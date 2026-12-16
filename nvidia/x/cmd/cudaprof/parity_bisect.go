package main

import (
	"bytes"
	"cmp"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/host/eval"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const (
	parityBisectUsage = "usage: cudaprof parity-bisect -base-graph FILE -target-graph FILE [-target-repeat FILE]... [-rank-pattern RE] [-abs-tol N] [-rel-tol N] [-repro-out DIR] [-json] BASE TARGET"
	reproOnlyHeader   = "// REPRO_ONLY — microscope, not PARITY_QUALIFIED\n"
)

type parityRankResult struct {
	Rank       string                   `json:"rank"`
	Difference *eval.BoundaryDifference `json:"difference,omitempty"`
}

type parityLaunch struct {
	timeline.Activity
	image   string
	process uint64
}

func runParityBisect(args []string, w io.Writer) error {
	args, limits, err := parseReadLimits(args)
	if err != nil {
		return err
	}
	fs := flag.NewFlagSet("parity-bisect", flag.ContinueOnError)
	fs.SetOutput(w)
	fs.Usage = func() { fmt.Fprintln(w, parityBisectUsage) }
	baseGraph := fs.String("base-graph", "", "base node-level graph capture")
	targetGraph := fs.String("target-graph", "", "target node-level graph capture")
	rankPattern := fs.String("rank-pattern", "", "rank token regexp for multi-process captures")
	reproOut := fs.String("repro-out", "", "write a standalone harness for the first divergent target launch")
	asJSON := fs.Bool("json", false, "write the per-rank report as JSON")
	absTol := fs.Float64("abs-tol", 0, "absolute tolerance with typed snapshots")
	relTol := fs.Float64("rel-tol", 0, "relative tolerance with typed snapshots")
	var targetRepeats []string
	fs.Func("target-repeat", "additional target eager capture for K>=2 repeatability-first check (repeatable)", func(v string) error {
		if v = strings.TrimSpace(v); v == "" {
			return errors.New("empty -target-repeat path")
		}
		targetRepeats = append(targetRepeats, v)
		return nil
	})
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return err
	}
	if fs.NArg() != 2 || *baseGraph == "" || *targetGraph == "" {
		return errors.New(parityBisectUsage)
	}
	var pattern *regexp.Regexp
	if *rankPattern != "" {
		pattern, err = regexp.Compile(*rankPattern)
		if err != nil {
			return err
		}
	}
	var captures [4]map[string]*cudaprof.Capture
	for i, p := range []string{fs.Arg(0), fs.Arg(1), *baseGraph, *targetGraph} {
		cap, err := readCapturePathLimits(p, limits)
		if err != nil {
			return err
		}
		captures[i], err = parityRanks(cap, pattern)
		if err != nil {
			return fmt.Errorf("rank capture %s: %w", p, err)
		}
		if i != 0 && !slices.Equal(slices.Sorted(maps.Keys(captures[0])), slices.Sorted(maps.Keys(captures[i]))) {
			return fmt.Errorf("capture %s has a different rank inventory", p)
		}
	}
	repeatCaptures := make([]map[string]*cudaprof.Capture, len(targetRepeats))
	for i, p := range targetRepeats {
		cap, err := readCapturePathLimits(p, limits)
		if err != nil {
			return err
		}
		repeatCaptures[i], err = parityRanks(cap, pattern)
		if err != nil {
			return fmt.Errorf("rank capture %s: %w", p, err)
		}
		if !slices.Equal(slices.Sorted(maps.Keys(captures[0])), slices.Sorted(maps.Keys(repeatCaptures[i]))) {
			return fmt.Errorf("capture %s has a different rank inventory", p)
		}
	}
	var results []parityRankResult
	first := -1
	for _, rank := range slices.Sorted(maps.Keys(captures[0])) {
		var boundaries [2][]eval.KernelBoundaryRecord
		for i := range boundaries {
			eager, graph := captures[i][rank], captures[i+2][rank]
			boundaries[i], err = verifiedParityBoundaries(eager, graph, rank)
			if err != nil {
				return fmt.Errorf("rank %s arm %d: %w", rank, i+1, err)
			}
		}
		for i, repCap := range repeatCaptures {
			trialN, err := verifiedParityBoundaries(repCap[rank], captures[3][rank], rank)
			if err != nil {
				return fmt.Errorf("rank %s repeat trial %d: %w", rank, i+2, err)
			}
			d, err := eval.CompareKernelBoundaries(boundaries[1], trialN, 0, 0)
			if err != nil {
				return fmt.Errorf("rank %s repeat trial %d: %w", rank, i+2, err)
			}
			if d != nil {
				return &exitCodeError{
					Code: 3,
					Err:  fmt.Errorf("NONDETERMINISTIC: rank %s launch_idx %d %s differed between trial 1 and trial %d", rank, d.LaunchIndex, d.Kernel, i+2),
				}
			}
		}
		d, err := eval.CompareKernelBoundaries(boundaries[0], boundaries[1], *absTol, *relTol)
		if err != nil {
			return fmt.Errorf("rank %s: %w", rank, err)
		}
		if d != nil && (first < 0 || d.LaunchIndex < results[first].Difference.LaunchIndex) {
			first = len(results)
		}
		results = append(results, parityRankResult{rank, d})
	}
	if *asJSON {
		if err := json.NewEncoder(w).Encode(results); err != nil {
			return err
		}
	} else {
		for _, r := range results {
			if r.Difference == nil {
				fmt.Fprintf(w, "%s: all described launch buffers match\n", r.Rank)
				continue
			}
			d := r.Difference
			fmt.Fprintf(w, "%s launch %d %s: inputs_identical=%t outputs_differ=%t\n", r.Rank, d.LaunchIndex, d.Kernel, d.InputsIdentical, d.OutputsDiffer)
			if d.TypedComparison {
				fmt.Fprintf(w, "  max_abs_diff=%g max_rel_diff=%g nonfinite_diffs=%d\n", d.MaxAbsDiff, d.MaxRelDiff, d.NonfiniteDiffs)
			} else if *absTol != 0 || *relTol != 0 {
				fmt.Fprintln(w, "  tolerance scoring requires explicit typed snapshots; compared exact digests")
			}
		}
	}
	if first < 0 {
		return nil
	}
	if *reproOut != "" {
		r := results[first]
		cap := captures[1][r.Rank]
		index := r.Difference.LaunchIndex
		opts := reproKernelOptions{iters: 20, warmup: 5, launchIndex: &index}
		cfg, image, err := buildReproKernelConfig(cap, fs.Arg(1), regexp.MustCompile(".*"), opts)
		if err != nil {
			return fmt.Errorf("repro-kernel launch %d: %w", index, err)
		}
		cfg.Source.Rank = r.Rank
		if _, err := writeReproKernelHarness(*reproOut, cfg, image); err != nil {
			return err
		}
		if err := writeParityReproGoTest(*reproOut, cfg, r.Rank, index); err != nil {
			return err
		}
	}
	r := results[first]
	return &exitCodeError{Code: 2, Err: fmt.Errorf("first divergent launch: rank %s launch_idx %d", r.Rank, r.Difference.LaunchIndex)}
}

func parityRanks(cap *cudaprof.Capture, pattern *regexp.Regexp) (map[string]*cudaprof.Capture, error) {
	maxRecords, maxBytes := decodeLimits(cap, 0, 0)
	procs, err := timeline.SplitProcessesLimits(cap, maxRecords, maxBytes)
	if err != nil {
		return nil, err
	}
	if len(procs) == 1 && pattern == nil {
		return map[string]*cudaprof.Capture{"rank0": procs[0].Capture}, nil
	}
	ranks, err := processRanks(cap, pattern, io.Discard)
	if err != nil {
		return nil, err
	}
	out := make(map[string]*cudaprof.Capture)
	for _, r := range ranks {
		if strings.HasPrefix(r.Name, "pid") && pattern == nil {
			return nil, errors.New("rank identity is ambiguous; provide -rank-pattern")
		}
		out[r.Name] = r.Capture
	}
	return out, nil
}

func orderedParityLaunches(cap *cudaprof.Capture, graph bool) ([]parityLaunch, error) {
	journals, err := timeline.Journals(cap)
	if err != nil {
		return nil, err
	}
	maxRecords, maxBytes := decodeLimits(cap, 0, 0)
	recs, err := timeline.Decode(journals, maxRecords, maxBytes)
	if err != nil {
		return nil, err
	}
	if err := recs.CheckTimed(); err != nil {
		return nil, err
	}
	if len(recs.Graphs) != 0 {
		return nil, errors.New("graph replay envelopes hide kernel order; use --graph-trace=node")
	}
	owners := make(map[string]timeline.Journal)
	for _, j := range recs.Journals {
		owners[j.Name] = j
	}
	out := make([]parityLaunch, 0, len(recs.Activities))
	if len(recs.Journals) != 1 {
		return nil, errors.New("launch order requires a single process generation; select a rank")
	}
	owner := recs.Journals[0]
	images := make(map[uint32]string)
	for _, m := range cap.Modules {
		if pid, generation, ok := parseWorkerPrefix(m.ID); ok && (pid != owner.Process || generation != owner.Generation) {
			continue
		}
		if m.DriverID == 0 || m.ImageSHA256 == "" {
			continue
		}
		if prev, ok := images[m.DriverID]; ok && prev != m.ImageSHA256 {
			return nil, fmt.Errorf("ambiguous image for module %d", m.DriverID)
		}
		images[m.DriverID] = m.ImageSHA256
	}
	for _, a := range recs.Activities {
		if a.Subtype != "kernel" {
			continue
		}
		if !graph && (a.GraphID != 0 || a.GraphNodeID != 0) {
			return nil, errors.New("parity checksums require eager execution; found graph nodes")
		}
		if graph && a.GraphID == 0 {
			continue
		}
		image := images[a.Module]
		if image == "" {
			return nil, fmt.Errorf("kernel %q has no unambiguous module image digest", a.Name)
		}
		out = append(out, parityLaunch{a, image, owners[a.Journal].Process})
	}
	slices.SortFunc(out, func(a, b parityLaunch) int {
		return cmp.Compare(a.Start, b.Start)
	})
	for i := 1; i < len(out); i++ {
		if out[i-1].End > out[i].Start {
			return nil, fmt.Errorf("launches %d and %d overlap; serial order is ambiguous", i-1, i)
		}
	}
	if len(out) == 0 {
		return nil, errors.New("capture has no matching kernel launches")
	}
	return out, nil
}

func verifiedParityBoundaries(eager, graph *cudaprof.Capture, rank string) ([]eval.KernelBoundaryRecord, error) {
	a, err := orderedParityLaunches(eager, false)
	if err != nil {
		return nil, err
	}
	g, err := orderedParityLaunches(graph, true)
	if err != nil {
		return nil, err
	}
	if len(a) != len(g) {
		return nil, fmt.Errorf("eager and graph launch counts differ (%d vs %d)", len(a), len(g))
	}
	for i, v := range a {
		if v.Name != g[i].Name || v.Grid != g[i].Grid || v.Block != g[i].Block || v.image != g[i].image {
			return nil, fmt.Errorf("eager and graph launch provenance differs at launch_idx %d", i)
		}
	}
	var data eval.KernelBoundaryReceipt
	b, ok := eager.Files["parity-"+rank+".json"]
	if !ok {
		return nil, fmt.Errorf("missing workload boundary receipt for %s", rank)
	}
	dec := json.NewDecoder(bytes.NewReader(b))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&data); err != nil {
		return nil, err
	}
	if err := dec.Decode(new(any)); err != io.EOF {
		return nil, errors.New("boundary receipt contains trailing content")
	}
	if data.Process == 0 || data.Process != a[0].process {
		return nil, errors.New("boundary receipt does not name the journal process")
	}
	if len(data.Launches) != len(a) {
		return nil, fmt.Errorf("boundary receipt covers %d of %d observed launches", len(data.Launches), len(a))
	}
	outputs := 0
	for i, r := range data.Launches {
		if r.LaunchIndex != i || r.Correlation == 0 || r.Correlation != a[i].Correlation ||
			r.Kernel != a[i].Name || r.Grid != a[i].Grid || r.Block != a[i].Block {
			return nil, fmt.Errorf("boundary receipt disagrees with captured kernel at launch_idx %d", i)
		}
		outputs += len(r.Outputs)
	}
	if outputs == 0 {
		return nil, errors.New("boundary receipt has no described output buffers")
	}
	return data.Launches, nil
}

func writeParityReproGoTest(outDir string, cfg *ReproKernelConfig, rank string, launchIdx int) error {
	msg := fmt.Sprintf("REPRO_ONLY microscope for rank=%s launch_idx=%d kernel=%s; inspect launch_config.json", rank, launchIdx, cfg.Kernel)
	src := fmt.Sprintf("%spackage repro\n\nimport \"testing\"\n\nfunc TestReproMicroscope(t *testing.T) {\n\tt.Skip(%q)\n}\n", reproOnlyHeader, msg)
	return os.WriteFile(filepath.Join(outDir, "repro_test.go"), []byte(src), 0o644)
}
