package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"text/tabwriter"

	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudacmp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/internal/capturefiles"
)

const iketUsage = "usage: cudaprof iket [-dag file.iket_dag.json] [-scope warp|block|grid] [-pair-by-payload] [-critical-path] [-diff candidate.iket.json] [-chrome out.json] [-perfetto out.pftrace] [-flow flow.json] [-flush-region name] [-json] trace.iket.json"

const iketMaxBytes = 64 << 20

// IKETReport is the structured summary output of "cudaprof iket -json".
type IKETReport struct {
	Launches      int                      `json:"launches"`
	GraphLaunches int                      `json:"graphLaunches"`
	Warnings      []string                 `json:"warnings,omitempty"`
	Regions       []iket.RegionSummary     `json:"regions"`
	DAGName       string                   `json:"dagName,omitempty"`
	Edges         []iket.DAGEdgeSummary    `json:"edges,omitempty"`
	Violations    []iket.DAGViolation      `json:"violations,omitempty"`
	CriticalPath  *iket.CriticalPathReport `json:"critical_path,omitempty"`
	Validity      Validity                 `json:"validity"`
}

func readIKETTraceFile(path string) (*iket.Trace, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return iket.ParseTrace(io.LimitReader(f, iketMaxBytes))
}

func readIKETDAGFile(path string) (*iket.DAG, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	return iket.ParseDAG(io.LimitReader(f, iketMaxBytes))
}

func isCapturePath(path string, fi os.FileInfo) bool {
	if fi != nil && fi.IsDir() {
		return true
	}
	if isBundlePath(path) {
		return true
	}
	lower := strings.ToLower(path)
	return strings.HasSuffix(lower, ".cudaprof") || strings.HasSuffix(lower, ".pprof")
}

func readIKETPlainDir(dir string) (*iket.Trace, *cudacapture.Capture, error) {
	entries, err := os.ReadDir(dir)
	if err != nil {
		return nil, nil, err
	}
	var traceFiles []string
	var dagFiles []string
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}
		name := entry.Name()
		lower := strings.ToLower(name)
		if lower == "iket.dag.json" || lower == "iket_dag.json" ||
			strings.HasSuffix(lower, ".iket_dag.json") || strings.HasSuffix(lower, ".iket.dag.json") {
			dagFiles = append(dagFiles, name)
			continue
		}
		if strings.HasPrefix(lower, "iket_pid_") && strings.HasSuffix(lower, ".trace.json") ||
			lower == "iket.trace.json" || lower == "iket_trace.json" ||
			strings.HasSuffix(lower, ".iket.json") || strings.HasSuffix(lower, ".trace.json") {
			traceFiles = append(traceFiles, name)
		}
	}
	sort.Strings(traceFiles)
	sort.Strings(dagFiles)
	switch len(traceFiles) {
	case 0:
		return nil, nil, fmt.Errorf("no IKET trace files in directory %s", dir)
	case 1:
		tr, err := readIKETTraceFile(filepath.Join(dir, traceFiles[0]))
		if err != nil {
			return nil, nil, err
		}
		var cap *cudacapture.Capture
		if len(dagFiles) > 0 {
			cap = &cudacapture.Capture{Files: make(map[string][]byte, len(dagFiles))}
			for _, df := range dagFiles {
				if data, err := os.ReadFile(filepath.Join(dir, df)); err == nil {
					cap.Files[df] = data
				}
			}
		}
		return tr, cap, nil
	default:
		return nil, nil, fmt.Errorf("multiple IKET trace files in directory %s: %s", dir, strings.Join(traceFiles, ", "))
	}
}

func readIKETInput(path string) (*iket.Trace, *cudacapture.Capture, error) {
	fi, err := os.Stat(path)
	if err != nil {
		return nil, nil, err
	}
	if fi.IsDir() {
		if _, err := os.Stat(filepath.Join(path, "manifest.json")); err != nil {
			if _, err2 := os.Stat(filepath.Join(path, "gpu.pprof")); err2 != nil {
				return readIKETPlainDir(path)
			}
		}
	}
	if isCapturePath(path, fi) {
		cap, err := readCapturePath(path)
		if err != nil {
			return nil, nil, err
		}
		tr, _, err := capturefiles.IKET(cap)
		if err != nil {
			return nil, cap, err
		}
		if tr == nil {
			return nil, cap, fmt.Errorf("no IKET trace in capture %s", path)
		}
		return tr, cap, nil
	}
	if !strings.HasSuffix(strings.ToLower(path), ".json") {
		if cap, err := readCapturePath(path); err == nil && cap != nil {
			tr, _, err := capturefiles.IKET(cap)
			if err != nil {
				return nil, cap, err
			}
			if tr == nil {
				return nil, cap, fmt.Errorf("no IKET trace in capture %s", path)
			}
			return tr, cap, nil
		}
	}
	tr, err := readIKETTraceFile(path)
	if err != nil {
		return nil, nil, err
	}
	return tr, nil, nil
}

func runIKETCommand(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("iket", flag.ContinueOnError)
	fs.SetOutput(io.Discard)
	dagPath := fs.String("dag", "", "path to compile-time *.iket_dag.json dependency graph")
	scope := fs.String("scope", "warp", "DAG scope (warp, block, or grid)")
	pairByPayload := fs.Bool("pair-by-payload", false, "pair DAG source and target ranges by matching non-zero payload instead of position")
	criticalPath := fs.Bool("critical-path", false, "compute and report DAG critical path and per-region slack")
	diffPath := fs.String("diff", "", "path to candidate *.iket.json trace for differential analysis")
	chromePath := fs.String("chrome", "", "path to write Chrome/Perfetto Trace Event JSON")
	perfettoPath := fs.String("perfetto", "", "path to write Perfetto .pftrace protobuf")
	flowPath := fs.String("flow", "", "path to write Perfetto flow-enabled JSON")
	flushRegion := fs.String("flush-region", "", "promote shared-memory flush ranges with this region name to internal events")
	jsonOut := fs.Bool("json", false, "emit structured JSON report")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			_, err = fmt.Fprintln(stdout, iketUsage)
			return err
		}
		return fmt.Errorf("cudaprof: iket: %w", err)
	}
	if fs.NArg() != 1 {
		return errors.New(iketUsage)
	}
	switch iket.DAGScope(*scope) {
	case iket.ScopeWarp, iket.ScopeBlock, iket.ScopeGrid:
	default:
		return fmt.Errorf("cudaprof: iket: unsupported DAG scope %q", *scope)
	}

	it, baseCap, err := readIKETInput(fs.Arg(0))
	if err != nil {
		return fmt.Errorf("cudaprof: iket: %w", err)
	}

	if *flushRegion != "" {
		if _, _, err := it.PromoteFlushRangesToInternalEvents(*flushRegion); err != nil {
			return fmt.Errorf("cudaprof: iket: %w", err)
		}
	}

	var dag *iket.DAG
	if *dagPath != "" {
		dag, err = readIKETDAGFile(*dagPath)
		if err != nil {
			return fmt.Errorf("cudaprof: iket: %w", err)
		}
	} else if baseCap != nil {
		dag, _, err = capturefiles.IKETDAG(baseCap)
		if err != nil {
			return fmt.Errorf("cudaprof: iket: %w", err)
		}
	}

	if *chromePath != "" {
		var buf bytes.Buffer
		if err := it.WriteChromeTraceWithPayloads(&buf); err != nil {
			return fmt.Errorf("cudaprof: iket: encode chrome trace: %w", err)
		}
		if err := os.WriteFile(*chromePath, buf.Bytes(), 0644); err != nil {
			return fmt.Errorf("cudaprof: iket: write chrome trace: %w", err)
		}
	}

	if *perfettoPath != "" {
		var buf bytes.Buffer
		if err := it.WritePerfetto(&buf); err != nil {
			return fmt.Errorf("cudaprof: iket: encode perfetto trace: %w", err)
		}
		if err := os.WriteFile(*perfettoPath, buf.Bytes(), 0644); err != nil {
			return fmt.Errorf("cudaprof: iket: write perfetto trace: %w", err)
		}
	}

	if *flowPath != "" {
		f, err := os.Create(*flowPath)
		if err != nil {
			return fmt.Errorf("cudaprof: iket: create flow trace: %w", err)
		}
		if err := iket.WritePerfettoFlowJSON(f, it, dag); err != nil {
			f.Close()
			return fmt.Errorf("cudaprof: iket: write flow trace: %w", err)
		}
		if err := f.Close(); err != nil {
			return fmt.Errorf("cudaprof: iket: close flow trace: %w", err)
		}
	}

	if *diffPath != "" {
		candTrace, candCap, err := readIKETInput(*diffPath)
		if err != nil {
			return fmt.Errorf("cudaprof: iket: open candidate trace: %w", err)
		}
		if dag == nil && *dagPath == "" && candCap != nil {
			dag, _, err = capturefiles.IKETDAG(candCap)
			if err != nil {
				return fmt.Errorf("cudaprof: iket: %w", err)
			}
		}
		if *flushRegion != "" {
			if _, _, err := candTrace.PromoteFlushRangesToInternalEvents(*flushRegion); err != nil {
				return fmt.Errorf("cudaprof: iket: %w", err)
			}
		}
		comp, err := cudacmp.CompareIKET(it, candTrace, dag)
		if err != nil {
			return fmt.Errorf("cudaprof: iket: %w", err)
		}
		comp.Validity = buildIKETDiffValidity(it, candTrace, dag, comp, baseCap, candCap)
		if *jsonOut {
			enc := json.NewEncoder(stdout)
			enc.SetIndent("", "  ")
			if err := enc.Encode(comp); err != nil {
				return fmt.Errorf("cudaprof: iket: encode diff report: %w", err)
			}
		} else {
			if err := writeIKETDiffTextReport(stdout, comp, dag != nil); err != nil {
				return err
			}
		}
		if comp.CandidateViolations > 0 {
			return fmt.Errorf("cudaprof: iket: %d candidate DAG dependency violation(s)", comp.CandidateViolations)
		}
		return nil
	}

	regions, err := it.SummarizeRegions()
	if err != nil {
		return fmt.Errorf("cudaprof: iket: %w", err)
	}

	graphLaunches := 0
	for _, gls := range it.GraphLaunches {
		graphLaunches += len(gls)
	}
	rep := IKETReport{
		Launches:      len(it.Launches),
		GraphLaunches: graphLaunches,
		Regions:       regions,
	}
	if len(it.StringTable) > iket.StringTableWarnThreshold {
		rep.Warnings = append(rep.Warnings, fmt.Sprintf("stringTable has %d entries (> %d); CUTLASS wider event-ID encoding applies",
			len(it.StringTable), iket.StringTableWarnThreshold))
	}

	if dag != nil {
		edges, violations, err := dag.CheckTraceWithOptions(it, iket.DAGCheckOptions{
			Scope:         iket.DAGScope(*scope),
			PairByPayload: *pairByPayload,
		})
		if err != nil {
			return fmt.Errorf("cudaprof: iket: %w", err)
		}
		rep.DAGName = dag.Name
		rep.Edges = edges
		rep.Violations = violations
		if *criticalPath {
			cp, err := dag.CriticalPath(it)
			if err != nil {
				return fmt.Errorf("cudaprof: iket: %w", err)
			}
			rep.CriticalPath = cp
		}
	}
	rep.Validity = buildIKETValidity(it, dag, rep.Violations, baseCap)

	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		if err := enc.Encode(rep); err != nil {
			return fmt.Errorf("cudaprof: iket: encode report: %w", err)
		}
	} else {
		if err := writeIKETTextReport(stdout, rep); err != nil {
			return err
		}
	}

	if len(rep.Violations) > 0 {
		var kinds []string
		for _, v := range rep.Violations {
			k := string(v.Kind)
			if k != "" && !slices.Contains(kinds, k) {
				kinds = append(kinds, k)
			}
		}
		if len(kinds) > 0 {
			return fmt.Errorf("cudaprof: iket: %d DAG dependency violation(s) (%s)", len(rep.Violations), strings.Join(kinds, ", "))
		}
		return fmt.Errorf("cudaprof: iket: %d DAG dependency violation(s)", len(rep.Violations))
	}
	return nil
}

func writeIKETTextReport(w io.Writer, rep IKETReport) error {
	if _, err := fmt.Fprintf(w, "IKET trace: %d launch(es), %d graph launch(es), %d region(s)\n",
		rep.Launches, rep.GraphLaunches, len(rep.Regions)); err != nil {
		return err
	}
	if _, err := fmt.Fprintf(w, "Validity:\n%s", rep.Validity.FormatLines("  ")); err != nil {
		return err
	}
	for _, warn := range rep.Warnings {
		if _, err := fmt.Fprintf(w, "warning: %s\n", warn); err != nil {
			return err
		}
	}
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	fmt.Fprintln(tw, "REGION\tRANGES\tMARKERS\tMIN_NS\tP50_NS\tMAX_NS\tTOTAL_NS")
	for _, r := range rep.Regions {
		fmt.Fprintf(tw, "%s\t%d\t%d\t%d\t%d\t%d\t%d\n",
			r.Name, r.Ranges, r.Markers, r.MinDurNs, r.P50DurNs, r.MaxDurNs, r.TotalDurNs)
	}
	if rep.DAGName != "" {
		fmt.Fprintf(tw, "\nDAG %s (%d edge(s), %d violation(s)):\n", rep.DAGName, len(rep.Edges), len(rep.Violations))
		fmt.Fprintln(tw, "SOURCE -> TARGET\tVIA\tCOUNT\tMIN_GAP_NS\tMAX_GAP_NS\tVIOLATIONS")
		for _, e := range rep.Edges {
			via := e.Via
			if via == "" {
				via = "-"
			}
			fmt.Fprintf(tw, "%s -> %s\t%s\t%d\t%d\t%d\t%d\n",
				e.Source, e.Target, via, e.Count, e.MinGapNs, e.MaxGapNs, e.Violations)
		}
	}
	if cp := rep.CriticalPath; cp != nil {
		fmt.Fprintf(tw, "\nCRITICAL PATH:\n")
		fmt.Fprintf(tw, "MakespanNs: %d\n", cp.MakespanNs)
		fmt.Fprintf(tw, "BottleneckRegion: %s\n", cp.BottleneckRegion)
		fmt.Fprintf(tw, "CriticalChain: %s\n", strings.Join(cp.CriticalChain, " -> "))
		fmt.Fprintln(tw, "REGION\tCOUNT\tMEAN_NS\tTOTAL_NS\tSLACK_NS\tON_CRITICAL_PATH")
		for _, nd := range cp.Nodes {
			fmt.Fprintf(tw, "%s\t%d\t%d\t%d\t%d\t%v\n",
				nd.Region, nd.Count, nd.MeanDurNs, nd.TotalDurNs, nd.SlackNs, nd.OnCriticalPath)
		}
	}
	return tw.Flush()
}

func iketDiffStatus(baseNs, candNs uint64, regressed bool) string {
	switch {
	case regressed || candNs > baseNs:
		return "REGRESSED"
	case candNs < baseNs:
		return "FASTER"
	default:
		return "SAME"
	}
}

func formatIKETSpeedup(speedup float64) string {
	if speedup <= 0 {
		return "-"
	}
	return fmt.Sprintf("%.2fx", speedup)
}

func writeIKETDiffTextReport(w io.Writer, comp *cudacmp.IKETComparison, hasDAG bool) error {
	var val Validity
	if v, ok := comp.Validity.(Validity); ok {
		val = v.Normalized()
	} else {
		val = Validity{}.Normalized()
	}
	if _, err := fmt.Fprintf(w, "Validity:\n%s", val.FormatLines("  ")); err != nil {
		return err
	}
	tw := tabwriter.NewWriter(w, 0, 4, 2, ' ', 0)
	fmt.Fprintf(tw, "IKET differential report: kernel=%s\n", comp.Kernel)
	fmt.Fprintln(tw, "REGION\tBASE_NS\tCAND_NS\tDELTA_NS\tSPEEDUP\tSTATUS")
	for _, r := range comp.Regions {
		status := iketDiffStatus(r.BaselineTotalNs, r.CandidateTotalNs, r.Regressed)
		fmt.Fprintf(tw, "%s\t%d\t%d\t%+d\t%s\t%s\n",
			r.Name,
			r.BaselineTotalNs,
			r.CandidateTotalNs,
			r.DeltaTotalNs,
			formatIKETSpeedup(r.Speedup),
			status,
		)
	}
	overallStatus := iketDiffStatus(comp.BaselineTotalNs, comp.CandidateTotalNs, comp.CandidateTotalNs > comp.BaselineTotalNs)
	fmt.Fprintf(tw, "OVERALL\t%d\t%d\t%+d\t%s\t%s\n",
		comp.BaselineTotalNs,
		comp.CandidateTotalNs,
		comp.DeltaTotalNs,
		formatIKETSpeedup(comp.OverallSpeedup),
		overallStatus,
	)

	if hasDAG {
		fmt.Fprintf(tw, "\nDAG EDGE DIFF (baseline_violations=%d, candidate_violations=%d):\n",
			comp.BaselineViolations, comp.CandidateViolations)
		fmt.Fprintln(tw, "SOURCE -> TARGET\tSYNC\tBASE_MIN_GAP_NS\tCAND_MIN_GAP_NS\tDELTA_MIN_GAP_NS\tBASE_VIOL\tCAND_VIOL\tNEW_VIOLATIONS")
		for _, e := range comp.Edges {
			syncKind := e.SyncKind
			if syncKind == "" {
				syncKind = "-"
			}
			fmt.Fprintf(tw, "%s -> %s\t%s\t%d\t%d\t%+d\t%d\t%d\t%v\n",
				e.Source,
				e.Target,
				syncKind,
				e.BaselineMinGapNs,
				e.CandidateMinGapNs,
				e.DeltaMinGapNs,
				e.BaselineViolations,
				e.CandidateViolations,
				e.NewViolations,
			)
		}
	}
	return tw.Flush()
}
