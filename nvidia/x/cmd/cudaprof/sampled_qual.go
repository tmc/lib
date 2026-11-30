package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
)

const sampledQualUsage = `Usage: cudaprof qualify-sampled -manifest FILE -markdown FILE

The manifest is a JSON object with bursts, full_node, and sampled_node.
Each has a provenance object with gpu_sm, driver, cuda, workload, and metric.
bursts has blocks, an array of at least two ordered U/P/P/U blocks, each
with u1_ms, p1_ms, p2_ms, and u2_ms. Both node controls have a path to a
capture or finalized journal, relative to the manifest. Use the same
configuration for all three provenance objects. JSON is written to stdout.
Exit status is 0 for PASS, 1 for FAIL, and 3 for HOLD.
`

const (
	sampledOverheadLimit = 4.0
	sampledShareLimit    = 2.0
	sampledQualMaxJSON   = 1 << 20
)

type sampledProvenance struct {
	GPUSM    string `json:"gpu_sm"`
	Driver   string `json:"driver"`
	CUDA     string `json:"cuda"`
	Workload string `json:"workload"`
	Metric   string `json:"metric"`
}

type sampledBurstBlock struct {
	U1 float64 `json:"u1_ms"`
	P1 float64 `json:"p1_ms"`
	P2 float64 `json:"p2_ms"`
	U2 float64 `json:"u2_ms"`
}

type sampledControl struct {
	Path       string            `json:"path"`
	Provenance sampledProvenance `json:"provenance"`
}

type sampledQualManifest struct {
	Bursts struct {
		Provenance sampledProvenance   `json:"provenance"`
		Blocks     []sampledBurstBlock `json:"blocks"`
	} `json:"bursts"`
	FullNode    sampledControl `json:"full_node"`
	SampledNode sampledControl `json:"sampled_node"`
}

type sampledQualReceipt struct {
	Verdict          string                          `json:"verdict"`
	Reasons          []string                        `json:"reasons"`
	Provenance       sampledProvenance               `json:"provenance"`
	BlockOverheadPct []float64                       `json:"block_overhead_pct,omitempty"`
	OverheadPct      *float64                        `json:"overhead_pct,omitempty"`
	MaxOverheadPct   float64                         `json:"max_overhead_pct"`
	MaxSharePP       float64                         `json:"max_share_pp"`
	Shares           *timeline.KernelShareComparison `json:"shares,omitempty"`
	Sampling         []timeline.GraphNodeSampling    `json:"graph_node_sampling,omitempty"`
}

func runSampledQual(args []string, stdout io.Writer) error {
	fs := flag.NewFlagSet("qualify-sampled", flag.ContinueOnError)
	fs.SetOutput(stdout)
	fs.Usage = func() { fmt.Fprint(stdout, sampledQualUsage) }
	manifest := fs.String("manifest", "", "recorded bursts and capture paths")
	markdown := fs.String("markdown", "", "new Markdown receipt path")
	if err := fs.Parse(args); err != nil {
		if errors.Is(err, flag.ErrHelp) {
			return nil
		}
		return &exitCodeError{Code: 2, Err: err}
	}
	if *manifest == "" || *markdown == "" || fs.NArg() != 0 {
		return &exitCodeError{Code: 2, Err: errors.New(sampledQualUsage)}
	}
	m, err := readSampledQualManifest(*manifest)
	if err != nil {
		return &exitCodeError{Code: 2, Err: err}
	}
	result := qualifySampled(m, func(path string) (timeline.Records, error) {
		mode := "node"
		if path == m.SampledNode.Path {
			mode = "node-sampled"
		}
		if !filepath.IsAbs(path) {
			path = filepath.Join(filepath.Dir(*manifest), path)
		}
		return readSampledQualRecords(path, mode)
	})
	f, err := os.OpenFile(*markdown, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0644)
	if err != nil {
		return err
	}
	err = writeSampledQualMarkdown(f, result)
	if err := errors.Join(err, f.Close()); err != nil {
		return err
	}
	enc := json.NewEncoder(stdout)
	enc.SetIndent("", "  ")
	if err := enc.Encode(result); err != nil {
		return err
	}
	switch result.Verdict {
	case "PASS":
		return nil
	case "HOLD":
		return &exitCodeError{Code: 3}
	default:
		return &exitCodeError{Code: 1}
	}
}

func readSampledQualManifest(path string) (sampledQualManifest, error) {
	var m sampledQualManifest
	f, err := os.Open(path)
	if err != nil {
		return m, err
	}
	defer f.Close()
	data, err := io.ReadAll(io.LimitReader(f, sampledQualMaxJSON+1))
	if err != nil {
		return m, err
	}
	if len(data) > sampledQualMaxJSON {
		return m, fmt.Errorf("qualify-sampled: manifest exceeds %d bytes", sampledQualMaxJSON)
	}
	d := json.NewDecoder(strings.NewReader(string(data)))
	d.DisallowUnknownFields()
	if err := d.Decode(&m); err != nil {
		return m, fmt.Errorf("qualify-sampled: decode manifest: %w", err)
	}
	if err := d.Decode(new(any)); err != io.EOF {
		return m, fmt.Errorf("qualify-sampled: manifest must contain one JSON object")
	}
	return m, nil
}

func readSampledQualRecords(path, mode string) (timeline.Records, error) {
	f, err := os.Open(path)
	if err != nil {
		return timeline.Records{}, err
	}
	defer f.Close()
	cap, captureErr := cudaprof.Read(f)
	if captureErr == nil {
		journals, err := timeline.Journals(cap)
		if err != nil {
			return timeline.Records{}, err
		}
		return decodeSampledQualJournals(journals, mode)
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return timeline.Records{}, err
	}
	data, err := io.ReadAll(io.LimitReader(f, cudaprof.MaxCaptureInputBytes+1))
	if err != nil {
		return timeline.Records{}, err
	}
	if int64(len(data)) > cudaprof.MaxCaptureInputBytes {
		return timeline.Records{}, fmt.Errorf("capture exceeds input byte limit")
	}
	records, err := decodeSampledQualJournals(map[string][]byte{filepath.Base(path): data}, mode)
	if err != nil {
		return timeline.Records{}, fmt.Errorf("read %s as capture or journal: %w", path, errors.Join(captureErr, err))
	}
	return records, nil
}

func decodeSampledQualJournals(journals map[string][]byte, mode string) (timeline.Records, error) {
	records, err := timeline.Decode(journals, timeline.MaxRecords, cudaprof.MaxCaptureInputBytes)
	if err != nil {
		return timeline.Records{}, err
	}
	for _, j := range records.Journals {
		if !j.NoCUDA {
			if err := checkSampledQualJournal(journals[j.Name], mode); err != nil {
				return timeline.Records{}, fmt.Errorf("journal %q: %w", j.Name, err)
			}
		}
	}
	return records, nil
}

func checkSampledQualJournal(data []byte, wantMode string) error {
	r, err := timeline.OpenJournal(data, cudaprof.MaxCaptureInputBytes)
	if err != nil {
		return err
	}
	defer r.Close()
	d := wire.NewDecoder(r, wire.Limits{MaxRecords: timeline.MaxRecords})
	var capability, finalized bool
	for {
		rec, err := d.Next()
		if err == io.EOF {
			break
		}
		if err != nil {
			return err
		}
		switch rec.Kind {
		case wire.KindCapability:
			var v struct {
				Mode string `json:"graph_trace_mode"`
			}
			if err := json.Unmarshal(rec.Payload, &v); err != nil {
				return err
			}
			if capability || v.Mode != wantMode {
				return fmt.Errorf("requires graph trace mode %q, got %q", wantMode, v.Mode)
			}
			capability = true
		case wire.KindFinalized:
			var v struct {
				State string `json:"state"`
			}
			if err := json.Unmarshal(rec.Payload, &v); err != nil {
				return err
			}
			if finalized || v.State != "collected" {
				return fmt.Errorf("requires a collected finalized journal, got state %q", v.State)
			}
			finalized = true
		}
	}
	if !capability || !finalized {
		return fmt.Errorf("missing graph trace capability or finalized record")
	}
	return nil
}

func qualifySampled(m sampledQualManifest, read func(string) (timeline.Records, error)) sampledQualReceipt {
	r := sampledQualReceipt{
		Verdict: "FAIL", Provenance: m.Bursts.Provenance,
		MaxOverheadPct: sampledOverheadLimit, MaxSharePP: sampledShareLimit,
	}
	p := m.Bursts.Provenance
	for _, field := range []string{p.GPUSM, p.Driver, p.CUDA, p.Workload, p.Metric} {
		if strings.TrimSpace(field) == "" {
			r.Reasons = []string{"all five provenance fields are required"}
			return r
		}
	}
	if m.FullNode.Provenance != p || m.SampledNode.Provenance != p {
		r.Reasons = []string{"burst and node-control provenance must match"}
		return r
	}
	if m.FullNode.Path == "" || m.SampledNode.Path == "" || m.FullNode.Path == m.SampledNode.Path {
		r.Reasons = []string{"distinct full-node and sampled-node controls are required"}
		return r
	}
	if len(m.Bursts.Blocks) < 2 {
		r.Reasons = []string{"need at least two complete U/P/P/U blocks"}
		return r
	}
	var baseline []float64
	for i, b := range m.Bursts.Blocks {
		for _, ms := range []float64{b.U1, b.P1, b.P2, b.U2} {
			if ms <= 0 || math.IsNaN(ms) || math.IsInf(ms, 0) {
				r.Reasons = []string{fmt.Sprintf("block %d must provide four positive finite burst times", i+1)}
				return r
			}
		}
		baseline = append(baseline, b.U1, b.U2)
		delta := 100 * ((b.P1/2+b.P2/2)/(b.U1/2+b.U2/2) - 1)
		if math.IsInf(delta, 0) || math.IsNaN(delta) {
			r.Reasons = []string{fmt.Sprintf("block %d yields a non-finite overhead", i+1)}
			return r
		}
		r.BlockOverheadPct = append(r.BlockOverheadPct, delta)
	}
	full, err := read(m.FullNode.Path)
	if err != nil {
		r.Reasons = []string{fmt.Sprintf("read full-node control: %v", err)}
		return r
	}
	sampled, err := read(m.SampledNode.Path)
	if err != nil {
		r.Reasons = []string{fmt.Sprintf("read sampled-node control: %v", err)}
		return r
	}
	shares, err := timeline.CompareKernelShares(full, sampled)
	if err != nil {
		r.Reasons = []string{err.Error()}
		return r
	}
	r.Shares = &shares
	r.Sampling = sampled.GraphNodeSamples()
	slices.Sort(baseline)
	for i := 2; i <= len(baseline)-2; i++ {
		lo, hi := baseline[i-1], baseline[i]
		span := max(lo-baseline[0], baseline[len(baseline)-1]-hi)
		if hi-lo > 2*span && hi-lo > 0.02*hi {
			r.Verdict = "HOLD"
			r.Reasons = []string{fmt.Sprintf("unprofiled baseline splits between %.4g and %.4g ms (%d and %d observations)", lo, hi, i, len(baseline)-i)}
			return r
		}
	}
	blockOverheads := slices.Clone(r.BlockOverheadPct)
	slices.Sort(blockOverheads)
	mid := len(blockOverheads) / 2
	overhead := blockOverheads[mid]
	if len(blockOverheads)%2 == 0 {
		overhead = blockOverheads[mid-1]/2 + overhead/2
	}
	r.OverheadPct = &overhead
	// Allow roundoff at an exact boundary, without rounding measured values.
	if overhead > sampledOverheadLimit+1e-12 {
		r.Reasons = append(r.Reasons, fmt.Sprintf("median paired overhead %.6g%% exceeds %.1f%%", overhead, sampledOverheadLimit))
	}
	if shares.MaxDeltaPP > sampledShareLimit+1e-12 {
		r.Reasons = append(r.Reasons, fmt.Sprintf("maximum kernel share delta %.6g pp exceeds %.1f pp", shares.MaxDeltaPP, sampledShareLimit))
	}
	if len(shares.Missing)+len(shares.Extra) != 0 {
		r.Reasons = append(r.Reasons, fmt.Sprintf("kernel sets differ: %d missing, %d extra", len(shares.Missing), len(shares.Extra)))
	}
	if len(r.Reasons) == 0 {
		r.Verdict = "PASS"
		r.Reasons = []string{"median paired overhead and maximum kernel share delta satisfy their limits"}
	}
	return r
}

func writeSampledQualMarkdown(w io.Writer, r sampledQualReceipt) error {
	var b strings.Builder
	fmt.Fprintf(&b, "# Sampled-node qualification\n\n**%s**\n\n", r.Verdict)
	for _, reason := range r.Reasons {
		fmt.Fprintf(&b, "- %s\n", reason)
	}
	p := r.Provenance
	fmt.Fprintf(&b, "\nGPU/SM %s · Driver %s · CUDA %s · Workload %s · Metric %s\n",
		p.GPUSM, p.Driver, p.CUDA, p.Workload, p.Metric)
	if r.OverheadPct != nil {
		fmt.Fprintf(&b, "\nMedian paired U/P/P/U overhead %.6g%% (limit %.1f%%).\n", *r.OverheadPct, r.MaxOverheadPct)
	}
	if r.Shares != nil {
		fmt.Fprintf(&b, "\nMaximum kernel share delta %.6g pp (limit %.1f pp). L1 delta %.6g pp.\n",
			r.Shares.MaxDeltaPP, r.MaxSharePP, r.Shares.L1DeltaPP)
	}
	_, err := io.WriteString(w, b.String())
	return err
}
