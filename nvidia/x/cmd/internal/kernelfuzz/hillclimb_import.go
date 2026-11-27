package kernelfuzz

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cuptix/benchfmt"
)

// ImportCudaprofReceipt reads a compare JSON report or a benchfmt version 1 run
// and optionally attaches findings from an advise JSON report. A compare
// report provides paired operation medians but cannot establish ABBA order.
func ImportCudaprofReceipt(compare, advice []byte, operation string) (*GPUReceipt, error) {
	return importCudaprofReceipt(compare, advice, operation, false)
}

func importCudaprofReceipt(compare, advice []byte, operation string, allowPlanned bool) (*GPUReceipt, error) {
	var fields map[string]json.RawMessage
	if err := json.Unmarshal(compare, &fields); err != nil {
		return nil, fmt.Errorf("decode cudaprof comparison: %w", err)
	}
	var g *GPUReceipt
	var err error
	switch {
	case fields["version"] != nil && fields["samples"] != nil:
		g, err = importBenchRun(compare, allowPlanned)
	case fields["base"] != nil && fields["target"] != nil:
		g, err = importCompareReport(compare, operation)
	default:
		err = errors.New("expected compare base/target or versioned benchfmt samples")
	}
	if err != nil {
		return nil, fmt.Errorf("import cudaprof comparison: %w", err)
	}
	if advice != nil {
		g.AdviseTopCauses, err = importAdvise(advice)
		if err != nil {
			return nil, fmt.Errorf("import cudaprof advise: %w", err)
		}
	}
	return g, nil
}

func importCompareReport(src []byte, operation string) (*GPUReceipt, error) {
	type side struct {
		Device string `json:"device"`
	}
	type op struct {
		Name   string  `json:"op"`
		Base   float64 `json:"base_median_ns"`
		Target float64 `json:"target_median_ns"`
	}
	var rep struct {
		Base   *side `json:"base"`
		Target *side `json:"target"`
		Ops    []op  `json:"ops"`
	}
	if err := json.Unmarshal(src, &rep); err != nil {
		return nil, err
	}
	if rep.Base == nil || rep.Target == nil {
		return nil, errors.New("compare report requires both capture sides")
	}
	var selected *op
	for i := range rep.Ops {
		row := &rep.Ops[i]
		if row.Name == operation {
			if selected != nil {
				return nil, fmt.Errorf("multiple compare rows for operation %q", operation)
			}
			selected = row
		}
	}
	if selected == nil && len(rep.Ops) == 1 {
		selected = &rep.Ops[0]
	}
	if selected == nil {
		return nil, fmt.Errorf("no unique median row for operation %q", operation)
	}
	g, err := importedMedians(selected.Base, selected.Target)
	if err != nil {
		return nil, err
	}
	if rep.Base.Device == rep.Target.Device {
		g.DeviceName = rep.Base.Device
	}
	g.ConsistencyNote = "compare report has no ordered ABBA trials or driver/CUDA provenance"
	return g, nil
}

func importBenchRun(src []byte, allowPlanned bool) (*GPUReceipt, error) {
	run, err := benchfmt.Decode(bytes.NewReader(src))
	if err != nil {
		return nil, err
	}
	if err := benchfmt.Write(io.Discard, run); err != nil {
		return nil, err
	}
	first := run.Samples[0]
	keys := []string{"device_name", "driver_version", "cuda_version"}
	device := make(map[string]string)
	for _, key := range keys {
		device[key] = strings.TrimSpace(first.Provenance[key])
	}
	var a, b, ordered []float64
	orderOK := len(run.Samples) >= 4 && len(run.Samples)%4 == 0
	sameWork := true
	// Benchfmt preserves the input sample order. An ABBA producer records
	// A for baseline and B for candidate in each sample's provenance.
	for i, sample := range run.Samples {
		if !allowPlanned && (sample.Source == "cudaprof campaign" || sample.Provenance["optimizer_plan_sha256"] != "" ||
			sample.Provenance["site_window_receipt_sha256"] != "" || sample.Provenance["site_window_verifier_sha256"] != "") {
			return nil, errors.New("campaign benchmark requires the planned optimizer and site window path")
		}
		sameWork = sameWork && sample.Name == first.Name && sample.Scope == first.Scope
		for _, key := range keys {
			if strings.TrimSpace(sample.Provenance[key]) != device[key] {
				device[key] = ""
			}
		}
		var ns float64
		for _, m := range sample.Measurements {
			if m.Kind == "device-elapsed" {
				ns = *m.Value
				if m.Basis == "total" {
					ns /= float64(sample.Operations)
				}
				break
			}
		}
		if ns <= 0 || !finite(ns) {
			return nil, fmt.Errorf("sample %q has no positive device-elapsed timing", sample.ID)
		}
		arm := sample.Provenance["arm"]
		orderOK = orderOK && arm == []string{"A", "B", "B", "A"}[i%4]
		switch arm {
		case "A":
			a = append(a, ns)
		case "B":
			b = append(b, ns)
		}
		ordered = append(ordered, ns)
	}
	g, err := importedMedians(sampleMedian(a), sampleMedian(b))
	if err != nil {
		return nil, err
	}
	g.DeviceName = device["device_name"]
	g.DriverVersion = device["driver_version"]
	g.CUDAVersion = device["cuda_version"]
	switch {
	case g.DeviceName == "" || g.DriverVersion == "" || g.CUDAVersion == "":
		g.ConsistencyNote = "missing or mismatched device, driver or CUDA provenance"
	case !sameWork:
		g.ConsistencyNote = "benchfmt samples have different workloads or scopes"
	case !orderOK:
		g.ConsistencyNote = "benchfmt samples do not form complete ordered A/B/B/A quartets"
	default:
		g.ABBAConsistent = true
		for i := 0; i < len(ordered); i += 4 {
			if timingDirection(ordered[i+1], ordered[i]) != timingDirection(g.CandidateMedianNs, g.BaselineMedianNs) ||
				timingDirection(ordered[i+2], ordered[i+3]) != timingDirection(g.CandidateMedianNs, g.BaselineMedianNs) {
				g.ABBAConsistent = false
				g.ConsistencyNote = "paired timings disagree with the median direction"
				break
			}
		}
	}
	return g, nil
}

func timingDirection(candidate, baseline float64) int {
	switch {
	case candidate < baseline:
		return -1
	case candidate > baseline:
		return 1
	default:
		return 0
	}
}

func sampleMedian(xs []float64) float64 {
	if len(xs) == 0 {
		return 0
	}
	slices.Sort(xs)
	i := len(xs) / 2
	if len(xs)%2 != 0 {
		return xs[i]
	}
	return xs[i-1] + (xs[i]-xs[i-1])/2
}

func importedMedians(base, candidate float64) (*GPUReceipt, error) {
	if !finite(base) || !finite(candidate) || base <= 0 || candidate <= 0 {
		return nil, errors.New("missing or non-positive baseline or candidate median")
	}
	g := &GPUReceipt{BaselineMedianNs: base, CandidateMedianNs: candidate}
	if pct := 100 * (1 - candidate/base); finite(pct) {
		g.SpeedupPct = pct
	}
	return g, nil
}

func importAdvise(src []byte) ([]string, error) {
	var rep struct {
		Items *[]struct {
			Rule    string `json:"rule"`
			Finding string `json:"finding"`
		} `json:"items"`
	}
	if err := json.Unmarshal(src, &rep); err != nil {
		return nil, err
	}
	if rep.Items == nil {
		// The producer can emit null for an empty list, but an unrelated JSON
		// document should not be mistaken for an advise report.
		var fields map[string]json.RawMessage
		if err := json.Unmarshal(src, &fields); err != nil {
			return nil, err
		}
		if !bytes.Equal(bytes.TrimSpace(fields["items"]), []byte("null")) {
			return nil, errors.New("missing advise items")
		}
		return nil, nil
	}
	var causes []string
	for _, item := range *rep.Items {
		if item.Rule == "" || item.Finding == "" {
			continue
		}
		cause := item.Rule + ": " + item.Finding
		if !slices.Contains(causes, cause) {
			causes = append(causes, cause)
		}
		if len(causes) == 5 {
			break
		}
	}
	return causes, nil
}
