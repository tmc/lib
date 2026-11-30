package timeline

import (
	"fmt"
	"math"
	"slices"
	"strings"
)

// KernelShareDelta compares one kernel's share of summed graph-node time.
type KernelShareDelta struct {
	Kernel    string  `json:"kernel"`
	FullPP    float64 `json:"full_pp"`
	SampledPP float64 `json:"sampled_pp"`
	DeltaPP   float64 `json:"delta_pp"`
}

// KernelShareComparison records the union of the two kernel populations.
type KernelShareComparison struct {
	Kernels    []KernelShareDelta `json:"kernels"`
	Missing    []string           `json:"missing,omitempty"`
	Extra      []string           `json:"extra,omitempty"`
	MaxDeltaPP float64            `json:"max_delta_pp"`
	L1DeltaPP  float64            `json:"l1_delta_pp"`
}

// CompareKernelShares compares full-node timings with observed-correlation
// estimates. Each sampled journal must supply its own usable extrapolation.
func CompareKernelShares(full, sampled Records) (KernelShareComparison, error) {
	control, err := graphKernelTimes(full, false)
	if err != nil {
		return KernelShareComparison{}, fmt.Errorf("full-node control: %w", err)
	}
	estimate, err := graphKernelTimes(sampled, true)
	if err != nil {
		return KernelShareComparison{}, fmt.Errorf("sampled capture: %w", err)
	}
	keys := make(map[string]bool, len(control)+len(estimate))
	for k := range control {
		keys[k] = true
	}
	for k := range estimate {
		keys[k] = true
	}
	names := make([]string, 0, len(keys))
	for k := range keys {
		names = append(names, k)
	}
	slices.Sort(names)
	// Sum in a stable order so receipts are reproducible.
	var ft, st float64
	for _, k := range names {
		ft += control[k]
		st += estimate[k]
	}
	var out KernelShareComparison
	for _, k := range names {
		f, s := 100*control[k]/ft, 100*estimate[k]/st
		d := math.Abs(f - s)
		out.Kernels = append(out.Kernels, KernelShareDelta{k, f, s, d})
		out.MaxDeltaPP = max(out.MaxDeltaPP, d)
		out.L1DeltaPP += d
		if _, ok := control[k]; !ok {
			out.Extra = append(out.Extra, k)
		}
		if _, ok := estimate[k]; !ok {
			out.Missing = append(out.Missing, k)
		}
	}
	return out, nil
}

func graphKernelTimes(r Records, sampled bool) (map[string]float64, error) {
	if r.UntimedKernels != 0 || len(r.Graphs) != 0 {
		return nil, fmt.Errorf("requires timed graph-node records without graph envelopes")
	}
	journals := make(map[string]bool)
	for _, j := range r.Journals {
		if j.NoCUDA {
			continue
		}
		if j.GraphNodeSampling == nil && sampled || j.GraphNodeSampling != nil && !sampled {
			return nil, fmt.Errorf("journal %q has incompatible sampling provenance", j.Name)
		}
		if journals[j.Name] {
			return nil, fmt.Errorf("duplicate journal %q", j.Name)
		}
		journals[j.Name] = true
	}
	scales := make(map[string]float64)
	if sampled {
		for _, p := range r.GraphNodeSamples() {
			if p.ScaleFactor == nil || *p.ScaleFactor < 1 || math.IsInf(*p.ScaleFactor, 0) || math.IsNaN(*p.ScaleFactor) {
				return nil, fmt.Errorf("journal %q lacks a valid observed-correlation scale", p.Journal)
			}
			scales[p.Journal] = *p.ScaleFactor
		}
		if len(scales) == 0 || len(scales) != len(journals) {
			return nil, fmt.Errorf("missing valid sampling provenance for all journals")
		}
	}
	out := make(map[string]float64)
	for _, a := range r.Activities {
		if a.Subtype != "kernel" && a.Subtype != "" || a.GraphID == 0 && a.GraphNodeID == 0 {
			continue
		}
		name := strings.TrimSpace(a.Name)
		if !journals[a.Journal] || sampled && a.Subtype != "kernel" || a.GraphNodeID == 0 || a.Correlation == 0 || name == "" || a.Start < 0 || a.End <= a.Start {
			return nil, fmt.Errorf("journal %q contains incomplete graph-node timing evidence", a.Journal)
		}
		scale := 1.0
		if sampled {
			scale = scales[a.Journal]
		}
		out[name] += float64(a.End-a.Start) * scale
	}
	if len(out) == 0 {
		return nil, fmt.Errorf("no timed graph kernels")
	}
	return out, nil
}
