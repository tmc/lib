package timeline

import (
	"cmp"
	"slices"
)

// GraphNodeSamplingConfig records the native window configuration and the
// number of driver graph launch entries counted by one process generation.
type GraphNodeSamplingConfig struct {
	SampleEvery   uint64 `json:"sample_every"`
	SampleWindow  uint64 `json:"sample_window"`
	TotalLaunches uint64 `json:"total_launches"`
}

// GraphNodeSampling estimates graph kernel work from observed replay
// correlations. The estimate does not change the captured timeline.
type GraphNodeSampling struct {
	GraphNodeSamplingConfig
	Journal                 string               `json:"journal"`
	Mode                    string               `json:"mode"`
	ObservedSampledLaunches uint64               `json:"observed_sampled_launches"`
	ScaleFactor             *float64             `json:"scale_factor"`
	Kernels                 []SampledGraphKernel `json:"kernels,omitempty"`
}

// SampledGraphKernel carries the measured work and its extrapolation.
type SampledGraphKernel struct {
	Name           string  `json:"name"`
	ObservedCount  uint64  `json:"observed_count"`
	ObservedNanos  float64 `json:"observed_nanos"`
	EstimatedCount float64 `json:"estimated_count"`
	EstimatedNanos float64 `json:"estimated_nanos"`
}

// GraphNodeSamples returns full-capture estimates per journal. A missing scale
// means the observed correlations cannot support an estimate.
func (r Records) GraphNodeSamples() []GraphNodeSampling {
	type sample struct {
		index   int
		replays map[uint32]bool
		kernels map[string]SampledGraphKernel
	}
	var out []GraphNodeSampling
	samples := make(map[string]sample)
	for _, j := range r.Journals {
		if j.GraphNodeSampling == nil || j.GraphNodeSampling.SampleEvery <= 1 {
			continue
		}
		samples[j.Name] = sample{len(out), make(map[uint32]bool), make(map[string]SampledGraphKernel)}
		out = append(out, GraphNodeSampling{
			GraphNodeSamplingConfig: *j.GraphNodeSampling,
			Journal:                 j.Name,
			Mode:                    "approximate-window-observed-correlation",
		})
	}
	if len(out) == 0 {
		return nil
	}
	for _, a := range r.Activities {
		s, ok := samples[a.Journal]
		if !ok || a.Subtype != "kernel" || a.GraphNodeID == 0 || a.Correlation == 0 || a.End <= a.Start {
			continue
		}
		s.replays[a.Correlation] = true
		k := s.kernels[a.Name]
		k.Name = a.Name
		k.ObservedCount++
		k.ObservedNanos += float64(a.End) - float64(a.Start)
		s.kernels[a.Name] = k
	}
	for _, s := range samples {
		p := &out[s.index]
		p.ObservedSampledLaunches = uint64(len(s.replays))
		if p.ObservedSampledLaunches == 0 || p.ObservedSampledLaunches > p.TotalLaunches || p.SampleWindow == 0 {
			continue
		}
		scale := float64(p.TotalLaunches) / float64(p.ObservedSampledLaunches)
		p.ScaleFactor = &scale
		for _, k := range s.kernels {
			k.EstimatedCount = float64(k.ObservedCount) * scale
			k.EstimatedNanos = k.ObservedNanos * scale
			p.Kernels = append(p.Kernels, k)
		}
		slices.SortFunc(p.Kernels, func(a, b SampledGraphKernel) int {
			return cmp.Compare(a.Name, b.Name)
		})
	}
	return out
}
