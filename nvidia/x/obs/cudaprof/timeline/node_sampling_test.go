package timeline

import (
	"math"
	"testing"
)

func TestGraphNodeSamples(t *testing.T) {
	for _, tc := range []struct {
		name  string
		every uint64
		corr  []uint32
	}{
		{"off", 0, []uint32{1, 2}},
		{"full", 1, []uint32{1, 2}},
		{"nominal", 4, []uint32{1, 2}},
		{"boundary-drop", 4, []uint32{2}},
		{"boundary-extra", 4, []uint32{1, 2, 3}},
		{"no-observations", 4, nil},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := Records{Journals: []Journal{{Name: "a", GraphNodeSampling: &GraphNodeSamplingConfig{
				SampleEvery: tc.every, SampleWindow: 2, TotalLaunches: 8,
			}}}}
			for _, corr := range tc.corr {
				r.Activities = append(r.Activities,
					Activity{Journal: "a", Subtype: "kernel", Name: "fast", GraphNodeID: 1, Correlation: corr, Start: 1, End: 31},
					Activity{Journal: "a", Subtype: "kernel", Name: "slow", GraphNodeID: 2, Correlation: corr, Start: 31, End: 101})
			}
			got := AnalyzeLaunches(r, LaunchOptions{}).GraphNodeSampling
			if tc.every <= 1 {
				if got != nil {
					t.Fatalf("unsampled launch analysis has sampling metadata: %+v", got)
				}
				return
			}
			if len(got) != 1 || got[0].SampleEvery != tc.every || got[0].SampleWindow != 2 ||
				got[0].Mode != "approximate-window-observed-correlation" ||
				got[0].TotalLaunches != 8 || got[0].ObservedSampledLaunches != uint64(len(tc.corr)) {
				t.Fatalf("bad provenance: %+v", got)
			}
			s := got[0]
			if len(tc.corr) == 0 {
				if s.ScaleFactor != nil || len(s.Kernels) != 0 {
					t.Fatalf("estimate with no observed replays: %+v", s)
				}
				return
			}
			if s.ScaleFactor == nil || *s.ScaleFactor != 8/float64(len(tc.corr)) || len(s.Kernels) != 2 {
				t.Fatalf("bad scale or kernels: %+v", s)
			}
			fast, slow := s.Kernels[0], s.Kernels[1]
			total := fast.EstimatedNanos + slow.EstimatedNanos
			if math.Abs(total-800) > 1e-9 || math.Abs(100*fast.EstimatedNanos/total-30) >= 0.5 ||
				fast.EstimatedCount != 8 || slow.EstimatedCount != 8 {
				t.Fatalf("incorrect stationary-workload estimates: %+v", s.Kernels)
			}
		})
	}
}
