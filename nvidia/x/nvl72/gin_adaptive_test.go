package nvl72_test

import (
	"fmt"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudacollective"
	"github.com/tmc/lib/nvidia/x/nvl72"
)

func make8RailTopology(bwGBps float64, degradedIndices, stalledIndices []int) []cudacollective.GINRailHealth {
	rails := make([]cudacollective.GINRailHealth, 8)
	for i := range 8 {
		degraded := slices.Contains(degradedIndices, i)
		stalled := slices.Contains(stalledIndices, i)
		bw := bwGBps
		if degraded {
			bw = bwGBps * 0.25
		}
		if stalled {
			bw = 0
		}
		rails[i] = cudacollective.GINRailHealth{
			RailIndex:      i,
			Degraded:       degraded,
			Stalled:        stalled,
			ObservedBwGBps: bw,
		}
	}
	return rails
}

func TestPlanAdaptiveGINMultiRackEP(t *testing.T) {
	tests := []struct {
		name         string
		gen          nvl72.RackGeneration
		numRacks     int
		rails        []cudacollective.GINRailHealth
		wantHealthy  int
		wantDegraded int
		wantStalled  int
		wantTr       cudacollective.TransportType
		wantBwGBs    float64
		wantReason   string
		wantPositive bool
	}{
		{
			name:         "GB200_NVL72_8rail_healthy",
			gen:          nvl72.GenGB200,
			numRacks:     4,
			rails:        make8RailTopology(50.0, nil, nil),
			wantHealthy:  8,
			wantDegraded: 0,
			wantStalled:  0,
			wantTr:       cudacollective.TransportTypeGIN,
			wantBwGBs:    400.0,
			wantPositive: true,
		},
		{
			name:         "GB300_NVL72_8rail_healthy",
			gen:          nvl72.GenGB300,
			numRacks:     4,
			rails:        make8RailTopology(100.0, nil, nil),
			wantHealthy:  8,
			wantDegraded: 0,
			wantStalled:  0,
			wantTr:       cudacollective.TransportTypeGIN,
			wantBwGBs:    800.0,
			wantPositive: true,
		},
		{
			name:         "GB300_NVL72_8rail_partially_degraded",
			gen:          nvl72.GenGB300,
			numRacks:     4,
			rails:        make8RailTopology(100.0, []int{1, 5}, []int{3, 7}),
			wantHealthy:  4,
			wantDegraded: 2,
			wantStalled:  2,
			wantTr:       cudacollective.TransportTypeGIN,
			wantBwGBs:    400.0,
			wantPositive: true,
		},
		{
			name:         "GB200_NVL72_8rail_degraded_only",
			gen:          nvl72.GenGB200,
			numRacks:     4,
			rails:        make8RailTopology(50.0, []int{0, 2, 4, 6}, []int{1, 3, 5, 7}),
			wantHealthy:  0,
			wantDegraded: 4,
			wantStalled:  4,
			wantTr:       cudacollective.TransportTypeGIN,
			wantBwGBs:    50.0,
			wantReason:   "gin_degraded_rails_only",
			wantPositive: true,
		},
		{
			name:         "GB300_NVL72_8rail_all_stalled",
			gen:          nvl72.GenGB300,
			numRacks:     4,
			rails:        make8RailTopology(100.0, nil, []int{0, 1, 2, 3, 4, 5, 6, 7}),
			wantHealthy:  0,
			wantDegraded: 0,
			wantStalled:  8,
			wantTr:       cudacollective.TransportTypeMoonEP,
			wantBwGBs:    0,
			wantReason:   "all_gin_rails_stalled",
			wantPositive: false,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := nvl72.PlanAdaptiveGINMultiRackEP(tc.gen, tc.numRacks, 64, 4096, 8, 288, tc.rails)
			if err != nil {
				t.Fatalf("PlanAdaptiveGINMultiRackEP: %v", err)
			}
			if got.ScaleOut == nil {
				t.Fatal("ScaleOut = nil")
			}
			if got.AdaptiveCollective == nil {
				t.Fatal("AdaptiveCollective = nil")
			}
			if got.HealthyRailCount != tc.wantHealthy {
				t.Fatalf("HealthyRailCount = %d, want %d", got.HealthyRailCount, tc.wantHealthy)
			}
			if got.DegradedRailCount != tc.wantDegraded {
				t.Fatalf("DegradedRailCount = %d, want %d", got.DegradedRailCount, tc.wantDegraded)
			}
			if got.StalledRailCount != tc.wantStalled {
				t.Fatalf("StalledRailCount = %d, want %d", got.StalledRailCount, tc.wantStalled)
			}
			if got.AdaptiveCollective.SelectedTransport != tc.wantTr {
				t.Fatalf("SelectedTransport = %v, want %v", got.AdaptiveCollective.SelectedTransport, tc.wantTr)
			}
			if got.EffectiveScaleOutGBs != tc.wantBwGBs {
				t.Fatalf("EffectiveScaleOutGBs = %v, want %v", got.EffectiveScaleOutGBs, tc.wantBwGBs)
			}
			if got.AdaptiveCollective.FallbackReason != tc.wantReason {
				t.Fatalf("FallbackReason = %q, want %q", got.AdaptiveCollective.FallbackReason, tc.wantReason)
			}
			if tc.wantPositive && got.EstimatedScaleOutNs == 0 {
				t.Fatal("EstimatedScaleOutNs = 0, want > 0")
			}
			if !tc.wantPositive && got.EstimatedScaleOutNs != 0 {
				t.Fatalf("EstimatedScaleOutNs = %d, want 0", got.EstimatedScaleOutNs)
			}
		})
	}

	if _, err := nvl72.PlanAdaptiveGINMultiRackEP("H100", 4, 64, 4096, 8, 288, make8RailTopology(50, nil, nil)); err == nil {
		t.Fatal("expected error for unsupported generation")
	}
	if _, err := nvl72.PlanAdaptiveGINMultiRackEP(nvl72.GenGB300, 4, 64, 4096, 8, 288, nil); err == nil {
		t.Fatal("expected error for empty rails")
	}
}

func ExamplePlanAdaptiveGINMultiRackEP() {
	rails := []cudacollective.GINRailHealth{
		{RailIndex: 0, ObservedBwGBps: 100.0},
		{RailIndex: 1, ObservedBwGBps: 100.0},
		{RailIndex: 2, Degraded: true, ObservedBwGBps: 25.0, ErrorCount: 3},
		{RailIndex: 3, Stalled: true, ErrorCount: 18},
	}
	plan, err := nvl72.PlanAdaptiveGINMultiRackEP(nvl72.GenGB300, 4, 64, 4096, 8, 288, rails)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Printf("gen=%s healthy=%d degraded=%d stalled=%d bw=%.0f steps=%v\n",
		plan.ScaleOut.Pod.Generation,
		plan.HealthyRailCount,
		plan.DegradedRailCount,
		plan.StalledRailCount,
		plan.EffectiveScaleOutGBs,
		plan.AdaptiveCollective.StepRails,
	)
	// Output:
	// gen=GB300 healthy=2 degraded=1 stalled=1 bw=200 steps=[0 1 0]
}
