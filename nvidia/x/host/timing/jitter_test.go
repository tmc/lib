package timing_test

import (
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/timing"
)

func TestABBAScheduleAndCompareRegionJitter(t *testing.T) {
	if got := timing.ABBASchedule(0); got != nil {
		t.Fatalf("ABBASchedule(0) = %v, want nil", got)
	}
	sched := timing.ABBASchedule(2)
	want := []string{"A", "B", "B", "A", "A", "B", "B", "A"}
	if !slices.Equal(sched, want) {
		t.Fatalf("ABBASchedule(2) = %v, want %v", sched, want)
	}
	trials := make([]timing.RegionTrial, len(sched))
	for i, arm := range sched {
		dur := 100.0
		if arm == "B" {
			dur = 150.0
		}
		trials[i] = timing.RegionTrial{
			Trial:   i,
			Arm:     arm,
			Regions: map[string][]float64{"gemm": {dur}},
		}
	}
	rep, err := timing.CompareRegionJitterABBA(trials)
	if err != nil {
		t.Fatalf("CompareRegionJitterABBA: %v", err)
	}
	if rep.Pairs != 4 || len(rep.Regions) != 1 || rep.Regions[0].SignWinsA != 4 {
		t.Fatalf("unexpected report: %+v", rep)
	}
}
