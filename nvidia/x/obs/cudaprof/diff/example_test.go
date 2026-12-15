package diff_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
)

func ExampleCompare() {
	finalized := true
	base := &diff.Snapshot{
		Telemetry: diff.TelemetryInput{Status: diff.StatusMeasured, CollectorFinalized: &finalized},
		Memory:    diff.MemoryInput{MinMemAvailStatus: diff.StatusMeasured, MinMemAvailGiB: 64},
		Phases: []diff.PhaseInput{
			{Name: "steady_decode", WallMS: 10.0, BusyMS: 9.0, IdleMS: 0.5, MemcpyMS: 0.2, LaunchTaxMS: 0.3, Launches: 10},
		},
	}
	cand := &diff.Snapshot{
		UnifiedMemory: true,
		Parity:        &diff.ParityInput{Status: diff.StatusMeasured, Passed: true},
		Telemetry:     diff.TelemetryInput{Status: diff.StatusMeasured, CollectorFinalized: &finalized},
		Memory:        diff.MemoryInput{MinMemAvailStatus: diff.StatusMeasured, MinMemAvailGiB: 48},
		Phases: []diff.PhaseInput{
			{Name: "steady_decode", WallMS: 14.0, BusyMS: 9.0, IdleMS: 0.5, MemcpyMS: 0.2, LaunchTaxMS: 4.3, Launches: 1000},
		},
	}

	d := diff.Compare(base, nil, cand)
	fmt.Printf("mode=%s exit=%d delta_wall=%.1fms top_cf=%.1fms\n",
		d.Mode, d.ExitCode, d.Phases[0].DeltaWallMS, d.Counterfactuals[0].CeilingMS)
	// Output:
	// mode=2way exit=0 delta_wall=4.0ms top_cf=-4.0ms
}
