package diag_test

import (
	"context"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

func TestReplayRejectsUnverifiedReceipts(t *testing.T) {
	for _, test := range []struct {
		name     string
		complete bool
		output   float64
		warmup   int
	}{
		{"incomplete", false, 1, 0}, {"baseline-oracle", true, 1.0000001, 0}, {"warmup-oracle", true, 1.0000001, 1},
	} {
		t.Run(test.name, func(t *testing.T) {
			inc := validAdmittedIncident()
			plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{WarmupRuns: test.warmup, Rounds: 3, Oracle: diag.CorrectnessOracle{Method: "numerical-tolerance"}})
			if err != nil {
				t.Fatal(err)
			}
			runner := diag.ReplayFunc(func(context.Context, string, int) (timing.Receipt, []float64, error) {
				return timing.Receipt{Complete: test.complete, WallElapsed: time.Second}, []float64{test.output}, nil
			})
			execution, comparison, err := diag.Replay(context.Background(), plan, runner, diag.ReplayOptions{CurrentEnvironment: inc.ObservedEnvironment, ReferenceValues: []float64{1}})
			if err == nil && comparison != nil && comparison.Verdict == "pass" {
				t.Fatal("unverified run passed")
			}
			if execution != nil && execution.OutputsVerified {
				t.Fatal("unverified outputs promoted")
			}
		})
	}
}
