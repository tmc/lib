package diag_test

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

func TestReplayCUDAEvent(t *testing.T) {
	inc := validAdmittedIncident()
	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{
		Oracle:         diag.CorrectnessOracle{Method: "numerical-tolerance"},
		Rounds:         3,
		ExecutionScope: diag.TimingScope{Channel: timing.TimingCUDAEvent},
		StoppingRules:  diag.RegressStoppingRules{RelativeThreshold: 0.1, MinSamples: 3},
	})
	if err != nil {
		t.Fatal(err)
	}
	runner := diag.ReplayFunc(func(ctx context.Context, name string, round int) (timing.Receipt, []float64, error) {
		d := 100 * time.Nanosecond
		if name == "candidate" {
			d = 130 * time.Nanosecond
		}
		r := timing.Receipt{Name: name, Round: round, Complete: true}
		if err := r.RecordTiming(timing.TimingCUDAEvent, d); err != nil {
			return r, nil, err
		}
		return r, []float64{1}, nil
	})
	opts := diag.ReplayOptions{CurrentEnvironment: inc.ObservedEnvironment, ReferenceValues: []float64{1}}
	exec, comp, err := diag.Replay(context.Background(), plan, runner, opts)
	if err != nil {
		t.Fatal(err)
	}
	if comp.TimingChannel != timing.TimingCUDAEvent || comp.BaselineDuration != 100*time.Nanosecond || comp.CandidateDuration != 130*time.Nanosecond || !comp.RegressionDetected {
		t.Fatalf("event comparison = %+v", comp)
	}
	for _, r := range exec.ArmReceipts {
		for _, kind := range []timing.TimingKind{timing.TimingWallElapsed, timing.TimingSummedKernel, timing.TimingGPUBusy, timing.TimingAPICall} {
			if r.HasTiming(kind) {
				t.Errorf("%s unexpectedly measured %s", r.Name, kind)
			}
		}
	}
	second, err := diag.CompareExecution(plan, exec, opts)
	if err != nil || second.TimingChannel != timing.TimingCUDAEvent || second.CandidateDuration != comp.CandidateDuration {
		t.Fatalf("compare = %+v, %v", second, err)
	}
	missing := *exec
	missing.ArmReceipts = append([]timing.Receipt(nil), exec.ArmReceipts...)
	missing.ArmReceipts[0].Timings = nil
	if _, err := diag.CompareExecution(plan, &missing, opts); err == nil || !strings.Contains(err.Error(), "missing requested timing") {
		t.Fatalf("missing event: %v", err)
	}

	unknown, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{Oracle: diag.CorrectnessOracle{Method: "numerical-tolerance"}, Rounds: 3, ExecutionScope: diag.TimingScope{Channel: "unknown"}})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := diag.Replay(context.Background(), unknown, runner, opts); !errors.Is(err, diag.ErrUnsupportedTimingChannel) {
		t.Fatalf("unknown channel: %v", err)
	}
}
