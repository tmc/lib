package diag_test

import (
	"context"
	"fmt"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/tracecontract"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

func Example_regress() {
	ctx := context.Background()

	// 1. Ingest an admitted incident from cudadiag / tracecontract.
	incident := diag.Incident{
		ID:       "inc-gemm-slowdown-101",
		Admitted: true,
		Workload: diag.WorkloadIdentity{
			WorkloadName: "llm_prefill_gemm",
			RunID:        "run-42",
		},
		Diagnosis: diag.DiagnosisResult{
			Admitted:  true,
			Mechanism: diag.MechanismDeviceBottleneck,
		},
		PrimaryFinding: tracecontract.Finding{
			ID:    "finding-dev-bottleneck",
			Class: tracecontract.FindingObserved,
			Admission: tracecontract.Admission{
				Admitted: true,
				Status:   "admitted",
			},
		},
		ObservedEnvironment: diag.Environment{
			DeviceIndex:       0,
			Model:             "NVIDIA GB10",
			ComputeCapability: "sm_121a",
			Driver:            "550.54.14",
			CUDA:              "12.8",
		},
		CreatedAt: time.Now(),
	}

	// 2. Generate a bounded, replayable ExperimentPlan.
	plan, planRec, err := diag.NewPlanFromIncident(incident, diag.PlanOptions{
		Oracle:     diag.CorrectnessOracle{Method: "numerical-tolerance"},
		WarmupRuns: 1,
		Rounds:     3,
		ExecutionScope: diag.TimingScope{
			Channel: timing.TimingSummedKernel,
		},
		StoppingRules: diag.RegressStoppingRules{
			RelativeThreshold: 0.10, // 10% regression threshold
			MinSamples:        3,
		},
	})
	if err != nil {
		fmt.Printf("plan generation failed: %v\n", err)
		return
	}

	fmt.Printf("Plan created: %s (closure valid: %t)\n", plan.IncidentID, planRec.ArtifactClosureValid)

	// 3. Replay with runner executing baseline and candidate arms.
	runner := diag.ReplayFunc(func(ctx context.Context, armName string, round int) (timing.Receipt, []float64, error) {
		dur := 100 * time.Microsecond
		if armName == "candidate" {
			dur = 125 * time.Microsecond // 25% regression
		}
		r := timing.Receipt{
			Name:         armName,
			Round:        round,
			Complete:     true,
			Digest:       "digest-ok",
			SummedKernel: dur,
			DeviceNs:     dur.Nanoseconds(),
			TimingKind:   timing.TimingSummedKernel,
		}
		_ = r.RecordTiming(timing.TimingSummedKernel, dur)
		return r, []float64{1.0, 2.0}, nil
	})

	execRec, compRec, err := diag.Replay(ctx, plan, runner, diag.ReplayOptions{
		CurrentEnvironment: incident.ObservedEnvironment,
		ReferenceValues:    []float64{1, 2},
	})
	if err != nil {
		fmt.Printf("replay failed: %v\n", err)
		return
	}

	fmt.Printf("Rounds completed: %d\n", execRec.RoundsCompleted)
	fmt.Printf("Verdict: %s (regression detected: %t)\n", compRec.Verdict, compRec.RegressionDetected)

	// Output:
	// Plan created: inc-gemm-slowdown-101 (closure valid: true)
	// Rounds completed: 3
	// Verdict: fail (regression detected: true)
}

func ExampleNewPlanFromIncident() {
	incident := diag.Incident{
		ID:       "inc-norm-01",
		Admitted: true,
		Workload: diag.WorkloadIdentity{WorkloadName: "layernorm"},
		ObservedEnvironment: diag.Environment{
			Model:             "NVIDIA H100",
			ComputeCapability: "sm_90",
		},
	}

	plan, receipt, err := diag.NewPlanFromIncident(incident, diag.PlanOptions{
		WarmupRuns: 2,
		Rounds:     4,
	})
	if err != nil {
		fmt.Printf("error: %v\n", err)
		return
	}

	fmt.Printf("Plan ID: %s, Rounds: %d, Verified: %d\n",
		plan.IncidentID, plan.Rounds, receipt.ArtifactsVerified)

	// Output:
	// Plan ID: inc-norm-01, Rounds: 4, Verified: 0
}
