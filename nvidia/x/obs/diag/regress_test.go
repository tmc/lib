package diag_test

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/tracecontract"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

func makeTestArtifact(t *testing.T, dir, filename, content string) diag.ArtifactRef {
	t.Helper()
	p := filepath.Join(dir, filename)
	if err := os.WriteFile(p, []byte(content), 0644); err != nil {
		t.Fatalf("failed to write test artifact: %v", err)
	}
	h := sha256.Sum256([]byte(content))
	return diag.ArtifactRef{
		Name:      filename,
		Path:      p,
		Digest:    hex.EncodeToString(h[:]),
		SizeBytes: int64(len(content)),
	}
}

func validAdmittedIncident() diag.Incident {
	return diag.Incident{
		ID:       "inc-001",
		Admitted: true,
		Workload: diag.WorkloadIdentity{
			WorkloadName: "matmul_gemm",
			RunID:        "run-10",
		},
		Diagnosis: diag.DiagnosisResult{
			Admitted:  true,
			Mechanism: diag.MechanismDeviceBottleneck,
		},
		PrimaryFinding: tracecontract.Finding{
			ID:    "finding-001",
			Class: tracecontract.FindingObserved,
			Admission: tracecontract.Admission{
				Admitted: true,
				Status:   "admitted",
			},
		},
		ObservedEnvironment: diag.Environment{
			Model:             "NVIDIA GB10",
			ComputeCapability: "sm_121a",
			Driver:            "550.54.14",
			CUDA:              "12.8",
			Clock:             "1500MHz",
		},
		CreatedAt: time.Now(),
	}
}

func TestPlanGeneration_Admitted(t *testing.T) {
	inc := validAdmittedIncident()
	tmpDir := t.TempDir()
	src := makeTestArtifact(t, tmpDir, "kernel.cu", "__global__ void matmul() {}")
	bin := makeTestArtifact(t, tmpDir, "kernel.cubin", "CUBIN_BINARY_DATA")

	plan, rec, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{
		Sources:  []diag.ArtifactRef{src},
		Binaries: []diag.ArtifactRef{bin},
		Rounds:   5,
	})
	if err != nil {
		t.Fatalf("expected plan generation to succeed, got %v", err)
	}
	if plan.PlanID == "" {
		t.Errorf("plan ID is empty")
	}
	if plan.PlanDigest == "" {
		t.Errorf("plan digest is empty")
	}
	if !rec.ArtifactClosureValid {
		t.Errorf("expected artifact closure to be valid")
	}
	if rec.ArtifactsVerified < 2 {
		t.Errorf("expected at least 2 verified artifacts, got %d", rec.ArtifactsVerified)
	}
}

func TestPlanGeneration_UnadmittedRefusal(t *testing.T) {
	tests := []struct {
		name string
		inc  diag.Incident
	}{
		{
			name: "incident unadmitted",
			inc: diag.Incident{
				ID:             "inc-unadmitted",
				Admitted:       false,
				WithheldReason: "loss_exceeded",
			},
		},
		{
			name: "diagnosis withheld",
			inc: diag.Incident{
				ID:       "inc-diag-withheld",
				Admitted: true,
				Diagnosis: diag.DiagnosisResult{
					Admitted:       false,
					Mechanism:      diag.MechanismWithheld,
					WithheldReason: "clock_uncertainty_exceeded",
				},
			},
		},
		{
			name: "primary finding withheld",
			inc: diag.Incident{
				ID:       "inc-finding-withheld",
				Admitted: true,
				PrimaryFinding: tracecontract.Finding{
					ID:    "finding-01",
					Class: tracecontract.FindingUnavailable,
					Admission: tracecontract.Admission{
						Admitted: false,
						Status:   "withheld",
						Reason:   "missing_return",
					},
				},
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			_, _, err := diag.NewPlanFromIncident(tc.inc, diag.PlanOptions{})
			if err == nil {
				t.Fatalf("expected refusal error, got nil")
			}
			if !errors.Is(err, diag.ErrIncidentNotAdmitted) {
				t.Errorf("expected ErrIncidentNotAdmitted, got %v", err)
			}
		})
	}
}

func TestPlanValidation_ArtifactClosure(t *testing.T) {
	tmpDir := t.TempDir()
	src := makeTestArtifact(t, tmpDir, "test.cu", "int main() {}")

	inc := validAdmittedIncident()
	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{
		Sources: []diag.ArtifactRef{src},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if err := diag.ValidatePlan(plan); err != nil {
		t.Errorf("expected valid plan, got %v", err)
	}
}

func TestPlanValidation_MissingArtifactBlocker(t *testing.T) {
	inc := validAdmittedIncident()
	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Add missing artifact reference
	plan.SourceArtifacts = append(plan.SourceArtifacts, diag.ArtifactRef{
		Name:   "missing.cu",
		Path:   "/path/to/nonexistent/missing.cu",
		Digest: "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
	})

	err = diag.ValidatePlan(plan)
	if err == nil {
		t.Fatalf("expected error for missing artifact, got nil")
	}
	if !errors.Is(err, diag.ErrArtifactMissing) {
		t.Errorf("expected ErrArtifactMissing, got %v", err)
	}
}

func TestPlanValidation_CorruptArtifactBlocker(t *testing.T) {
	tmpDir := t.TempDir()
	src := makeTestArtifact(t, tmpDir, "corrupt.cu", "original content")

	inc := validAdmittedIncident()
	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Deliberately corrupt digest
	src.Digest = "0000000000000000000000000000000000000000000000000000000000000000"
	plan.SourceArtifacts = append(plan.SourceArtifacts, src)

	err = diag.ValidatePlan(plan)
	if err == nil {
		t.Fatalf("expected error for corrupted artifact digest, got nil")
	}
	if !errors.Is(err, diag.ErrArtifactCorrupted) {
		t.Errorf("expected ErrArtifactCorrupted, got %v", err)
	}
}

func TestReplay_EnvironmentDrift(t *testing.T) {
	inc := validAdmittedIncident()
	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{
		Rounds: 3,
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Drifted environment: different compute capability
	driftedEnv := inc.ObservedEnvironment
	driftedEnv.ComputeCapability = "sm_90" // plan expected sm_121a

	runner := diag.ReplayFunc(func(ctx context.Context, armName string, round int) (timing.Receipt, []float64, error) {
		return timing.Receipt{Complete: true, Name: armName, TimingKind: timing.TimingWallElapsed, WallNs: 1000, WallElapsed: time.Microsecond}, nil, nil
	})

	// 1. Without allow-drift: must refuse
	_, _, err = diag.Replay(context.Background(), plan, runner, diag.ReplayOptions{
		CurrentEnvironment: driftedEnv,
		AllowDriftFork:     false,
	})
	if err == nil {
		t.Fatalf("expected drift refusal, got nil")
	}
	if !errors.Is(err, diag.ErrEnvironmentDrift) {
		t.Errorf("expected ErrEnvironmentDrift, got %v", err)
	}

	// 2. With allow-drift: forks a new explicitly identified experiment plan
	execRec, compRec, err := diag.Replay(context.Background(), plan, runner, diag.ReplayOptions{
		CurrentEnvironment: driftedEnv,
		AllowDriftFork:     true,
		DriftRationale:     "evaluating regression candidate on Hopper sm_90 target",
	})
	if err != nil {
		t.Fatalf("expected successful fork replay, got %v", err)
	}
	if execRec.PlanID == plan.PlanID {
		t.Errorf("forked plan ID should differ from parent plan ID")
	}
	if compRec == nil {
		t.Errorf("expected comparison receipt")
	}
}

func TestPlan_SafeExecutionContract(t *testing.T) {
	tmpDir := t.TempDir()
	bin := makeTestArtifact(t, tmpDir, "safe_binary", "#!/bin/sh\nexit 0\n")

	inc := validAdmittedIncident()
	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{
		Binaries: []diag.ArtifactRef{bin},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// 1. Attempt to execute undeclared binary
	_, err = diag.SafeCommandArm(plan, "cand", "/bin/sh")
	if err == nil {
		t.Fatalf("expected refusal of undeclared binary, got nil")
	}
	if !errors.Is(err, diag.ErrUnsafeCommandRefused) {
		t.Errorf("expected ErrUnsafeCommandRefused, got %v", err)
	}

	// 2. Attempt to inject shell meta-characters
	_, err = diag.SafeCommandArm(plan, "cand", bin.Path, "arg1; rm -rf /")
	if err == nil {
		t.Fatalf("expected refusal of shell metacharacter, got nil")
	}
	if !errors.Is(err, diag.ErrUnsafeCommandRefused) {
		t.Errorf("expected ErrUnsafeCommandRefused, got %v", err)
	}
}

func TestReplay_KnownRegression(t *testing.T) {
	ctx := context.Background()
	inc := validAdmittedIncident()
	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{
		Oracle:     diag.CorrectnessOracle{Method: "numerical-tolerance"},
		WarmupRuns: 1,
		Rounds:     4,
		ExecutionScope: diag.TimingScope{
			Channel: timing.TimingSummedKernel,
		},
		StoppingRules: diag.RegressStoppingRules{
			RelativeThreshold: 0.10, // 10% regression threshold
			MinSamples:        3,
		},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	runner := diag.ReplayFunc(func(ctx context.Context, armName string, round int) (timing.Receipt, []float64, error) {
		dur := 100 * time.Microsecond
		if armName == "candidate" {
			dur = 130 * time.Microsecond // 30% slowdown -> clear regression
		}
		r := timing.Receipt{
			Name:         armName,
			Round:        round,
			Complete:     true,
			Digest:       "exact-digest",
			SummedKernel: dur,
			DeviceNs:     dur.Nanoseconds(),
			TimingKind:   timing.TimingSummedKernel,
		}
		_ = r.RecordTiming(timing.TimingSummedKernel, dur)
		return r, []float64{1.0}, nil
	})

	execRec, compRec, err := diag.Replay(ctx, plan, runner, diag.ReplayOptions{
		CurrentEnvironment: inc.ObservedEnvironment,
		ReferenceValues:    []float64{1},
	})
	if err != nil {
		t.Fatalf("replay failed: %v", err)
	}

	if !compRec.RegressionDetected {
		t.Errorf("expected regression to be detected")
	}
	if compRec.Verdict != cudaprof.Fail {
		t.Errorf("expected Verdict Fail, got %v", compRec.Verdict)
	}
	if compRec.Ratio < 1.25 {
		t.Errorf("expected ratio >= 1.25, got %f", compRec.Ratio)
	}
	if execRec.RoundsCompleted != 4 {
		t.Errorf("expected 4 rounds, got %d", execRec.RoundsCompleted)
	}
}

func TestReplay_NoRegression_NullControl(t *testing.T) {
	ctx := context.Background()
	inc := validAdmittedIncident()
	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{
		Oracle:     diag.CorrectnessOracle{Method: "numerical-tolerance"},
		WarmupRuns: 1,
		Rounds:     3,
		ExecutionScope: diag.TimingScope{
			Channel: timing.TimingSummedKernel,
		},
		StoppingRules: diag.RegressStoppingRules{
			RelativeThreshold: 0.10,
			MinSamples:        3,
		},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Baseline and candidate have identical duration
	runner := diag.ReplayFunc(func(ctx context.Context, armName string, round int) (timing.Receipt, []float64, error) {
		dur := 100 * time.Microsecond
		r := timing.Receipt{
			Name:         armName,
			Round:        round,
			Complete:     true,
			Digest:       "exact-digest",
			SummedKernel: dur,
			DeviceNs:     dur.Nanoseconds(),
			TimingKind:   timing.TimingSummedKernel,
		}
		_ = r.RecordTiming(timing.TimingSummedKernel, dur)
		return r, []float64{1.0}, nil
	})

	_, compRec, err := diag.Replay(ctx, plan, runner, diag.ReplayOptions{
		CurrentEnvironment: inc.ObservedEnvironment,
		ReferenceValues:    []float64{1},
	})
	if err != nil {
		t.Fatalf("replay failed: %v", err)
	}

	if compRec.RegressionDetected {
		t.Errorf("expected no regression detected")
	}
	if compRec.Verdict != cudaprof.Pass {
		t.Errorf("expected Verdict Pass, got %v", compRec.Verdict)
	}
}

func TestReplay_NumericalMismatch(t *testing.T) {
	ctx := context.Background()
	inc := validAdmittedIncident()
	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{
		WarmupRuns: 0,
		Rounds:     2,
		Oracle: diag.CorrectnessOracle{
			Method:    "numerical-tolerance",
			Tolerance: 1e-4,
		},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Runner emits mismatched outputs for candidate
	runner := diag.ReplayFunc(func(ctx context.Context, armName string, round int) (timing.Receipt, []float64, error) {
		r := timing.Receipt{
			Name:        armName,
			Round:       round,
			Complete:    true,
			WallElapsed: 10 * time.Millisecond,
		}
		if armName == "candidate" {
			return r, []float64{1.0, 5.0}, nil // 5.0 vs reference 2.0 -> exceeds tolerance
		}
		return r, []float64{1.0, 2.0}, nil
	})

	_, _, err = diag.Replay(ctx, plan, runner, diag.ReplayOptions{
		CurrentEnvironment: inc.ObservedEnvironment,
		ReferenceValues:    []float64{1.0, 2.0},
	})
	if err == nil {
		t.Fatalf("expected error on numerical mismatch, got nil")
	}
	if !errors.Is(err, diag.ErrCorrectnessOracleFailed) {
		t.Errorf("expected ErrCorrectnessOracleFailed, got %v", err)
	}
}

func TestReplay_PartialRun(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())

	inc := validAdmittedIncident()
	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{
		WarmupRuns: 0,
		Rounds:     5,
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	runner := diag.ReplayFunc(func(c context.Context, armName string, round int) (timing.Receipt, []float64, error) {
		if round == 2 && armName == "candidate" {
			cancel() // cancel during round 2
		}
		return timing.Receipt{
			Name:        armName,
			Round:       round,
			Complete:    true,
			WallElapsed: 50 * time.Microsecond,
		}, nil, nil
	})

	execRec, _, err := diag.Replay(ctx, plan, runner, diag.ReplayOptions{
		CurrentEnvironment: inc.ObservedEnvironment,
	})
	if err == nil {
		t.Fatalf("expected error from cancellation, got nil")
	}
	if execRec == nil {
		t.Fatalf("expected partial execution receipt, got nil")
	}
	if !execRec.Partial {
		t.Errorf("expected receipt to be marked Partial")
	}
	if execRec.HaltReason == "" {
		t.Errorf("expected non-empty HaltReason")
	}
}

func TestPreserve_MissingFamiliesVsMeasuredZero(t *testing.T) {
	inc := validAdmittedIncident()
	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{Rounds: 3})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	execRec := &diag.ExecutionReceipt{
		PlanID: plan.PlanID, PlanDigest: plan.PlanDigest, RoundsCompleted: 3,
		ExecutionID: "exec-fam-test",
		ArmReceipts: []timing.Receipt{
			{Name: "baseline", Round: 1, Complete: true, WallElapsed: 100 * time.Microsecond},
			{Name: "candidate", Round: 1, Complete: true, WallElapsed: 100 * time.Microsecond},
			{Name: "candidate", Round: 2, Complete: true, WallElapsed: 100 * time.Microsecond},
			{Name: "baseline", Round: 2, Complete: true, WallElapsed: 100 * time.Microsecond},
			{Name: "baseline", Round: 3, Complete: true, WallElapsed: 100 * time.Microsecond},
			{Name: "candidate", Round: 3, Complete: true, WallElapsed: 100 * time.Microsecond},
		},
	}

	// Baseline has "gemm_mma" and "layernorm". Candidate has only "gemm_mma".
	comp, err := diag.CompareExecution(plan, execRec, diag.ReplayOptions{
		BaselineFamilies:  []string{"gemm_mma", "layernorm"},
		CandidateFamilies: []string{"gemm_mma"},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	foundMissing := false
	for _, fam := range comp.MissingFamilies {
		if fam == "layernorm" {
			foundMissing = true
		}
	}
	if !foundMissing {
		t.Errorf("expected layernorm to be reported in MissingFamilies")
	}
}

func TestPreserve_ResourceVsPerformanceChanges(t *testing.T) {
	inc := validAdmittedIncident()
	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{Rounds: 3})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	execRec := &diag.ExecutionReceipt{
		PlanID: plan.PlanID, PlanDigest: plan.PlanDigest, RoundsCompleted: 3,
		ExecutionID: "exec-res-test",
		ArmReceipts: []timing.Receipt{
			{Name: "baseline", Round: 1, Complete: true, WallElapsed: 100 * time.Microsecond},
			{Name: "candidate", Round: 1, Complete: true, WallElapsed: 100 * time.Microsecond},
			{Name: "candidate", Round: 2, Complete: true, WallElapsed: 100 * time.Microsecond},
			{Name: "baseline", Round: 2, Complete: true, WallElapsed: 100 * time.Microsecond},
			{Name: "baseline", Round: 3, Complete: true, WallElapsed: 100 * time.Microsecond},
			{Name: "candidate", Round: 3, Complete: true, WallElapsed: 100 * time.Microsecond},
		},
	}

	comp, err := diag.CompareExecution(plan, execRec, diag.ReplayOptions{
		BaselineResources: map[string]string{
			"clock_mhz": "1500",
			"registers": "32",
		},
		CandidateResources: map[string]string{
			"clock_mhz": "1200", // thermal throttling
			"registers": "48",   // increased register usage
		},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	if len(comp.ResourceChanges) != 2 {
		t.Fatalf("expected 2 resource changes, got %d", len(comp.ResourceChanges))
	}
	// Verify performance changes does not contain resource strings
	for _, pc := range comp.PerformanceChanges {
		if pc.Channel == "" {
			t.Errorf("performance change missing channel")
		}
	}
}

func TestProfileHistoryLink(t *testing.T) {
	inc := validAdmittedIncident()
	inc.ObservedEnvironment.Clock = "test_clock"
	inc.ObservedEnvironment.Domain = "test_domain"
	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{
		ExecutionScope: diag.TimingScope{Channel: timing.TimingWallElapsed},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	execRec := &diag.ExecutionReceipt{
		ExecutionID:         "exec-hist-test",
		PlanID:              plan.PlanID,
		PlanDigest:          plan.PlanDigest,
		OutputsVerified:     true,
		OutputDigests:       map[string]string{"candidate": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"},
		EnvironmentObserved: inc.ObservedEnvironment,
		ArmReceipts: []timing.Receipt{
			{Name: "baseline", Complete: true, WallElapsed: 100 * time.Microsecond},
			{Name: "candidate", Complete: true, WallElapsed: 120 * time.Microsecond},
		},
	}

	compRec := &diag.ComparisonReceipt{
		ExecutionID:       execRec.ExecutionID,
		PlanID:            plan.PlanID,
		TimingChannel:     timing.TimingWallElapsed,
		CandidateDuration: 120 * time.Microsecond,
		Verdict:           cudaprof.Pass,
	}

	art, err := kernel.NewArtifact(kernel.KindPTX, []byte(".version 8.0\n.target sm_121a\n.address_size 64\n.visible .entry matmul() { ret; }\n"), "matmul", kernel.Schema{}, "sm_121a")
	if err != nil {
		t.Fatal(err)
	}
	rec, err := diag.LinkToProfileHistory(plan, execRec, compRec, diag.HistoryLinkOptions{
		CompilerInputKey: "test-source",
		Artifact:         art,
		Compiler: nvrtc.CacheCompilerIdentity{
			NVRTCVersion: "12.8",
			DriverSONAME: "libcuda.so.1",
			TargetArch:   "sm_121a",
		},
		Workload: nvrtc.WorkloadIdentity{
			ProgramID:     "gemm_repro",
			NumericalMode: "fp32",
			ShapeDims:     []int{128, 128},
		},
		Entry:     "matmul",
		Qualified: true,
	})
	if err != nil {
		t.Fatalf("failed to link to profile history: %v", err)
	}

	if rec.Key == "" {
		t.Errorf("record key should not be empty")
	}

	// Validate record via cudaprofilehistory validator
	if err := rec.Validate(); err != nil {
		t.Errorf("record validation failed: %v", err)
	}
}

func TestIndependentRerun_Reconstruction(t *testing.T) {
	inc := validAdmittedIncident()
	tmpDir := t.TempDir()
	bin := makeTestArtifact(t, tmpDir, "binary.bin", "BINARY")

	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{
		Binaries: []diag.ArtifactRef{bin},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	// Check on matching environment: reconstructable
	reconstructable, blockers := diag.CheckReconstruction(plan, inc.ObservedEnvironment)
	if !reconstructable || len(blockers) > 0 {
		t.Errorf("expected reconstructable on matching environment, got blockers: %v", blockers)
	}

	// Check on drifted environment: not reconstructable, explains limitation
	drifted := inc.ObservedEnvironment
	drifted.Model = "NVIDIA A100"
	reconstructable, blockers = diag.CheckReconstruction(plan, drifted)
	if reconstructable {
		t.Errorf("expected not reconstructable on drifted device")
	}
	if len(blockers) == 0 {
		t.Errorf("expected blockers to explain limitation")
	}
}

func TestMinimalReproducer_Export(t *testing.T) {
	inc := validAdmittedIncident()
	tmpDir := t.TempDir()
	src := makeTestArtifact(t, tmpDir, "repro.cu", "int main() {}")

	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{
		Sources: []diag.ArtifactRef{src},
	})
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}

	exportDir := filepath.Join(tmpDir, "reproducer_bundle")
	if err := diag.ExportMinimalReproducer(plan, exportDir); err != nil {
		t.Fatalf("failed to export minimal reproducer: %v", err)
	}

	for _, fname := range []string{"plan.json", "manifest.json", "README.md"} {
		if _, err := os.Stat(filepath.Join(exportDir, fname)); err != nil {
			t.Errorf("missing exported file %s: %v", fname, err)
		}
	}
}

func TestNumericalToleranceRejectsInvalid(t *testing.T) {
	for _, tol := range []float64{math.NaN(), math.Inf(1), -1} {
		if err := diag.CheckRegressNumericalCorrectness([]float64{1}, []float64{100}, tol); err == nil {
			t.Fatalf("accepted tolerance %v", tol)
		}
	}
}
func TestReplayRequiresNumericalReference(t *testing.T) {
	inc := validAdmittedIncident()
	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{Oracle: diag.CorrectnessOracle{Method: "numerical-tolerance", Tolerance: 1e-6}})
	if err != nil {
		t.Fatal(err)
	}
	called := false
	runner := diag.ReplayFunc(func(context.Context, string, int) (timing.Receipt, []float64, error) {
		called = true
		return timing.Receipt{}, nil, nil
	})
	if _, _, err := diag.Replay(context.Background(), plan, runner, diag.ReplayOptions{}); err == nil || called {
		t.Fatal("missing reference did not refuse before execution")
	}
}

func TestComparisonDoesNotSubstituteTiming(t *testing.T) {
	inc := validAdmittedIncident()
	plan, _, err := diag.NewPlanFromIncident(inc, diag.PlanOptions{ExecutionScope: diag.TimingScope{Channel: timing.TimingGPUBusy}})
	if err != nil {
		t.Fatal(err)
	}
	execution := &diag.ExecutionReceipt{ExecutionID: "missing-channel", PlanID: plan.PlanID, PlanDigest: plan.PlanDigest, Partial: true, ArmReceipts: []timing.Receipt{{Name: "baseline", Round: 1, Complete: true, WallElapsed: time.Second}}}
	if _, err := diag.CompareExecution(plan, execution, diag.ReplayOptions{}); err == nil || !strings.Contains(err.Error(), "missing requested timing channel") {
		t.Fatalf("requested channel did not fail at timing admission: %v", err)
	}
}

func TestPlanValidationClosureAndLimits(t *testing.T) {
	for _, change := range []string{"digest", "missing artifact digest", "library", "trials"} {
		t.Run(change, func(t *testing.T) {
			plan, _, err := diag.NewPlanFromIncident(validAdmittedIncident(), diag.PlanOptions{})
			if err != nil {
				t.Fatal(err)
			}
			switch change {
			case "digest":
				plan.PlanDigest = "invalid"
			case "missing artifact digest":
				plan.BinaryArtifacts = []diag.ArtifactRef{{Path: "unused"}}
			case "library":
				plan.LibraryClosure = []diag.LibraryRef{{Name: "unknown"}}
			case "trials":
				plan.StoppingRules.MaxTrials = 1
				plan.PlanDigest, _ = diag.ComputePlanDigest(plan)
			}
			if err := diag.ValidatePlan(plan); err == nil {
				t.Fatal("invalid closure admitted")
			}
		})
	}
}
func TestEnvironmentMissingAndUUID(t *testing.T) {
	plan, _, err := diag.NewPlanFromIncident(validAdmittedIncident(), diag.PlanOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if err := diag.ValidateEnvironment(plan, diag.Environment{}); err == nil {
		t.Fatal("unknown environment admitted")
	}
	plan.DeviceConfig.DeviceUUID = "GPU-required"
	if err := diag.ValidateEnvironment(plan, validAdmittedIncident().ObservedEnvironment); err == nil {
		t.Fatal("unknown UUID admitted")
	}
}
