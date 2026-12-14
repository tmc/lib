package diag

import (
	"bytes"
	"context"
	"errors"
	"maps"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/host/timing"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
)

func TestNewTrial(t *testing.T) {
	tests := []struct {
		name    string
		cfg     TrialConfig
		wantErr bool
	}{
		{
			name: "valid config",
			cfg: TrialConfig{
				WorkloadTokensPath: "test.json",
				ContextLength:      4096,
				PrefillTokens:      2048,
				DecodeTokens:       16,
				InterleavedRuns:    5,
				WarmupRuns:         1,
				COraclePath:        "/bin/echo",
				Residency:          obsmodel.DeviceResident,
			},
			wantErr: false,
		},
		{
			name: "negative interleaved runs",
			cfg: TrialConfig{
				InterleavedRuns: -1,
			},
			wantErr: true,
		},
		{
			name: "negative warmup runs",
			cfg: TrialConfig{
				WarmupRuns: -1,
			},
			wantErr: true,
		},
		{
			name: "negative prefill tokens",
			cfg: TrialConfig{
				PrefillTokens: -1,
			},
			wantErr: true,
		},
		{
			name: "negative decode tokens",
			cfg: TrialConfig{
				DecodeTokens: -1,
			},
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			trial, err := NewTrial(tt.cfg)
			if (err != nil) != tt.wantErr {
				t.Fatalf("NewTrial() error = %v, wantErr %v", err, tt.wantErr)
			}
			if !tt.wantErr && trial == nil {
				t.Fatal("expected non-nil trial on success")
			}
			if !tt.wantErr && trial.Config().ContextLength != tt.cfg.ContextLength {
				t.Errorf("Config().ContextLength = %d, want %d", trial.Config().ContextLength, tt.cfg.ContextLength)
			}
		})
	}
}

func TestRender(t *testing.T) {
	reports := []DifferentialReport{
		{
			Phase:        PhasePrefill,
			Family:       FamilyExperts,
			Availability: AvailableBoth,
			Available:    true,
			CObserved:    true,
			GoObserved:   true,
			CDurationNs:  12_500_000,
			GoDurationNs: 10_000_000,
			DeltaNs:      -2_500_000,
			Speedup:      1.25,
			NullDriftNs:  50_000,
			ExceedsDrift: true,
		},
		{
			Phase:        PhaseDecode,
			Family:       FamilyDenseQ8,
			Availability: AvailableBoth,
			Available:    true,
			CObserved:    true,
			GoObserved:   true,
			CDurationNs:  8_000_000,
			GoDurationNs: 8_020_000,
			DeltaNs:      20_000,
			Speedup:      0.9975,
			NullDriftNs:  50_000,
			ExceedsDrift: false,
		},
		{
			Phase:        PhaseDecode,
			Family:       FamilyResidual,
			Availability: AvailableCOnly,
			Available:    false,
			CObserved:    true,
			GoObserved:   false,
			CDurationNs:  1_000_000,
			NullDriftNs:  50_000,
		},
	}

	var buf bytes.Buffer
	if err := Render(&buf, reports); err != nil {
		t.Fatalf("Render failed: %v", err)
	}

	out := buf.String()
	if !strings.Contains(out, "PHASE") || !strings.Contains(out, "FAMILY") {
		t.Errorf("missing headers in output: %s", out)
	}
	if !strings.Contains(out, "experts") || !strings.Contains(out, "dense_q8") {
		t.Errorf("missing family names in output: %s", out)
	}
	if !strings.Contains(out, "YES") || !strings.Contains(out, "NOISE") {
		t.Errorf("missing drift flags in output: %s", out)
	}
	if !strings.Contains(out, "UNAVAILABLE") {
		t.Errorf("expected UNAVAILABLE in output, got: %s", out)
	}
}

func TestHelperMethods(t *testing.T) {
	km := KernelMetric{
		Timing: LatencyDecomposition{DeviceNs: 5_000_000},
	}
	if got := km.Duration(); got != 5*time.Millisecond {
		t.Errorf("km.Duration() = %v, want 5ms", got)
	}

	pc := PhaseCensus{
		SummedKernelNs: 10_000_000,
		GPUBusyNs:      8_000_000,
	}
	if got := pc.SummedKernelDuration(); got != 10*time.Millisecond {
		t.Errorf("pc.SummedKernelDuration() = %v, want 10ms", got)
	}
	if got := pc.GPUBusyDuration(); got != 8*time.Millisecond {
		t.Errorf("pc.GPUBusyDuration() = %v, want 8ms", got)
	}
	if got := pc.Duration(); got != 10*time.Millisecond {
		t.Errorf("pc.Duration() = %v, want 10ms", got)
	}

	dr := DifferentialReport{
		CDurationNs:  15_000_000,
		GoDurationNs: 10_000_000,
		DeltaNs:      -5_000_000,
	}
	if got := dr.CDuration(); got != 15*time.Millisecond {
		t.Errorf("CDuration() = %v, want 15ms", got)
	}
	if got := dr.GoDuration(); got != 10*time.Millisecond {
		t.Errorf("GoDuration() = %v, want 10ms", got)
	}
	if got := dr.Delta(); got != -5*time.Millisecond {
		t.Errorf("Delta() = %v, want -5ms", got)
	}
}

func TestTrialRun(t *testing.T) {
	baseCalls := 0
	candCalls := 0

	baseArm := func(ctx context.Context, phase CmpPhase) (timing.Receipt, error) {
		baseCalls++
		r := timing.Receipt{
			Name:     "baseline",
			Complete: true,
			Digest:   "hash_match",
		}
		_ = r.RecordTiming(timing.TimingGPUBusy, 100*time.Millisecond)
		return r, nil
	}

	candArm := func(ctx context.Context, phase CmpPhase) (timing.Receipt, error) {
		candCalls++
		r := timing.Receipt{
			Name:     "candidate",
			Complete: true,
			Digest:   "hash_match",
		}
		_ = r.RecordTiming(timing.TimingGPUBusy, 80*time.Millisecond)
		return r, nil
	}

	cfg := TrialConfig{
		InterleavedRuns: 2,
		WarmupRuns:      1,
		PrefillTokens:   128,
		DecodeTokens:    0, // test only prefill
		TimingKind:      timing.TimingGPUBusy,
		BaselineArm:     baseArm,
		CandidateArm:    candArm,
	}

	trial, err := NewTrial(cfg)
	if err != nil {
		t.Fatalf("NewTrial failed: %v", err)
	}

	res, err := trial.RunTrial(context.Background())
	if err != nil {
		t.Fatalf("RunTrial failed: %v", err)
	}

	// Warmup: 1 run each = 2 warmup receipts
	if len(res.WarmupReceipts) != 2 {
		t.Errorf("warmup receipts = %d, want 2", len(res.WarmupReceipts))
	}

	// Null control: 2 arms * 2 rounds = 4 null receipts
	if len(res.NullControlReceipts) != 4 {
		t.Errorf("null control receipts = %d, want 4", len(res.NullControlReceipts))
	}

	// Trial: 2 arms * 2 rounds = 4 receipts (2 baseline, 2 candidate)
	if len(res.BaselineReceipts) != 2 {
		t.Errorf("baseline receipts = %d, want 2", len(res.BaselineReceipts))
	}
	if len(res.CandidateReceipts) != 2 {
		t.Errorf("candidate receipts = %d, want 2", len(res.CandidateReceipts))
	}

	// Single report for prefill
	if len(res.Reports) != 1 {
		t.Fatalf("reports count = %d, want 1", len(res.Reports))
	}

	rep := res.Reports[0]
	if rep.Phase != PhasePrefill {
		t.Errorf("report phase = %v, want %v", rep.Phase, PhasePrefill)
	}
	if rep.CDurationNs != int64(100*time.Millisecond) {
		t.Errorf("CDurationNs = %v, want 100ms", rep.CDurationNs)
	}
	if rep.GoDurationNs != int64(80*time.Millisecond) {
		t.Errorf("GoDurationNs = %v, want 80ms", rep.GoDurationNs)
	}
	if rep.DeltaNs != int64(-20*time.Millisecond) {
		t.Errorf("DeltaNs = %v, want -20ms", rep.DeltaNs)
	}
	if rep.Speedup != 1.25 {
		t.Errorf("Speedup = %v, want 1.25", rep.Speedup)
	}
	if !rep.ExceedsDrift {
		t.Errorf("ExceedsDrift = false, want true (null drift was 0, delta was 20ms)")
	}
}

func digestArm(digest string, elapsed time.Duration) ArmRunner {
	return func(context.Context, CmpPhase) (timing.Receipt, error) {
		r := timing.Receipt{Complete: true, Digest: digest}
		err := r.RecordTiming(timing.TimingGPUBusy, elapsed)
		return r, err
	}
}

func TestTrialDigests(t *testing.T) {
	tests := []struct {
		name, baseline, candidate, control, wantErr string
	}{
		{"equal", "A", "A", "A", ""},
		{"unequal", "A", "B", "A", "mismatch"},
		{"all missing", "", "", "", "missing"},
		{"missing candidate", "A", "", "A", "missing"},
		{"missing baseline", "", "A", "", "missing"},
		{"unequal control", "A", "A", "B", "mismatch"},
		{"missing control", "A", "A", "", "missing"},
		{"blank", " ", " ", " ", "missing"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			trial, err := NewTrial(TrialConfig{
				InterleavedRuns:    2,
				PrefillTokens:      10,
				TimingKind:         timing.TimingGPUBusy,
				BaselineArm:        digestArm(tt.baseline, 100*time.Millisecond),
				CandidateArm:       digestArm(tt.candidate, 80*time.Millisecond),
				BaselineControlArm: digestArm(tt.control, 100*time.Millisecond),
			})
			if err != nil {
				t.Fatal(err)
			}
			res, err := trial.RunTrial(t.Context())
			if tt.wantErr != "" {
				if res != nil || err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("RunTrial returned result=%t, err=%v, want nil and %q error", res != nil, err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if len(res.Reports) != 1 || res.Reports[0].Speedup != 1.25 || !res.Reports[0].ExceedsDrift {
				t.Fatalf("reports = %+v, want 1.25x exceeding drift", res.Reports)
			}
			if res.Reports[0].StatisticallyValid {
				t.Error("reported statistical validity without a statistical test")
			}
		})
	}
}

func TestTrialPhaseDigests(t *testing.T) {
	arm := func(ctx context.Context, phase CmpPhase) (timing.Receipt, error) {
		return timing.Receipt{Complete: true, Digest: string(phase)}, nil
	}
	cfg := TrialConfig{InterleavedRuns: 1, BaselineArm: arm, CandidateArm: arm}
	trial, err := NewTrial(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := trial.RunTrial(t.Context()); err != nil {
		t.Fatalf("different digests across phases: %v", err)
	}

	// Both measured arms agree, but their output differs from the controls.
	cfg.PrefillTokens = 10
	cfg.BaselineControlArm = arm
	first := true
	cfg.BaselineArm = func(ctx context.Context, phase CmpPhase) (timing.Receipt, error) {
		if first {
			first = false
			return arm(ctx, phase)
		}
		return timing.Receipt{Complete: true, Digest: "changed"}, nil
	}
	cfg.CandidateArm = digestArm("changed", 80*time.Millisecond)
	trial, err = NewTrial(cfg)
	if err != nil {
		t.Fatal(err)
	}
	res, err := trial.RunTrial(t.Context())
	if res != nil || err == nil || !strings.Contains(err.Error(), "mismatch") {
		t.Fatalf("RunTrial with changed output returned result=%t, err=%v, want nil and mismatch", res != nil, err)
	}
}

func TestTrialDigestChangesBetweenRounds(t *testing.T) {
	round := 0
	trial, err := NewTrial(TrialConfig{
		InterleavedRuns: 2,
		PrefillTokens:   10,
		BaselineArm:     digestArm("A", 100*time.Millisecond),
		CandidateArm: func(context.Context, CmpPhase) (timing.Receipt, error) {
			round++
			if round == 1 {
				return timing.Receipt{Complete: true, Digest: "A"}, nil
			}
			return timing.Receipt{Complete: true, Digest: "B"}, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	reports, err := trial.Run(t.Context())
	if reports != nil || err == nil || !strings.Contains(err.Error(), "round 2") {
		t.Fatalf("Run = %v, %v, want nil and round 2 error", reports, err)
	}
}

func TestTrialValidateOutput(t *testing.T) {
	seen := make(map[string]int)
	cfg := TrialConfig{
		InterleavedRuns:    2,
		PrefillTokens:      10,
		TimingKind:         timing.TimingGPUBusy,
		BaselineArm:        digestArm("A", 100*time.Millisecond),
		CandidateArm:       digestArm("B", 80*time.Millisecond),
		BaselineControlArm: digestArm("C", 100*time.Millisecond),
		ValidateOutput: func(phase CmpPhase, digest string) error {
			if phase != PhasePrefill {
				t.Errorf("validator got phase %q, want prefill", phase)
			}
			seen[digest]++
			return nil
		},
	}
	trial, err := NewTrial(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := trial.RunTrial(t.Context()); err != nil {
		t.Fatal(err)
	}
	if want := map[string]int{"A": 4, "B": 2, "C": 2}; !maps.Equal(seen, want) {
		t.Errorf("validator calls = %v, want %v", seen, want)
	}

	badControl := errors.New("bad control")
	cfg.ValidateOutput = func(phase CmpPhase, digest string) error {
		if digest == "C" {
			return badControl
		}
		return nil
	}
	trial, err = NewTrial(cfg)
	if err != nil {
		t.Fatal(err)
	}
	res, err := trial.RunTrial(t.Context())
	if res != nil || !errors.Is(err, badControl) {
		t.Fatalf("RunTrial returned result=%t, err=%v, want nil and bad control error", res != nil, err)
	}
}

func TestTrialRejections(t *testing.T) {
	baseArm := digestArm("hash_base", 100*time.Millisecond)

	t.Run("reject incomplete candidate arm", func(t *testing.T) {
		candIncomplete := func(ctx context.Context, phase CmpPhase) (timing.Receipt, error) {
			return timing.Receipt{
				Name:     "candidate",
				Complete: false,
			}, nil
		}

		trial, _ := NewTrial(TrialConfig{
			InterleavedRuns: 1,
			PrefillTokens:   10,
			BaselineArm:     baseArm,
			CandidateArm:    candIncomplete,
			TimingKind:      timing.TimingGPUBusy,
		})
		_, err := trial.Run(context.Background())
		if err == nil {
			t.Fatal("expected error on incomplete candidate, got nil")
		}
	})

	t.Run("context cancellation halts trial", func(t *testing.T) {
		ctx, cancel := context.WithCancel(context.Background())
		candArm := func(c context.Context, phase CmpPhase) (timing.Receipt, error) {
			cancel() // cancel context during execution
			r := timing.Receipt{Name: "candidate", Complete: true, Digest: "hash_base"}
			_ = r.RecordTiming(timing.TimingGPUBusy, 80*time.Millisecond)
			return r, nil
		}

		trial, _ := NewTrial(TrialConfig{
			InterleavedRuns: 5,
			PrefillTokens:   10,
			BaselineArm:     baseArm,
			CandidateArm:    candArm,
			TimingKind:      timing.TimingGPUBusy,
		})
		_, err := trial.Run(ctx)
		if err == nil {
			t.Fatal("expected error on context cancellation, got nil")
		}
	})
}
