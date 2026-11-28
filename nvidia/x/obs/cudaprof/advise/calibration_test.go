package advise

import (
	"math"
	"path/filepath"
	"testing"
	"time"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func TestCalibration_EmbeddedSeedAndJointAttribution(t *testing.T) {
	l := DefaultCalibrationLedger()
	entries := l.Entries()
	if len(entries) != 25 {
		t.Fatalf("DefaultCalibrationLedger entries = %d, want 25 (4 initial + 20 campaign verdicts + exact4 PL20 e2e)", len(entries))
	}
	if !entries[0].IsJoint() {
		t.Fatalf("seed entry 0 (%s) IsJoint() = false, want true", entries[0].VerdictID)
	}
	if entries[0].TargetArch != "sm_103" {
		t.Errorf("seed entry 0 TargetArch = %q, want sm_103", entries[0].TargetArch)
	}

	// Constituent rules of the Tile GEMM 18.31x joint fix that have no
	// single-cause verdicts must NOT be credited with the joint gain.
	for _, rule := range []string{"no-tma-utmaldg", "narrow-ldg-loads"} {
		s, ok := l.Summary(rule, "sm_103a")
		if !ok {
			t.Fatalf("Summary(%q) not found", rule)
		}
		if s.Samples != 0 {
			t.Errorf("%s: Samples = %d, want 0 (joint sample must not inflate single-cause samples)", rule, s.Samples)
		}
		if s.Hits != 0 || s.HitRate != 0 || s.MedianRatio != 0 {
			t.Errorf("%s: got Hits=%d HitRate=%v MedianRatio=%v, want all 0", rule, s.Hits, s.HitRate, s.MedianRatio)
		}
		if s.DampingFactor != 1.0 {
			t.Errorf("%s: DampingFactor = %v, want 1.0", rule, s.DampingFactor)
		}
		if s.JointSamples != 1 {
			t.Errorf("%s: JointSamples = %d, want 1", rule, s.JointSamples)
		}
		if len(s.JointVerdicts) != 1 || s.JointVerdicts[0] != "gb300-20261124-tile-gemm-tma" {
			t.Errorf("%s: JointVerdicts = %v, want [gb300-20261124-tile-gemm-tma]", rule, s.JointVerdicts)
		}
	}

	// warp-mma-tcgen05 has 1 single-cause verdict (FA4 2-CTA) AND 1 joint verdict (Tile GEMM).
	s, ok := l.Summary("warp-mma-tcgen05", "sm_103a")
	if !ok {
		t.Fatal("Summary(warp-mma-tcgen05) not found")
	}
	if s.Samples != 1 || s.Hits != 1 || s.HitRate != 1.0 {
		t.Errorf("warp-mma-tcgen05: Samples=%d Hits=%d HitRate=%v, want 1/1/1.0", s.Samples, s.Hits, s.HitRate)
	}
	if math.Abs(s.MedianRatio-1.14) > 0.02 {
		t.Errorf("warp-mma-tcgen05: MedianRatio = %.3f, want ~1.14 (FA4 only, not Tile GEMM 1.89)", s.MedianRatio)
	}
	if s.JointSamples != 1 {
		t.Errorf("warp-mma-tcgen05: JointSamples = %d, want 1", s.JointSamples)
	}
	if s.DampingFactor != 1.0 {
		t.Errorf("warp-mma-tcgen05: DampingFactor = %v, want 1.0", s.DampingFactor)
	}

	// Verify backfilled campaign rules and voided-verdict exclusion.
	// mma-remark-tile-shape has 3 dead-end/loss verdicts and 2 voided MXFP8 comparisons.
	sTile, ok := l.Summary("mma-remark-tile-shape", "sm_103a")
	if !ok {
		t.Fatal("Summary(mma-remark-tile-shape) not found")
	}
	if sTile.Samples != 3 || sTile.Hits != 0 || sTile.VoidedSamples != 2 {
		t.Errorf("mma-remark-tile-shape: Samples=%d Hits=%d VoidedSamples=%d, want 3/0/2", sTile.Samples, sTile.Hits, sTile.VoidedSamples)
	}
	if sTile.DampingFactor != CalibrationDampingFloor {
		t.Errorf("mma-remark-tile-shape: DampingFactor=%v, want floor %v", sTile.DampingFactor, CalibrationDampingFloor)
	}

	// tma-remark has 0 single-cause samples and 1 voided verdict (SDPA vs FlashInfer).
	sTMA, ok := l.Summary("tma-remark", "sm_103a")
	if !ok {
		t.Fatal("Summary(tma-remark) not found")
	}
	if sTMA.Samples != 0 || sTMA.VoidedSamples != 1 {
		t.Errorf("tma-remark: Samples=%d VoidedSamples=%d, want 0/1", sTMA.Samples, sTMA.VoidedSamples)
	}

	// chain-fusion has 4 valid single-cause verdicts, 1 joint (exact4 PL20), and 1 voided (D=1920 vs D=960).
	sChain, ok := l.Summary("chain-fusion", "sm_103a")
	if !ok {
		t.Fatal("Summary(chain-fusion) not found")
	}
	if sChain.Samples != 4 || sChain.DistinctKernels != 4 || sChain.JointSamples != 1 || sChain.VoidedSamples != 1 {
		t.Errorf("chain-fusion: Samples=%d DistinctKernels=%d Joint=%d Voided=%d, want 4/4/1/1",
			sChain.Samples, sChain.DistinctKernels, sChain.JointSamples, sChain.VoidedSamples)
	}

	// wave-quantization has 3 single-cause verdicts (splitk, fa4_tma_splitkv, fa4_exact_n128) + 1 joint.
	sWave, ok := l.Summary("wave-quantization", "sm_103a")
	if !ok {
		t.Fatal("Summary(wave-quantization) not found")
	}
	if sWave.Samples != 3 || sWave.DistinctKernels != 3 || sWave.JointSamples != 1 {
		t.Errorf("wave-quantization: Samples=%d DistinctKernels=%d Joint=%d, want 3/3/1",
			sWave.Samples, sWave.DistinctKernels, sWave.JointSamples)
	}

	for _, tt := range []struct {
		rule            string
		samples, voided int
	}{
		{"cpasync-decode-no-tma", 0, 2},
		{"moe-1cta-gather", 2, 0},
	} {
		got, ok := l.Summary(tt.rule, "sm_103a")
		if !ok {
			t.Fatalf("Summary(%q) not found", tt.rule)
		}
		if got.Samples != tt.samples || got.DistinctKernels != tt.samples || got.VoidedSamples != tt.voided {
			t.Errorf("%s: samples/kernels/voided = %d/%d/%d, want %d/%d/%d",
				tt.rule, got.Samples, got.DistinctKernels, got.VoidedSamples, tt.samples, tt.samples, tt.voided)
		}
	}
}

func TestCalibration_ArchFirstWithGlobalFallback(t *testing.T) {
	l := NewCalibrationLedger()
	// Add 3 sm_90 samples with ratio 0.40 (bad on sm_90).
	for i := 0; i < 3; i++ {
		if err := l.Record(CalibrationEntry{
			RuleID:           "gpr-cliff",
			VerdictID:        "h100-v",
			TargetArch:       "sm_90a",
			PredictedGainPct: 20.0,
			MeasuredGainPct:  8.0, // ratio 0.40
		}); err != nil {
			t.Fatal(err)
		}
	}
	// Add 2 sm_103 samples with ratio 1.20 (< 3, so sm_103a must fall back to global).
	for i := 0; i < 2; i++ {
		if err := l.Record(CalibrationEntry{
			RuleID:           "gpr-cliff",
			VerdictID:        "gb300-v",
			TargetArch:       "sm_103a",
			PredictedGainPct: 20.0,
			MeasuredGainPct:  24.0, // ratio 1.20
		}); err != nil {
			t.Fatal(err)
		}
	}

	s, ok := l.Summary("gpr-cliff", "sm_103a")
	if !ok {
		t.Fatal("Summary(gpr-cliff, sm_103a) not found")
	}
	if s.ArchUsed != "global" {
		t.Errorf("with n_arch=2: ArchUsed = %q, want global", s.ArchUsed)
	}
	if s.Samples != 5 {
		t.Errorf("with n_arch=2: Samples = %d, want 5", s.Samples)
	}
	// Sorted ratios: [0.40, 0.40, 0.40, 1.20, 1.20] -> median 0.40.
	if math.Abs(s.MedianRatio-0.40) > 1e-6 {
		t.Errorf("with n_arch=2: MedianRatio = %.3f, want 0.40", s.MedianRatio)
	}
	if math.Abs(s.DampingFactor-0.40) > 1e-6 {
		t.Errorf("with n_arch=2: DampingFactor = %.3f, want 0.40", s.DampingFactor)
	}

	// Add a 3rd sm_103 sample -> now n_arch == 3, arch-first kicks in!
	if err := l.Record(CalibrationEntry{
		RuleID:           "gpr-cliff",
		VerdictID:        "gb300-v3",
		TargetArch:       "sm_103a",
		PredictedGainPct: 20.0,
		MeasuredGainPct:  24.0, // ratio 1.20
	}); err != nil {
		t.Fatal(err)
	}

	s, ok = l.Summary("gpr-cliff", "sm_103a")
	if !ok {
		t.Fatal("Summary(gpr-cliff, sm_103a) not found")
	}
	if s.ArchUsed != "sm_103" {
		t.Errorf("with n_arch=3: ArchUsed = %q, want sm_103", s.ArchUsed)
	}
	if s.Samples != 3 {
		t.Errorf("with n_arch=3: Samples = %d, want 3", s.Samples)
	}
	if math.Abs(s.MedianRatio-1.20) > 1e-6 {
		t.Errorf("with n_arch=3: MedianRatio = %.3f, want 1.20", s.MedianRatio)
	}
	if s.DampingFactor != 1.0 {
		t.Errorf("with n_arch=3: DampingFactor = %.3f, want 1.0 (never boosts > 1.0)", s.DampingFactor)
	}
}

func TestCalibration_PredictedGainPctScalingAndPriorFallback(t *testing.T) {
	items := []Item{
		{
			Rule:           "no-tma-utmaldg", // prior 50.0%
			Severity:       SeverityCost,
			ShareOfProfile: 60.0, // 60% of profile -> 30.0% predicted gain
		},
		{
			Rule:           "no-tma-utmaldg", // no share -> prior fallback 50.0%
			Severity:       SeverityCost,
			ShareOfProfile: 0,
		},
		{
			Rule:             "wave-quantization", // explicit emit-time value preserved
			Severity:         SeverityCost,
			ShareOfProfile:   80.0,
			PredictedGainPct: 42.5,
		},
	}
	populatePredictedGains(items)

	if math.Abs(items[0].PredictedGainPct-30.0) > 1e-6 {
		t.Errorf("timed item PredictedGainPct = %.2f, want 30.0", items[0].PredictedGainPct)
	}
	if math.Abs(items[1].PredictedGainPct-50.0) > 1e-6 {
		t.Errorf("prior-fallback item PredictedGainPct = %.2f, want 50.0", items[1].PredictedGainPct)
	}
	if math.Abs(items[2].PredictedGainPct-42.5) > 1e-6 {
		t.Errorf("explicit emit-time item PredictedGainPct = %.2f, want 42.5", items[2].PredictedGainPct)
	}
}

func TestCalibration_BoundedDownRankingAndExemptions(t *testing.T) {
	l := NewCalibrationLedger()

	// Rule A ("short-sequence"): 3 single-cause samples with ratio 0.40 -> damping 0.40.
	for i := 0; i < 3; i++ {
		if err := l.Record(CalibrationEntry{
			RuleID:           "short-sequence",
			TargetArch:       "sm_103",
			PredictedGainPct: 20.0,
			MeasuredGainPct:  8.0, // hit (>= 5.0), ratio 0.40
		}); err != nil {
			t.Fatal(err)
		}
	}

	// Rule B ("fastmath") and Rule E ("tma-remark"): 3 single-cause samples with
	// ratio 0.10 and 0% hit rate -> damping clamped at 0.25 AND +25 priority shift
	// (except when SeverityReadFirst, which is exempt).
	for _, rule := range []string{"fastmath", "tma-remark"} {
		for i := 0; i < 3; i++ {
			if err := l.Record(CalibrationEntry{
				RuleID:           rule,
				TargetArch:       "sm_103",
				PredictedGainPct: 20.0,
				MeasuredGainPct:  2.0, // ratio 0.10, < 0.25*20 = 5.0 => miss
			}); err != nil {
				t.Fatal(err)
			}
		}
	}

	// Rule C ("missing-work"): 3 terrible single-cause samples -> MUST stay exempt!
	for i := 0; i < 3; i++ {
		if err := l.Record(CalibrationEntry{
			RuleID:           "missing-work",
			TargetArch:       "sm_103",
			PredictedGainPct: 50.0,
			MeasuredGainPct:  0.0,
		}); err != nil {
			t.Fatal(err)
		}
	}

	// Rule D ("chain-fusion"): 5 terrible JOINT samples -> MUST NOT damp!
	for i := 0; i < 5; i++ {
		if err := l.Record(CalibrationEntry{
			RuleIDs:          []string{"chain-fusion", "host-loop"},
			VerdictID:        "joint-bad",
			TargetArch:       "sm_103",
			PredictedGainPct: 50.0,
			MeasuredGainPct:  0.0,
		}); err != nil {
			t.Fatal(err)
		}
	}

	report := &Report{
		Items: []Item{
			{
				Rule:            "short-sequence", // default priority (10)
				Severity:        SeverityCost,
				Category:        CategoryDispatch,
				DeviceTimeNanos: 10_000_000, // 10ms * 0.40 = 4ms effective
				ShareOfProfile:  50.0,
			},
			{
				Rule:            "chain-fusion", // same default priority (10), un-damped (joint only)
				Severity:        SeverityCost,
				Category:        CategoryDispatch,
				DeviceTimeNanos: 6_000_000, // 6ms * 1.0 = 6ms effective -> outranks short-sequence!
				ShareOfProfile:  30.0,
			},
			{
				Rule:            "fastmath", // default priority (10) + 25 penalty = 35 -> drops below gpr-cliff (priority 20)!
				Severity:        SeverityCost,
				Category:        CategoryCompute,
				DeviceTimeNanos: 50_000_000,
				ShareOfProfile:  90.0,
			},
			{
				Rule:            "gpr-cliff", // priority 20, uncalibrated -> outranks penalized fastmath (priority 35)!
				Severity:        SeverityCost,
				Category:        CategoryRegisterPressure,
				DeviceTimeNanos: 2_000_000,
				ShareOfProfile:  10.0,
			},
			{
				Rule:            "missing-work", // exempt from damping & priority penalty
				Severity:        SeverityCost,
				Category:        CategoryDispatch,
				DeviceTimeNanos: 1_000_000,
				ShareOfProfile:  5.0,
			},
			{
				Rule:            "tma-remark",
				Severity:        SeverityReadFirst,
				severityByKind:  true,
				Category:        CategoryMemory,
				DeviceTimeNanos: 1_000_000,
				ShareOfProfile:  5.0,
			},
		},
	}

	finalizeAndRankFindingsWithCalibration(report, nil, 0, true, l, "sm_103")

	wantOrder := []struct {
		rule string
		sev  Severity
	}{
		{"tma-remark", SeverityReadFirst}, // ReadFirst is always exempt
		{"missing-work", SeverityCost},    // missing-work is exempt (priority 0)
		{"chain-fusion", SeverityCost},    // 6ms effective (joint samples did not damp it)
		{"short-sequence", SeverityCost},  // 4ms effective (damped from 10ms by 0.40)
		{"gpr-cliff", SeverityCost},       // priority 20
		{"fastmath", SeverityCost},        // priority 10 + 25 = 35 (chronically over-promising)
	}
	if len(report.Items) != len(wantOrder) {
		t.Fatalf("got %d items, want %d", len(report.Items), len(wantOrder))
	}
	for i, want := range wantOrder {
		got := report.Items[i]
		if got.Rule != want.rule || got.Severity != want.sev {
			t.Errorf("rank[%d] = (%s, %s), want (%s, %s)", i, got.Rule, got.Severity, want.rule, want.sev)
		}
	}

	// Verify damping floor clamping on fastmath.
	s, ok := report.RuleCalibration["fastmath"]
	if !ok {
		t.Fatal("report.RuleCalibration missing fastmath")
	}
	if s.DampingFactor != CalibrationDampingFloor {
		t.Errorf("fastmath DampingFactor = %v, want floor %v", s.DampingFactor, CalibrationDampingFloor)
	}
}

func TestCalibration_AppendLoadAndAnalyzeOptions(t *testing.T) {
	dir := t.TempDir()
	ledgerPath := filepath.Join(dir, "user_calibration.jsonl")

	// Append 3 single-cause verdicts for latency-bound.
	for i := 0; i < 3; i++ {
		err := AppendCalibrationEntry(ledgerPath, CalibrationEntry{
			RuleID:           "latency-bound",
			VerdictID:        "v-user",
			Kernel:           "tiny_k",
			TargetArch:       "sm_103a",
			PredictedGainPct: 20.0,
			MeasuredGainPct:  10.0,
			Timestamp:        time.Date(2026, 11, 25, 0, 0, 0, 0, time.UTC),
		})
		if err != nil {
			t.Fatalf("AppendCalibrationEntry: %v", err)
		}
	}

	merged, err := LoadCalibrationLedger(ledgerPath)
	if err != nil {
		t.Fatalf("LoadCalibrationLedger: %v", err)
	}
	// 25 seed entries + 3 user entries = 28 entries.
	if got := len(merged.Entries()); got != 28 {
		t.Fatalf("merged entries = %d, want 28", got)
	}
	// latency-bound has 2 seed (0.61, 5.83) + 3 user (0.50, 0.50, 0.50) = 5 sm_103 samples -> median 0.50.
	s, ok := merged.Summary("latency-bound", "sm_103a")
	if !ok {
		t.Fatal("Summary(latency-bound) missing")
	}
	if s.Samples != 5 || s.ArchUsed != "sm_103" {
		t.Errorf("latency-bound Samples=%d ArchUsed=%q, want 5/sm_103", s.Samples, s.ArchUsed)
	}
	if math.Abs(s.DampingFactor-0.50) > 1e-6 {
		t.Errorf("latency-bound DampingFactor = %.3f, want 0.50", s.DampingFactor)
	}

	// Verify AnalyzeWithOptions DisableCalibration vs CalibrationLedger.
	cap := &obsprofcore.Capture{
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "gpu_time", Unit: "nanoseconds"}},
		},
	}
	repDisabled, err := AnalyzeWithOptions(cap, Options{DisableCalibration: true})
	if err != nil {
		t.Fatalf("AnalyzeWithOptions(DisableCalibration): %v", err)
	}
	if len(repDisabled.RuleCalibration) != 0 {
		t.Errorf("DisableCalibration left RuleCalibration populated: %+v", repDisabled.RuleCalibration)
	}
	if _, err := AnalyzeWithOptions(cap, Options{CalibrationLedger: filepath.Join(dir, "missing.jsonl")}); err == nil {
		t.Error("AnalyzeWithOptions with missing CalibrationLedger succeeded, want error")
	}
}

func TestCalibration_BoundedUpwardBoostGating(t *testing.T) {
	// Keep chain-fusion prior honest at 15.0%.
	if prior, ok := RuleExpectedGainPct("chain-fusion"); !ok || prior != 15.0 {
		t.Fatalf("RuleExpectedGainPct(chain-fusion) = (%v, %v), want (15.0, true)", prior, ok)
	}

	// Case 1: n=4 across 4 distinct kernels with median_ratio=2.6 -> blocked (n < 5).
	l4 := NewCalibrationLedger()
	for i, k := range []string{"k1", "k2", "k3", "k4"} {
		if err := l4.Record(CalibrationEntry{
			RuleID:           "chain-fusion",
			VerdictID:        "v4",
			Kernel:           k,
			TargetArch:       "sm_103a",
			PredictedGainPct: 15.0,
			MeasuredGainPct:  39.0, // ratio 2.6
		}); err != nil {
			t.Fatalf("record %d: %v", i, err)
		}
	}
	s4, ok := l4.Summary("chain-fusion", "sm_103a")
	if !ok {
		t.Fatal("Summary(chain-fusion) missing")
	}
	if s4.Samples != 4 || s4.DistinctKernels != 4 {
		t.Errorf("n=4: Samples=%d DistinctKernels=%d, want 4/4", s4.Samples, s4.DistinctKernels)
	}
	if s4.DampingFactor != 1.0 {
		t.Errorf("n=4: DampingFactor=%v, want 1.0 (blocked when samples < 5)", s4.DampingFactor)
	}

	// Case 2: n=5 on 1 distinct kernel (plus empty kernel names) -> blocked (DistinctKernels < 2).
	l1k := NewCalibrationLedger()
	for i, k := range []string{"m0_v3", " m0_v3 ", "m0_v3", "", "   "} {
		if err := l1k.Record(CalibrationEntry{
			RuleID:           "chain-fusion",
			VerdictID:        "v1k",
			Kernel:           k,
			TargetArch:       "sm_103a",
			PredictedGainPct: 15.0,
			MeasuredGainPct:  39.0, // ratio 2.6
		}); err != nil {
			t.Fatalf("record %d: %v", i, err)
		}
	}
	s1k, ok := l1k.Summary("chain-fusion", "sm_103a")
	if !ok {
		t.Fatal("Summary(chain-fusion) missing")
	}
	if s1k.Samples != 5 || s1k.DistinctKernels != 1 {
		t.Errorf("n=5/1k: Samples=%d DistinctKernels=%d, want 5/1", s1k.Samples, s1k.DistinctKernels)
	}
	if s1k.DampingFactor != 1.0 {
		t.Errorf("n=5/1k: DampingFactor=%v, want 1.0 (blocked when DistinctKernels < 2)", s1k.DampingFactor)
	}

	// Case 3: n=5 across 2 distinct kernels with median_ratio=1.6 -> enabled at 1.6x.
	lMid := NewCalibrationLedger()
	for i, k := range []string{"k_a", "k_a", "k_a", "k_b", "k_b"} {
		if err := lMid.Record(CalibrationEntry{
			RuleID:           "chain-fusion",
			VerdictID:        "vmid",
			Kernel:           k,
			TargetArch:       "sm_103a",
			PredictedGainPct: 15.0,
			MeasuredGainPct:  24.0, // ratio 1.6
		}); err != nil {
			t.Fatalf("record %d: %v", i, err)
		}
	}
	sMid, ok := lMid.Summary("chain-fusion", "sm_103a")
	if !ok {
		t.Fatal("Summary(chain-fusion) missing")
	}
	if sMid.Samples != 5 || sMid.DistinctKernels != 2 {
		t.Errorf("n=5/2k mid: Samples=%d DistinctKernels=%d, want 5/2", sMid.Samples, sMid.DistinctKernels)
	}
	if math.Abs(sMid.DampingFactor-1.6) > 1e-6 {
		t.Errorf("n=5/2k mid: DampingFactor=%v, want 1.6", sMid.DampingFactor)
	}

	// Case 4: n=5 across 2 distinct kernels with median_ratio=2.6 -> enabled and capped at 2.0x.
	lCap := NewCalibrationLedger()
	for i, k := range []string{"k_a", "k_a", "k_a", "k_b", "k_b"} {
		if err := lCap.Record(CalibrationEntry{
			RuleID:           "chain-fusion",
			VerdictID:        "vcap",
			Kernel:           k,
			TargetArch:       "sm_103a",
			PredictedGainPct: 15.0,
			MeasuredGainPct:  39.0, // ratio 2.6 -> capped at 2.0
		}); err != nil {
			t.Fatalf("record %d: %v", i, err)
		}
	}
	sCap, ok := lCap.Summary("chain-fusion", "sm_103a")
	if !ok {
		t.Fatal("Summary(chain-fusion) missing")
	}
	if sCap.Samples != 5 || sCap.DistinctKernels != 2 {
		t.Errorf("n=5/2k cap: Samples=%d DistinctKernels=%d, want 5/2", sCap.Samples, sCap.DistinctKernels)
	}
	if sCap.DampingFactor != CalibrationDampingCeiling {
		t.Errorf("n=5/2k cap: DampingFactor=%v, want cap %v", sCap.DampingFactor, CalibrationDampingCeiling)
	}

	// Verify bounded upward boost elevates ranking: chain-fusion (6ms * 2.0 = 12ms)
	// outranks uncalibrated host-loop (10ms * 1.0 = 10ms) at the same priority.
	report := &Report{
		Items: []Item{
			{
				Rule:            "host-loop",
				Severity:        SeverityCost,
				Category:        CategoryDispatch,
				DeviceTimeNanos: 10_000_000,
				ShareOfProfile:  50.0,
			},
			{
				Rule:            "chain-fusion",
				Severity:        SeverityCost,
				Category:        CategoryDispatch,
				DeviceTimeNanos: 6_000_000,
				ShareOfProfile:  30.0,
			},
		},
	}
	finalizeAndRankFindingsWithCalibration(report, nil, 0, true, lCap, "sm_103a")
	if len(report.Items) != 2 || report.Items[0].Rule != "chain-fusion" {
		t.Fatalf("ranked order = [%s, %s], want chain-fusion first via 2.0x boost", report.Items[0].Rule, report.Items[1].Rule)
	}
}

func TestCalibration_MMARemarkSplitPrior(t *testing.T) {
	if got, ok := RuleExpectedGainPct("mma-remark-missing-tc"); !ok || got != 45.0 {
		t.Errorf("RuleExpectedGainPct(mma-remark-missing-tc) = (%v, %v), want (45.0, true)", got, ok)
	}
	if got, ok := RuleExpectedGainPct("mma-remark-tile-shape"); !ok || got != 20.0 {
		t.Errorf("RuleExpectedGainPct(mma-remark-tile-shape) = (%v, %v), want (20.0, true)", got, ok)
	}
	if got, ok := RuleExpectedGainPct("mma-remark"); !ok || got != 20.0 {
		t.Errorf("RuleExpectedGainPct(mma-remark) = (%v, %v), want (20.0, true)", got, ok)
	}

	items := []Item{
		{
			Rule:           "mma-remark",
			Severity:       SeverityCost,
			Finding:        "MMA operation failed to optimize to use Tensor Cores, it is using FMA instructions instead [shape: [1, 1, 1]]",
			ShareOfProfile: 0,
		},
		{
			Rule:           "mma-remark",
			Severity:       SeverityCost,
			Finding:        "Tensor Core MMA instruction selection failed: fell back to FMA instructions (reason: unsupported tile shape) [shape: [8, 8, 8]]",
			ShareOfProfile: 50.0, // 50% of 45.0% = 22.5%
		},
		{
			Rule:           "mma-remark",
			Severity:       SeverityCost,
			Finding:        "Suboptimal MMA tile shape vs tuned cuBLAS library [shape: [64, 64, 16]]",
			ShareOfProfile: 0,
		},
		{
			Rule:           "mma-remark",
			Severity:       SeverityCost,
			Finding:        "MMA tile-shape tuning opportunity against tuned library",
			ShareOfProfile: 50.0, // 50% of 20.0% = 10.0%
		},
	}
	populatePredictedGains(items)

	wants := []float64{45.0, 22.5, 20.0, 10.0}
	for i, want := range wants {
		if math.Abs(items[i].PredictedGainPct-want) > 1e-6 {
			t.Errorf("items[%d] (%q) PredictedGainPct = %.2f, want %.2f", i, items[i].Finding, items[i].PredictedGainPct, want)
		}
	}
}

func TestCalibrationSeedMatchesPriorTable(t *testing.T) {
	l := DefaultCalibrationLedger()
	entries := l.Entries()
	if len(entries) == 0 {
		t.Fatal("DefaultCalibrationLedger returned no entries")
	}
	for i, e := range entries {
		wantPrior, ok := expectedSeedPriorGainPct(e)
		if !ok {
			t.Errorf("seed[%d] (%s): no static prior found for rule_id=%q rule_ids=%v", i, e.VerdictID, e.RuleID, e.RuleIDs)
			continue
		}
		if e.PredictedGainPct != wantPrior {
			t.Errorf("seed[%d] (%s): predicted_gain_pct=%.2f, want exact match with prior table %.2f", i, e.VerdictID, e.PredictedGainPct, wantPrior)
		}
		wantRatio := e.MeasuredGainPct / e.PredictedGainPct
		if math.Abs(e.Ratio-wantRatio) > 0.01 {
			t.Errorf("seed[%d] (%s): ratio=%.4f disagrees with measured/predicted=%.4f", i, e.VerdictID, e.Ratio, wantRatio)
		}
	}
}

func TestCalibrationKernelServingGapScoring(t *testing.T) {
	const rule = "chain-fusion"
	l := NewCalibrationLedger()
	serving := 0.07
	e := CalibrationEntry{RuleID: rule, Kernel: "kernel", PredictedGainPct: 15,
		MeasuredGainPct: 74, Ratio: 4.93, ServingGainPct: &serving}
	if err := l.Record(e); err != nil {
		t.Fatal(err)
	}
	s, ok := l.Summary(rule, "")
	if !ok || s.Hits != 0 || s.MedianRatio != serving/e.PredictedGainPct {
		t.Fatalf("summary = %+v, %v, want serving gain to determine hits and ratio", s, ok)
	}
}
