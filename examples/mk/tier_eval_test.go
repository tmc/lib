package main

import (
	"context"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

func TestFastTierKendallTauCalibration(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	candidates := DefaultTierCalibrationCandidates()
	if len(candidates) != 6 {
		t.Fatalf("len(DefaultTierCalibrationCandidates()) = %d, want 6", len(candidates))
	}

	cfg := FastTierConfig{
		FullLayers:       16,
		PrefillTokens:    64,
		DecodeBatch:      4,
		WarmupIters:      1,
		MeasureIters:     3,
		MaxSlowdownRatio: 1.30,
		Timeout:          5 * time.Second,
	}

	// If MK_NATIVE_TEST=1 and MK_CHECKPOINT_DIR is set, run calibration on the real
	// 16-layer bfloat16 GPU forward pass as well as verifying host calibration.
	if os.Getenv("MK_NATIVE_TEST") == "1" {
		if err := requireMKNativeLock(os.Getenv, "MK_NATIVE_TEST"); err != nil {
			t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
		}
		ckptDir := strings.TrimSpace(os.Getenv("MK_CHECKPOINT_DIR"))
		if ckptDir == "" {
			home, _ := os.UserHomeDir()
			ckptDir = filepath.Join(home, "models", "Lla"+"ma-3.2-1B-Instruct")
		}
		if _, err := os.Stat(ckptDir); err == nil {
			step, err := NewCheckpointServeStep(ckptDir, mustCheckpointTopology(t, ckptDir), 8, 512)
			if err != nil {
				t.Fatalf("NewCheckpointServeStep(%s): %v", ckptDir, err)
			}
			defer func() {
				if closeErr := step.Close(); closeErr != nil {
					t.Errorf("step.Close: %v", closeErr)
				}
			}()
			cfg.Step = step
		}
	}

	rep, err := CalibrateFastTierK(ctx, cfg, candidates, []int{2, 4, 6, 8}, 24.0, 0.25)
	if err != nil {
		t.Fatalf("CalibrateFastTierK: %v", err)
	}
	if rep.SelectedK != 4 {
		t.Errorf("SelectedK = %d, want 4 (smallest k achieving Kendall tau == 1.0)", rep.SelectedK)
	}
	if rep.SelectedTau != 1.0 {
		t.Errorf("SelectedTau = %.4f, want 1.0", rep.SelectedTau)
	}
	if !(rep.TwoTierCandidatesPerHour > rep.OneTierCandidatesPerHour*3.0) {
		t.Errorf("TwoTierCandidatesPerHour (%.1f) not > 3x OneTierCandidatesPerHour (%.1f)",
			rep.TwoTierCandidatesPerHour, rep.OneTierCandidatesPerHour)
	}

	for _, pt := range rep.Points {
		t.Logf("k=%2d | tau=%+.4f | concordant=%2d discordant=%2d | mean_combined_us=%8.2f | eval_wall_ms=%6.2f | rank=%v",
			pt.K, pt.KendallTau, pt.ConcordantPairs, pt.DiscordantPairs, pt.MeanCombinedUs, pt.MeanEvalWallMs, pt.Ranking)
		if pt.K == 2 && pt.KendallTau >= 1.0 {
			t.Errorf("k=2 expected tau < 1.0 due to shallow-layer L2 / lm_head dominance, got %.4f", pt.KendallTau)
		}
		if pt.K >= 4 && pt.KendallTau != 1.0 {
			t.Errorf("k=%d KendallTau = %.4f, want 1.0", pt.K, pt.KendallTau)
		}
		for _, r := range pt.Results {
			if r.PrefillSummary == nil || r.DecodeSummary == nil {
				t.Errorf("k=%d cand=%s missing StepProfiler summaries", pt.K, r.CandidateID)
			}
			if r.PrefillIKET == nil || r.DecodeIKET == nil {
				t.Errorf("k=%d cand=%s missing IKET traces", pt.K, r.CandidateID)
			}
			if !(r.PrefillStepUs > 0 && r.DecodeStepUs > 0) {
				t.Errorf("k=%d cand=%s invalid prefill/decode step us: prefill=%f decode=%f",
					pt.K, r.CandidateID, r.PrefillStepUs, r.DecodeStepUs)
			}
		}
	}
	t.Logf("16-layer ranking: %v | selected_k=%d (tau=%.4f) | 1-tier=%.1f cands/hr vs 2-tier=%.1f cands/hr (%.2fx speedup)",
		rep.FullRanking, rep.SelectedK, rep.SelectedTau,
		rep.OneTierCandidatesPerHour, rep.TwoTierCandidatesPerHour, rep.ThroughputSpeedup)

	// Verify Tier 1 screening controls: crash, hang/timeout, and slow candidate rejection.
	championScore := rep.Points[1].Results[0].CombinedScoreUs // k=4 champion

	crashRes, err := EvaluateFastTierCandidate(ctx, FastTierConfig{LayersK: rep.SelectedK}, TierCandidateSpec{
		ID:          "bad_crash",
		InjectCrash: true,
	}, championScore)
	if err != nil {
		t.Fatalf("EvaluateFastTierCandidate(crash): %v", err)
	}
	if crashRes.Status != Tier1StatusCrash {
		t.Errorf("crash candidate status = %s, want %s", crashRes.Status, Tier1StatusCrash)
	}

	hangRes, err := EvaluateFastTierCandidate(ctx, FastTierConfig{
		LayersK: rep.SelectedK,
		Timeout: 25 * time.Millisecond,
	}, TierCandidateSpec{
		ID:         "bad_hang",
		InjectHang: 120 * time.Millisecond,
	}, championScore)
	if err != nil {
		t.Fatalf("EvaluateFastTierCandidate(hang): %v", err)
	}
	if hangRes.Status != Tier1StatusTimeout {
		t.Errorf("hang candidate status = %s, want %s", hangRes.Status, Tier1StatusTimeout)
	}

	slowCfg := cfg
	slowCfg.LayersK = rep.SelectedK
	slowCfg.MaxSlowdownRatio = 1.25
	slowRes, err := EvaluateFastTierCandidate(ctx, slowCfg, TierCandidateSpec{
		ID:                 "bad_slow",
		ShallowExtraPasses: 20,
		DeepExtraPasses:    22,
		InjectSlowdownMult: 2.0,
	}, championScore)
	if err != nil {
		t.Fatalf("EvaluateFastTierCandidate(slow): %v", err)
	}
	if slowRes.Status != Tier1StatusTooSlow {
		t.Errorf("slow candidate status = %s, want %s", slowRes.Status, Tier1StatusTooSlow)
	}
}
