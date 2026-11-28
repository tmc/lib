package hotreload_test

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/hotreload"
)

func makeSpeedupBlock(baseNS int64, speedupPct float64) hotreload.ABBABlock {
	candNS := int64(math.Round(float64(baseNS) * (1.0 - speedupPct/100.0)))
	return hotreload.ABBABlock{
		A1: hotreload.Sample{DurationNS: baseNS},
		B1: hotreload.Sample{DurationNS: candNS},
		B2: hotreload.Sample{DurationNS: candNS},
		A2: hotreload.Sample{DurationNS: baseNS},
	}
}

func makeSpeedupBlocks(baseNS int64, speedups ...float64) []hotreload.ABBABlock {
	blocks := make([]hotreload.ABBABlock, len(speedups))
	for i, pct := range speedups {
		blocks[i] = makeSpeedupBlock(baseNS, pct)
	}
	return blocks
}

func TestScoreABBANoiseFloorAndSignGate(t *testing.T) {
	const baseNS = 100_000

	tests := []struct {
		name           string
		noiseFloorPct  float64
		trainSpeedups  []float64
		heldSpeedups   []float64
		wantVerdict    string
		wantOutcome    string
		wantMeanSign   int // >0, <0, or 0 to skip sign check
		wantMedianSign int
		checkTStatMin  float64
	}{
		{
			// 5 blocks at 1% + 4 outlier blocks at 8.65%:
			// median = 1.0% (< 3%), mean = 4.4% (> 3%), t ~= 3.27 (> 2.0).
			name:           "outlier_pulls_mean_above_floor_subfloor_median",
			noiseFloorPct:  3.0,
			trainSpeedups:  []float64{1.0, 1.0, 1.0, 1.0, 8.65, 8.65, 8.65, 8.65},
			heldSpeedups:   []float64{1.0},
			wantVerdict:    hotreload.VerdictWithinNoise,
			wantOutcome:    hotreload.OutcomeNoEffect,
			wantMeanSign:   1,
			wantMedianSign: 1,
			checkTStatMin:  2.0,
		},
		{
			// Symmetric case: median clears 3% floor (4%), but mean is pulled below floor (1.78%).
			name:           "median_above_floor_subfloor_mean",
			noiseFloorPct:  3.0,
			trainSpeedups:  []float64{4.0, 4.0, 4.0, 4.0, -1.0, -1.0, -1.0, -1.0},
			heldSpeedups:   []float64{4.0},
			wantVerdict:    hotreload.VerdictWithinNoise,
			wantOutcome:    hotreload.OutcomeNoEffect,
			wantMeanSign:   1,
			wantMedianSign: 1,
		},
		{
			name:           "two_pct_speedup_below_three_pct_floor",
			noiseFloorPct:  3.0,
			trainSpeedups:  []float64{2.0, 2.0, 2.0, 2.0},
			heldSpeedups:   []float64{2.0},
			wantVerdict:    hotreload.VerdictWithinNoise,
			wantOutcome:    hotreload.OutcomeNoEffect,
			wantMeanSign:   1,
			wantMedianSign: 1,
			checkTStatMin:  2.0,
		},
		{
			// 11 blocks at -3.5% + 10 blocks at +15.0%:
			// mean ~= +5.31% (> 3%), median = -3.5% (< -3%), t ~= 2.57 (> 2.0).
			name:           "sign_disagreement_mean_positive_median_negative",
			noiseFloorPct:  3.0,
			trainSpeedups:  []float64{-3.5, -3.5, -3.5, -3.5, -3.5, -3.5, -3.5, -3.5, -3.5, -3.5, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0},
			heldSpeedups:   []float64{-3.5},
			wantVerdict:    hotreload.VerdictWithinNoise,
			wantOutcome:    hotreload.OutcomeNoEffect,
			wantMeanSign:   1,
			wantMedianSign: -1,
			checkTStatMin:  2.0,
		},
		{
			name:           "genuine_win_mean_and_median_agree_and_clear_floor",
			noiseFloorPct:  3.0,
			trainSpeedups:  []float64{5.0, 5.2, 4.8, 5.1},
			heldSpeedups:   []float64{4.9},
			wantVerdict:    hotreload.VerdictSignificantWin,
			wantOutcome:    hotreload.OutcomeHelped,
			wantMeanSign:   1,
			wantMedianSign: 1,
			checkTStatMin:  2.0,
		},
		{
			name:           "genuine_regression_mean_and_median_agree_and_clear_floor",
			noiseFloorPct:  3.0,
			trainSpeedups:  []float64{-5.0, -5.2, -4.8, -5.1},
			heldSpeedups:   []float64{-4.9},
			wantVerdict:    hotreload.VerdictSignificantRegression,
			wantOutcome:    hotreload.OutcomeHurt,
			wantMeanSign:   -1,
			wantMedianSign: -1,
			checkTStatMin:  2.0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := hotreload.ScorerConfig{
				ScorerUID:     1000,
				WorkerUID:     2000,
				NoiseFloorPct: tc.noiseFloorPct,
			}
			req := hotreload.ScoreRequest{
				SlotName:            "matmul_fwd",
				BaselineDeviceArch:  "sm_121a",
				CandidateDeviceArch: "sm_121a",
				Train: []hotreload.ShapeMeasurement{{
					ShapeName:    "train_m256",
					ParityPassed: true,
					Blocks:       makeSpeedupBlocks(baseNS, tc.trainSpeedups...),
				}},
				HeldOut: []hotreload.ShapeMeasurement{{
					ShapeName:    "held_m512",
					HeldOut:      true,
					ParityPassed: true,
					Blocks:       makeSpeedupBlocks(baseNS, tc.heldSpeedups...),
				}},
			}

			res := hotreload.ScoreABBA(cfg, req)
			if res.Verdict != tc.wantVerdict || res.Outcome != tc.wantOutcome {
				t.Fatalf("got verdict=%q outcome=%q (mean=%.2f%% median=%.2f%% t=%.2f reason=%q); want verdict=%q outcome=%q",
					res.Verdict, res.Outcome, res.MeanSpeedupPct, res.MedianSpeedupPct, res.TStat, res.Reason, tc.wantVerdict, tc.wantOutcome)
			}
			if tc.wantMeanSign > 0 && res.MeanSpeedupPct <= 0 {
				t.Errorf("MeanSpeedupPct = %.2f%%, want > 0", res.MeanSpeedupPct)
			}
			if tc.wantMeanSign < 0 && res.MeanSpeedupPct >= 0 {
				t.Errorf("MeanSpeedupPct = %.2f%%, want < 0", res.MeanSpeedupPct)
			}
			if tc.wantMedianSign > 0 && res.MedianSpeedupPct <= 0 {
				t.Errorf("MedianSpeedupPct = %.2f%%, want > 0", res.MedianSpeedupPct)
			}
			if tc.wantMedianSign < 0 && res.MedianSpeedupPct >= 0 {
				t.Errorf("MedianSpeedupPct = %.2f%%, want < 0", res.MedianSpeedupPct)
			}
			if tc.checkTStatMin > 0 && math.Abs(res.TStat) < tc.checkTStatMin {
				t.Errorf("|TStat| = %.2f, want >= %.2f (so test exercises noise-floor/sign gate, not z-score gate)", math.Abs(res.TStat), tc.checkTStatMin)
			}
		})
	}
}
