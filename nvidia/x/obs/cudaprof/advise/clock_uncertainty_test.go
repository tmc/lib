package advise

import (
	"encoding/json"
	"math"
	"strings"
	"testing"
)

func withStatusJSON(t *testing.T, capMap map[string]any, baseCap *Rank) {
	t.Helper()
	b, err := json.Marshal(capMap)
	if err != nil {
		t.Fatal(err)
	}
	if baseCap.Capture.Files == nil {
		baseCap.Capture.Files = make(map[string][]byte)
	}
	baseCap.Capture.Files["capture-status.json"] = b
}

func TestClockUncertaintyCollectiveResidualsAndDrift(t *testing.T) {
	// 3 ranks over 5 collectives spaced 1s apart (total anchor span = 4s).
	// r0 and r1 end together (0 residual).
	// r2 has a 10 ppm linear clock drift relative to r0/r1:
	//   end_r2 = end_r0 + k * 10_000 ns (10us per 1s step -> 10 ppm, 4s span -> half-span drift = 20us).
	// Median offset aligns k=2 (20us), leaving residuals [-20us, -10us, 0, +10us, +20us] -> p95=20us, drift=20us -> total=40us.
	mk := func(extraStart uint64, endDriftPerStep int64) []struct{ start, end uint64 } {
		out := make([]struct{ start, end uint64 }, 5)
		for k := 0; k < 5; k++ {
			base := uint64(10_000_000_000) + uint64(k)*1_000_000_000
			end := uint64(int64(base+500_000) + int64(k)*endDriftPerStep)
			out[k] = struct{ start, end uint64 }{start: base + extraStart, end: end}
		}
		return out
	}

	// Case 1: r2 starts 100us late -> mean skew (100us) > max uncertainty (40us).
	ranks := []Rank{
		{Name: "r0", Capture: makeCustomRankCapture(mk(0, 0))},
		{Name: "r1", Capture: makeCustomRankCapture(mk(0, 0))},
		{Name: "r2", Capture: makeCustomRankCapture(mk(100_000, 10_000))},
	}
	rep, err := AnalyzeRanks(ranks, AlignCollective)
	if err != nil {
		t.Fatal(err)
	}
	cu := rep.Ranks.ClockUncertainty
	if cu == nil {
		t.Fatal("ClockUncertainty = nil")
	}
	if len(cu.Pairs) != 3 {
		t.Fatalf("len(Pairs) = %d, want 3", len(cu.Pairs))
	}
	if math.Abs(cu.MaxUncertaintyUs-40.0) > 0.5 {
		t.Errorf("MaxUncertaintyUs = %.2f, want ~40.0", cu.MaxUncertaintyUs)
	}
	if !cu.MeanSkewExceedsBound || !cu.MaxSkewExceedsBound {
		t.Errorf("expected skew to exceed bound: %+v", cu)
	}
	// Verify r0-r1 pair has 0 uncertainty while r0-r2 has ~40us and 10 ppm drift.
	if cu.Pairs[0].UncertaintyUs != 0 {
		t.Errorf("r0-r1 uncertainty = %.2f, want 0", cu.Pairs[0].UncertaintyUs)
	}
	if math.Abs(cu.Pairs[1].DriftPPM-10.0) > 0.1 {
		t.Errorf("r0-r2 drift_ppm = %.2f, want ~10.0", cu.Pairs[1].DriftPPM)
	}

	md := rep.Markdown()
	if !strings.Contains(md, "### Clock alignment uncertainty") || !strings.Contains(md, "max clock uncertainty 40.0 us") {
		t.Errorf("markdown missing clock uncertainty section:\n%s", md)
	}

	// Case 2: r2 starts only 15us late -> mean skew (~15us) is within max uncertainty (40us).
	ranksSmall := []Rank{
		{Name: "r0", Capture: makeCustomRankCapture(mk(0, 0))},
		{Name: "r1", Capture: makeCustomRankCapture(mk(0, 0))},
		{Name: "r2", Capture: makeCustomRankCapture(mk(15_000, 10_000))},
	}
	repSmall, err := AnalyzeRanks(ranksSmall, AlignCollective)
	if err != nil {
		t.Fatal(err)
	}
	cuSmall := repSmall.Ranks.ClockUncertainty
	if cuSmall == nil {
		t.Fatal("ClockUncertainty = nil")
	}
	if cuSmall.MeanSkewExceedsBound {
		t.Errorf("expected mean skew (%.1f us) to be within uncertainty (%.1f us)", cuSmall.MeasuredMeanSkewUs, cuSmall.MaxUncertaintyUs)
	}
	var skewItem *Item
	for i := range repSmall.Items {
		if repSmall.Items[i].Rule == "rank-skew" {
			skewItem = &repSmall.Items[i]
			break
		}
	}
	if skewItem == nil || !strings.Contains(skewItem.Finding, "is within clock uncertainty") {
		t.Errorf("rank-skew finding should note skew is within clock uncertainty: %+v", skewItem)
	}
}

func TestClockUncertaintyAlignClockMetadataAndUnified(t *testing.T) {
	// Subtest 1: clocks_unified=true on both ranks -> 0 us uncertainty, source "unified-clock".
	t.Run("unified-clock", func(t *testing.T) {
		r0 := Rank{Name: "r0", Capture: rankCapture(0, 0)}
		r1 := Rank{Name: "r1", Capture: rankCapture(0, 50_000)}
		withStatusJSON(t, map[string]any{"status": map[string]any{"capability": map[string]any{"clocks_unified": true}}}, &r0)
		withStatusJSON(t, map[string]any{"status": map[string]any{"capability": map[string]any{"clocks_unified": true}}}, &r1)

		rep, err := AnalyzeRanks([]Rank{r0, r1}, AlignClock)
		if err != nil {
			t.Fatal(err)
		}
		cu := rep.Ranks.ClockUncertainty
		if cu == nil || len(cu.Pairs) != 1 {
			t.Fatalf("ClockUncertainty = %+v", cu)
		}
		if cu.Pairs[0].Source != "unified-clock" || cu.MaxUncertaintyUs != 0 || !cu.MeanSkewExceedsBound {
			t.Errorf("unexpected unified-clock uncertainty: %+v", cu)
		}
	})

	// Subtest 2: explicit clock_sync metadata with residual + drift over anchor span.
	t.Run("clock-sync-metadata", func(t *testing.T) {
		r0 := Rank{Name: "r0", Capture: rankCapture(0, 0)}
		r1 := Rank{Name: "r1", Capture: rankCapture(0, 80_000)}
		// r0: 5us residual, 2 ppm drift over 10s -> half-span drift = 10us -> 15us.
		// r1: 10us residual, 4 ppm drift over 10s -> half-span drift = 20us -> 30us.
		// Combined pair bound: residual = 15us, drift = 30us, total = 45us.
		withStatusJSON(t, map[string]any{
			"status": map[string]any{
				"clock_sync": map[string]any{
					"residual_ns":    5_000,
					"drift_ppm":      2.0,
					"anchor_span_ns": 10_000_000_000,
				},
			},
		}, &r0)
		withStatusJSON(t, map[string]any{
			"status": map[string]any{
				"clock_sync": map[string]any{
					"residual_ns":    10_000,
					"drift_ppm":      4.0,
					"anchor_span_ns": 10_000_000_000,
				},
			},
		}, &r1)

		rep, err := AnalyzeRanks([]Rank{r0, r1}, AlignClock)
		if err != nil {
			t.Fatal(err)
		}
		cu := rep.Ranks.ClockUncertainty
		if cu == nil || len(cu.Pairs) != 1 {
			t.Fatalf("ClockUncertainty = %+v", cu)
		}
		p := cu.Pairs[0]
		if p.Source != "clock-sync-metadata" {
			t.Errorf("source = %q, want clock-sync-metadata", p.Source)
		}
		if math.Abs(p.ResidualUs-15.0) > 0.01 || math.Abs(p.DriftUs-30.0) > 0.01 || math.Abs(p.UncertaintyUs-45.0) > 0.01 {
			t.Errorf("pair = %+v, want residual=15 drift=30 uncertainty=45", p)
		}
		if !cu.MeanSkewExceedsBound {
			t.Errorf("80us skew should exceed 45us bound: %+v", cu)
		}
	})
}
