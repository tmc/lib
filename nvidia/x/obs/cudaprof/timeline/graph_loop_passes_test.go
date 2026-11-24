package timeline

import (
	"math"
	"regexp"
	"testing"
)

func TestParseLoopRange(t *testing.T) {
	valid := []struct {
		spec       string
		want       LoopRange
		wantLayers int
		wantVisits int
		wantMin    int
	}{
		{"5:15:3", LoopRange{Start: 5, End: 15, Passes: 3}, 10, 30, 35},
		{" 0:8:2 ", LoopRange{Start: 0, End: 8, Passes: 2}, 8, 16, 16},
		{"2:3:1", LoopRange{Start: 2, End: 3, Passes: 1}, 1, 1, 3},
	}
	for _, tc := range valid {
		got, err := ParseLoopRange(tc.spec)
		if err != nil {
			t.Errorf("ParseLoopRange(%q) unexpected error: %v", tc.spec, err)
			continue
		}
		if got != tc.want {
			t.Errorf("ParseLoopRange(%q) = %+v, want %+v", tc.spec, got, tc.want)
		}
		if got.LayerCount() != tc.wantLayers || got.LoopVisits() != tc.wantVisits || got.MinVisits() != tc.wantMin {
			t.Errorf("ParseLoopRange(%q) counts = (%d, %d, %d), want (%d, %d, %d)",
				tc.spec, got.LayerCount(), got.LoopVisits(), got.MinVisits(),
				tc.wantLayers, tc.wantVisits, tc.wantMin)
		}
	}

	invalid := []string{
		"",
		"5:15",
		"5:15:3:1",
		"-1:15:3",
		"15:15:3",
		"15:5:3",
		"5:15:0",
		"5:15:-2",
		"a:15:3",
		"5:b:3",
		"5:15:c",
	}
	for _, spec := range invalid {
		if got, err := ParseLoopRange(spec); err == nil {
			t.Errorf("ParseLoopRange(%q) = %+v, want error", spec, got)
		}
	}
}

// buildLooped3xReplay creates one replay of a 40-visit looped 3x model
// (5:15:3: prefix layers 0..4, layers 5..14 x 3 passes, suffix layers 15..19).
// Each visit has 3 kernels: fused_add_rmsnorm (anchor), flash_attn_decode, swiglu_mlp.
// Pass 2 runs 1.25x faster than Pass 1 (-20%), Pass 3 runs 1.3333x faster (-25%).
func buildLooped3xReplay(journal string, graphID, corr uint32, baseStart int64, includePreAnchor bool) []Activity {
	var acts []Activity
	t := baseStart
	seq := uint64(1)
	add := func(name string, dur int64) {
		acts = append(acts, Activity{
			Sequence:    seq,
			Journal:     journal,
			Subtype:     "kernel",
			Name:        name,
			Start:       t,
			End:         t + dur,
			Correlation: corr,
			GraphID:     graphID,
			GraphNodeID: seq,
		})
		seq++
		t += dur
	}

	if includePreAnchor {
		add("embed_tokens", 20_000)
	}

	// 40 visits:
	//   0..4   Prefix: 100us/visit (20 + 50 + 30)
	//   5..14  Pass 1: 120us/visit (20 + 60 + 40)
	//   15..24 Pass 2:  96us/visit (16 + 48 + 32)  -> 1.25x vs Pass 1 (-20%)
	//   25..34 Pass 3:  90us/visit (15 + 45 + 30)  -> 1.3333x vs Pass 1 (-25%)
	//   35..39 Suffix: 100us/visit (20 + 50 + 30)
	for v := 0; v < 40; v++ {
		var d0, d1, d2 int64
		switch {
		case v < 5:
			d0, d1, d2 = 20_000, 50_000, 30_000
		case v < 15:
			d0, d1, d2 = 20_000, 60_000, 40_000
		case v < 25:
			d0, d1, d2 = 16_000, 48_000, 32_000
		case v < 35:
			d0, d1, d2 = 15_000, 45_000, 30_000
		default:
			d0, d1, d2 = 20_000, 50_000, 30_000
		}
		add("fused_add_rmsnorm", d0)
		add("flash_attn_decode", d1)
		add("swiglu_mlp", d2)
	}
	return acts
}

func TestAnalyzeGraphLoopPassesLooped3x(t *testing.T) {
	anchor := regexp.MustCompile(`^fused_add_rmsnorm$`)
	lr, err := ParseLoopRange("5:15:3")
	if err != nil {
		t.Fatalf("ParseLoopRange: %v", err)
	}

	// 3 replays of the 40-visit graph, with pre-anchor embedding kernel.
	var records Records
	for i := 0; i < 3; i++ {
		acts := buildLooped3xReplay("j0", 7, uint32(100+i), int64(1_000_000+i*10_000_000), true)
		records.Activities = append(records.Activities, acts...)
	}

	bd := AnalyzeRecordsGraphs(records, GraphAnalysisOptions{
		VisitAnchor: anchor,
		LoopRange:   &lr,
	})
	if len(bd.Graphs) != 1 {
		t.Fatalf("len(Graphs) = %d, want 1", len(bd.Graphs))
	}
	lp := bd.Graphs[0].LoopPasses
	if lp == nil {
		t.Fatalf("LoopPasses = nil, want breakdown")
	}

	if lp.MatchedReplays != 3 || lp.CompleteReplays != 3 {
		t.Fatalf("replays = (%d matched, %d complete), want (3, 3)", lp.MatchedReplays, lp.CompleteReplays)
	}
	if lp.MinVisits != 40 || lp.MaxVisits != 40 || lp.TotalVisits != 120 {
		t.Fatalf("visits = (min=%d, max=%d, total=%d), want (40, 40, 120)", lp.MinVisits, lp.MaxVisits, lp.TotalVisits)
	}
	if lp.PreAnchorLaunches != 3 || lp.PreAnchorNanos != 60_000 {
		t.Fatalf("pre-anchor = (%d launches, %d ns), want (3, 60000)", lp.PreAnchorLaunches, lp.PreAnchorNanos)
	}

	if len(lp.Sections) != 5 {
		t.Fatalf("len(Sections) = %d, want 5", len(lp.Sections))
	}

	wantSecs := []struct {
		name         string
		kind         string
		pass         int
		layerStart   int
		layerEnd     int
		visitCount   int
		launches     int
		totalNanos   int64
		meanNanos    int64
		speedup      float64
		deltaPct     float64
	}{
		{"Prefix", "prefix", 0, 0, 5, 5, 45, 1_500_000, 500_000, 0, 0},
		{"Pass 1", "pass", 1, 5, 15, 10, 90, 3_600_000, 1_200_000, 1.0, 0},
		{"Pass 2", "pass", 2, 5, 15, 10, 90, 2_880_000, 960_000, 1.25, -20.0},
		{"Pass 3", "pass", 3, 5, 15, 10, 90, 2_700_000, 900_000, 4.0 / 3.0, -25.0},
		{"Suffix", "suffix", 0, 15, 20, 5, 45, 1_500_000, 500_000, 0, 0},
	}

	for i, want := range wantSecs {
		got := lp.Sections[i]
		if got.Name != want.name || got.Kind != want.kind || got.Pass != want.pass {
			t.Errorf("section[%d] identity = (%q, %q, %d), want (%q, %q, %d)",
				i, got.Name, got.Kind, got.Pass, want.name, want.kind, want.pass)
		}
		if got.LayerStart != want.layerStart || got.LayerEnd != want.layerEnd || got.VisitCount != want.visitCount {
			t.Errorf("section[%d] (%s) layers/visits = (%d..%d, %d), want (%d..%d, %d)",
				i, got.Name, got.LayerStart, got.LayerEnd, got.VisitCount,
				want.layerStart, want.layerEnd, want.visitCount)
		}
		if got.Launches != want.launches || got.TotalNanos != want.totalNanos || got.MeanReplayNanos != want.meanNanos {
			t.Errorf("section[%d] (%s) metrics = (launches=%d, total=%d, mean=%d), want (%d, %d, %d)",
				i, got.Name, got.Launches, got.TotalNanos, got.MeanReplayNanos,
				want.launches, want.totalNanos, want.meanNanos)
		}
		if math.Abs(got.SpeedupVsPass1-want.speedup) > 1e-6 {
			t.Errorf("section[%d] (%s) SpeedupVsPass1 = %.6f, want %.6f", i, got.Name, got.SpeedupVsPass1, want.speedup)
		}
		if math.Abs(got.DeltaPctVsPass1-want.deltaPct) > 1e-6 {
			t.Errorf("section[%d] (%s) DeltaPctVsPass1 = %.6f, want %.6f", i, got.Name, got.DeltaPctVsPass1, want.deltaPct)
		}
		if len(got.Layers) != want.visitCount {
			t.Errorf("section[%d] (%s) len(Layers) = %d, want %d", i, got.Name, len(got.Layers), want.visitCount)
		}
	}

	// Verify per-layer mapping in Pass 2 (visits 15..24 -> layers 5..14).
	pass2 := lp.Sections[2]
	for idx, lv := range pass2.Layers {
		wantLayer := 5 + idx
		wantVisit := 15 + idx
		if lv.Layer != wantLayer || lv.VisitIndex != wantVisit || lv.MeanReplayNanos != 96_000 || lv.Launches != 9 {
			t.Errorf("Pass 2 layer[%d] = %+v, want layer=%d visit=%d mean=96000 launches=9",
				idx, lv, wantLayer, wantVisit)
		}
	}

	// Verify PassComparisons: Pass 2 vs Pass 1, Pass 3 vs Pass 1.
	if len(lp.PassComparisons) != 2 {
		t.Fatalf("len(PassComparisons) = %d, want 2", len(lp.PassComparisons))
	}
	c2 := lp.PassComparisons[0]
	if c2.Label != "Pass 2 vs Pass 1" || c2.SavedNanos != 240_000 || math.Abs(c2.Speedup-1.25) > 1e-6 || math.Abs(c2.DeltaPct-(-20.0)) > 1e-6 || c2.LaunchDelta != 0 {
		t.Errorf("Pass 2 comparison = %+v", c2)
	}
	c3 := lp.PassComparisons[1]
	if c3.Label != "Pass 3 vs Pass 1" || c3.SavedNanos != 300_000 || math.Abs(c3.Speedup-4.0/3.0) > 1e-6 || math.Abs(c3.DeltaPct-(-25.0)) > 1e-6 || c3.LaunchDelta != 0 {
		t.Errorf("Pass 3 comparison = %+v", c3)
	}
}

func TestAnalyzeGraphLoopPassesEdgeCases(t *testing.T) {
	anchor := regexp.MustCompile(`rmsnorm`)

	// 1. No anchor matches -> nil breakdown.
	noMatch := []Activity{
		{Sequence: 1, Name: "gemm_0", Start: 100, End: 200},
		{Sequence: 2, Name: "gemm_1", Start: 200, End: 350},
	}
	if got := AnalyzeGraphLoopPasses([][]Activity{noMatch}, anchor, nil); got != nil {
		t.Fatalf("non-matching anchor returned %+v, want nil", got)
	}

	// 2. Visit-anchor only (no LoopRange), unsorted input activities.
	unsorted := []Activity{
		{Sequence: 3, Name: "rmsnorm", Start: 300, End: 350},
		{Sequence: 1, Name: "rmsnorm", Start: 100, End: 140},
		{Sequence: 4, Name: "mlp", Start: 350, End: 450},
		{Sequence: 2, Name: "attn", Start: 140, End: 240},
	}
	got := AnalyzeGraphLoopPasses([][]Activity{unsorted}, anchor, nil)
	if got == nil || len(got.Sections) != 1 || got.Sections[0].Kind != "visits" || got.Sections[0].VisitCount != 2 {
		t.Fatalf("visit-only breakdown = %+v", got)
	}
	if got.Sections[0].Layers[0].MeanReplayNanos != 140 || got.Sections[0].Layers[1].MeanReplayNanos != 150 {
		t.Errorf("visit-only layer times = (%d, %d), want (140, 150)",
			got.Sections[0].Layers[0].MeanReplayNanos, got.Sections[0].Layers[1].MeanReplayNanos)
	}

	// 3. Partial/truncated second replay (only 20 visits out of 40) with 5:15:3.
	lr, _ := ParseLoopRange("5:15:3")
	full := buildLooped3xReplay("j0", 7, 1, 1_000_000, false)
	partial := buildLooped3xReplay("j0", 7, 2, 20_000_000, false)[:20*3] // 20 visits: Prefix + Pass 1 + 5 layers of Pass 2
	gotPartial := AnalyzeGraphLoopPasses([][]Activity{full, partial}, anchor, &lr)
	if gotPartial == nil {
		t.Fatalf("partial breakdown = nil")
	}
	if gotPartial.MatchedReplays != 2 || gotPartial.CompleteReplays != 1 {
		t.Errorf("partial replays = (%d matched, %d complete), want (2, 1)", gotPartial.MatchedReplays, gotPartial.CompleteReplays)
	}
	if gotPartial.MinVisits != 20 || gotPartial.MaxVisits != 40 {
		t.Errorf("partial min/max visits = (%d, %d), want (20, 40)", gotPartial.MinVisits, gotPartial.MaxVisits)
	}
}

func TestParseVisitAnchorsAndFallback(t *testing.T) {
	anchors, err := ParseVisitAnchors("flash_fwd_kernel, fused_moe , rmsnorm{1,2}")
	if err != nil {
		t.Fatalf("ParseVisitAnchors: %v", err)
	}
	if len(anchors) != 3 {
		t.Fatalf("len(anchors) = %d, want 3", len(anchors))
	}
	if anchors[0].String() != "flash_fwd_kernel" || anchors[1].String() != "fused_moe" || anchors[2].String() != "rmsnorm{1,2}" {
		t.Errorf("anchors = %q, %q, %q", anchors[0], anchors[1], anchors[2])
	}
	for _, bad := range []string{"", ",foo", "foo,", "foo,,bar", "foo,["} {
		if _, err := ParseVisitAnchors(bad); err == nil {
			t.Errorf("ParseVisitAnchors(%q) succeeded, want error", bad)
		}
	}

	// Breakable prefill graph: no flash_fwd_kernel (attention is eager), only 1 fused_moe,
	// and 3 rmsnorm visits -> fallback selects rmsnorm (>= 2 visits).
	replayNoAttn := []Activity{
		{Sequence: 1, Name: "rmsnorm_kernel", Start: 100, End: 120},
		{Sequence: 2, Name: "fused_moe_kernel", Start: 120, End: 200},
		{Sequence: 3, Name: "rmsnorm_kernel", Start: 200, End: 220},
		{Sequence: 4, Name: "gemm_mlp", Start: 220, End: 300},
		{Sequence: 5, Name: "rmsnorm_kernel", Start: 300, End: 320},
		{Sequence: 6, Name: "gemm_mlp", Start: 320, End: 400},
	}
	fallbackAnchors, err := ParseVisitAnchors("flash_fwd_kernel,fused_moe,rmsnorm")
	if err != nil {
		t.Fatal(err)
	}
	got := AnalyzeGraphLoopPassesWithAnchors([][]Activity{replayNoAttn}, fallbackAnchors, nil)
	if got == nil {
		t.Fatal("AnalyzeGraphLoopPassesWithAnchors returned nil")
	}
	if got.MatchedAnchor != "rmsnorm" {
		t.Errorf("MatchedAnchor = %q, want %q", got.MatchedAnchor, "rmsnorm")
	}
	if got.VisitAnchor != "flash_fwd_kernel,fused_moe,rmsnorm" {
		t.Errorf("VisitAnchor = %q, want full spec", got.VisitAnchor)
	}
	if got.MinVisits != 3 || got.MaxVisits != 3 {
		t.Errorf("visits = (%d, %d), want (3, 3)", got.MinVisits, got.MaxVisits)
	}

	// When fused_moe matches >= 2 visits, it wins before rmsnorm.
	replayWithMoE := []Activity{
		{Sequence: 1, Name: "rmsnorm_kernel", Start: 100, End: 110},
		{Sequence: 2, Name: "fused_moe_kernel", Start: 110, End: 200},
		{Sequence: 3, Name: "rmsnorm_kernel", Start: 200, End: 210},
		{Sequence: 4, Name: "fused_moe_kernel", Start: 210, End: 300},
	}
	gotMoE := AnalyzeGraphLoopPassesWithAnchors([][]Activity{replayWithMoE}, fallbackAnchors, nil)
	if gotMoE == nil || gotMoE.MatchedAnchor != "fused_moe" || gotMoE.MinVisits != 2 {
		t.Fatalf("gotMoE = %+v, want MatchedAnchor=fused_moe MinVisits=2", gotMoE)
	}
}
