package advise

import (
	"math"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func buildCustomAllReduceRankCapture(t *testing.T, kernelName string, steps int, extraComputeNs uint64, gridIDs []int, spinPerStepNs, transferPerStepNs uint64, multiWarp, reverseIKETOrder bool) *obsprofcore.Capture {
	t.Helper()
	var samples []*profile.Sample
	var launches []iket.Launch

	for step := 0; step < steps; step++ {
		base := uint64(step+1) * 1_000_000
		gemmEnd := base + 300_000 + extraComputeNs
		arStart := gemmEnd + 10_000
		arEnd := base + 500_000

		gemm := microKernelSample("gemm_bf16_tn", 7, base, gemmEnd, 2*step+1)
		ar := microKernelSample(kernelName, 7, arStart, arEnd, 2*step+2)
		gid := 0
		if step < len(gridIDs) {
			gid = gridIDs[step]
		}
		if gid > 0 {
			ar.NumLabel["grid_id"] = []int64{int64(gid)}
		}
		samples = append(samples, gemm, ar)

		var ranges []iket.Range
		var lifetimes []iket.WarpLifetime
		if spinPerStepNs > 0 {
			ranges = append(ranges, iket.Range{
				WarpLocIdxs:  []int{0},
				StartTs:      arStart,
				EndTs:        arStart + spinPerStepNs,
				RangeNameIdx: 0, // "barrier_spin"
			})
			if multiWarp {
				// Second warp covering the exact same spin interval; union must not double-count.
				ranges = append(ranges, iket.Range{
					WarpLocIdxs:  []int{1},
					StartTs:      arStart,
					EndTs:        arStart + spinPerStepNs,
					RangeNameIdx: 0,
				})
			}
		}
		if transferPerStepNs > 0 {
			xferStart := arStart + spinPerStepNs
			ranges = append(ranges, iket.Range{
				WarpLocIdxs:  []int{0},
				StartTs:      xferStart,
				EndTs:        xferStart + transferPerStepNs,
				RangeNameIdx: 1, // "nvlink_transfer"
			})
			if multiWarp {
				ranges = append(ranges, iket.Range{
					WarpLocIdxs:  []int{1},
					StartTs:      xferStart,
					EndTs:        xferStart + transferPerStepNs,
					RangeNameIdx: 1,
				})
			}
		}
		lifetimes = append(lifetimes, iket.WarpLifetime{
			LocIdx:  0,
			StartTs: arStart,
			EndTs:   arStart + spinPerStepNs + transferPerStepNs,
		})
		launches = append(launches, iket.Launch{
			GridID:        gid,
			KernelName:    kernelName,
			GridDimX:      4,
			GridDimY:      1,
			GridDimZ:      1,
			BlockDimX:     128,
			BlockDimY:     1,
			BlockDimZ:     1,
			Ranges:        ranges,
			Markers:       []iket.Marker{},
			WarpLifetimes: lifetimes,
		})
	}

	if reverseIKETOrder && len(launches) > 1 {
		for l, r := 0, len(launches)-1; l < r; l, r = l+1, r-1 {
			launches[l], launches[r] = launches[r], launches[l]
		}
	}

	tr := &iket.Trace{
		StringTable: []string{"barrier_spin", "nvlink_transfer"},
		LocationTable: []iket.Location{
			{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0},
			{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 1},
		},
		Launches: launches,
	}

	return &obsprofcore.Capture{
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
			Sample:     samples,
		},
		Files: map[string][]byte{
			"iket.trace.json": mustMarshalIKETTrace(t, tr),
		},
	}
}

func TestMultiRankIKETCustomAllReduce(t *testing.T) {
	const kernel = "custom_all_reduce_bf16_stage1"
	const steps = 3
	gridIDs := []int{1001, 1002, 1003}

	// 4 ranks: r2 is the straggler (+50 us GEMM -> 0 spin, 20 us transfer).
	// Early ranks r0, r1, r3 spin 50 us, 40 us, 30 us respectively + 20 us transfer.
	type rankSpec struct {
		name     string
		extraNs  uint64
		spinNs   uint64
		xferNs   uint64
		multiWrp bool
	}
	specs := []rankSpec{
		{name: "r0", extraNs: 0, spinNs: 50_000, xferNs: 20_000, multiWrp: true},
		{name: "r1", extraNs: 10_000, spinNs: 40_000, xferNs: 20_000},
		{name: "r2", extraNs: 50_000, spinNs: 0, xferNs: 20_000},
		{name: "r3", extraNs: 20_000, spinNs: 30_000, xferNs: 20_000},
	}

	ranks := make([]Rank, len(specs))
	for i, sp := range specs {
		// Reverse IKET launch order on r0 to prove join uses (rank, kernel, grid_id).
		ranks[i] = Rank{
			Name: sp.name,
			Capture: buildCustomAllReduceRankCapture(
				t, kernel, steps, sp.extraNs, gridIDs, sp.spinNs, sp.xferNs, sp.multiWrp, i == 0,
			),
		}
	}

	rep, err := AnalyzeRanks(ranks, AlignClock)
	if err != nil {
		t.Fatalf("AnalyzeRanks: %v", err)
	}
	tl := rep.Ranks
	if tl == nil || tl.IKETCollective == nil {
		t.Fatalf("expected IKETCollective summary, got nil")
	}

	ic := tl.IKETCollective
	if ic.RanksWithIKET != 4 || ic.JoinedLaunches != 12 {
		t.Fatalf("RanksWithIKET=%d JoinedLaunches=%d, want 4 and 12", ic.RanksWithIKET, ic.JoinedLaunches)
	}
	if ic.GridIDMatches != 12 || ic.FallbackMatches != 0 {
		t.Errorf("GridIDMatches=%d FallbackMatches=%d, want 12 and 0", ic.GridIDMatches, ic.FallbackMatches)
	}

	wantTotalSpin := int64(steps) * (50_000 + 40_000 + 0 + 30_000) // 360_000 ns
	wantTotalXfer := int64(steps) * (20_000 * 4)                   // 240_000 ns
	if ic.TotalSpinNanos != wantTotalSpin || ic.TotalTransferNanos != wantTotalXfer {
		t.Errorf("totals spin=%d xfer=%d, want %d and %d", ic.TotalSpinNanos, ic.TotalTransferNanos, wantTotalSpin, wantTotalXfer)
	}
	wantSpinPct := 60.0 // 360k / 600k
	if math.Abs(ic.SpinPct-wantSpinPct) > 1e-6 {
		t.Errorf("SpinPct=%.4f, want %.4f", ic.SpinPct, wantSpinPct)
	}

	// Verify per-rank summaries and dominant spin rank (r0).
	for i, sp := range specs {
		wantSpin := int64(steps) * int64(sp.spinNs)
		wantXfer := int64(steps) * int64(sp.xferNs)
		got := tl.Ranks[i]
		if got.IKETLaunches != steps || got.IKETSpinNanos != wantSpin || got.IKETTransferNanos != wantXfer {
			t.Errorf("rank %s RankSummary IKET=(launches=%d spin=%d xfer=%d), want (%d, %d, %d)",
				sp.name, got.IKETLaunches, got.IKETSpinNanos, got.IKETTransferNanos, steps, wantSpin, wantXfer)
		}
		if (i == 0) != ic.Ranks[i].DominantSpinRank {
			t.Errorf("rank %s DominantSpinRank=%v, want %v", sp.name, ic.Ranks[i].DominantSpinRank, i == 0)
		}
	}

	// Structured Finding iket-collective-spin must be emitted.
	iketItems := filterItemsByRule(rep, "iket-collective-spin")
	if len(iketItems) != 1 {
		t.Fatalf("iket-collective-spin findings = %d, want 1", len(iketItems))
	}
	item := iketItems[0]
	if item.Severity != SeverityCost || item.Category != CategoryCommunication || item.EvidenceLevel != EvidenceObserved {
		t.Errorf("unexpected item metadata: sev=%s cat=%s ev=%s", item.Severity, item.Category, item.EvidenceLevel)
	}
	if item.DeviceTimeNanos != wantTotalSpin {
		t.Errorf("item.DeviceTimeNanos=%d, want %d", item.DeviceTimeNanos, wantTotalSpin)
	}
	for _, want := range []string{"12 launch(es) on 4/4 rank(s)", "custom_all_reduce_bf16_stage1", "12 by (rank, kernel, grid_id)", "60.0% spin", "Most spin on r0", "least spin on r2"} {
		if !strings.Contains(item.Finding, want) {
			t.Errorf("finding missing %q:\n%s", want, item.Finding)
		}
	}

	// exposed-comm findings should report measured IKET breakdown instead of skew-only inference.
	exposedItems := filterItemsByRule(rep, "exposed-comm")
	if len(exposedItems) != 4 {
		t.Fatalf("exposed-comm findings = %d, want 4", len(exposedItems))
	}
	for _, ex := range exposedItems {
		if !strings.Contains(ex.Finding, "Measured IKET breakdown") {
			t.Errorf("exposed-comm finding did not report measured IKET breakdown:\n%s", ex.Finding)
		}
		if strings.Contains(ex.Finding, "so at most") {
			t.Errorf("exposed-comm finding still used skew-only inference:\n%s", ex.Finding)
		}
	}

	md := rep.Markdown()
	if !strings.Contains(md, "### Measured IKET collective spin vs transfer") {
		t.Errorf("markdown missing IKET collective table:\n%s", md)
	}
}

func TestMultiRankIKETGridIDFallbackAndMismatch(t *testing.T) {
	const kernel = "custom_all_reduce_fp16"

	t.Run("fallback_when_grid_id_absent", func(t *testing.T) {
		ranks := []Rank{
			{Name: "r0", Capture: buildCustomAllReduceRankCapture(t, kernel, 2, 0, nil, 30_000, 10_000, false, false)},
			{Name: "r1", Capture: buildCustomAllReduceRankCapture(t, kernel, 2, 30_000, nil, 0, 10_000, false, false)},
		}
		rep, err := AnalyzeRanks(ranks, AlignClock)
		if err != nil {
			t.Fatalf("AnalyzeRanks: %v", err)
		}
		ic := rep.Ranks.IKETCollective
		if ic == nil {
			t.Fatalf("expected IKETCollective on grid_id=0 fallback")
		}
		if ic.GridIDMatches != 0 || ic.FallbackMatches != 4 {
			t.Errorf("GridIDMatches=%d FallbackMatches=%d, want 0 and 4", ic.GridIDMatches, ic.FallbackMatches)
		}
		if ic.TotalSpinNanos != 60_000 || ic.TotalTransferNanos != 40_000 {
			t.Errorf("totals spin=%d xfer=%d, want 60000 and 40000", ic.TotalSpinNanos, ic.TotalTransferNanos)
		}
	})

	t.Run("explicit_grid_id_mismatch_does_not_join", func(t *testing.T) {
		// Events have grid_id 101, 102; IKET launches have grid_id 201, 202.
		c0 := buildCustomAllReduceRankCapture(t, kernel, 2, 0, []int{101, 102}, 30_000, 10_000, false, false)
		c1 := buildCustomAllReduceRankCapture(t, kernel, 2, 30_000, []int{101, 102}, 0, 10_000, false, false)
		// Rewrite IKET traces to use distinct non-zero grid IDs.
		mismatchTrace := &iket.Trace{
			StringTable:   []string{"barrier_spin", "nvlink_transfer"},
			LocationTable: []iket.Location{{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0}},
			Launches: []iket.Launch{
				{
					GridID: 201, KernelName: kernel,
					GridDimX: 1, GridDimY: 1, GridDimZ: 1,
					BlockDimX: 128, BlockDimY: 1, BlockDimZ: 1,
					Ranges:        []iket.Range{{WarpLocIdxs: []int{0}, StartTs: 1000, EndTs: 5000, RangeNameIdx: 0}},
					Markers:       []iket.Marker{},
					WarpLifetimes: []iket.WarpLifetime{},
				},
			},
		}
		raw := mustMarshalIKETTrace(t, mismatchTrace)
		c0.Files["iket.trace.json"] = raw
		c1.Files["iket.trace.json"] = raw

		rep, err := AnalyzeRanks([]Rank{{Name: "r0", Capture: c0}, {Name: "r1", Capture: c1}}, AlignClock)
		if err != nil {
			t.Fatalf("AnalyzeRanks: %v", err)
		}
		if rep.Ranks.IKETCollective != nil {
			t.Fatalf("expected nil IKETCollective on mismatched non-zero grid IDs, got %+v", rep.Ranks.IKETCollective)
		}
		if got := filterItemsByRule(rep, "iket-collective-spin"); len(got) != 0 {
			t.Errorf("expected 0 iket-collective-spin items, got %d", len(got))
		}
	})

	t.Run("spin_only_derives_transfer_from_wall_span", func(t *testing.T) {
		// Spin=30us, no explicit transfer ranges; warp lifetime spans 45us -> transfer=15us.
		c0 := buildCustomAllReduceRankCapture(t, kernel, 1, 0, []int{55}, 30_000, 0, false, false)
		tr0 := &iket.Trace{
			StringTable:   []string{"spin_wait"},
			LocationTable: []iket.Location{{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0}},
			Launches: []iket.Launch{{
				GridID: 55, KernelName: kernel,
				GridDimX: 1, GridDimY: 1, GridDimZ: 1,
				BlockDimX: 128, BlockDimY: 1, BlockDimZ: 1,
				Ranges:        []iket.Range{{WarpLocIdxs: []int{0}, StartTs: 1_310_000, EndTs: 1_340_000, RangeNameIdx: 0}},
				Markers:       []iket.Marker{},
				WarpLifetimes: []iket.WarpLifetime{{LocIdx: 0, StartTs: 1_310_000, EndTs: 1_355_000}},
			}},
		}
		c0.Files["iket.trace.json"] = mustMarshalIKETTrace(t, tr0)
		c1 := buildCustomAllReduceRankCapture(t, kernel, 1, 0, []int{55}, 0, 15_000, false, false)

		rep, err := AnalyzeRanks([]Rank{{Name: "r0", Capture: c0}, {Name: "r1", Capture: c1}}, AlignClock)
		if err != nil {
			t.Fatalf("AnalyzeRanks: %v", err)
		}
		if rep.Ranks.Ranks[0].IKETSpinNanos != 30_000 || rep.Ranks.Ranks[0].IKETTransferNanos != 15_000 {
			t.Errorf("r0 derived spin/xfer = %d/%d, want 30000/15000",
				rep.Ranks.Ranks[0].IKETSpinNanos, rep.Ranks.Ranks[0].IKETTransferNanos)
		}
	})
}

func TestMultiRankIKETNoOpWithoutIKET(t *testing.T) {
	ranks := []Rank{
		{Name: "r0", Capture: rankCapture(0, 0)},
		{Name: "r1", Capture: rankCapture(0, 0)},
		{Name: "r2", Capture: rankCapture(0, 50_000)},
		{Name: "r3", Capture: rankCapture(0, 0)},
	}
	rep, err := AnalyzeRanks(ranks, AlignClock)
	if err != nil {
		t.Fatalf("AnalyzeRanks: %v", err)
	}
	if rep.Ranks.IKETCollective != nil {
		t.Fatalf("expected nil IKETCollective without IKET files, got %+v", rep.Ranks.IKETCollective)
	}
	if got := filterItemsByRule(rep, "iket-collective-spin"); len(got) != 0 {
		t.Errorf("expected 0 iket-collective-spin items, got %d", len(got))
	}
	for _, rs := range rep.Ranks.Ranks {
		if rs.IKETLaunches != 0 || rs.IKETSpinNanos != 0 || rs.IKETTransferNanos != 0 {
			t.Errorf("rank %s unexpected IKET fields: %+v", rs.Name, rs)
		}
	}
	// Existing skew-only inference text must remain intact for non-IKET captures.
	exposed := filterItemsByRule(rep, "exposed-comm")
	foundSkewInference := false
	for _, ex := range exposed {
		if strings.Contains(ex.Finding, "so at most") {
			foundSkewInference = true
		}
		if strings.Contains(ex.Finding, "Measured IKET breakdown") {
			t.Errorf("unexpected IKET text on non-IKET capture: %s", ex.Finding)
		}
	}
	if !foundSkewInference {
		t.Errorf("expected skew-only inference text in exposed-comm for non-IKET capture")
	}

	sample, err := SummarizeFleetCapture("no-iket-tray", ranks, AlignClock)
	if err != nil {
		t.Fatalf("SummarizeFleetCapture: %v", err)
	}
	if sample.HasIKET || sample.IKETSpinMS != 0 || sample.IKETTransferMS != 0 || sample.IKETSpinPct != 0 {
		t.Errorf("expected zero IKET fields on FleetSample without IKET, got %+v", sample)
	}
}

func TestFleetSampleIKETPropagation(t *testing.T) {
	const kernel = "custom_all_reduce_bf16"
	buildTray := func(spinEarlyNs, xferNs uint64) []Rank {
		gids := []int{10, 11, 12}
		return []Rank{
			{Name: "TP0", Capture: buildCustomAllReduceRankCapture(t, kernel, 3, 0, gids, spinEarlyNs, xferNs, false, false)},
			{Name: "TP1", Capture: buildCustomAllReduceRankCapture(t, kernel, 3, 0, gids, spinEarlyNs, xferNs, false, false)},
			{Name: "TP2", Capture: buildCustomAllReduceRankCapture(t, kernel, 3, 40_000, gids, 0, xferNs, false, false)},
			{Name: "TP3", Capture: buildCustomAllReduceRankCapture(t, kernel, 3, 0, gids, spinEarlyNs, xferNs, false, false)},
		}
	}

	// Single tray propagation:
	// 3 steps * (3 ranks * 60us + 1 rank * 0) = 540us total spin -> mean 0.135 ms/rank.
	// 3 steps * (4 ranks * 20us) = 240us total transfer -> mean 0.060 ms/rank.
	// SpinPct = 540 / (540 + 240) * 100 = 69.230769%.
	ranks := buildTray(60_000, 20_000)
	sample, err := SummarizeFleetCapture("sr3-tray0", ranks, AlignClock)
	if err != nil {
		t.Fatalf("SummarizeFleetCapture: %v", err)
	}
	if !sample.HasIKET {
		t.Fatalf("expected FleetSample.HasIKET == true")
	}
	if math.Abs(sample.IKETSpinMS-0.135) > 1e-6 {
		t.Errorf("IKETSpinMS = %.6f, want 0.135", sample.IKETSpinMS)
	}
	if math.Abs(sample.IKETTransferMS-0.060) > 1e-6 {
		t.Errorf("IKETTransferMS = %.6f, want 0.060", sample.IKETTransferMS)
	}
	wantPct := 540.0 / 780.0 * 100.0
	if math.Abs(sample.IKETSpinPct-wantPct) > 1e-6 {
		t.Errorf("IKETSpinPct = %.6f, want %.6f", sample.IKETSpinPct, wantPct)
	}

	// Window filter keeps only step 2 ([2.9ms..3.6ms]) -> 1/3 of spin and transfer.
	keep := func(start, end uint64) bool { return start >= 2_900_000 && end <= 3_600_000 }
	for i := range ranks {
		ranks[i].Keep = keep
	}
	winSample, err := SummarizeFleetCapture("sr3-tray0-win", ranks, AlignClock)
	if err != nil {
		t.Fatalf("SummarizeFleetCapture(window): %v", err)
	}
	if !winSample.HasIKET || math.Abs(winSample.IKETSpinMS-0.045) > 1e-6 || math.Abs(winSample.IKETTransferMS-0.020) > 1e-6 {
		t.Errorf("windowed IKET = (has=%v spin=%.6f xfer=%.6f), want (true, 0.045, 0.020)",
			winSample.HasIKET, winSample.IKETSpinMS, winSample.IKETTransferMS)
	}

	// Fleet A/B comparison across replicas surfaces IKET spin reduction as SIGNAL.
	var armA, armB []FleetSample
	for i := 0; i < 3; i++ {
		sA, err := SummarizeFleetCapture("a", buildTray(uint64(60_000+i*1_000), 20_000), AlignClock)
		if err != nil {
			t.Fatal(err)
		}
		sB, err := SummarizeFleetCapture("b", buildTray(uint64(20_000+i*1_000), 20_000), AlignClock)
		if err != nil {
			t.Fatal(err)
		}
		armA = append(armA, sA)
		armB = append(armB, sB)
	}
	cmp := CompareFleets(armA, armB)
	spinMetric := findCompareMetric(t, cmp, "iket_spin_ms")
	if spinMetric.Verdict != FleetVerdictSignal || spinMetric.Delta >= 0 {
		t.Errorf("iket_spin_ms verdict=%s delta=%.4f, want SIGNAL with negative delta", spinMetric.Verdict, spinMetric.Delta)
	}
	pctMetric := findCompareMetric(t, cmp, "iket_spin_pct")
	if pctMetric.Verdict != FleetVerdictSignal {
		t.Errorf("iket_spin_pct verdict=%s, want SIGNAL", pctMetric.Verdict)
	}
}
