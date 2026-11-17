package advise

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
	"math"
	"strings"
	"testing"
)

func mustMarshalIKETTrace(t *testing.T, tr *iket.Trace) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := tr.WriteJSON(&buf); err != nil {
		t.Fatalf("WriteJSON(Trace): %v", err)
	}
	return buf.Bytes()
}

func mustMarshalIKETDAG(t *testing.T, d *iket.DAG) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := d.WriteJSON(&buf); err != nil {
		t.Fatalf("WriteJSON(DAG): %v", err)
	}
	return buf.Bytes()
}

func filterItemsByRule(rep *Report, rule string) []Item {
	var out []Item
	if rep == nil {
		return nil
	}
	for _, item := range rep.Items {
		if item.Rule == rule {
			out = append(out, item)
		}
		for _, p := range item.Patterns {
			if p.Rule == rule {
				out = append(out, p)
			}
		}
	}
	return out
}

func TestAnalyzeIKETFindings(t *testing.T) {
	newTwoStageDAG := func(t *testing.T) *iket.DAG {
		t.Helper()
		d, err := iket.NewDAG("gemm_pipe")
		if err != nil {
			t.Fatalf("NewDAG: %v", err)
		}
		if err := d.AddEdge("dma_load", "mma_compute", "tma_to_mma", "mbarrier"); err != nil {
			t.Fatalf("AddEdge: %v", err)
		}
		return d
	}

	buildTwoStageTrace := func(m0Start, m0End, m1Start, m1End uint64) *iket.Trace {
		return &iket.Trace{
			StringTable:   []string{"dma_load", "mma_compute"},
			LocationTable: []iket.Location{{CTAID: [3]int{0, 0, 0}, WarpID: 0}},
			Launches: []iket.Launch{
				{
					KernelName: "gemm_kernel",
					GridDimX:   1, GridDimY: 1, GridDimZ: 1,
					BlockDimX: 128, BlockDimY: 1, BlockDimZ: 1,
					Ranges: []iket.Range{
						{WarpLocIdxs: []int{0}, StartTs: 1000, EndTs: 5000, RangeNameIdx: 0},
						{WarpLocIdxs: []int{0}, StartTs: m0Start, EndTs: m0End, RangeNameIdx: 1},
						{WarpLocIdxs: []int{0}, StartTs: 10000, EndTs: 16000, RangeNameIdx: 0},
						{WarpLocIdxs: []int{0}, StartTs: m1Start, EndTs: m1End, RangeNameIdx: 1},
					},
					Markers: []iket.Marker{},
					WarpLifetimes: []iket.WarpLifetime{
						{LocIdx: 0, StartTs: 1000, EndTs: m1End},
					},
				},
			},
		}
	}

	t.Run("planted_ordering_violation", func(t *testing.T) {
		dag := newTwoStageDAG(t)
		// Pair 0 inversion: 5000 - 3000 = 2000 ns.
		// Pair 1 inversion: 16000 - 12500 = 3500 ns (worst inversion).
		tr := buildTwoStageTrace(3000, 7000, 12500, 18000)
		cap := &obsprofcore.Capture{
			Files: map[string][]byte{
				"iket.trace.json": mustMarshalIKETTrace(t, tr),
				"iket.dag.json":   mustMarshalIKETDAG(t, dag),
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		got := filterItemsByRule(rep, "iket-dag-violation")
		if len(got) != 1 {
			t.Fatalf("iket-dag-violation findings = %d, want 1; items=%+v", len(got), rep.Items)
		}
		f := got[0].Finding
		for _, want := range []string{"dma_load -> mma_compute", string(iket.ViolationOrdering), "3500 ns"} {
			if !strings.Contains(f, want) {
				t.Errorf("finding %q missing %q", f, want)
			}
		}
	})

	t.Run("control_ordering_violation_removed", func(t *testing.T) {
		dag := newTwoStageDAG(t)
		// Identical trace with mma_compute starting after dma_load ends.
		tr := buildTwoStageTrace(5500, 9500, 16500, 22000)
		cap := &obsprofcore.Capture{
			Files: map[string][]byte{
				"iket.trace.json": mustMarshalIKETTrace(t, tr),
				"iket.dag.json":   mustMarshalIKETDAG(t, dag),
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		got := filterItemsByRule(rep, "iket-dag-violation")
		if len(got) != 0 {
			t.Fatalf("control iket-dag-violation findings = %d, want 0; got %+v", len(got), got)
		}
	})

	t.Run("planted_unpaired_edge", func(t *testing.T) {
		dag := newTwoStageDAG(t)
		if err := dag.AddEdge("mma_compute", "epilogue_store", "mma_to_epilogue", "bar.sync"); err != nil {
			t.Fatalf("AddEdge: %v", err)
		}
		// Trace has dma_load and mma_compute, but zero epilogue_store ranges.
		tr := buildTwoStageTrace(5500, 9500, 16500, 22000)
		cap := &obsprofcore.Capture{
			Files: map[string][]byte{
				"iket.trace.json": mustMarshalIKETTrace(t, tr),
				"iket.dag.json":   mustMarshalIKETDAG(t, dag),
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		got := filterItemsByRule(rep, "iket-dag-violation")
		if len(got) != 1 {
			t.Fatalf("iket-dag-violation findings = %d, want 1; got %+v", len(got), got)
		}
		f := got[0].Finding
		for _, want := range []string{"mma_compute -> epilogue_store", string(iket.ViolationUnpairedEdge)} {
			if !strings.Contains(f, want) {
				t.Errorf("finding %q missing %q", f, want)
			}
		}
	})

	t.Run("planted_count_mismatch", func(t *testing.T) {
		dag := newTwoStageDAG(t)
		// 2 dma_load ranges but only 1 mma_compute range on warp 0.
		tr := buildTwoStageTrace(5500, 9500, 16500, 22000)
		tr.Launches[0].Ranges = tr.Launches[0].Ranges[:3]
		cap := &obsprofcore.Capture{
			Files: map[string][]byte{
				"iket.trace.json": mustMarshalIKETTrace(t, tr),
				"iket.dag.json":   mustMarshalIKETDAG(t, dag),
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		got := filterItemsByRule(rep, "iket-dag-violation")
		if len(got) != 1 {
			t.Fatalf("iket-dag-violation findings = %d, want 1; got %+v", len(got), got)
		}
		f := got[0].Finding
		for _, want := range []string{"dma_load -> mma_compute", string(iket.ViolationCountMismatch)} {
			if !strings.Contains(f, want) {
				t.Errorf("finding %q missing %q", f, want)
			}
		}
	})

	t.Run("critical_path_bottleneck_share", func(t *testing.T) {
		dag := newTwoStageDAG(t)
		if err := dag.AddEdge("mma_compute", "epilogue_store", "mma_to_epilogue", "bar.sync"); err != nil {
			t.Fatalf("AddEdge: %v", err)
		}
		tr := &iket.Trace{
			StringTable:   []string{"dma_load", "mma_compute", "epilogue_store"},
			LocationTable: []iket.Location{{CTAID: [3]int{0, 0, 0}, WarpID: 0}},
			Launches: []iket.Launch{
				{
					KernelName: "gemm_kernel",
					GridDimX:   1, GridDimY: 1, GridDimZ: 1,
					BlockDimX: 128, BlockDimY: 1, BlockDimZ: 1,
					Ranges: []iket.Range{
						{WarpLocIdxs: []int{0}, StartTs: 1000, EndTs: 3000, RangeNameIdx: 0},   // 2000 ns
						{WarpLocIdxs: []int{0}, StartTs: 3500, EndTs: 15500, RangeNameIdx: 1},  // 12000 ns
						{WarpLocIdxs: []int{0}, StartTs: 16000, EndTs: 20000, RangeNameIdx: 2}, // 4000 ns
					},
					Markers: []iket.Marker{},
					WarpLifetimes: []iket.WarpLifetime{
						{LocIdx: 0, StartTs: 1000, EndTs: 20000},
					},
				},
			},
		}

		cp, err := dag.CriticalPath(tr)
		if err != nil {
			t.Fatalf("dag.CriticalPath: %v", err)
		}
		var bottleneckDur uint64
		for _, nd := range cp.Nodes {
			if nd.Region == cp.BottleneckRegion {
				bottleneckDur = nd.TotalDurNs
				break
			}
		}
		wantShare := float64(bottleneckDur) / float64(cp.MakespanNs) * 100.0

		cap := &obsprofcore.Capture{
			Files: map[string][]byte{
				"iket.trace.json": mustMarshalIKETTrace(t, tr),
				"iket.dag.json":   mustMarshalIKETDAG(t, dag),
			},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		got := filterItemsByRule(rep, "iket-critical-path")
		if len(got) != 1 {
			t.Fatalf("iket-critical-path findings = %d, want 1; items=%+v", len(got), rep.Items)
		}
		item := got[0]
		if math.Abs(item.ShareOfProfile-wantShare) > 1e-6 {
			t.Errorf("ShareOfProfile = %v, want %v (from CriticalPath: %d / %d)", item.ShareOfProfile, wantShare, bottleneckDur, cp.MakespanNs)
		}
		for _, want := range []string{
			cp.BottleneckRegion,
			fmt.Sprintf("%d ns", cp.MakespanNs),
			fmt.Sprintf("%.1f%%", wantShare),
		} {
			if !strings.Contains(item.Finding, want) {
				t.Errorf("finding %q missing %q", item.Finding, want)
			}
		}
	})

	t.Run("capture_without_iket", func(t *testing.T) {
		cap := &obsprofcore.Capture{
			Files: map[string][]byte{},
		}
		rep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze: %v", err)
		}
		if got := filterItemsByRule(rep, "iket-dag-violation"); len(got) != 0 {
			t.Errorf("unexpected iket-dag-violation findings: %+v", got)
		}
		if got := filterItemsByRule(rep, "iket-critical-path"); len(got) != 0 {
			t.Errorf("unexpected iket-critical-path findings: %+v", got)
		}
	})
}

func TestAnalyzeIKETTraceIntrinsicRulesWithoutDAG(t *testing.T) {
	runBoth := func(t *testing.T, tr *iket.Trace) *Report {
		t.Helper()
		directRep := &Report{}
		if err := analyzeIKETTrace(tr, nil, "iket.trace.json", directRep); err != nil {
			t.Fatalf("analyzeIKETTrace(trace, nil): %v", err)
		}
		cap := &obsprofcore.Capture{
			Files: map[string][]byte{
				"iket.trace.json": mustMarshalIKETTrace(t, tr),
			},
		}
		capRep, err := Analyze(cap)
		if err != nil {
			t.Fatalf("Analyze(cap without DAG): %v", err)
		}
		for _, rule := range []string{
			"iket-warp-skew",
			"iket-unresolved-substage",
			"iket-sm-wave-imbalance",
			"iket-buffer-overflow",
		} {
			dGot := filterItemsByRule(directRep, rule)
			cGot := filterItemsByRule(capRep, rule)
			if len(dGot) != len(cGot) {
				t.Fatalf("rule %q count mismatch between analyzeIKETTrace(trace, nil) (%d) and Analyze(cap) (%d)",
					rule, len(dGot), len(cGot))
			}
		}
		return capRep
	}

	t.Run("balanced_resolved_trace_emits_zero_false_positives", func(t *testing.T) {
		tr := &iket.Trace{
			StringTable: []string{"rmsnorm", "decode_attn", "swiglu"},
			LocationTable: []iket.Location{
				{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0},
				{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 1},
				{SMID: 1, CTAID: [3]int{1, 0, 0}, WarpID: 0},
				{SMID: 1, CTAID: [3]int{1, 0, 0}, WarpID: 1},
			},
			Launches: []iket.Launch{
				{
					KernelName: "megakernel_decode",
					GridDimX:   2, GridDimY: 1, GridDimZ: 1,
					BlockDimX: 64, BlockDimY: 1, BlockDimZ: 1,
					Ranges: []iket.Range{
						{RangeID: 0, RangeNameIdx: 0, WarpLocIdxs: []int{0}, StartTs: 1000, EndTs: 5000},
						{RangeID: 1, RangeNameIdx: 0, WarpLocIdxs: []int{1}, StartTs: 1000, EndTs: 5200},
						{RangeID: 2, RangeNameIdx: 0, WarpLocIdxs: []int{2}, StartTs: 1000, EndTs: 5100},
						{RangeID: 3, RangeNameIdx: 0, WarpLocIdxs: []int{3}, StartTs: 1000, EndTs: 5300},
						{RangeID: 4, RangeNameIdx: 1, WarpLocIdxs: []int{0}, StartTs: 5500, EndTs: 13500},
						{RangeID: 5, RangeNameIdx: 1, WarpLocIdxs: []int{1}, StartTs: 5500, EndTs: 13800},
						{RangeID: 6, RangeNameIdx: 1, WarpLocIdxs: []int{2}, StartTs: 5500, EndTs: 13600},
						{RangeID: 7, RangeNameIdx: 1, WarpLocIdxs: []int{3}, StartTs: 5500, EndTs: 14000},
						{RangeID: 8, RangeNameIdx: 2, WarpLocIdxs: []int{0}, StartTs: 14200, EndTs: 18200},
						{RangeID: 9, RangeNameIdx: 2, WarpLocIdxs: []int{1}, StartTs: 14200, EndTs: 18400},
						{RangeID: 10, RangeNameIdx: 2, WarpLocIdxs: []int{2}, StartTs: 14200, EndTs: 18300},
						{RangeID: 11, RangeNameIdx: 2, WarpLocIdxs: []int{3}, StartTs: 14200, EndTs: 18500},
					},
					Markers: []iket.Marker{},
					WarpLifetimes: []iket.WarpLifetime{
						{LocIdx: 0, StartTs: 1000, EndTs: 18500},
						{LocIdx: 1, StartTs: 1000, EndTs: 18500},
						{LocIdx: 2, StartTs: 1000, EndTs: 18500},
						{LocIdx: 3, StartTs: 1000, EndTs: 18500},
					},
				},
			},
		}
		rep := runBoth(t, tr)
		for _, rule := range []string{
			"iket-warp-skew",
			"iket-unresolved-substage",
			"iket-sm-wave-imbalance",
			"iket-buffer-overflow",
			"iket-dag-violation",
			"iket-critical-path",
		} {
			if got := filterItemsByRule(rep, rule); len(got) != 0 {
				t.Errorf("balanced trace emitted unexpected %s finding(s): %+v", rule, got)
			}
		}
	})

	t.Run("iket_warp_skew_straggler_attribution_and_thresholds", func(t *testing.T) {
		// Stage "decode_attn.kv_loop_softmax" (>80% of kernel time) has 4 warps:
		// warps 0..2 take 4000..4400 ns, while straggler warp (SMID=3, CTAID=[2,1,0], WarpID=3)
		// takes 10000 ns -> WarpSkewNs = 6000 ns (60% of 10000 ns > 25%, and >= 1000 ns).
		// Stage "minor_epilogue" (<10% of kernel time: 400 ns / 12000 ns = 3.3%) has high
		// relative skew (700 ns..1800 ns -> 1100 ns skew) but must NOT fire iket-warp-skew
		// because its kernel share is < 10%.
		tr := &iket.Trace{
			StringTable: []string{"decode_attn.kv_loop_softmax", "minor_epilogue"},
			LocationTable: []iket.Location{
				{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0},
				{SMID: 1, CTAID: [3]int{1, 0, 0}, WarpID: 1},
				{SMID: 2, CTAID: [3]int{2, 0, 0}, WarpID: 2},
				{SMID: 3, CTAID: [3]int{2, 1, 0}, WarpID: 3},
			},
			Launches: []iket.Launch{
				{
					KernelName: "ServeAttention4",
					GridDimX:   4, GridDimY: 2, GridDimZ: 1,
					BlockDimX: 128, BlockDimY: 1, BlockDimZ: 1,
					Ranges: []iket.Range{
						{RangeID: 0, RangeNameIdx: 0, WarpLocIdxs: []int{0}, StartTs: 1000, EndTs: 5000},  // 4000 ns (min)
						{RangeID: 1, RangeNameIdx: 0, WarpLocIdxs: []int{1}, StartTs: 1000, EndTs: 5200},  // 4200 ns
						{RangeID: 2, RangeNameIdx: 0, WarpLocIdxs: []int{2}, StartTs: 1000, EndTs: 5400},  // 4400 ns
						{RangeID: 3, RangeNameIdx: 0, WarpLocIdxs: []int{3}, StartTs: 1000, EndTs: 11000}, // 10000 ns (straggler max)
						// Minor stage (<10% of kernel time: 800 ns union out of >10800 ns)
						{RangeID: 4, RangeNameIdx: 1, WarpLocIdxs: []int{0}, StartTs: 11200, EndTs: 11900}, // 700 ns
						{RangeID: 5, RangeNameIdx: 1, WarpLocIdxs: []int{1}, StartTs: 11200, EndTs: 12000}, // 800 ns
					},
					Markers: []iket.Marker{},
					WarpLifetimes: []iket.WarpLifetime{
						{LocIdx: 0, StartTs: 1000, EndTs: 12000},
						{LocIdx: 1, StartTs: 1000, EndTs: 12000},
						{LocIdx: 2, StartTs: 1000, EndTs: 12000},
						{LocIdx: 3, StartTs: 1000, EndTs: 12000},
					},
				},
			},
		}

		rep := runBoth(t, tr)
		got := filterItemsByRule(rep, "iket-warp-skew")
		if len(got) != 1 {
			t.Fatalf("iket-warp-skew findings = %d, want 1; got %+v", len(got), got)
		}
		f := got[0].Finding
		for _, want := range []string{
			"decode_attn.kv_loop_softmax",
			"SMID=3",
			"CTAID=[2,1,0]",
			"WarpID=3",
			"min=4000 ns",
			"max=10000 ns",
			"6000 ns",
		} {
			if !strings.Contains(f, want) {
				t.Errorf("iket-warp-skew finding %q missing %q", f, want)
			}
		}
		if !strings.Contains(got[0].ActionableRecommendation, "decode slots") && !strings.Contains(got[0].ActionableRecommendation, "split-K") {
			t.Errorf("iket-warp-skew recommendation %q missing expected remedy guidance", got[0].ActionableRecommendation)
		}

		// Negative control: skew < 1,000 ns (e.g., 4200 vs 5000 = 800 ns) must not fire.
		trSmallSkew := &iket.Trace{
			StringTable: []string{"decode_attn.kv_loop_softmax"},
			LocationTable: []iket.Location{
				{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0},
				{SMID: 1, CTAID: [3]int{1, 0, 0}, WarpID: 1},
			},
			Launches: []iket.Launch{
				{
					KernelName: "ServeAttention4",
					GridDimX:   2, GridDimY: 1, GridDimZ: 1,
					BlockDimX: 64, BlockDimY: 1, BlockDimZ: 1,
					Ranges: []iket.Range{
						{RangeID: 0, RangeNameIdx: 0, WarpLocIdxs: []int{0}, StartTs: 1000, EndTs: 2800}, // 1800 ns
						{RangeID: 1, RangeNameIdx: 0, WarpLocIdxs: []int{1}, StartTs: 1000, EndTs: 3600}, // 2600 ns (skew 800 ns = 30.8% > 25%, but < 1000 ns)
					},
					Markers: []iket.Marker{},
					WarpLifetimes: []iket.WarpLifetime{
						{LocIdx: 0, StartTs: 1000, EndTs: 3600},
						{LocIdx: 1, StartTs: 1000, EndTs: 3600},
					},
				},
			},
		}
		repSmall := runBoth(t, trSmallSkew)
		if gotSmall := filterItemsByRule(repSmall, "iket-warp-skew"); len(gotSmall) != 0 {
			t.Fatalf("skew < 1000 ns emitted unexpected iket-warp-skew: %+v", gotSmall)
		}
	})

	t.Run("iket_unresolved_substage_32ns_l4_1024ns_and_overhead", func(t *testing.T) {
		// Case 1: 32 ns default tick resolution -> P50DurNs = 96 ns < 128 ns (Unresolved == true).
		// Case 2: P50DurNs = 400 ns >= 128 ns (Unresolved == false), but 1 * 120 ns = 30% > 20% overhead.
		// Case 3: Resolved stage with P50DurNs = 4000 ns (3% overhead) -> must NOT be flagged.
		tr32 := &iket.Trace{
			StringTable:   []string{"rmsnorm.block_reduce", "rmsnorm.scale_pack", "rmsnorm.coarse"},
			LocationTable: []iket.Location{{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0}},
			Launches: []iket.Launch{
				{
					KernelName: "ServeRMSNormFP8",
					GridDimX:   1, GridDimY: 1, GridDimZ: 1,
					BlockDimX: 32, BlockDimY: 1, BlockDimZ: 1,
					Ranges: []iket.Range{
						{RangeID: 0, RangeNameIdx: 2, WarpLocIdxs: []int{0}, StartTs: 1000, EndTs: 5000}, // 4000 ns (resolved, 3% overhead)
						{RangeID: 1, RangeNameIdx: 0, WarpLocIdxs: []int{0}, StartTs: 1100, EndTs: 1196}, // 96 ns (< 128 ns, unresolved)
						{RangeID: 2, RangeNameIdx: 1, WarpLocIdxs: []int{0}, StartTs: 1300, EndTs: 1700}, // 400 ns (>= 128 ns, but 120/400 = 30% > 20%)
					},
					Markers: []iket.Marker{},
					WarpLifetimes: []iket.WarpLifetime{
						{LocIdx: 0, StartTs: 1000, EndTs: 5000},
					},
				},
			},
		}
		rep32 := runBoth(t, tr32)
		got32 := filterItemsByRule(rep32, "iket-unresolved-substage")
		if len(got32) != 2 {
			t.Fatalf("32ns trace iket-unresolved-substage findings = %d, want 2; got %+v", len(got32), got32)
		}
		joined32 := got32[0].Finding + "\n" + got32[1].Finding
		for _, want := range []string{
			"rmsnorm.block_reduce",
			"p50=96 ns",
			"4x_threshold=128 ns",
			"unresolved=true",
			"rmsnorm.scale_pack",
			"p50=400 ns",
			"unresolved=false",
			"30.0%",
		} {
			if !strings.Contains(joined32, want) {
				t.Errorf("32ns findings %q missing %q", joined32, want)
			}
		}
		if strings.Contains(joined32, `"rmsnorm.coarse"`) {
			t.Errorf("resolved stage rmsnorm.coarse should not be flagged: %s", joined32)
		}

		// Case 4: L4 1,024 ns tick resolution -> P50DurNs = 2,048 ns < 4,096 ns (Unresolved == true).
		trL4 := &iket.Trace{
			TimerResolutionNs: 1024,
			XLib:              &iket.LibExt{TimerResolutionNs: 1024},
			StringTable:       []string{"rope.substage"},
			LocationTable:     []iket.Location{{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0}},
			Launches: []iket.Launch{
				{
					KernelName: "ServeRoPEStore",
					GridDimX:   1, GridDimY: 1, GridDimZ: 1,
					BlockDimX: 32, BlockDimY: 1, BlockDimZ: 1,
					Ranges: []iket.Range{
						{RangeID: 0, RangeNameIdx: 0, WarpLocIdxs: []int{0}, StartTs: 1024, EndTs: 3072}, // 2048 ns (< 4096 ns on L4)
					},
					Markers: []iket.Marker{},
					WarpLifetimes: []iket.WarpLifetime{
						{LocIdx: 0, StartTs: 1024, EndTs: 3072},
					},
				},
			},
		}
		repL4 := runBoth(t, trL4)
		gotL4 := filterItemsByRule(repL4, "iket-unresolved-substage")
		if len(gotL4) != 1 {
			t.Fatalf("L4 trace iket-unresolved-substage findings = %d, want 1; got %+v", len(gotL4), gotL4)
		}
		for _, want := range []string{"rope.substage", "p50=2048 ns", "tick_resolution=1024 ns", "4x_threshold=4096 ns", "unresolved=true"} {
			if !strings.Contains(gotL4[0].Finding, want) {
				t.Errorf("L4 finding %q missing %q", gotL4[0].Finding, want)
			}
		}
	})

	t.Run("iket_sm_wave_imbalance_tail_effect_and_control", func(t *testing.T) {
		// 5 CTAs across 4 active SMs (SM 0, 1, 2, 3):
		// Wave 0 runs CTAs 0..3 on SMs 0..3 during [1000, 6000] (5000 ns).
		// Wave 1 runs CTA 4 sequentially on SM 2 during [6200, 11200] (5000 ns = 49.0% of 10200 ns wall time > 30%).
		trWave := &iket.Trace{
			StringTable: []string{"gemm_main"},
			LocationTable: []iket.Location{
				{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0},
				{SMID: 1, CTAID: [3]int{1, 0, 0}, WarpID: 0},
				{SMID: 2, CTAID: [3]int{2, 0, 0}, WarpID: 0},
				{SMID: 3, CTAID: [3]int{3, 0, 0}, WarpID: 0},
				{SMID: 2, CTAID: [3]int{4, 0, 0}, WarpID: 0},
			},
			Launches: []iket.Launch{
				{
					KernelName: "skinny_gemm",
					GridDimX:   5, GridDimY: 1, GridDimZ: 1,
					BlockDimX: 32, BlockDimY: 1, BlockDimZ: 1,
					Ranges: []iket.Range{
						{RangeID: 0, RangeNameIdx: 0, WarpLocIdxs: []int{0}, StartTs: 1000, EndTs: 6000},
						{RangeID: 1, RangeNameIdx: 0, WarpLocIdxs: []int{1}, StartTs: 1000, EndTs: 6000},
						{RangeID: 2, RangeNameIdx: 0, WarpLocIdxs: []int{2}, StartTs: 1000, EndTs: 6000},
						{RangeID: 3, RangeNameIdx: 0, WarpLocIdxs: []int{3}, StartTs: 1000, EndTs: 6000},
						{RangeID: 4, RangeNameIdx: 0, WarpLocIdxs: []int{4}, StartTs: 6200, EndTs: 11200},
					},
					Markers: []iket.Marker{},
					WarpLifetimes: []iket.WarpLifetime{
						{LocIdx: 0, StartTs: 1000, EndTs: 6000},
						{LocIdx: 1, StartTs: 1000, EndTs: 6000},
						{LocIdx: 2, StartTs: 1000, EndTs: 6000},
						{LocIdx: 3, StartTs: 1000, EndTs: 6000},
						{LocIdx: 4, StartTs: 6200, EndTs: 11200},
					},
				},
			},
		}
		repWave := runBoth(t, trWave)
		gotWave := filterItemsByRule(repWave, "iket-sm-wave-imbalance")
		if len(gotWave) != 1 {
			t.Fatalf("iket-sm-wave-imbalance findings = %d, want 1; got %+v", len(gotWave), gotWave)
		}
		for _, want := range []string{
			"skinny_gemm",
			"active_sms=4",
			"wave_count=2",
			"tail_sms=[2]",
			"5000 ns",
		} {
			if !strings.Contains(gotWave[0].Finding, want) {
				t.Errorf("iket-sm-wave-imbalance finding %q missing %q", gotWave[0].Finding, want)
			}
		}

		// Negative control: tail wave <= 30% of kernel wall time (e.g., 2000 ns tail out of 12000 ns = 16.7%).
		trShortTail := &iket.Trace{
			StringTable: []string{"gemm_main"},
			LocationTable: []iket.Location{
				{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0},
				{SMID: 1, CTAID: [3]int{1, 0, 0}, WarpID: 0},
				{SMID: 1, CTAID: [3]int{2, 0, 0}, WarpID: 0},
			},
			Launches: []iket.Launch{
				{
					KernelName: "skinny_gemm",
					GridDimX:   3, GridDimY: 1, GridDimZ: 1,
					BlockDimX: 32, BlockDimY: 1, BlockDimZ: 1,
					Ranges: []iket.Range{
						{RangeID: 0, RangeNameIdx: 0, WarpLocIdxs: []int{0}, StartTs: 1000, EndTs: 11000},
						{RangeID: 1, RangeNameIdx: 0, WarpLocIdxs: []int{1}, StartTs: 1000, EndTs: 11000},
						{RangeID: 2, RangeNameIdx: 0, WarpLocIdxs: []int{2}, StartTs: 11000, EndTs: 13000},
					},
					Markers: []iket.Marker{},
					WarpLifetimes: []iket.WarpLifetime{
						{LocIdx: 0, StartTs: 1000, EndTs: 11000},
						{LocIdx: 1, StartTs: 1000, EndTs: 11000},
						{LocIdx: 2, StartTs: 11000, EndTs: 13000},
					},
				},
			},
		}
		repShortTail := runBoth(t, trShortTail)
		if got := filterItemsByRule(repShortTail, "iket-sm-wave-imbalance"); len(got) != 0 {
			t.Fatalf("short tail wave (16.7%% <= 30%%) emitted unexpected iket-sm-wave-imbalance: %+v", got)
		}
	})

	t.Run("iket_buffer_overflow_trace_and_raw_buffer", func(t *testing.T) {
		// 1. Synthetic Trace with segment.overflow marker (64 dropped events at default MaxEventsPerWarp=256).
		trOverflow := &iket.Trace{
			StringTable:   []string{"main_stage", "segment.overflow"},
			LocationTable: []iket.Location{{SMID: 0, CTAID: [3]int{0, 0, 0}, WarpID: 0}},
			Launches: []iket.Launch{
				{
					KernelName: "persistent_megakernel",
					GridDimX:   1, GridDimY: 1, GridDimZ: 1,
					BlockDimX: 32, BlockDimY: 1, BlockDimZ: 1,
					Ranges: []iket.Range{
						{RangeID: 0, RangeNameIdx: 0, WarpLocIdxs: []int{0}, StartTs: 1000, EndTs: 9000},
					},
					Markers: []iket.Marker{
						{
							MarkerNameIdx: 1,
							Timestamp:     9000,
							LocIdx:        0,
							PayloadType:   iket.PayloadUI32,
							PayloadVal:    iket.Uint64Payload(64),
						},
					},
					WarpLifetimes: []iket.WarpLifetime{
						{LocIdx: 0, StartTs: 1000, EndTs: 9000},
					},
				},
			},
		}
		repOverflow := runBoth(t, trOverflow)
		gotOverflow := filterItemsByRule(repOverflow, "iket-buffer-overflow")
		if len(gotOverflow) != 1 {
			t.Fatalf("iket-buffer-overflow findings = %d, want 1; got %+v", len(gotOverflow), gotOverflow)
		}
		for _, want := range []string{
			"persistent_megakernel",
			"dropped 64 event(s)",
			"MaxEventsPerWarp=256",
			"MaxEventsPerWarp>=320",
			"+64",
		} {
			if !strings.Contains(gotOverflow[0].Finding, want) {
				t.Errorf("iket-buffer-overflow finding %q missing %q", gotOverflow[0].Finding, want)
			}
		}
		if !strings.Contains(gotOverflow[0].ActionableRecommendation, "MaxEventsPerWarp") {
			t.Errorf("iket-buffer-overflow recommendation %q missing MaxEventsPerWarp", gotOverflow[0].ActionableRecommendation)
		}

		// 2. Raw binary IKET buffer in cap.Files with Segment.Overflow = 48 and MaxEventsPerWarp = 128.
		rawBuf, err := iket.NewBuffer(iket.Config{
			Grid:             [3]int{1, 1, 1},
			Block:            [3]int{32, 1, 1},
			MaxEventsPerWarp: 128,
		})
		if err != nil {
			t.Fatalf("NewBuffer: %v", err)
		}
		// Segment 0 starts at offset 64: used=176, overflow=48, sm_id=1.
		le := binary.LittleEndian
		le.PutUint32(rawBuf[64+0:], 176)
		le.PutUint32(rawBuf[64+4:], 48)
		le.PutUint32(rawBuf[64+8:], 1)

		capRaw := &obsprofcore.Capture{
			Files: map[string][]byte{
				"iket.bin": rawBuf,
			},
		}
		repRaw, err := Analyze(capRaw)
		if err != nil {
			t.Fatalf("Analyze(raw iket.bin): %v", err)
		}
		gotRaw := filterItemsByRule(repRaw, "iket-buffer-overflow")
		if len(gotRaw) != 1 {
			t.Fatalf("raw buffer iket-buffer-overflow findings = %d, want 1; got %+v", len(gotRaw), gotRaw)
		}
		for _, want := range []string{
			"dropped 48 event(s)",
			"MaxEventsPerWarp=128",
			"MaxEventsPerWarp>=176",
			"+48",
		} {
			if !strings.Contains(gotRaw[0].Finding, want) {
				t.Errorf("raw iket-buffer-overflow finding %q missing %q", gotRaw[0].Finding, want)
			}
		}
	})
}
