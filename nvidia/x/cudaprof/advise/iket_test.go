package advise

import (
	"bytes"
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudacapture"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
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
		if item.rule == rule {
			out = append(out, item)
		}
		for _, p := range item.Patterns {
			if p.rule == rule {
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
		cap := &cudacapture.Capture{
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
		cap := &cudacapture.Capture{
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
		cap := &cudacapture.Capture{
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
		cap := &cudacapture.Capture{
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

		cap := &cudacapture.Capture{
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
		cap := &cudacapture.Capture{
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
