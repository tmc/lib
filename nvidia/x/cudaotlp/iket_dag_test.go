package cudaotlp_test

import (
	"fmt"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
)

const (
	dagTraceID  = "0102030405060708090a0b0c0d0e0f10"
	dagKernelID = "1000000000000001"
)

// dagTrace has two warps in CTA 0 and one warp in CTA 1. Warp 1's load
// starts first, so block-scope pairing differs from warp-scope pairing.
func dagTrace() *cudaotlp.IKETTrace {
	r := func(loc, region int, start, end uint64) cudaotlp.IKETRange {
		return cudaotlp.IKETRange{LocationID: loc, RegionID: region, StartTs: start, EndTs: end}
	}
	return &cudaotlp.IKETTrace{
		RegionTable: map[int]string{1: "load", 2: "reduce", 3: "store"},
		LocationTable: map[int]cudaotlp.IKETLocation{
			0: {Block: 0, Warp: 0},
			1: {Block: 0, Warp: 1},
			2: {Block: 1, Warp: 0},
		},
		TimerResolutionNs: 1,
		Launches: map[string]cudaotlp.IKETLaunch{
			"0": {KernelName: "k", Ranges: []cudaotlp.IKETRange{
				r(0, 1, 100, 200),
				r(1, 1, 90, 260),
				r(2, 1, 100, 160),
				r(0, 2, 210, 300),
				r(1, 2, 250, 320),
				r(2, 2, 160, 200),
				r(0, 3, 310, 330),
			}},
		},
	}
}

func dagSpans(t *testing.T, edges ...cudaotlp.IKETEdge) (kernel cudaotlp.Span, stages []cudaotlp.Span) {
	t.Helper()
	in := []cudaotlp.Span{{
		TraceID: dagTraceID,
		SpanID:  dagKernelID,
		Name:    "k",
		Start:   50,
		End:     500,
		Attrs:   map[string]any{"span_kind": cudaotlp.SpanKindKernel},
	}}
	out, _, err := cudaotlp.AppendIKETChildSpans(in, dagKernelID, dagTrace(), nil, &cudaotlp.IKETOptions{Edges: edges})
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := in[0].Attrs["dag.violations"]; ok {
		t.Fatal("AppendIKETChildSpans mutated the caller's kernel attributes")
	}
	if _, err := cudaotlp.InspectExport(out); err != nil {
		t.Fatalf("InspectExport: %v", err)
	}
	return out[0], out[1:]
}

// where names a stage span by its stage, CTA and warp.
func where(s cudaotlp.Span) string {
	return fmt.Sprintf("%s/%d/%d", s.Name, s.Attrs["block_id"], s.Attrs["warp_id"])
}

func TestIKETEdgeLinks(t *testing.T) {
	type handoff struct {
		producer string
		latency  int64
		starved  bool
	}
	tests := []struct {
		scope string
		want  map[string]handoff // consumer -> producer
	}{
		{"warp", map[string]handoff{
			"reduce/0/0": {"load/0/0", 10, false},
			"reduce/0/1": {"load/0/1", -10, true},
			"reduce/1/0": {"load/1/0", 0, false}, // zero latency is not starved
		}},
		{"block", map[string]handoff{
			"reduce/0/0": {"load/0/1", -50, true},
			"reduce/0/1": {"load/0/0", 50, false},
			"reduce/1/0": {"load/1/0", 0, false}, // zero latency is not starved
		}},
		{"grid", map[string]handoff{
			"reduce/1/0": {"load/0/1", -100, true},
			"reduce/0/0": {"load/1/0", 50, false},
			"reduce/0/1": {"load/0/0", 50, false},
		}},
	}
	for _, tt := range tests {
		t.Run(tt.scope, func(t *testing.T) {
			_, stages := dagSpans(t, cudaotlp.IKETEdge{FromStage: "load", ToStage: "reduce", Scope: tt.scope})
			byID := make(map[string]cudaotlp.Span)
			for _, s := range stages {
				byID[s.SpanID] = s
			}
			got := make(map[string]handoff)
			for _, s := range stages {
				if len(s.Links) == 0 {
					if _, ok := s.Attrs["dag.producer_span_id"]; ok {
						t.Errorf("%s: dag attributes without a link", where(s))
					}
					continue
				}
				if len(s.Links) != 1 {
					t.Fatalf("%s: %d links, want 1", where(s), len(s.Links))
				}
				l := s.Links[0]
				p, ok := byID[l.SpanID]
				if !ok || l.TraceID != dagTraceID {
					t.Fatalf("%s: link %+v does not name a stage span", where(s), l)
				}
				if s.Attrs["dag.producer_span_id"] != p.SpanID || s.Attrs["dag.producer_stage"] != "load" ||
					s.Attrs["dag.producer_warp_id"] != p.Attrs["warp_id"] || s.Attrs["dag.ordering_valid"] != true {
					t.Errorf("%s: attrs %v disagree with producer %s", where(s), s.Attrs, where(p))
				}
				starved, _ := s.Attrs["dag.consumer_starved"].(bool)
				latency, _ := s.Attrs["dag.handoff_latency_ns"].(int64)
				got[where(s)] = handoff{where(p), latency, starved}
			}
			if fmt.Sprint(got) != fmt.Sprint(tt.want) {
				t.Errorf("handoffs:\n got %v\nwant %v", got, tt.want)
			}
		})
	}
}

func TestIKETDAGKernelAttrs(t *testing.T) {
	tests := []struct {
		name  string
		edges []cudaotlp.IKETEdge
		want  map[string]any
	}{
		{"none", nil, map[string]any{}},
		{
			// store/0/0 follows reduce/0/0, which follows load/0/1 at 90.
			"chain",
			[]cudaotlp.IKETEdge{
				{FromStage: "load", ToStage: "reduce", Scope: "block"},
				{FromStage: "reduce", ToStage: "store", Scope: "block"},
			},
			map[string]any{"dag.critical_path_ns": int64(330 - 90), "dag.starved_handoffs": 1, "dag.violations": 0},
		},
		{
			// store/0/0 [310,330] cannot produce load/0/0 [100,200].
			"violation",
			[]cudaotlp.IKETEdge{{FromStage: "store", ToStage: "load"}},
			map[string]any{"dag.critical_path_ns": int64(200 - 100), "dag.starved_handoffs": 0, "dag.violations": 1},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			kernel, _ := dagSpans(t, tt.edges...)
			got := make(map[string]any)
			for k, v := range kernel.Attrs {
				if len(k) > 4 && k[:4] == "dag." {
					got[k] = v
				}
			}
			if fmt.Sprint(got) != fmt.Sprint(tt.want) {
				t.Errorf("kernel dag attrs = %v, want %v", got, tt.want)
			}
		})
	}
}

func TestIKETEdgeInvalid(t *testing.T) {
	for _, e := range []cudaotlp.IKETEdge{
		{FromStage: "load", ToStage: "reduce", Scope: "cluster"},
		{FromStage: "", ToStage: "reduce"},
	} {
		opts := &cudaotlp.IKETOptions{Edges: []cudaotlp.IKETEdge{e}}
		if _, _, err := cudaotlp.IKETChildSpans(dagTraceID, dagKernelID, dagTrace(), nil, opts); err == nil {
			t.Errorf("IKETChildSpans(%+v): no error", e)
		}
	}
}

func ExampleIKETEdge() {
	trace := &cudaotlp.IKETTrace{
		RegionTable:   map[int]string{1: "tma_load", 2: "mma"},
		LocationTable: map[int]cudaotlp.IKETLocation{0: {Warp: 0}, 1: {Warp: 1}},
		Launches: map[string]cudaotlp.IKETLaunch{"0": {Ranges: []cudaotlp.IKETRange{
			{LocationID: 0, RegionID: 1, StartTs: 1000, EndTs: 1400},
			{LocationID: 1, RegionID: 2, StartTs: 1450, EndTs: 2000},
		}}},
	}
	opts := &cudaotlp.IKETOptions{Edges: []cudaotlp.IKETEdge{
		{FromStage: "tma_load", ToStage: "mma", Scope: "block"},
	}}
	spans, _, err := cudaotlp.IKETChildSpans(dagTraceID, dagKernelID, trace, nil, opts)
	if err != nil {
		fmt.Println(err)
		return
	}
	mma := spans[1]
	fmt.Println(mma.Links[0].SpanID == spans[0].SpanID)
	fmt.Println(mma.Attrs["dag.producer_warp_id"], mma.Attrs["dag.handoff_latency_ns"])
	fmt.Println(cudaotlp.IKETDAGAttrs(spans))
	// Output:
	// true
	// 0 50
	// map[dag.critical_path_ns:1000 dag.starved_handoffs:0 dag.violations:0]
}

func TestIKETDAGKernelAttrsMultiLaunch(t *testing.T) {
	tr := dagTrace()
	l := tr.Launches["0"]
	l.GridID = 1
	tr.Launches["0"] = l
	l.GridID = 2
	tr.Launches["1"] = l
	var in []cudaotlp.Span
	for i, id := range []string{"1000000000000001", "1000000000000002"} {
		in = append(in, cudaotlp.Span{
			TraceID: dagTraceID,
			SpanID:  id,
			Name:    "k",
			Attrs:   map[string]any{"span_kind": cudaotlp.SpanKindKernel, "grid_id": i + 1},
		})
	}
	opts := &cudaotlp.IKETOptions{Edges: []cudaotlp.IKETEdge{
		{FromStage: "load", ToStage: "reduce", Scope: "block"},
		{FromStage: "reduce", ToStage: "store", Scope: "block"},
	}}
	out, _, err := cudaotlp.AppendIKETChildSpans(in, "", tr, nil, opts)
	if err != nil {
		t.Fatal(err)
	}
	for _, k := range out[:2] {
		if got := k.Attrs["dag.critical_path_ns"]; got != int64(240) {
			t.Errorf("kernel %s: dag.critical_path_ns = %v, want 240", k.SpanID, got)
		}
	}
	for _, s := range out[2:] {
		for _, l := range s.Links {
			p := out[slices.IndexFunc(out, func(p cudaotlp.Span) bool { return p.SpanID == l.SpanID })]
			if p.ParentID != s.ParentID {
				t.Errorf("%s links across launches to %s", where(s), where(p))
			}
		}
	}
}
