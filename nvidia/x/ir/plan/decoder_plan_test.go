package plan

import (
	"encoding/json"
	"fmt"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/graph"
)

func TestDecoderPlanVisits(t *testing.T) {
	m := testFacts(256, 512, 2, 4, 2, 64)
	m.KVCache = "e4m3"
	m.Layers[1].MLP.Intermediate = 768
	m.Layers[1].Attention.OutputGate = true
	visits := []int{0, 1, 0, 1, 0}
	p, err := DecoderPlanFromFacts(m, visits)
	if err != nil {
		t.Fatal(err)
	}
	want := []DecoderVisit{{0, 0, 0, 0}, {1, 1, 0, 1}, {2, 0, 1, 2}, {3, 1, 1, 3}, {4, 0, 2, 4}}
	if !reflect.DeepEqual(p.Visits, want) {
		t.Fatalf("visits %v, want %v", p.Visits, want)
	}
	visits[0] = 1
	if p.Visits[0].Layer != 0 {
		t.Fatal("plan retained mutable visit input")
	}
	for i, layer := range p.Layers {
		if layer.Config == nil || layer.Unsupported != "" ||
			layer.Config.IntermediateSize != 512+i*256 || layer.Config.AttentionGate != (i == 1) {
			t.Fatalf("layer %d lost its own architecture: %+v", i, layer)
		}
	}
	if _, err := ArchConfigFromFacts(m); err == nil {
		t.Fatal("homogeneous compiler accepted a heterogeneous model")
	}
	data, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	var decoded DecoderPlan
	if err := json.Unmarshal(data, &decoded); err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(decoded.Visits, want) {
		t.Fatalf("round trip lost visits: %+v", decoded.Visits)
	}
	for i, layer := range decoded.Layers {
		if layer.ABI.Weights != "bf16" || layer.ABI.KVCache != "e4m3" ||
			!reflect.DeepEqual(layer.ABI.RoPE, m.Layers[i].RoPE) {
			t.Fatalf("round trip lost layer %d ABI: %+v", i, layer.ABI)
		}
	}
	if err := CheckDecoderPlan(&decoded); err == nil ||
		!strings.Contains(err.Error(), "RoPE lowering unavailable") {
		t.Fatalf("wanted RoPE refusal, got %v", err)
	}
	decoded.Visits[2].StateSlot = 0
	if err := CheckDecoderPlan(&decoded); err == nil ||
		!strings.Contains(err.Error(), "invalid visit") {
		t.Fatalf("wanted cache slot reuse refusal, got %v", err)
	}
}

func TestDecoderPlanUnsupportedVisit(t *testing.T) {
	m := testFacts(256, 512, 2, 4, 2, 64)
	// Use a valid fact that cannot be compiled by the existing fixed-64
	// attention path. The planner must preserve the blocked visit.
	m.Layers[1].HeadDim = 128
	p, err := DecoderPlanFromFacts(m, nil)
	if err != nil {
		t.Fatal(err)
	}
	if p.Layers[0].Config == nil || p.Layers[1].Config != nil ||
		!strings.Contains(p.Layers[1].Unsupported, "head_dim") {
		t.Fatalf("unexpected layer support: %+v", p.Layers)
	}
	if err := CheckDecoderPlan(p); err == nil ||
		!strings.Contains(err.Error(), "visit 1 layer 1 unsupported") {
		t.Fatalf("blocked compilation: %v", err)
	}
	for _, bad := range [][]int{{}, {-1}, {2}} {
		if _, err := DecoderPlanFromFacts(m, bad); err == nil {
			t.Errorf("accepted invalid visit schedule %v", bad)
		}
	}
}

func ExampleDecoderPlanFromFacts() {
	m := testFacts(256, 512, 2, 4, 2, 64)
	p, err := DecoderPlanFromFacts(m, []int{0, 1, 0})
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, visit := range p.Visits {
		fmt.Printf("visit %d: layer %d occurrence %d\n", visit.Index, visit.Layer, visit.Occurrence)
	}
	// Output:
	// visit 0: layer 0 occurrence 0
	// visit 1: layer 1 occurrence 0
	// visit 2: layer 0 occurrence 1
}

func ExampleCheckDecoderPlan() {
	p, err := DecoderPlanFromFacts(testFacts(256, 512, 1, 4, 2, 64), []int{0, 0})
	if err != nil {
		fmt.Println(err)
		return
	}
	err = CheckDecoderPlan(p)
	fmt.Println(err)
	// Output: check decoder plan: visit 0 layer 0: cache format "bf16" unsupported; attention requires e4m3
}

// TestPL20VisitPlanning exercises the handoff schedule and KV geometry
// with synthetic names and permuted slot IDs. It does not bind weights.
func TestPL20VisitPlanning(t *testing.T) {
	m := testFacts(960, 3840, 20, 16, 2, 128)
	for i := range m.Layers {
		l := &m.Layers[i]
		if i == 7 || i == 15 || i == 19 {
			l.RoPE = nil
			l.Attention.ScaleExpr = &graph.QScaleExpr{Kind: graph.QScaleLog1pPos, DType: "f32", ScaleParam: "fixture_ml4"}
		} else {
			l.RoPE = &graph.RoPE{Theta: 10000, RotaryDim: 128}
			l.Attention.SlidingWindow = 512
		}
	}
	for _, r := range [][2]int{{0, 5}, {5, 15}, {5, 15}, {5, 15}, {15, 20}} {
		for i := r[0]; i < r[1]; i++ {
			n := len(m.Visits)
			m.Visits = append(m.Visits, graph.Visit{Ordinal: n, Layer: i, KVSlot: (7*n + 3) % 40})
		}
	}
	p, err := DecoderPlanFromFacts(m, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(p.Layers) != 20 || len(p.Visits) != 40 {
		t.Fatalf("got %d physical layers and %d visits", len(p.Layers), len(p.Visits))
	}
	var full []int
	for i, v := range p.Visits {
		fact := m.Visits[i]
		if v.Index != fact.Ordinal || v.Layer != fact.Layer || v.StateSlot != fact.KVSlot {
			t.Fatalf("visit %d = %+v, want exact binding %+v", i, v, fact)
		}
		if p.Layers[v.Layer].ABI.RoPE == nil {
			full = append(full, v.Index)
		}
	}
	if !reflect.DeepEqual(full, []int{7, 17, 27, 35, 39}) ||
		p.Visits[7].Occurrence != 0 || p.Visits[17].Occurrence != 1 || p.Visits[27].Occurrence != 2 {
		t.Fatalf("unexpected full attention visits %v, repeated visits %+v %+v %+v", full, p.Visits[7], p.Visits[17], p.Visits[27])
	}
	if err := CheckDecoderPlan(p); err == nil || !strings.Contains(err.Error(), "unsupported") {
		t.Fatalf("unlowered PL20 operations not refused: %v", err)
	}
	if _, err := DecoderPlanFromFacts(m, []int{0, 1}); err == nil || !strings.Contains(err.Error(), "conflicts") {
		t.Fatalf("conflicting schedule not refused: %v", err)
	}

	const capTokens, bytesPerKV = 3, 3 * 2 * 128 * 2 // BF16 K or V.
	s, err := AllocateDecoderState(m, p, 1, capTokens, 40*2*bytesPerKV)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range p.Visits {
		state := &s.Visits[v.StateSlot]
		if state.Visit != v || len(state.K.Data) != bytesPerKV || len(state.V.Data) != bytesPerKV {
			t.Fatalf("visit %d state slot %d has wrong identity or geometry", i, v.StateSlot)
		}
		state.K.Data[0] = byte(i + 1)
	}
	for i, v := range p.Visits {
		state := &s.Visits[v.StateSlot]
		if state.K.Data[0] != byte(i+1) || state.V.Data[0] != 0 {
			t.Fatalf("visit %d aliases another state buffer", i)
		}
	}
	p.Visits[7].StateSlot, p.Visits[17].StateSlot = p.Visits[17].StateSlot, p.Visits[7].StateSlot
	if _, err := AllocateDecoderState(m, p, 1, capTokens, 40*2*bytesPerKV); err == nil || !strings.Contains(err.Error(), "differs from model facts") {
		t.Fatalf("changed slot binding not refused: %v", err)
	}
	p.Visits[17].StateSlot = p.Visits[7].StateSlot
	if err := CheckDecoderPlan(p); err == nil || !strings.Contains(err.Error(), "invalid visit") {
		t.Fatalf("duplicate slot not refused: %v", err)
	}
}

func TestDecoderPlanPreservesSparseSlots(t *testing.T) {
	m := testFacts(256, 512, 2, 4, 2, 64)
	m.Visits = []graph.Visit{{Ordinal: 0, Layer: 1, KVSlot: 3000}}
	p, err := DecoderPlanFromFacts(m, nil)
	if err != nil {
		t.Fatal(err)
	}
	if got := p.Visits[0].StateSlot; got != 3000 {
		t.Fatalf("sparse slot was renumbered to %d", got)
	}
	if _, err := AllocateDecoderState(m, p, 1, 1, 1024); err == nil || !strings.Contains(err.Error(), "sparse state slot") {
		t.Fatalf("sparse slot allocation not refused: %v", err)
	}
}
