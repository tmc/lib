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

func TestDecoderPlanRejectsUnsupportedExplicitVisitSlots(t *testing.T) {
	m := testFacts(256, 512, 2, 4, 2, 64)
	m.Visits = []graph.Visit{{Ordinal: 0, Layer: 1, KVSlot: 3}}
	if err := m.Validate(); err != nil {
		t.Fatal(err)
	}
	if _, err := DecoderPlanFromFacts(m, nil); err == nil || !strings.Contains(err.Error(), "explicit model visits and KV slots are not lowered") {
		t.Fatalf("explicit slots not refused: %v", err)
	}
}
