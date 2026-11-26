package plan

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/graph"
)

func TestAllocateDecoderState(t *testing.T) {
	m := testFacts(256, 512, 2, 4, 2, 64)
	l := &m.Layers[1]
	l.Kind = graph.LayerGatedDeltaNet
	l.Heads, l.KVHeads, l.HeadDim = 0, 0, 0
	l.Q, l.K, l.V, l.O = graph.Projection{}, graph.Projection{}, graph.Projection{}, graph.Projection{}
	l.RoPE, l.Attention = graph.RoPE{}, graph.Attention{}
	w := graph.Projection{Weight: "weight"}
	l.GatedDeltaNet = &graph.GatedDeltaNet{
		KeyHeads: 1, ValueHeads: 2, KeyHeadDim: 2, ValueHeadDim: 3, ConvKernel: 2,
		QKV: w, Z: w, A: w, B: w, Output: w, ConvWeight: "conv", ALog: "a", DTBias: "dt",
		OutputNorm: graph.Norm{Weight: "norm", Eps: 1e-6}, ConvHistoryDType: "f32", StateDType: "f32",
	}
	p, err := DecoderPlanFromFacts(m, []int{0, 1, 0, 1})
	if err != nil {
		t.Fatal(err)
	}
	encoded, err := json.Marshal(p)
	if err != nil {
		t.Fatal(err)
	}
	var decoded DecoderPlan
	if err := json.Unmarshal(encoded, &decoded); err != nil {
		t.Fatal(err)
	}
	p = &decoded
	const kv, history, recurrent = 1536, 80, 96
	const total = 4*kv + 2*(history+recurrent)
	s, err := AllocateDecoderState(m, p, 2, 3, total)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range s.Visits {
		if v.Visit != p.Visits[i] {
			t.Fatalf("slot %d has visit %+v", i, v.Visit)
		}
		type expectation struct {
			dtype string
			shape []int
			bytes int
		}
		want := [2]expectation{{"bf16", []int{2, 3, 2, 64}, kv}, {"bf16", []int{2, 3, 2, 64}, kv}}
		if v.Visit.Layer == 1 {
			want = [2]expectation{{"f32", []int{2, 10, 1}, history}, {"f32", []int{2, 2, 2, 3}, recurrent}}
		}
		for j, buf := range v.buffers() {
			w := want[j]
			if buf.DType != w.dtype || !slices.Equal(buf.Shape, w.shape) || len(buf.Data) != w.bytes || cap(buf.Data) != w.bytes {
				t.Fatalf("visit %d buffer %d: dtype=%s shape=%v len=%d cap=%d", i, j, buf.DType, buf.Shape, len(buf.Data), cap(buf.Data))
			}
			// Write each buffer before checking the next. In particular the
			// second visit to the same layer must still have zero state.
			for k, b := range buf.Data {
				if b != 0 {
					t.Fatalf("visit %d buffer %d byte %d is not zero", i, j, k)
				}
				buf.Data[k] = 1
			}
		}
	}
	for _, tc := range []struct {
		name               string
		batch, tokens, max int
		err                string
	}{
		{"one-byte-short", 2, 3, total - 1, "byte limit"},
		{"extent-overflow", math.MaxInt, 2, math.MaxInt, "overflows int"},
		{"zero-tokens", 2, 0, total, "must be positive"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if s, err := AllocateDecoderState(m, p, tc.batch, tc.tokens, tc.max); s != nil || err == nil || !strings.Contains(err.Error(), tc.err) {
				t.Fatalf("state present=%t error=%v, want %s", s != nil, err, tc.err)
			}
		})
	}
	for _, tc := range []struct {
		name   string
		change func(*graph.Model)
	}{
		{"kv-format", func(m *graph.Model) { m.KVCache = "e4m3" }},
		{"kv-heads", func(m *graph.Model) { m.Layers[0].KVHeads = 1 }},
		{"gdn-history", func(m *graph.Model) { m.Layers[1].GatedDeltaNet.ConvKernel++ }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			changed := *m
			changed.Layers = slices.Clone(m.Layers)
			g := *m.Layers[1].GatedDeltaNet
			changed.Layers[1].GatedDeltaNet = &g
			tc.change(&changed)
			if s, err := AllocateDecoderState(&changed, p, 2, 3, total); s != nil || err == nil || !strings.Contains(err.Error(), "state ABI differs") {
				t.Fatalf("state present=%t error=%v, want state ABI refusal", s != nil, err)
			}
		})
	}
	p.Visits[2].StateSlot = 0
	if s, err := AllocateDecoderState(m, p, 2, 3, total); s != nil || err == nil || !strings.Contains(err.Error(), "invalid visit") {
		t.Fatalf("duplicate slot: state present=%t error=%v", s != nil, err)
	}
}

func TestDecoderStateArenaTooLarge(t *testing.T) {
	if math.MaxInt <= 1<<32-1 {
		t.Skip("runtime arena limit is address-space dependent")
	}
	if data, err := makeStateArena(math.MaxInt); data != nil || err == nil {
		t.Fatal("accepted unrepresentable arena size")
	}
}

func ExampleAllocateDecoderState() {
	m := testFacts(256, 512, 1, 4, 2, 64)
	p, err := DecoderPlanFromFacts(m, []int{0, 0})
	if err != nil {
		fmt.Println(err)
		return
	}
	state, err := AllocateDecoderState(m, p, 1, 4, 4096)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(len(state.Visits), len(state.Visits[0].K.Data))
	// Output: 2 1024
}
