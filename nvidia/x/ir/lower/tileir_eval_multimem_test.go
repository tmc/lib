package lower

import (
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// multimemKernel returns a kernel whose block i reaches tile i of four
// elements of the multicast memory %m, of n elements: op "load" stores
// the load-reduce of it by kind to tile i of %z, op "reduce" reduces
// tile i of %z into it by kind, and op "store" stores tile i of %z to
// it.
func multimemKernel(elem tileir.Type, op, kind string, n int64) *tileir.Module {
	mc := &tileir.TensorViewType{Shape: []int64{n}, Strides: []int64{1}, ElementType: elem, Attr: "multicast"}
	mpv := &tileir.PartitionViewType{TileShape: []int64{4}, View: mc}
	tv := &tileir.TensorViewType{Shape: []int64{n}, Strides: []int64{1}, ElementType: elem}
	pv := &tileir.PartitionViewType{TileShape: []int64{4}, View: tv, Padding: tileir.PadZero}
	var b tilebuild.Builder
	tok := b.MakeToken()
	bx, _, _ := b.BlockID()
	m := b.MakePartitionView(b.MakeTensorView("%m", mc, nil), mpv)
	z := b.MakePartitionView(b.MakeTensorView("%z", tv, nil), pv)
	switch op {
	case "load":
		val, tok := b.MultimemLoadReduce(tilebuild.Ordering{Semantics: "weak"}, kind, m, mpv, []string{bx}, tok)
		b.StoreView(z, val, []string{bx}, tok)
	case "reduce":
		val, tok := b.LoadView(z, pv, []string{bx}, tok)
		b.MultimemReduce(tilebuild.Ordering{Semantics: "relaxed", Scope: "sys"}, kind, m, val, []string{bx}, tok)
	case "store":
		val, tok := b.LoadView(z, pv, []string{bx}, tok)
		b.MultimemStore(tilebuild.Ordering{Semantics: "weak"}, m, val, []string{bx}, tok)
	}
	b.Return()
	return &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name: "k", Entry: true,
		Params: []*tileir.Param{
			tilebuild.Param("%m", tileir.NewTile(nil, &tileir.PointerType{Pointee: elem, Attr: "multicast"})),
			tilebuild.Param("%z", tileir.NewTile(nil, tileir.NewPointer(elem))),
		},
		Operations: b.Ops(),
	}}}
}

// TestEvalMultimem checks each multimem operation over one replica and
// over three that differ, so that an interpreter that reached only one
// of them would fail. Two blocks of four elements run.
func TestEvalMultimem(t *testing.T) {
	tests := []struct {
		name     string
		elem     tileir.Type
		op, kind string
		replicas Replicas
		z        any
		want     any // the replicas, for reduce and store; z, for load
	}{
		{"load add f32 one", tileir.Float32, "load", "add",
			Replicas{[]float32{1, 2, 3, 4, 5, 6, 7, 8}}, make([]float32, 8),
			[]float32{1, 2, 3, 4, 5, 6, 7, 8}},
		{"load add f32 three", tileir.Float32, "load", "add",
			Replicas{[]float32{1, 2, 3, 4, 5, 6, 7, 8}, []float32{10, 20, 30, 40, 50, 60, 70, 80}, []float32{100, 200, 300, 400, 500, 600, 700, 800}}, make([]float32, 8),
			[]float32{111, 222, 333, 444, 555, 666, 777, 888}},
		{"load add f32 rounds each sum", tileir.Float32, "load", "add",
			Replicas{[]float32{1 << 24, 0, 0, 0, 0, 0, 0, 0}, []float32{1, 0, 0, 0, 0, 0, 0, 0}, []float32{1, 0, 0, 0, 0, 0, 0, 0}}, make([]float32, 8),
			[]float32{1 << 24, 0, 0, 0, 0, 0, 0, 0}},
		{"load min i32", tileir.Int32, "load", "min",
			Replicas{[]int32{5, -1, 3, 0, 9, 9, 9, 9}, []int32{4, 2, 7, -8, 1, 9, 9, 9}}, make([]int32, 8),
			[]int32{4, -1, 3, -8, 1, 9, 9, 9}},
		{"load umax i32", tileir.Int32, "load", "umax",
			Replicas{[]int32{-1, 2, 0, 0, 0, 0, 0, 0}, []int32{3, -2, 0, 0, 0, 0, 0, 1}}, make([]int32, 8),
			[]int32{-1, -2, 0, 0, 0, 0, 0, 1}},
		{"load xor i64", tileir.Int64, "load", "xor",
			Replicas{[]int64{1, 3, 0, 0, 0, 0, 0, 0}, []int64{2, 1, 0, 0, 0, 0, 0, 0}, []int64{4, 1, 0, 0, 0, 0, 0, 0}}, make([]int64, 8),
			[]int64{7, 3, 0, 0, 0, 0, 0, 0}},
		{"reduce add i32 three", tileir.Int32, "reduce", "add",
			Replicas{[]int32{1, 1, 1, 1, 1, 1, 1, 1}, []int32{2, 2, 2, 2, 2, 2, 2, 2}, []int32{3, 3, 3, 3, 3, 3, 3, 3}}, []int32{10, 20, 30, 40, 50, 60, 70, 80},
			Replicas{[]int32{11, 21, 31, 41, 51, 61, 71, 81}, []int32{12, 22, 32, 42, 52, 62, 72, 82}, []int32{13, 23, 33, 43, 53, 63, 73, 83}}},
		{"reduce max i64 one", tileir.Int64, "reduce", "max",
			Replicas{[]int64{5, 5, 5, 5, -5, -5, -5, -5}}, []int64{1, 9, 1, 9, 1, 9, 1, 9},
			Replicas{[]int64{5, 9, 5, 9, 1, 9, 1, 9}}},
		{"store f32 two", tileir.Float32, "store", "",
			Replicas{[]float32{1, 1, 1, 1, 1, 1, 1, 1}, []float32{2, 2, 2, 2, 2, 2, 2, 2}}, []float32{1, 2, 3, 4, 5, 6, 7, 8},
			Replicas{[]float32{1, 2, 3, 4, 5, 6, 7, 8}, []float32{1, 2, 3, 4, 5, 6, 7, 8}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mod := multimemKernel(tt.elem, tt.op, tt.kind, 8)
			if err := EvalBuffers(mod, [3]int{2, 1, 1}, map[string]any{"m": tt.replicas, "z": tt.z}); err != nil {
				t.Fatal(err)
			}
			got := any(tt.replicas)
			if tt.op == "load" {
				got = tt.z
			}
			if !reflect.DeepEqual(got, tt.want) {
				t.Errorf("got %v, want %v", got, tt.want)
			}
		})
	}
}

// TestEvalMultimemRefused checks that a multicast parameter takes
// replicas of one length and nothing else.
func TestEvalMultimemRefused(t *testing.T) {
	mod := multimemKernel(tileir.Float32, "load", "add", 8)
	for _, tt := range []struct {
		name string
		m    any
		want string
	}{
		{"a slice", make([]float32, 8), "a multicast pointer needs a Replicas"},
		{"no replicas", Replicas{}, "a multicast pointer needs a Replicas"},
		{"lengths differ", Replicas{make([]float32, 8), make([]float32, 4)}, "replica 1 has 4 elements, replica 0 8"},
		{"wrong type", Replicas{make([]float32, 8), make([]int32, 8)}, "replica 1"},
	} {
		err := EvalBuffers(mod, [3]int{2, 1, 1}, map[string]any{"m": tt.m, "z": make([]float32, 8)})
		if err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: %v, want an error with %q", tt.name, err, tt.want)
		}
	}
}
