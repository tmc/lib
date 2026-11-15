package lower

import (
	"math"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// redView returns a kernel whose block i loads tile i of four elements
// of %x, of n elements, and reduces it by mode into tile i of %z.
func redView(elem tileir.Type, mode string, n int64) *tileir.Module {
	tv := &tileir.TensorViewType{Shape: []int64{n}, Strides: []int64{1}, ElementType: elem}
	pv := &tileir.PartitionViewType{TileShape: []int64{4}, View: tv, Padding: tileir.PadZero}
	var b tilebuild.Builder
	tok := b.MakeToken()
	bx, _, _ := b.BlockID()
	view := func(p string) string { return b.MakePartitionView(b.MakeTensorView(p, tv, nil), pv) }
	x, z := view("%x"), view("%z")
	val, tok := b.LoadView(x, pv, []string{bx}, tok)
	b.AtomicRedView("device", mode, z, val, []string{bx}, tok)
	b.Return()
	ptr := tileir.NewTile(nil, tileir.NewPointer(elem))
	return &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name: "k", Entry: true,
		Params:     []*tileir.Param{tilebuild.Param("%x", ptr), tilebuild.Param("%z", ptr)},
		Operations: b.Ops(),
	}}}
}

// TestEvalAtomicRedView checks each mode, and that an addf of f32
// flushes a subnormal in memory, in the value or in the sum to a zero of
// its sign, while one of f64 does not. Two blocks of four elements run.
func TestEvalAtomicRedView(t *testing.T) {
	const tiny32 = 0x1p-127 // subnormal in f32
	sub := math.SmallestNonzeroFloat64
	tests := []struct {
		mode string
		elem tileir.Type
		z, x any
		want any
	}{
		{"add", tileir.Int32, []int32{math.MaxInt32, 5, 7, 0, 1, 2, 3, 4}, []int32{1, 2, 3, 4, 5, 6, 7, 8}, []int32{math.MinInt32, 7, 10, 4, 6, 8, 10, 12}},
		{"and", tileir.Int64, []int64{0xff, 0x3c, 7, 0, 1, 1, 1, 1}, []int64{0x0f, 0x0f, 1, 9, 1, 0, 1, 0}, []int64{0x0f, 0x0c, 1, 0, 1, 0, 1, 0}},
		{"or", tileir.Int32, []int32{0xf0, 1, 0, 0, 0, 0, 0, 0}, []int32{0x0f, 2, 0, 1, 2, 3, 4, 5}, []int32{0xff, 3, 0, 1, 2, 3, 4, 5}},
		{"xor", tileir.Int32, []int32{0xff, 1, 7, 7, 0, 0, 0, 0}, []int32{0x0f, 3, 7, 0, 1, 1, 1, 1}, []int32{0xf0, 2, 0, 7, 1, 1, 1, 1}},
		{"min", tileir.Int32, []int32{5, 5, -1, 0, 0, 0, 0, 0}, []int32{math.MinInt32, 9, 2, 1, 0, 0, 0, 0}, []int32{math.MinInt32, 5, -1, 0, 0, 0, 0, 0}},
		{"max", tileir.Int64, []int64{5, 5, -1, 0, 0, 0, 0, 0}, []int64{math.MaxInt64, 2, 9, 1, 0, 0, 0, 0}, []int64{math.MaxInt64, 5, 9, 1, 0, 0, 0, 0}},
		// Read as unsigned, -1 is the largest value.
		{"umin", tileir.Int32, []uint32{5, 5, math.MaxUint32, 0, 0, 0, 0, 0}, []uint32{0, 9, 2, 1, 0, 0, 0, 0}, []uint32{0, 5, 2, 0, 0, 0, 0, 0}},
		{"umax", tileir.Int64, []uint64{5, 5, 1 << 63, 0, 0, 0, 0, 0}, []uint64{math.MaxUint64, 2, 9, 1, 0, 0, 0, 0}, []uint64{math.MaxUint64, 5, 1 << 63, 1, 0, 0, 0, 0}},
		// Element 0: a subnormal value, whose sum with the least normal
		// number would be normal; 1: a subnormal in memory, likewise;
		// 2: two normal numbers whose sum is subnormal, flushed to -0;
		// 3: the sum rounds to nearest even, 2^24 + 1 is 2^24.
		{"addf", tileir.Float32, []float32{0x1p-126, tiny32, 0x1p-125, 1 << 24, 0, 0, 0, 0}, []float32{tiny32, 0x1p-126, -0x1.4p-125, 1, 0, 0, 0, 0}, []float32{0x1p-126, 0x1p-126, float32(negZero), 1 << 24, 0, 0, 0, 0}},
		{"addf", tileir.Float64, []float64{0, sub, 1, 1 << 53, 0, 0, 0, 0}, []float64{sub, sub, sub, 1, 0, 0, 0, 0}, []float64{sub, 2 * sub, 1, 1 << 53, 0, 0, 0, 0}},
	}
	for _, tt := range tests {
		t.Run(tt.mode+"/"+tt.elem.String(), func(t *testing.T) {
			if err := EvalBuffers(redView(tt.elem, tt.mode, 8), [3]int{2, 1, 1}, map[string]any{"x": tt.x, "z": tt.z}); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(bitsOf(tt.z), bitsOf(tt.want)) {
				t.Errorf("z = %v, want %v", tt.z, tt.want)
			}
		})
	}
}

// bitsOf returns the elements of a []float32 or []float64 as their
// encodings, so that a comparison tells -0 from 0, and anything else as
// it is.
func bitsOf(s any) any {
	switch s := s.(type) {
	case []float32:
		var b []uint32
		for _, f := range s {
			b = append(b, math.Float32bits(f))
		}
		return b
	case []float64:
		var b []uint64
		for _, f := range s {
			b = append(b, math.Float64bits(f))
		}
		return b
	}
	return s
}

// TestEvalAtomicRedViewEdge checks that a tile reaching outside the
// tensor updates only the elements inside it: the zeros of the padding
// of x, the minimum of any element of z, reach none.
func TestEvalAtomicRedViewEdge(t *testing.T) {
	x, z := []int32{1, 2, 3, 4, 5, 6}, []int32{10, 10, 10, 10, 10, 10}
	if err := EvalBuffers(redView(tileir.Int32, "min", 6), [3]int{2, 1, 1}, map[string]any{"x": x, "z": z}); err != nil {
		t.Fatal(err)
	}
	if want := []int32{1, 2, 3, 4, 5, 6}; !reflect.DeepEqual(z, want) {
		t.Errorf("z = %v, want %v", z, want)
	}
}

// TestEvalAtomicRedViewRefused checks that a mode the operation does not
// have fails.
func TestEvalAtomicRedViewRefused(t *testing.T) {
	err := EvalBuffers(redView(tileir.Int32, "xchg", 8), [3]int{2, 1, 1}, map[string]any{"x": make([]int32, 8), "z": make([]int32, 8)})
	if err == nil || !strings.Contains(err.Error(), "xchg") {
		t.Errorf("EvalBuffers: %v", err)
	}
}
