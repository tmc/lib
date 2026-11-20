package lower

import (
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// allocaReverse returns a kernel that stores the four elements of %x
// into memory that alloca makes, in reverse order, loads them back in
// order and stores them to %out.
func allocaReverse(elem tileir.Type) *tileir.Module {
	lanes := []int64{4}
	var b tilebuild.Builder
	tok := b.MakeToken()
	mem := b.Alloca(elem, 4, 8)
	idx := b.Iota(4)
	x, tok := b.LoadOf(elem, b.OffsetPtrOf(elem, "%x", idx, lanes), tok, lanes)
	rev := b.WrapI("subi", b.ConstI64("three", 3, lanes), idx, tileir.NewTile(lanes, tileir.Int64))
	tok = b.Store(b.OffsetPtrOf(elem, mem, rev, lanes), x, tok)
	y, tok := b.LoadOf(elem, b.OffsetPtrOf(elem, mem, idx, lanes), tok, lanes)
	b.Store(b.OffsetPtrOf(elem, "%out", idx, lanes), y, tok)
	b.Return()
	ptr := tileir.NewTile(nil, tileir.NewPointer(elem))
	return &tileir.Module{Name: "m", Functions: []*tileir.Function{{
		Name: "k", Entry: true,
		Params:     []*tileir.Param{tilebuild.Param("%x", ptr), tilebuild.Param("%out", ptr)},
		Operations: b.Ops(),
	}}}
}

// TestAlloca runs allocaReverse for an integer and a floating-point
// element type, on two blocks, each of which has memory of its own.
func TestAlloca(t *testing.T) {
	in, out := []int32{3, 1, 4, 5}, make([]int32, 4)
	if err := EvalBuffers(allocaReverse(tileir.Int32), [3]int{2, 1, 1}, map[string]any{"x": in, "out": out}); err != nil {
		t.Fatal(err)
	}
	if want := []int32{5, 4, 1, 3}; !slices.Equal(out, want) {
		t.Errorf("int32: out = %v, want %v", out, want)
	}
	fin, fout := []float64{0.5, -2, 7, 1e300}, make([]float64, 4)
	if err := EvalBuffers(allocaReverse(tileir.Float64), [3]int{1, 1, 1}, map[string]any{"x": fin, "out": fout}); err != nil {
		t.Fatal(err)
	}
	if want := []float64{1e300, 7, -2, 0.5}; !slices.Equal(fout, want) {
		t.Errorf("float64: out = %v, want %v", fout, want)
	}
	for _, elem := range []tileir.Type{tileir.Float8E4M3, tileir.Float8E5M2, tileir.Float8E8M0} {
		f8in, f8out := []uint8{0x38, 0xc0, 0x7e, 0x01}, make([]uint8, 4)
		if err := EvalBuffers(allocaReverse(elem), [3]int{1, 1, 1}, map[string]any{"x": f8in, "out": f8out}); err != nil {
			t.Fatalf("%s: %v", elem, err)
		}
		if want := []uint8{0x01, 0x7e, 0xc0, 0x38}; !slices.Equal(f8out, want) {
			t.Errorf("%s: out = %#x, want %#x", elem, f8out, want)
		}
	}
}

// TestAllocaBounds checks that a load past the end of the memory of an
// alloca is an error, as one past the end of a parameter's is.
func TestAllocaBounds(t *testing.T) {
	mod := allocaReverse(tileir.Int32)
	for _, op := range mod.Functions[0].Operations {
		if op.OpCode == "cuda_tile.alloca" {
			op.Attributes = "{num_elem = 3, alignment = 8}"
		}
	}
	err := EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{"x": make([]int32, 4), "out": make([]int32, 4)})
	if err == nil || !strings.Contains(err.Error(), "out of bounds [0,3)") {
		t.Errorf("EvalBuffers = %v, want an error out of bounds", err)
	}
}
