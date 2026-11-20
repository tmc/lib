package lower

import (
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// globalGather returns a kernel that loads the element of the global @g,
// i32 [7, -1, 40, 3], at the index each block loads from %x, adds the
// element of %x and stores the sum to %out, and also to the global if
// store is set.
func globalGather(store bool) *tileir.Module {
	var b tilebuild.Builder
	tok := b.MakeToken()
	bx, _, _ := b.BlockID()
	i := b.ExtI(bx, true, tileir.NewTile(nil, tileir.Int64))
	at := func(base string) string { return b.OffsetPtrOf(tileir.Int32, base, i, nil) }
	x, tok := b.LoadOf(tileir.Int32, at("%x"), tok, nil)
	j := b.ExtI(x, true, tileir.NewTile(nil, tileir.Int64))
	g := b.GetGlobal(tileir.Int32, "g")
	y, tok := b.LoadOf(tileir.Int32, b.OffsetPtrOf(tileir.Int32, g, j, nil), tok, nil)
	sum := b.WrapI("addi", x, y, tileir.NewTile(nil, tileir.Int32))
	if store {
		tok = b.Store(b.OffsetPtrOf(tileir.Int32, g, j, nil), sum, tok)
	}
	b.Store(at("%out"), sum, tok)
	b.Return()
	ptr := tileir.NewTile(nil, tileir.NewPointer(tileir.Int32))
	return &tileir.Module{
		Name:    "m",
		Globals: []*tileir.Global{tilebuild.Global("g", tileir.Int32, []uint64{7, 1<<32 - 1, 40, 3})},
		Functions: []*tileir.Function{{
			Name: "k", Entry: true,
			Params:     []*tileir.Param{tilebuild.Param("%x", ptr), tilebuild.Param("%out", ptr)},
			Operations: b.Ops(),
		}},
	}
}

// TestGlobal checks that a global holds its value when the launch
// starts, in every block.
func TestGlobal(t *testing.T) {
	x, out := []int32{2, 1, 2, 0}, make([]int32, 4)
	if err := EvalBuffers(globalGather(false), [3]int{4, 1, 1}, map[string]any{"x": x, "out": out}); err != nil {
		t.Fatal(err)
	}
	if want := []int32{42, 0, 42, 7}; !slices.Equal(out, want) {
		t.Errorf("out = %v, want %v", out, want)
	}
}

// TestGlobalConstant checks that a store to a global, which is
// constant, fails.
func TestGlobalConstant(t *testing.T) {
	x, out := []int32{0}, make([]int32, 1)
	err := EvalBuffers(globalGather(true), [3]int{1, 1, 1}, map[string]any{"x": x, "out": out})
	if err == nil || !strings.Contains(err.Error(), "store to a constant global") {
		t.Errorf("EvalBuffers: %v", err)
	}
}

// TestGlobalFloat8 checks that 8-bit floating-point globals round-trip
// through bytecode and evaluate in get_global + load_ptr_tko.
func TestGlobalFloat8(t *testing.T) {
	for _, tc := range []struct {
		elem tileir.Type
		vals []uint64
		want []uint8
	}{
		{tileir.Float8E4M3, []uint64{0x38, 0xbc, 0x42, 0x7e}, []uint8{0x42, 0xbc, 0x7e, 0x38}},
		{tileir.Float8E5M2, []uint64{0x34, 0xc0, 0x46, 0x7b}, []uint8{0x46, 0xc0, 0x7b, 0x34}},
		{tileir.Float8E8M0, []uint64{126, 127, 128, 130}, []uint8{128, 127, 130, 126}},
	} {
		var b tilebuild.Builder
		tok := b.MakeToken()
		bx, _, _ := b.BlockID()
		i := b.ExtI(bx, true, tileir.NewTile(nil, tileir.Int64))
		x, tok := b.LoadOf(tileir.Int32, b.OffsetPtrOf(tileir.Int32, "%x", i, nil), tok, nil)
		j := b.ExtI(x, true, tileir.NewTile(nil, tileir.Int64))
		g := b.GetGlobal(tc.elem, "g")
		y, tok := b.LoadOf(tc.elem, b.OffsetPtrOf(tc.elem, g, j, nil), tok, nil)
		b.Store(b.OffsetPtrOf(tc.elem, "%out", i, nil), y, tok)
		b.Return()
		mod := &tileir.Module{
			Name:    "m",
			Globals: []*tileir.Global{tilebuild.Global("g", tc.elem, tc.vals)},
			Functions: []*tileir.Function{{
				Name: "k", Entry: true,
				Params: []*tileir.Param{
					tilebuild.Param("%x", tileir.NewTile(nil, tileir.NewPointer(tileir.Int32))),
					tilebuild.Param("%out", tileir.NewTile(nil, tileir.NewPointer(tc.elem))),
				},
				Operations: b.Ops(),
			}},
		}
		code, err := mod.EncodeBytecode()
		if err != nil {
			t.Fatalf("%s: EncodeBytecode: %v", tc.elem, err)
		}
		bm, err := tileir.DecodeBytecodeBytes(code)
		if err != nil {
			t.Fatalf("%s: DecodeBytecodeBytes: %v", tc.elem, err)
		}
		out := make([]uint8, 4)
		if err := EvalBuffers(bm.ToModule(), [3]int{4, 1, 1}, map[string]any{"arg0": []int32{2, 1, 3, 0}, "arg1": out}); err != nil {
			t.Fatalf("%s: EvalBuffers: %v", tc.elem, err)
		}
		if !slices.Equal(out, tc.want) {
			t.Errorf("%s: out = %#x, want %#x", tc.elem, out, tc.want)
		}
	}
}
