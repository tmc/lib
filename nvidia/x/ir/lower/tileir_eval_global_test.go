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
