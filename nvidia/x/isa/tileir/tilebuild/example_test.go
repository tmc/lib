package tilebuild_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/ir/lower"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// Example builds a kernel in which tile block i stores x+y into elements
// 4i through 4i+3 of z.
func Example() {
	ptr := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
	one, lanes := []int64{1}, []int64{4}
	i64 := tileir.NewTile(lanes, tileir.Int64)
	f32 := tileir.NewTile(lanes, tileir.Float32)

	var b tilebuild.Builder
	tok := b.MakeToken()
	bx, _, _ := b.BlockID()
	block := b.ExtendU64(b.Reshape(bx, tileir.NewTile(one, tileir.Int32)), one)
	start := b.BinaryI("muli", block, b.ConstI64("n", 4, one), tileir.NewTile(one, tileir.Int64))
	elems := b.BinaryI("addi", b.Iota(4), b.Broadcast(start, i64), i64)
	x, tok := b.Load(b.OffsetPtr("%x", elems, lanes), tok, lanes)
	y, tok := b.Load(b.OffsetPtr("%y", elems, lanes), tok, lanes)
	b.Store(b.OffsetPtr("%z", elems, lanes), b.BinaryF("addf", x, y, f32), tok)
	b.Return()

	mod := &tileir.Module{
		Name: "add_module",
		Functions: []*tileir.Function{{
			Name:       "add",
			Entry:      true,
			Params:     []*tileir.Param{tilebuild.Param("%z", ptr), tilebuild.Param("%x", ptr), tilebuild.Param("%y", ptr)},
			Operations: b.Ops(),
		}},
	}
	if err := mod.CheckOpTable(); err != nil {
		fmt.Println(err)
		return
	}
	xs, ys, zs := []float32{1, 2, 3, 4, 5, 6, 7, 8}, []float32{10, 20, 30, 40, 50, 60, 70, 80}, make([]float32, 8)
	// Two blocks of four elements, run by the host interpreter.
	if err := lower.EvalGrid(mod, [3]int{2, 1, 1}, map[string][]float32{"x": xs, "y": ys, "z": zs}); err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(b.Len(), "operations")
	fmt.Println(zs)
	// Output:
	// 23 operations
	// [11 22 33 44 55 66 77 88]
}
