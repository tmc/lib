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

// ExampleBuilder_MmaFScaled builds and evaluates a 2x32 by 32x2 MXFP8
// block-scaled matrix product (V = 32) with per-row and per-column E8M0
// power-of-two scales.
func ExampleBuilder_MmaFScaled() {
	ptrE4 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float8E4M3))
	ptrE8 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float8E8M0))
	ptrF32 := tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))

	var b tilebuild.Builder
	tok := b.MakeToken()
	c0 := b.ConstI32("z", 0, nil)

	loadView := func(ptr string, elem tileir.Type, shape, strides []int64) string {
		tv := &tileir.TensorViewType{Shape: shape, Strides: strides, ElementType: elem}
		pv := &tileir.PartitionViewType{TileShape: shape, View: tv, Padding: tileir.PadZero}
		tview := b.MakeTensorView(ptr, tv, nil)
		pview := b.MakePartitionView(tview, pv)
		var val string
		val, tok = b.LoadView(pview, pv, []string{c0, c0}, tok)
		return val
	}
	lhs := loadView("%a", tileir.Float8E4M3, []int64{2, 32}, []int64{32, 1})
	rhs := loadView("%b", tileir.Float8E4M3, []int64{32, 2}, []int64{2, 1})
	sa := loadView("%sa", tileir.Float8E8M0, []int64{2, 1}, []int64{1, 1})
	sb := loadView("%sb", tileir.Float8E8M0, []int64{1, 2}, []int64{2, 1})

	outTy := tileir.NewTile([]int64{2, 2}, tileir.Float32)
	acc := b.Broadcast(b.Reshape(b.ConstF32("acc", 1, nil), tileir.NewTile([]int64{1, 1}, tileir.Float32)), outTy)
	res := b.MmaFScaled(lhs, rhs, acc, sa, sb, outTy)

	tvOut := &tileir.TensorViewType{Shape: []int64{2, 2}, Strides: []int64{2, 1}, ElementType: tileir.Float32}
	pvOut := &tileir.PartitionViewType{TileShape: []int64{2, 2}, View: tvOut}
	pviewOut := b.MakePartitionView(b.MakeTensorView("%out", tvOut, nil), pvOut)
	tok = b.StoreView(pviewOut, res, []string{c0, c0}, tok)
	_ = tok
	b.Return()

	mod := &tileir.Module{
		Name: "mmaf_scaled_module",
		Functions: []*tileir.Function{{
			Name:  "mmaf_scaled",
			Entry: true,
			Params: []*tileir.Param{
				tilebuild.Param("%a", ptrE4),
				tilebuild.Param("%b", ptrE4),
				tilebuild.Param("%sa", ptrE8),
				tilebuild.Param("%sb", ptrE8),
				tilebuild.Param("%out", ptrF32),
			},
			Operations: b.Ops(),
		}},
	}
	a := make([]uint8, 2*32)
	rhsBuf := make([]uint8, 32*2)
	for k := range 32 {
		a[0*32+k] = 0x38 // 1.0 in f8E4M3FN
		a[1*32+k] = 0x44 // 3.0 in f8E4M3FN
		rhsBuf[k*2+0] = 0x38
		rhsBuf[k*2+1] = 0x30 // 0.5 in f8E4M3FN
	}
	// E8M0: 127 -> 2^0 = 1, 128 -> 2^1 = 2, 129 -> 2^2 = 4.
	saBuf := []uint8{128, 127}
	sbBuf := []uint8{127, 129}
	out := make([]float32, 4)
	if err := lower.EvalBuffers(mod, [3]int{1, 1, 1}, map[string]any{
		"a": a, "b": rhsBuf, "sa": saBuf, "sb": sbBuf, "out": out,
	}); err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(out)
	// Output:
	// [65 129 97 193]
}

func ExampleBuilder_ConvertFloat() {
	var b tilebuild.Builder
	b.ConvertFloat("%x", tileir.Float64, tileir.Float8E4M3, []int64{32})
	for _, op := range b.Ops() {
		if op.OpCode == "cuda_tile.ftof" {
			fmt.Println(op.TypeVal.(*tileir.TileType).ElementType)
		}
	}
	// Output:
	// f32
	// f8E4M3FN
}
