package layout_test

import (
	"errors"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/tile/layout"
)

func ExampleParseLayout() {
	l, err := layout.ParseLayout("((2,2),2):((4,1),2)")
	if err != nil {
		panic(err)
	}
	for i := range l.Size() {
		o, _ := l.Index(i)
		fmt.Print(o, " ")
	}
	fmt.Println()
	// Output: 0 4 1 5 2 6 3 7
}

func ExampleNewLayout() {
	l, err := layout.NewLayout(
		layout.TupleShape(layout.IntShape(4), layout.IntShape(8)),
		layout.TupleStride(layout.IntStride(8), layout.IntStride(1)))
	fmt.Println(l, l.Size(), err)

	_, err = layout.NewLayout(
		layout.TupleShape(layout.IntShape(4), layout.IntShape(8)),
		layout.IntStride(1))
	fmt.Println(errors.Is(err, layout.ErrUnsupported))
	// Output:
	// (4,8):(8,1) 32 <nil>
	// true
}

func ExampleCompactLayout() {
	shape, _ := layout.ParseShape("(4,(2,3))")
	l, _ := layout.CompactLayout(shape)
	fmt.Println(l)
	// Output: (4,(2,3)):(1,(4,8))
}

// Offset takes an integral coordinate, one integer per top-level mode, or
// one per leaf. All three name the same element here.
func ExampleLayout_Offset() {
	l, _ := layout.ParseLayout("((2,2),2):((4,1),2)")
	a, _ := l.Offset(7)
	b, _ := l.Offset(3, 1)
	c, _ := l.Offset(1, 1, 1)
	fmt.Println(a, b, c)
	// Output: 7 7 7
}

func ExampleLayout_Coordinate() {
	l, _ := layout.ParseLayout("((2,2),2):((4,1),2)")
	crd, _ := l.Coordinate(5, nil)
	fmt.Println(crd)
	// Output: [1 0 1]
}

func ExampleLayout_Cosize() {
	l, _ := layout.ParseLayout("(4,2):(1,8)")
	n, _ := l.Cosize()
	fmt.Println(l.Size(), n)
	// Output: 8 12
}

// A layout with basis strides maps into coordinates: this one is the
// identity over a 4x6 index space, tiled as (4,(2,3)).
func ExampleLayout_BasisOffset() {
	l, _ := layout.ParseLayout("(4,(2,3)):(1@0,(1@1,2@1))")
	var buf []int
	for _, i := range []int{0, 5, 23} {
		buf, _ = l.BasisOffset(i, buf)
		fmt.Println(buf)
	}
	// Output:
	// [0 0]
	// [1 1]
	// [3 5]
}

func ExampleLayout_Mode() {
	l, _ := layout.ParseLayout("(4,(2,3)):(1,(4,8))")
	m, _ := l.Mode(1)
	fmt.Println(l.Rank(), m)
	// Output: 2 (2,3):(4,8)
}

func ExampleCoalesce() {
	l, _ := layout.ParseLayout("((2,2),(2,3)):((1,2),(8,16))")
	fmt.Println(layout.Coalesce(l))
	fmt.Println(layout.CoalesceByMode(l))
	// Output:
	// (4,6):(1,8)
	// (4,6):(1,8)
}

func ExampleCoalesceByMode() {
	l, _ := layout.ParseLayout("(2,4):(1,2)")
	fmt.Println(layout.Coalesce(l), layout.CoalesceByMode(l))
	// Output: 8:1 (2,4):(1,2)
}

func ExampleComposition() {
	a, _ := layout.ParseLayout("(6,2):(8,2)")
	b, _ := layout.ParseLayout("(4,3):(3,1)")
	r, err := layout.Composition(a, b)
	fmt.Println(r, err)

	// Stride 4 meets extent 6, which neither divides: rejected rather than
	// approximated.
	a, _ = layout.ParseLayout("(6,2):(1,7)")
	b, _ = layout.ParseLayout("4:4")
	_, err = layout.Composition(a, b)
	fmt.Println(errors.Is(err, layout.ErrUnsupported))
	// Output:
	// ((2,2),3):((24,2),8) <nil>
	// true
}

func ExampleComposeByMode() {
	a, _ := layout.ParseLayout("(12,(4,8)):(59,(13,1))")
	t0, _ := layout.ParseLayout("3:4")
	t1, _ := layout.ParseLayout("8:2")
	r, _ := layout.ComposeByMode(a, []layout.Layout{t0, t1})
	fmt.Println(r)
	// Output: (3,(2,4)):(236,(26,1))
}

func ExampleShapeTiler() {
	a, _ := layout.ParseLayout("(6,8):(1,6)")
	tiler, _ := layout.ShapeTiler(3, 4)
	r, _ := layout.ComposeByMode(a, tiler)
	fmt.Println(r)
	// Output: (3,4):(1,6)
}

func ExampleComplement() {
	l, _ := layout.ParseLayout("(2,2):(1,6)")
	r, _ := layout.Complement(l, 24)
	fmt.Println(r)
	// Output: (3,2):(2,12)
}

func ExampleLogicalDivide() {
	a, _ := layout.ParseLayout("(4,2,3):(2,1,8)")
	b, _ := layout.ParseLayout("4:2")
	r, _ := layout.LogicalDivide(a, b)
	fmt.Println(r)
	// Output: ((2,2),(2,3)):((4,1),(2,8))
}

func ExampleLogicalDivideByMode() {
	a, _ := layout.ParseLayout("(8,8):(1,8)")
	tiler, _ := layout.ShapeTiler(4, 2)
	r, _ := layout.LogicalDivideByMode(a, tiler)
	fmt.Println(r)
	// Output: ((4,2),(2,4)):((1,4),(8,16))
}

// ZippedDivide gathers the tiles into mode 0 and the tile index into mode 1:
// Offset(i, k) is element i of tile k.
func ExampleZippedDivide() {
	a, _ := layout.ParseLayout("(8,8):(1,8)")
	tiler, _ := layout.ShapeTiler(4, 2)
	z, _ := layout.ZippedDivide(a, tiler)
	o, _ := z.Offset(0, 3)
	fmt.Println(z, o)
	// Output: ((4,2),(2,4)):((1,8),(4,16)) 20
}

func ExampleF2Stride() {
	l, _ := layout.NewLayout(layout.IntShape(4), layout.F2Stride(3, 1))
	for i := range l.Size() {
		o, _ := l.Index(i)
		fmt.Print(o, " ")
	}
	fmt.Println()
	// Output: 0 3 1 2
}

func ExampleXORSwizzle_Apply() {
	s := layout.TMASwizzleXOR(layout.TMASwizzle128B)
	fmt.Println(s, s.Apply(0x80), s.Apply(0x390))
	// Output: Swizzle<3,4,3> 144 992
}

func ExampleXORSwizzle_Compose() {
	s, _ := layout.NewXORSwizzle(1, 0, 2)
	l, _ := layout.ParseLayout("8:1")
	r, _ := s.Compose(l)
	fmt.Println(r)
	// Output: 8:xor(1,2,5)
}

func ExampleNewXORSwizzle() {
	_, err := layout.NewXORSwizzle(3, 4, 2)
	fmt.Println(errors.Is(err, layout.ErrUnsupported))
	// Output: true
}

// The F2 layout of a tensor-map tile addresses the same bytes as
// SwizzledTile.
func ExampleTMASwizzleLayout() {
	l, _ := layout.TMASwizzleLayout(8, 64, 2, layout.TMASwizzle128B)
	tile, _ := layout.NewSwizzledTile(8, 64, 2, layout.TMASwizzle128B)
	a, _ := l.Offset(3, 9)
	b, _ := tile.ByteOffset(3, 9)
	fmt.Println(a, b)
	// Output: 418 418
}

// No instrument has measured a swizzle on a device, so the answer is
// pending, not refused.
func ExampleXORSwizzle_CheckDevice() {
	err := layout.TMASwizzleXOR(layout.TMASwizzle128B).CheckDevice(layout.TargetSM100a)
	fmt.Println(errors.Is(err, cuda.ErrHardwarePending), errors.Is(err, cuda.ErrUnsupported))
	// Output: true false
}

func ExampleShape_String() {
	s := layout.TupleShape(layout.IntShape(4), layout.TupleShape(layout.IntShape(2), layout.IntShape(3)))
	d := layout.TupleStride(layout.BasisStride(0, 1), layout.TupleStride(layout.IntStride(0), layout.F2Stride(8, 16)))
	fmt.Println(s, s.Rank(), d, d.Rank())
	// Output: (4,(2,3)) 2 (1@0,(0,xor(8,16))) 2
}

func ExampleParseStride() {
	d, _ := layout.ParseStride("(1@0,(4@0,1@1))")
	fmt.Println(d)
	// Output: (1@0,(4@0,1@1))
}

func ExampleLayout_Equal() {
	a, _ := layout.ParseLayout("(2,4):(1,2)")
	b, _ := layout.ParseLayout("8:1")
	fmt.Println(a.Equal(b), layout.Coalesce(a).Equal(b))
	// Output: false true
}
