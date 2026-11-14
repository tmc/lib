package lower

import (
	"errors"
	"fmt"
	"math"
	"math/bits"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// viewSteps returns the operations that make views and load and store
// tiles through them.
func viewSteps() []stepOp {
	return []stepOp{
		{name: "make_tensor_view", step: makeTensorView, result: someResult},
		{name: "make_partition_view", step: makePartitionView, result: someResult},
		{name: "get_tensor_shape", step: tensorShape, result: anyResults},
		{name: "get_index_space_shape", step: indexSpaceShape, result: anyResults},
		{name: "load_view_tko", step: loadView},
		{name: "store_view_tko", step: storeView, result: someResult},
	}
}

// A view is the value of a tensor view, or of a partition view of one:
// the element at coordinate c of the tensor is element
// base.off + Σ c[d]*strides[d] of buffer base.buf.
type tileView struct {
	base    ptrRef
	shape   []uint64
	strides []uint64
	part    *tileir.PartitionViewType // nil for a tensor view
}

// makeTensorView takes the extents the type leaves dynamic from the
// operands after the base pointer, read as unsigned integers: the dynamic
// shape extents in order and then the dynamic strides.
func makeTensorView(c *call) ([]*tileValue, error) {
	t, ok := c.types[0].(*tileir.TensorViewType)
	if !ok || len(c.args) == 0 || len(c.args[0].ptr) != 1 {
		return nil, fmt.Errorf("make_tensor_view of type %v", c.types[0])
	}
	dynamic := c.args[1:]
	extents := func(dims []int64) ([]uint64, error) {
		out := make([]uint64, len(dims))
		for i, d := range dims {
			if d != tileir.DynamicDim {
				out[i] = uint64(d)
				continue
			}
			if len(dynamic) == 0 || len(dynamic[0].i) != 1 {
				return nil, fmt.Errorf("make_tensor_view of %s is short of dynamic operands", t)
			}
			out[i] = unsigned(dynamic[0].i[0], intBits(dynamic[0].kind()))
			dynamic = dynamic[1:]
		}
		return out, nil
	}
	shape, err := extents(t.Shape)
	if err != nil {
		return nil, err
	}
	strides, err := extents(t.Strides)
	if err != nil {
		return nil, err
	}
	if len(dynamic) != 0 || len(shape) != len(strides) {
		return nil, fmt.Errorf("make_tensor_view of %s has %d operands too many", t, len(dynamic))
	}
	return []*tileValue{{view: &tileView{base: c.args[0].ptr[0], shape: shape, strides: strides}}}, nil
}

func makePartitionView(c *call) ([]*tileValue, error) {
	t, ok := c.types[0].(*tileir.PartitionViewType)
	if !ok || len(c.args) != 1 || c.args[0].view == nil || c.args[0].view.part != nil {
		return nil, fmt.Errorf("make_partition_view of type %v", c.types[0])
	}
	v := *c.args[0].view
	if len(t.TileShape) != len(v.shape) || !identity(t.DimMap) {
		return nil, fmt.Errorf("no interpretation for %s", t)
	}
	v.part = t
	return []*tileValue{{view: &v}}, nil
}

// tensorShape returns the extents of a tensor view.
func tensorShape(c *call) ([]*tileValue, error) {
	if len(c.args) != 1 || c.args[0].view == nil || c.args[0].view.part != nil {
		return nil, errors.New("get_tensor_shape of a value that is not a tensor view")
	}
	v := c.args[0].view
	if len(c.types) != len(v.shape) {
		return nil, fmt.Errorf("get_tensor_shape of a view of rank %d has %d results", len(v.shape), len(c.types))
	}
	return scalars(c, v.shape)
}

// indexSpaceShape returns the number of tiles of a partition view along
// each dimension: the ceil(shape/tile) tiles that hold an element.
func indexSpaceShape(c *call) ([]*tileValue, error) {
	if len(c.args) != 1 || c.args[0].view == nil || c.args[0].view.part == nil {
		return nil, errors.New("get_index_space_shape of a value that is not a partition view")
	}
	v := c.args[0].view
	if len(c.types) != len(v.shape) {
		return nil, fmt.Errorf("get_index_space_shape of a view of rank %d has %d results", len(v.shape), len(c.types))
	}
	space := make([]uint64, len(v.shape))
	for d, extent := range v.shape {
		tile := uint64(v.part.TileShape[d])
		space[d] = extent / tile
		if extent%tile != 0 {
			space[d]++
		}
	}
	return scalars(c, space)
}

func identity(dimMap []int32) bool {
	for i, d := range dimMap {
		if int(d) != i {
			return false
		}
	}
	return true
}

// A tileAccess is one tile of a partition view: the tile at index, whose
// element k, in row-major order, is the tensor element at coordinate
// index[d]*tile[d] + k[d] along each dimension d.
type tileAccess struct {
	v      *tileView
	origin []uint64 // coordinate of the tile's first element
	tile   []uint64
}

// access returns the tile of the partition view pv at the index operands
// index, read as unsigned integers. The index space along dimension d is
// the ceil(shape[d]/tile[d]) tiles that hold an element of the tensor;
// an index outside it is an error, as is a tile that reaches outside the
// tensor along a dimension that inbounds promises it does not.
func (c *call) access(pv *tileValue, index []*tileValue) (*tileAccess, error) {
	v := pv.view
	if v == nil || v.part == nil {
		return nil, fmt.Errorf("%s through a value that is not a partition view", c.name)
	}
	rank := len(v.shape)
	if len(index) != rank {
		return nil, fmt.Errorf("%s has %d index operands for a view of rank %d", c.name, len(index), rank)
	}
	inbounds, err := boolList(tileAttr(c.op, "inbounds"), rank)
	if err != nil {
		return nil, err
	}
	a := &tileAccess{v: v, origin: make([]uint64, rank), tile: make([]uint64, rank)}
	for d := range rank {
		if len(index[d].i) != 1 {
			return nil, fmt.Errorf("%s index %d is not a scalar integer", c.name, d)
		}
		i := unsigned(index[d].i[0], intBits(index[d].kind()))
		tile, extent := uint64(v.part.TileShape[d]), v.shape[d]
		space := extent / tile
		if extent%tile != 0 {
			space++
		}
		if i >= space {
			return nil, fmt.Errorf("%s index %d of dimension %d is outside the view's %d tiles of %d over %d elements", c.name, i, d, space, tile, extent)
		}
		// i < space, so i*tile < extent and does not overflow.
		a.origin[d], a.tile[d] = i*tile, tile
		if inbounds[d] && extent-a.origin[d] < tile {
			return nil, fmt.Errorf("%s declares dimension %d in bounds, but the tile at index %d reaches element %d of %d", c.name, d, i, a.origin[d]+tile, extent)
		}
	}
	return a, nil
}

// boolList parses the printed form of a dense bool array attribute of n
// elements. An absent one is all false.
func boolList(text string, n int) ([]bool, error) {
	list := make([]bool, n)
	if text == "" {
		return list, nil
	}
	fields := strings.Split(strings.TrimSuffix(strings.TrimPrefix(text, "["), "]"), ",")
	if len(fields) != n {
		return nil, fmt.Errorf("inbounds %s has not %d elements", text, n)
	}
	for i, f := range fields {
		list[i] = strings.TrimSpace(f) == "true"
	}
	return list, nil
}

// each calls f for each element of the tile in row-major order: with its
// number and, if the element is inside the tensor, the buffer element it
// is, and otherwise with inside false. A coordinate at or past the
// tensor's extent in any dimension is outside. An element inside the
// tensor that is not in the buffer is an error.
func (a *tileAccess) each(in *interp, what string, f func(i int, off int, inside bool) error) error {
	rank := len(a.tile)
	n := 1
	for _, t := range a.tile {
		n *= int(t)
	}
	buf := in.bufs[a.v.base.buf]
	k := make([]uint64, rank)
	for i := range n {
		// The coordinates of element i: the last dimension varies fastest.
		for d, rest := rank-1, uint64(i); d >= 0; d-- {
			k[d] = rest % a.tile[d]
			rest /= a.tile[d]
		}
		// delta is Σ coordinate[d]*stride[d], the element's distance from
		// the base in elements.
		inside, overflow := true, false
		var delta uint64
		for d := range rank {
			if k[d] >= a.v.shape[d]-a.origin[d] {
				inside = false
				break
			}
			hi, lo := bits.Mul64(a.origin[d]+k[d], a.v.strides[d])
			var carry uint64
			delta, carry = bits.Add64(delta, lo, 0)
			overflow = overflow || hi != 0 || carry != 0
		}
		off := a.v.base.off + int64(delta)
		if inside && (overflow || delta > math.MaxInt64 || off < a.v.base.off || off < 0 || off >= int64(buf.len())) {
			coord := make([]uint64, rank)
			for d := range rank {
				coord[d] = a.origin[d] + k[d]
			}
			return fmt.Errorf("%s of view element %v out of bounds [0,%d)", what, coord, buf.len())
		}
		if err := f(i, int(off), inside); err != nil {
			return err
		}
	}
	return nil
}

// loadView reads the tile of the partition view args[0] at the index
// operands that follow it. An element of the tile outside the tensor
// reads as the view's padding value. A view without one leaves the
// element unspecified, so reading it is an error here.
func loadView(c *call) ([]*tileValue, error) {
	if len(c.args) < 2 {
		return nil, fmt.Errorf("load_view_tko has %d operands", len(c.args))
	}
	a, err := c.access(c.args[0], c.args[1:len(c.args)-1])
	if err != nil {
		return nil, err
	}
	part := a.v.part
	if !sameTile(c.rt, part) {
		return nil, fmt.Errorf("load_view_tko of %s through %s", c.rt, part)
	}
	v := newValue(c.rt)
	buf := c.in.bufs[a.v.base.buf]
	err = a.each(c.in, "load", func(i, off int, inside bool) error {
		if inside {
			buf.load(v, i, off)
			return nil
		}
		return v.pad(i, part.Padding)
	})
	if err != nil {
		return nil, err
	}
	return []*tileValue{v, {}}, nil
}

// pad sets element i of v to the padding value named padding.
func (v *tileValue) pad(i int, padding string) error {
	var f float64
	switch padding {
	case "":
		return fmt.Errorf("load of element %d of the tile, which is outside the tensor view, through a view with no padding value", i)
	case tileir.PadZero:
		if v.f == nil {
			v.i[i] = 0
			return nil
		}
	case tileir.PadNegZero:
		f = math.Copysign(0, -1)
	case tileir.PadNaN:
		f = math.NaN()
	case tileir.PadPosInf:
		f = math.Inf(1)
	case tileir.PadNegInf:
		f = math.Inf(-1)
	default:
		return fmt.Errorf("unknown padding value %q", padding)
	}
	if v.f == nil {
		return fmt.Errorf("padding value %s for an integer tile", padding)
	}
	v.f[i] = f
	return nil
}

// storeView writes the tile args[0] to the partition view args[1] at the
// index operands that follow it. An element of the tile outside the
// tensor is not written.
func storeView(c *call) ([]*tileValue, error) {
	if len(c.args) < 3 {
		return nil, fmt.Errorf("store_view_tko has %d operands", len(c.args))
	}
	val := c.args[0]
	a, err := c.access(c.args[1], c.args[2:len(c.args)-1])
	if err != nil {
		return nil, err
	}
	if !sameTile(val.typ, a.v.part) {
		return nil, fmt.Errorf("store_view_tko of %s through %s", val.typ, a.v.part)
	}
	buf := c.in.bufs[a.v.base.buf]
	err = a.each(c.in, "store", func(i, off int, inside bool) error {
		if inside {
			buf.store(val, i, off)
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	return []*tileValue{{}}, nil
}

// sameTile reports whether t is the type of the tiles of part.
func sameTile(t *tileir.TileType, part *tileir.PartitionViewType) bool {
	if t == nil || len(t.Shape) != len(part.TileShape) || t.ElementType.Kind() != part.View.ElementType.Kind() {
		return false
	}
	for d := range t.Shape {
		if t.Shape[d] != part.TileShape[d] {
			return false
		}
	}
	return true
}
