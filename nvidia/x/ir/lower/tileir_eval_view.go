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
		{name: "make_strided_view", step: makeStridedView, result: someResult},
		{name: "make_gather_scatter_view", step: makeGatherScatterView, result: someResult},
		{name: "get_tensor_shape", step: tensorShape, result: anyResults},
		{name: "get_index_space_shape", step: indexSpaceShape, result: anyResults},
		{name: "load_view_tko", step: loadView},
		{name: "store_view_tko", step: storeView, result: someResult},
	}
}

// A view is the value of a tensor view, or of a partition, strided or
// gather/scatter view of one: the element at coordinate c of the tensor
// is element base.off + Σ c[d]*strides[d] of buffer base.buf. At most one
// of part, strided and gather is set; none is for a tensor view.
type tileView struct {
	base    ptrRef
	elem    tileir.TypeKind
	packing int // unit-stride packing dimension for f4E2M1FN, or -1
	shape   []uint64
	strides []uint64
	part    *tileir.PartitionViewType
	strided *tileir.StridedViewType
	gather  *tileir.GatherScatterViewType
}

// tiled reports whether v is a view of tiles, not a tensor view.
func (v *tileView) tiled() bool { return v.part != nil || v.strided != nil || v.gather != nil }

// tile returns the shape of the tiles of v, which is tiled, and the
// value that a load reads for an element outside the tensor.
func (v *tileView) tile() (shape []int64, padding string) {
	switch {
	case v.part != nil:
		return v.part.TileShape, v.part.Padding
	case v.strided != nil:
		return v.strided.TileShape, v.strided.Padding
	}
	return v.gather.TileShape, v.gather.Padding
}

// tileType returns the type of the tiles of v, which is tiled.
func (v *tileView) tileType() *tileir.TileType {
	switch {
	case v.part != nil:
		return v.part.TileType()
	case v.strided != nil:
		return v.strided.TileType()
	}
	return v.gather.TileType()
}

// String returns the type of v, which is tiled.
func (v *tileView) String() string {
	switch {
	case v.part != nil:
		return v.part.String()
	case v.strided != nil:
		return v.strided.String()
	}
	return v.gather.String()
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
	packing := -1
	if t.ElementType.Kind() == tileir.KindFloat4E2M1 {
		for d, s := range t.Strides {
			if s == 1 {
				packing = d
				if shape[d]%2 != 0 && versionBefore(c.in.version, tileir.BytecodeVersion{Major: 13, Minor: 5}) {
					return nil, fmt.Errorf("make_tensor_view of %s has odd packing extent %d on dimension %d before Tile IR 13.5", t, shape[d], d)
				}
			} else if strides[d]%2 != 0 {
				return nil, fmt.Errorf("make_tensor_view of %s has odd stride %d on dimension %d", t, strides[d], d)
			}
		}
	}
	return []*tileValue{{view: &tileView{base: c.args[0].ptr[0], elem: t.ElementType.Kind(), packing: packing, shape: shape, strides: strides}}}, nil
}

func makePartitionView(c *call) ([]*tileValue, error) {
	t, ok := c.types[0].(*tileir.PartitionViewType)
	if !ok || len(c.args) != 1 || c.args[0].view == nil || c.args[0].view.tiled() {
		return nil, fmt.Errorf("make_partition_view of type %v", c.types[0])
	}
	v := *c.args[0].view
	if len(t.TileShape) != len(v.shape) || !identity(t.DimMap) {
		return nil, fmt.Errorf("no interpretation for %s", t)
	}
	v.part = t
	return []*tileValue{{view: &v}}, nil
}

func makeStridedView(c *call) ([]*tileValue, error) {
	t, ok := c.types[0].(*tileir.StridedViewType)
	if !ok || len(c.args) != 1 || c.args[0].view == nil || c.args[0].view.tiled() {
		return nil, fmt.Errorf("make_strided_view of type %v", c.types[0])
	}
	v := *c.args[0].view
	if len(t.TileShape) != len(v.shape) || len(t.TraversalStrides) != len(v.shape) || !identity(t.DimMap) {
		return nil, fmt.Errorf("no interpretation for %s", t)
	}
	for _, s := range t.TraversalStrides {
		if s <= 0 {
			return nil, fmt.Errorf("no interpretation for %s", t)
		}
	}
	v.strided = t
	return []*tileValue{{view: &v}}, nil
}

func makeGatherScatterView(c *call) ([]*tileValue, error) {
	t, ok := c.types[0].(*tileir.GatherScatterViewType)
	if !ok || len(c.args) != 1 || c.args[0].view == nil || c.args[0].view.tiled() {
		return nil, fmt.Errorf("make_gather_scatter_view of type %v", c.types[0])
	}
	v := *c.args[0].view
	if len(t.TileShape) != len(v.shape) || t.SparseDim < 0 || t.SparseDim >= len(v.shape) {
		return nil, fmt.Errorf("no interpretation for %s", t)
	}
	v.gather = t
	return []*tileValue{{view: &v}}, nil
}

// tensorShape returns the extents of a tensor view.
func tensorShape(c *call) ([]*tileValue, error) {
	if len(c.args) != 1 || c.args[0].view == nil || c.args[0].view.tiled() {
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

// A tileAccess is one tile of a view of tiles: element k of the tile, in
// row-major order, is the tensor element at coordinate coord(k)[d] along
// each dimension d. For a partition view the tile at index i starts at
// i[d]*tile[d]; for a strided view, at i[d]*step[d]; for a gather/scatter
// view it starts at the start offset of each dimension but the sparse
// one, whose coordinate is the element index of the tile's row k[d].
type tileAccess struct {
	v      *tileView
	origin []uint64 // coordinate of the tile's first element
	tile   []uint64
	sparse int      // the dimension reached by element index, or -1
	rows   []uint64 // the element indices of the sparse dimension
}

// access returns the tile of the view of tiles pv at the index operands
// index, read as unsigned integers. A partition or strided view's index
// space along dimension d is the ceil(shape[d]/step[d]) tiles that start
// inside the tensor, where step is the tile or the traversal stride; an
// index outside it is an error, as is a tile that reaches outside the
// tensor along a dimension that inbounds promises it does not. A
// gather/scatter view's start offsets must be inside the tensor, and its
// element indices need not be: a row outside is padding.
func (c *call) access(pv *tileValue, index []*tileValue) (*tileAccess, error) {
	v := pv.view
	if v == nil || !v.tiled() {
		return nil, fmt.Errorf("%s through a value that is not a view of tiles", c.name)
	}
	rank := len(v.shape)
	if len(index) != rank {
		return nil, fmt.Errorf("%s has %d index operands for a view of rank %d", c.name, len(index), rank)
	}
	inbounds, err := boolList(tileAttr(c.op, "inbounds"), rank)
	if err != nil {
		return nil, err
	}
	shape, _ := v.tile()
	a := &tileAccess{v: v, origin: make([]uint64, rank), tile: make([]uint64, rank), sparse: -1}
	if v.gather != nil {
		a.sparse = v.gather.SparseDim
	}
	for d := range rank {
		a.tile[d] = uint64(shape[d])
		if d == a.sparse {
			rows := index[d]
			if len(rows.i) != int(a.tile[d]) {
				return nil, fmt.Errorf("%s gather/scatter index has %d elements for a tile of %d rows", c.name, len(rows.i), a.tile[d])
			}
			bits := intBits(rows.kind())
			a.rows = make([]uint64, len(rows.i))
			for k, r := range rows.i {
				a.rows[k] = unsigned(r, bits)
			}
			continue
		}
		if len(index[d].i) != 1 {
			return nil, fmt.Errorf("%s index %d is not a scalar integer", c.name, d)
		}
		i := unsigned(index[d].i[0], intBits(index[d].kind()))
		tile, extent := a.tile[d], v.shape[d]
		if v.gather != nil {
			// The offset of a run of elements: it must start inside the
			// tensor, or the whole run is outside.
			if i >= extent {
				return nil, fmt.Errorf("%s start offset %d of dimension %d is outside the view's %d elements", c.name, i, d, extent)
			}
			a.origin[d] = i
		} else {
			step := tile
			if v.strided != nil {
				step = uint64(v.strided.TraversalStrides[d])
			}
			space := extent / step
			if extent%step != 0 {
				space++
			}
			if i >= space {
				every := ""
				if step != tile {
					every = fmt.Sprintf(" every %d", step)
				}
				return nil, fmt.Errorf("%s index %d of dimension %d is outside the view's %d tiles of %d%s over %d elements", c.name, i, d, space, tile, every, extent)
			}
			// i < space, so i*step < extent and does not overflow.
			a.origin[d] = i * step
		}
		if inbounds[d] && (v.gather != nil || extent-a.origin[d] < tile) {
			return nil, fmt.Errorf("%s declares dimension %d in bounds, but the tile at index %d reaches element %d of %d", c.name, d, i, a.origin[d]+tile, extent)
		}
	}
	for d, in := range inbounds {
		if in && d == a.sparse {
			return nil, fmt.Errorf("%s declares the gather/scatter dimension %d in bounds", c.name, d)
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
	coord := make([]uint64, rank)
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
			if d == a.sparse {
				coord[d] = a.rows[k[d]]
				if coord[d] >= a.v.shape[d] {
					inside = false
					break
				}
			} else {
				if k[d] >= a.v.shape[d]-a.origin[d] {
					inside = false
					break
				}
				coord[d] = a.origin[d] + k[d]
			}
			hi, lo := bits.Mul64(coord[d], a.v.strides[d])
			var carry uint64
			delta, carry = bits.Add64(delta, lo, 0)
			overflow = overflow || hi != 0 || carry != 0
		}
		off := a.v.base.off + int64(delta)
		if inside && a.v.packing >= 0 && a.v.shape[a.v.packing]%2 != 0 && coord[a.v.packing] == a.v.shape[a.v.packing]-1 {
			return fmt.Errorf("%s of unpaired final element %v on odd 4-bit packing dimension %d (extent %d) is undefined", what, coord, a.v.packing, a.v.shape[a.v.packing])
		}
		if inside && (overflow || delta > math.MaxInt64 || off < a.v.base.off || off < 0 || off >= int64(buf.len())) {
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
	_, padding := a.v.tile()
	if !sameTile(c.rt, a.v.tileType()) {
		return nil, fmt.Errorf("load_view_tko of %s through %s", c.rt, a.v)
	}
	v := newValue(c.rt)
	buf := c.in.bufs[a.v.base.buf]
	err = a.each(c.in, "load", func(i, off int, inside bool) error {
		if inside {
			buf.load(v, i, off)
			return nil
		}
		return v.pad(i, padding)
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
		if v.kind() == tileir.KindFloat8E8M0 {
			// On NVIDIA GB10 (sm_121, driver 580.173.02 / 13050, tileiras
			// V13.4.59 and V13.5.37), partition and strided views with
			// padding_value = zero on f8E8M0FNU fill raw byte 0x00, which
			// decodes to 2^-127 rather than 0.
			v.setBits(i, 0x00)
			return nil
		}
	case tileir.PadNegZero:
		f = math.Copysign(0, -1)
	case tileir.PadNaN:
		f = math.NaN()
	case tileir.PadPosInf:
		if v.kind() == tileir.KindFloat8E5M2 {
			// f8E5M2 padding_value = pos_inf fills IEEE +Inf (0x7c), not satfinite 0x7b.
			v.setBits(i, 0x7c)
			return nil
		}
		f = math.Inf(1)
	case tileir.PadNegInf:
		if v.kind() == tileir.KindFloat8E5M2 {
			// f8E5M2 padding_value = neg_inf fills IEEE -Inf (0xfc), not satfinite 0xfb.
			v.setBits(i, 0xfc)
			return nil
		}
		f = math.Inf(-1)
	default:
		return fmt.Errorf("unknown padding value %q", padding)
	}
	if v.f == nil {
		return fmt.Errorf("padding value %s for an integer tile", padding)
	}
	v.setFloat(i, f)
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
	if !sameTile(val.typ, a.v.tileType()) {
		return nil, fmt.Errorf("store_view_tko of %s through %s", val.typ, a.v)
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

// sameTile reports whether t is the type of the tiles of a view whose
// tiles have type want.
func sameTile(t, want *tileir.TileType) bool {
	if t == nil || len(t.Shape) != len(want.Shape) || t.ElementType.Kind() != want.ElementType.Kind() {
		return false
	}
	for d := range t.Shape {
		if t.Shape[d] != want.Shape[d] {
			return false
		}
	}
	return true
}
