package tileir

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"strings"
)

// viewOps returns the operations that make tensor views, partition
// views, strided views and gather/scatter views and that load and store
// tiles through them.
func viewOps() []astOp {
	return []astOp{
		{name: "make_tensor_view", check: checkMakeTensorView, groups: tensorViewGroups, region: outsideReduce},
		{name: "make_partition_view", check: checkMakePartitionView, region: outsideReduce},
		{name: "make_strided_view", check: checkMakeStridedView, region: outsideReduce},
		{name: "make_gather_scatter_view", check: checkMakeGatherScatterView, region: outsideReduce},
		{name: "get_tensor_shape", check: checkViewShape, region: outsideReduce},
		{name: "get_index_space_shape", check: checkViewShape, region: outsideReduce},
		{name: "load_view_tko", check: checkLoadView, groups: viewAccessGroups(0), attrs: checkViewAttrs, region: outsideReduce},
		{name: "store_view_tko", check: checkStoreView, groups: viewAccessGroups(1), attrs: checkViewAttrs, region: outsideReduce},
	}
}

// viewAccess reports whether name is a load or store through a view.
func viewAccess(name string) bool {
	return name == "cuda_tile.load_view_tko" || name == "cuda_tile.store_view_tko"
}

// memoryAccess reports whether name is a load or store, through pointers
// or through a view, an atomic operation, or a grid dependency operation:
// the operations of the memory token chain.
func memoryAccess(name string) bool {
	return memoryOp(name) || viewAccess(name) || atomicOp(name) || gridDependencyOp(name) || multimemOp(name)
}

// paddingValues are the padding values of a view in the order of the
// vendor's PaddingValue enumeration (AttrDefs.td:1150 at cuda-tile v13.5.0),
// which is their encoding.
var paddingValues = []string{PadZero, PadNegZero, PadNaN, PadPosInf, PadNegInf}

// dimMap returns the dimension map of p written out in full.
func (p *PartitionViewType) dimMap() []int32 {
	if p.DimMap != nil {
		return p.DimMap
	}
	m := make([]int32, len(p.TileShape))
	for i := range m {
		m[i] = int32(i)
	}
	return m
}

// TileType returns the type of the tiles of the view: TileShape elements
// of the tensor view's element type.
func (p *PartitionViewType) TileType() *TileType {
	return NewTile(p.TileShape, p.View.ElementType)
}

// dynamicDims returns the number of dynamic extents in dims.
func dynamicDims(dims []int64) int {
	n := 0
	for _, d := range dims {
		if d == DynamicDim {
			n++
		}
	}
	return n
}

// checkTensorView admits the tensor views the encoder writes: those
// TensorViewType::verify (Types.cpp:608 at cuda-tile v13.5.0) accepts, of a
// canonical integer, base float, public 8-bit float or f4E2M1FN element type,
// plus the 4-bit packing preconditions of cuda-tile v13.5.0 (Types.td:619-635).
func checkTensorView(t *TensorViewType) error {
	if t == nil {
		return astUnsupported("nil tensor view type")
	}
	if t.Attr != "" && !slices.Contains(PtrAttrs, t.Attr) {
		return astUnsupported("tensor view of pointer classification %q", t.Attr)
	}
	elem, ok := t.ElementType.(PrimitiveType)
	if !ok || (!memoryElement(elem.kind) && elem.kind != KindFloat4E2M1) || elem.name != elem.kind.String() {
		return astUnsupported("tensor view element type must be a canonical integer, base float, public 8-bit float or f4E2M1FN")
	}
	if len(t.Shape) != len(t.Strides) {
		return astUnsupported("tensor view shape of rank %d with strides of rank %d", len(t.Shape), len(t.Strides))
	}
	for _, dims := range [][]int64{t.Shape, t.Strides} {
		for _, d := range dims {
			if d <= 0 && d != DynamicDim {
				return astUnsupported("tensor view extents and strides must be positive or dynamic")
			}
		}
	}
	if elem.kind == KindFloat4E2M1 {
		// Enforce cuda-tile v13.5.0 4-bit packing preconditions
		// (Types.td:619-635 at cuda-tile v13.5.0): exactly one static
		// unit stride identifies the packing dimension, every
		// non-packing static stride must be even, and the tensor-view
		// extent in the packing dimension may be odd at bytecode 13.5+
		// (accepted by tileiras 13.5 V13.5.37; refused by tileiras
		// 13.3 V13.3.36 and 13.4 V13.4.59, so CheckTarget and astModule
		// require version 13.5+; accessing a tile that includes the
		// unpaired final element of an odd packing-dimension extent is
		// undefined behavior per Types.td:633-635 at cuda-tile
		// v13.5.0). TensorViewType::verify (Types.cpp:608 at cuda-tile
		// v13.5.0) does not check strides on the type itself.
		unitStrides := 0
		for d, stride := range t.Strides {
			if stride == 1 {
				unitStrides++
			} else if stride != DynamicDim && stride%2 != 0 {
				return astUnsupported("4-bit tensor view non-unit stride %d on dimension %d is odd", stride, d)
			}
		}
		if unitStrides != 1 {
			return astUnsupported("4-bit tensor view requires exactly one static unit-stride dimension, got %d", unitStrides)
		}
	}
	return nil
}

// hasOddF4PackingExtent reports whether t is a 4-bit floating-point tensor
// view whose static unit-stride packing dimension has an odd positive extent.
// tileiras 13.5 (V13.5.37) accepts such views while tileiras 13.3 (V13.3.36)
// and 13.4 (V13.4.59) refuse them.
func hasOddF4PackingExtent(t *TensorViewType) bool {
	if t == nil || t.ElementType == nil || t.ElementType.Kind() != KindFloat4E2M1 || len(t.Shape) != len(t.Strides) {
		return false
	}
	for d, stride := range t.Strides {
		if stride == 1 && t.Shape[d] > 0 && t.Shape[d]%2 != 0 {
			return true
		}
	}
	return false
}

// checkPartitionView admits the partition views the encoder writes:
// those verifyPartitionViewLike (Types.cpp:807-890 at cuda-tile v13.5.0)
// accepts whose dimension map is the identity.
func checkPartitionView(t *PartitionViewType) error {
	if t == nil || t.View == nil {
		return astUnsupported("nil partition view type")
	}
	if !identityDimMap(t.DimMap, len(t.TileShape)) {
		return astUnsupported("partition view with a non-identity dim_map")
	}
	return checkViewTile("partition view", t.TileShape, t.View, t.Padding)
}

// checkStridedView admits the strided views the encoder writes: those
// StridedViewType::verify (Types.cpp:1023 at cuda-tile v13.5.0) accepts whose
// dimension map is the identity.
func checkStridedView(t *StridedViewType) error {
	if t == nil || t.View == nil {
		return astUnsupported("nil strided view type")
	}
	if !identityDimMap(t.DimMap, len(t.TileShape)) {
		return astUnsupported("strided view with a non-identity dim_map")
	}
	if err := checkViewTile("strided view", t.TileShape, t.View, t.Padding); err != nil {
		return err
	}
	if len(t.TraversalStrides) != len(t.TileShape) {
		return astUnsupported("strided view tile of rank %d with %d traversal strides", len(t.TileShape), len(t.TraversalStrides))
	}
	for d, s := range t.TraversalStrides {
		if s <= 0 || s > math.MaxInt32 {
			return astUnsupported("strided view traversal strides must be positive and fit in an i32")
		}
		if t.View.ElementType.Kind() == KindFloat4E2M1 && t.View.Strides[d] == 1 && s%2 != 0 {
			return astUnsupported("strided view 4-bit traversal stride %d along unit-stride axis %d is odd", s, d)
		}
	}
	return nil
}

// checkGatherScatterView admits the gather/scatter views that
// GatherScatterViewType::verify (Types.cpp:1168 at cuda-tile v13.5.0) accepts.
func checkGatherScatterView(t *GatherScatterViewType) error {
	if t == nil || t.View == nil {
		return astUnsupported("nil gather/scatter view type")
	}
	if err := checkViewTile("gather/scatter view", t.TileShape, t.View, t.Padding); err != nil {
		return err
	}
	if t.SparseDim < 0 || t.SparseDim >= len(t.TileShape) {
		return astUnsupported("gather/scatter view sparse_dim %d outside a tensor view of rank %d", t.SparseDim, len(t.TileShape))
	}
	if t.View.ElementType.Kind() == KindFloat4E2M1 && t.View.Strides[t.SparseDim] == 1 {
		return astUnsupported("gather/scatter view of f4E2M1FN cannot use unit-stride packing dimension %d as sparse_dim", t.SparseDim)
	}
	return nil
}

// checkViewTile checks what the partition, strided and gather/scatter
// views share (verifyPartitionViewLike, Types.cpp:807 at cuda-tile v13.5.0): a
// tensor view the encoder writes, a tile of its rank whose extents are
// positive powers of two and a padding value that fits its element type.
func checkViewTile(what string, tile []int64, view *TensorViewType, padding string) error {
	if err := checkTensorView(view); err != nil {
		return err
	}
	if len(tile) == 0 || len(tile) != len(view.Shape) {
		return astUnsupported("%s tile of rank %d over a tensor view of rank %d", what, len(tile), len(view.Shape))
	}
	for _, d := range tile {
		if d <= 0 || d > math.MaxInt32 || d&(d-1) != 0 {
			return astUnsupported("%s tile dimensions must be positive powers of two", what)
		}
	}
	if view.ElementType.Kind() == KindFloat4E2M1 {
		// Keep odd packing-dimension tiles such as tile=(2x1) over
		// strides=[16,1] refused per Types.td:632, 868-874, 1121-1124,
		// 1209-1213 at cuda-tile v13.5.0, although verifyPartitionViewLike
		// (Types.cpp:807, 866 calling verifyConcreteTile at
		// Types.cpp:137-155 at cuda-tile v13.5.0) checks only that some
		// tile dimension is even and tileiras 13.5 (V13.5.37) accepts it
		// (tileiras 13.3 V13.3.36 and 13.4 V13.4.59 refuse it).
		for d, stride := range view.Strides {
			if stride == 1 && tile[d]%2 != 0 {
				return astUnsupported("%s 4-bit tile dimension %d along unit-stride axis has odd extent %d", what, d, tile[d])
			}
		}
	}
	switch padding {
	case "", PadZero:
	case PadNegZero, PadNaN, PadPosInf, PadNegInf:
		// verifyPartitionViewLike (Types.cpp:870-887 at cuda-tile v13.5.0)
		// and GatherScatterViewType::verify (Types.cpp:1211-1228 at
		// cuda-tile v13.5.0) check only llvm::isa<FloatType>, which
		// includes f4E2M1FN, f8E4M3FN, f8E5M2, and f8E8M0FNU.
		if !view.ElementType.IsFloat() {
			return astUnsupported("padding value %s on a view of %s, which is not floating-point", padding, view.ElementType)
		}
	default:
		return astUnsupported("unknown padding value %q", padding)
	}
	return checkASTType(NewTile(tile, view.ElementType))
}

// viewType reports whether t is a view type.
func viewType(t Type) bool {
	switch t.(type) {
	case *TensorViewType, *PartitionViewType, *StridedViewType, *GatherScatterViewType:
		return true
	}
	return false
}

// viewPtrAttr returns the classification of the pointer the view t is
// made from, or "" if it has none or t is not a view. The encoder writes
// the loads, stores and atomic reductions of views only through views
// without one; the vendor refuses multicast to them
// (SharedVerifiers.h:391-402 at cuda-tile v13.5.0).
func viewPtrAttr(t Type) string {
	switch v := t.(type) {
	case *TensorViewType:
		if v != nil {
			return v.Attr
		}
	case *PartitionViewType:
		if v != nil && v.View != nil {
			return v.View.Attr
		}
	case *StridedViewType:
		if v != nil && v.View != nil {
			return v.View.Attr
		}
	case *GatherScatterViewType:
		if v != nil && v.View != nil {
			return v.View.Attr
		}
	}
	return ""
}

// accessView reports whether t is a view that a tile is loaded from or
// stored to, and returns the number of its index operands and the type of
// its tiles.
func accessView(t Type) (rank int, tile *TileType, ok bool) {
	switch v := t.(type) {
	case *PartitionViewType:
		if v != nil && v.View != nil {
			return len(v.TileShape), v.TileType(), true
		}
	case *StridedViewType:
		if v != nil && v.View != nil {
			return len(v.TileShape), v.TileType(), true
		}
	case *GatherScatterViewType:
		if v != nil && v.View != nil {
			return len(v.TileShape), v.TileType(), true
		}
	}
	return 0, nil, false
}

// appendInt32s appends vals as the vendor's int32 array: an element count
// as a varint and then that many little-endian int32s.
func appendInt32s[T int32 | int64](b []byte, vals []T) []byte {
	b = appendVarInt(b, uint64(len(vals)))
	for _, v := range vals {
		b = binary.LittleEndian.AppendUint32(b, uint32(v))
	}
	return b
}

// encodePartitionView returns the type table entry of t: the tag, the
// optional-parameter bitfield whose bit 0 says a padding value follows,
// the tile shape, the tensor view's type index, the dimension map written
// out in full and the padding value. Before the unified bitfield of 13.3
// the padding value's presence is a varint ahead of it.
func encodePartitionView(t *PartitionViewType, pool []Type, ver BytecodeVersion) []byte {
	unified := versionAtLeast(ver, unifiedBitfieldVersion)
	pad := slices.Index(paddingValues, t.Padding)
	b := appendVarInt(nil, uint64(KindPartitionView))
	if unified {
		b = appendVarInt(b, uint64(b2u(pad >= 0)))
	}
	b = appendInt32s(b, t.TileShape)
	b = appendVarInt(b, uint64(findTypeIndex(pool, t.View)))
	b = appendInt32s(b, t.dimMap())
	if !unified {
		b = appendVarInt(b, uint64(b2u(pad >= 0)))
	}
	if pad >= 0 {
		b = appendVarInt(b, uint64(pad))
	}
	return b
}

func b2u(b bool) uint {
	if b {
		return 1
	}
	return 0
}

// ints reads an integer array: an element count as a varint and then that
// many little-endian signed integers of width bytes, 4 or 8.
func (c *astCursor) ints(width int) ([]int64, error) {
	count, err := c.uint()
	if err != nil || count > uint64((len(c.data)-c.off)/width) {
		return nil, fmt.Errorf("tileir: invalid integer array length")
	}
	var vals []int64
	for i := uint64(0); i < count; i++ {
		if width == 4 {
			vals = append(vals, int64(int32(binary.LittleEndian.Uint32(c.data[c.off:]))))
		} else {
			vals = append(vals, int64(binary.LittleEndian.Uint64(c.data[c.off:])))
		}
		c.off += width
	}
	return vals, nil
}

// typeRef reads the index of a type already in pool.
func (c *astCursor) typeRef(pool []Type) (Type, error) {
	index, err := c.uint()
	if err != nil || index >= uint64(len(pool)) || pool[index] == nil {
		return nil, fmt.Errorf("tileir: invalid type pool reference")
	}
	return pool[index], nil
}

// decodeTensorView reads the payload of a tensor view's type table entry.
func decodeTensorView(payload []byte, pool []Type, ver BytecodeVersion) (*TensorViewType, error) {
	c := astCursor{data: payload}
	flags, err := c.ptrAttrFlags(ver)
	if err != nil {
		return nil, err
	}
	elem, err := c.typeRef(pool)
	if err != nil {
		return nil, err
	}
	shape, err := c.ints(8)
	if err != nil {
		return nil, err
	}
	strides, err := c.ints(8)
	if err != nil {
		return nil, err
	}
	attr, err := c.ptrAttr(flags, ver)
	if err != nil {
		return nil, err
	}
	if c.off != len(payload) {
		return nil, fmt.Errorf("tileir: trailing tensor view type payload")
	}
	return &TensorViewType{Shape: shape, Strides: strides, ElementType: elem, Attr: attr}, nil
}

// decodePartitionView reads the payload of a partition view's type table
// entry. An identity dimension map decodes as a nil DimMap.
func decodePartitionView(payload []byte, pool []Type, ver BytecodeVersion) (*PartitionViewType, error) {
	c := astCursor{data: payload}
	unified := versionAtLeast(ver, unifiedBitfieldVersion)
	var flags uint64
	var err error
	if unified {
		if flags, err = c.uint(); err != nil {
			return nil, err
		}
	}
	p := new(PartitionViewType)
	if p.TileShape, err = c.ints(4); err != nil {
		return nil, err
	}
	view, err := c.typeRef(pool)
	if err != nil {
		return nil, err
	}
	var ok bool
	if p.View, ok = view.(*TensorViewType); !ok || p.View == nil {
		return nil, fmt.Errorf("tileir: partition view of a type that is not a tensor view")
	}
	dimMap, err := c.ints(4)
	if err != nil {
		return nil, err
	}
	if !unified {
		if flags, err = c.uint(); err != nil {
			return nil, err
		}
	}
	if flags > 1 {
		return nil, fmt.Errorf("tileir: invalid partition view optional parameters")
	}
	if flags == 1 {
		pad, err := c.uint()
		if err != nil || pad >= uint64(len(paddingValues)) {
			return nil, fmt.Errorf("tileir: invalid partition view padding value")
		}
		p.Padding = paddingValues[pad]
	}
	if c.off != len(payload) {
		return nil, fmt.Errorf("tileir: trailing partition view type payload")
	}
	m := make([]int32, len(dimMap))
	for i, d := range dimMap {
		m[i] = int32(d)
	}
	if !identityDimMap(m, len(p.TileShape)) || len(m) != len(p.TileShape) {
		p.DimMap = m
	}
	return p, nil
}

// encodeStridedView returns the type table entry of t: the tag, the
// optional-parameter bitfield whose bit 0 says a padding value follows,
// the tile shape, the traversal strides, the tensor view's type index,
// the dimension map written out in full and the padding value
// (_bytecode/type.py:184).
func encodeStridedView(t *StridedViewType, pool []Type) []byte {
	pad := slices.Index(paddingValues, t.Padding)
	b := appendVarInt(nil, uint64(KindStridedView))
	b = appendVarInt(b, uint64(b2u(pad >= 0)))
	b = appendInt32s(b, t.TileShape)
	b = appendInt32s(b, t.TraversalStrides)
	b = appendVarInt(b, uint64(findTypeIndex(pool, t.View)))
	b = appendInt32s(b, t.dimMap())
	if pad >= 0 {
		b = appendVarInt(b, uint64(pad))
	}
	return b
}

// encodeGatherScatterView returns the type table entry of t: the tag, the
// optional-parameter bitfield whose bit 0 says a padding value follows,
// the tile shape, the tensor view's type index, the sparse dimension and
// the padding value (_bytecode/type.py:168).
func encodeGatherScatterView(t *GatherScatterViewType, pool []Type) []byte {
	pad := slices.Index(paddingValues, t.Padding)
	b := appendVarInt(nil, uint64(KindGatherScatter))
	b = appendVarInt(b, uint64(b2u(pad >= 0)))
	b = appendInt32s(b, t.TileShape)
	b = appendVarInt(b, uint64(findTypeIndex(pool, t.View)))
	b = appendVarInt(b, uint64(t.SparseDim))
	if pad >= 0 {
		b = appendVarInt(b, uint64(pad))
	}
	return b
}

// viewFlags reads the optional-parameter bitfield of a strided or
// gather/scatter view's type table entry.
func (c *astCursor) viewFlags(what string) (hasPadding bool, err error) {
	flags, err := c.uint()
	if err != nil {
		return false, err
	}
	if flags > 1 {
		return false, fmt.Errorf("tileir: invalid %s optional parameters", what)
	}
	return flags == 1, nil
}

// tensorView reads the index of a tensor view type already in pool.
func (c *astCursor) tensorView(pool []Type, what string) (*TensorViewType, error) {
	view, err := c.typeRef(pool)
	if err != nil {
		return nil, err
	}
	tv, ok := view.(*TensorViewType)
	if !ok || tv == nil {
		return nil, fmt.Errorf("tileir: %s of a type that is not a tensor view", what)
	}
	return tv, nil
}

// padding reads a padding value.
func (c *astCursor) padding(what string) (string, error) {
	pad, err := c.uint()
	if err != nil || pad >= uint64(len(paddingValues)) {
		return "", fmt.Errorf("tileir: invalid %s padding value", what)
	}
	return paddingValues[pad], nil
}

// decodeStridedView reads the payload of a strided view's type table
// entry. An identity dimension map decodes as a nil DimMap.
func decodeStridedView(payload []byte, pool []Type) (*StridedViewType, error) {
	const what = "strided view"
	c := astCursor{data: payload}
	hasPadding, err := c.viewFlags(what)
	if err != nil {
		return nil, err
	}
	t := new(StridedViewType)
	if t.TileShape, err = c.ints(4); err != nil {
		return nil, err
	}
	if t.TraversalStrides, err = c.ints(4); err != nil {
		return nil, err
	}
	if t.View, err = c.tensorView(pool, what); err != nil {
		return nil, err
	}
	dimMap, err := c.ints(4)
	if err != nil {
		return nil, err
	}
	if hasPadding {
		if t.Padding, err = c.padding(what); err != nil {
			return nil, err
		}
	}
	if c.off != len(payload) {
		return nil, fmt.Errorf("tileir: trailing %s type payload", what)
	}
	m := make([]int32, len(dimMap))
	for i, d := range dimMap {
		m[i] = int32(d)
	}
	if len(m) != len(t.TileShape) || !identityDimMap(m, len(t.TileShape)) {
		t.DimMap = m
	}
	return t, nil
}

// decodeGatherScatterView reads the payload of a gather/scatter view's
// type table entry.
func decodeGatherScatterView(payload []byte, pool []Type) (*GatherScatterViewType, error) {
	const what = "gather/scatter view"
	c := astCursor{data: payload}
	hasPadding, err := c.viewFlags(what)
	if err != nil {
		return nil, err
	}
	t := new(GatherScatterViewType)
	if t.TileShape, err = c.ints(4); err != nil {
		return nil, err
	}
	if t.View, err = c.tensorView(pool, what); err != nil {
		return nil, err
	}
	dim, err := c.uint()
	if err != nil || dim > math.MaxInt32 {
		return nil, fmt.Errorf("tileir: invalid %s sparse dimension", what)
	}
	t.SparseDim = int(dim)
	if hasPadding {
		if t.Padding, err = c.padding(what); err != nil {
			return nil, err
		}
	}
	if c.off != len(payload) {
		return nil, fmt.Errorf("tileir: trailing %s type payload", what)
	}
	return t, nil
}

// indexTiles reports an error unless types are rank-0 tiles of one
// integer type, as view indices and dynamic extents must be
// (Types.cpp:911, CudaTile.cpp:5441 at cuda-tile v13.5.0).
func indexTiles(what string, types []Type) error {
	for _, t := range types {
		tile, ok := t.(*TileType)
		if !ok || tile == nil || len(tile.Shape) != 0 || tile.ElementType == nil || !tile.ElementType.IsInt() {
			return astUnsupported("%s must be scalar integer tiles", what)
		}
		if !typeEqual(t, types[0]) {
			return astUnsupported("%s must all be of one type", what)
		}
	}
	return nil
}

// tensorViewGroups returns the sizes of the operand groups of
// make_tensor_view: the base pointer, and a dynamic shape and a dynamic
// stride operand for each dynamic extent of the result type.
func tensorViewGroups(result Type, operands []Type) ([]int, error) {
	view, ok := result.(*TensorViewType)
	if !ok || view == nil {
		return nil, astUnsupported("make_tensor_view result must be a tensor view")
	}
	shape, strides := dynamicDims(view.Shape), dynamicDims(view.Strides)
	if len(operands) != 1+shape+strides {
		return nil, astUnsupported("make_tensor_view of %s needs %d dynamic shape and %d dynamic stride operands, got %d operands after the base", view, shape, strides, len(operands)-1)
	}
	return []int{1, shape, strides}, nil
}

func checkMakeTensorView(name string, result Type, operands, returns []Type) error {
	if _, err := tensorViewGroups(result, operands); err != nil {
		return err
	}
	view := result.(*TensorViewType)
	base, ok := operands[0].(*TileType)
	if !ok || base == nil || len(base.Shape) != 0 {
		return astUnsupported("make_tensor_view base must be a scalar pointer")
	}
	ptr, ok := base.ElementType.(*PointerType)
	if !ok || ptr == nil {
		return checkMemoryPointer(base)
	}
	if err := checkASTType(base); err != nil {
		return err
	}
	if !typeEqual(ptr.Pointee, view.ElementType) {
		return astUnsupported("make_tensor_view of %s from a pointer to %s", view, ptr.Pointee)
	}
	// MakeTensorViewOp::verify (CudaTile.cpp:5460-5474 at cuda-tile v13.5.0):
	// the view has the classification of its pointer, or neither has one.
	if ptr.Attr != view.Attr {
		return astUnsupported("make_tensor_view of %s from %s: the classifications differ", view, ptr)
	}
	return indexTiles("dynamic shape and stride operands", operands[1:])
}

func checkMakePartitionView(name string, result Type, operands, returns []Type) error {
	view, ok := result.(*PartitionViewType)
	if !ok || view == nil || len(operands) != 1 {
		return astUnsupported("make_partition_view result must be a partition view of one tensor view")
	}
	if tensor, ok := operands[0].(*TensorViewType); !ok || !typeEqual(tensor, view.View) {
		return astUnsupported("make_partition_view of %s, which is not the view's %s", operands[0], view.View)
	}
	return nil
}

func checkMakeStridedView(name string, result Type, operands, returns []Type) error {
	view, ok := result.(*StridedViewType)
	if !ok || view == nil || len(operands) != 1 {
		return astUnsupported("make_strided_view result must be a strided view of one tensor view")
	}
	if tensor, ok := operands[0].(*TensorViewType); !ok || !typeEqual(tensor, view.View) {
		return astUnsupported("make_strided_view of %s, which is not the view's %s", operands[0], view.View)
	}
	return nil
}

func checkMakeGatherScatterView(name string, result Type, operands, returns []Type) error {
	view, ok := result.(*GatherScatterViewType)
	if !ok || view == nil || len(operands) != 1 {
		return astUnsupported("make_gather_scatter_view result must be a gather/scatter view of one tensor view")
	}
	if tensor, ok := operands[0].(*TensorViewType); !ok || !typeEqual(tensor, view.View) {
		return astUnsupported("make_gather_scatter_view of %s, which is not the view's %s", operands[0], view.View)
	}
	return nil
}

// checkViewShape checks get_tensor_shape of a tensor view and
// get_index_space_shape of a partition view: one scalar integer tile for
// each dimension of the view, all of one type, i32 or i64.
func checkViewShape(name string, result Type, operands, returns []Type) error {
	if len(operands) != 1 {
		return astUnsupported("%s takes one view", name)
	}
	var rank int
	switch v := operands[0].(type) {
	case *TensorViewType:
		if name != "get_tensor_shape" {
			return astUnsupported("%s of %s, which is not a partition view", name, v)
		}
		rank = len(v.Shape)
	case *PartitionViewType:
		if name != "get_index_space_shape" {
			return astUnsupported("%s of %s, which is not a tensor view", name, v)
		}
		rank = len(v.TileShape)
	default:
		return astUnsupported("%s of %s, which is not a view", name, operands[0])
	}
	results := []Type{result}
	if tuple, ok := result.(*FunctionType); ok {
		results = tuple.Results
	}
	if len(results) != rank {
		return astUnsupported("%s of a view of rank %d has %d results", name, rank, len(results))
	}
	for _, t := range results {
		if !scalarMemoryType(t, KindInt32) && !scalarMemoryType(t, KindInt64) {
			return astUnsupported("%s results must be scalar tile<i32> or tile<i64>", name)
		}
		if !typeEqual(t, results[0]) {
			return astUnsupported("%s results must have one type", name)
		}
	}
	return nil
}

// viewAccessGroups returns the groups function of a view load or store,
// whose operands are before plain operands, the view, an index operand
// for each dimension of the view and an optional token.
func viewAccessGroups(before int) func(result Type, operands []Type) ([]int, error) {
	return func(result Type, operands []Type) ([]int, error) {
		if len(operands) <= before {
			return nil, astUnsupported("view access operand arity")
		}
		rank, _, ok := accessView(operands[before])
		if !ok {
			return nil, astUnsupported("view access through %s, which is not a partition, strided or gather/scatter view", operands[before])
		}
		token := len(operands) - before - 1 - rank
		if token != 0 && token != 1 {
			return nil, astUnsupported("view of rank %d needs %d index operands and at most one token, got %d operands after the view", rank, rank, len(operands)-before-1)
		}
		if token == 1 && !astTokenType(operands[len(operands)-1]) {
			return nil, astUnsupported("view access operand after the indices must be a token")
		}
		sizes := make([]int, before, before+3)
		for i := range sizes {
			sizes[i] = 1
		}
		return append(sizes, 1, rank, token), nil
	}
}

// checkViewAccess checks the view, index and tile types of a view load or
// store as verifyViewIndexTileMatch does (SharedVerifiers.h:101 at cuda-tile v13.5.0).
func checkViewAccess(before int, tile Type, operands []Type) error {
	sizes, err := viewAccessGroups(before)(nil, operands)
	if err != nil {
		return err
	}
	if attr := viewPtrAttr(operands[before]); attr != "" {
		return astUnsupported("view access through a view of a %s pointer", attr)
	}
	_, want, _ := accessView(operands[before])
	index := operands[before+1 : before+1+sizes[before+1]]
	if g, ok := operands[before].(*GatherScatterViewType); ok {
		if err := gatherScatterIndices(g, index); err != nil {
			return err
		}
	} else if err := indexTiles("view index operands", index); err != nil {
		return err
	}
	if !typeEqual(tile, want) {
		return astUnsupported("view access of %s through a view of %s", tile, want)
	}
	return nil
}

// gatherScatterIndices checks the index operands of an access through g
// as GatherScatterViewType::verifyIndices does (Types.cpp:1244 at cuda-tile
// v13.5.0): a rank-one integer tile of TileShape[SparseDim] element indices at
// SparseDim and, at every other dimension, a scalar integer tile, all of
// one type.
func gatherScatterIndices(g *GatherScatterViewType, index []Type) error {
	sparse := index[g.SparseDim]
	tile, ok := sparse.(*TileType)
	if !ok || tile == nil || len(tile.Shape) != 1 || tile.ElementType == nil || !tile.ElementType.IsInt() {
		return astUnsupported("gather/scatter index at dimension %d must be a rank-one integer tile", g.SparseDim)
	}
	if n := g.TileShape[g.SparseDim]; tile.Shape[0] != n {
		return astUnsupported("gather/scatter index of %d elements at dimension %d, which the view's tile has %d of", tile.Shape[0], g.SparseDim, n)
	}
	dense := slices.Concat(index[:g.SparseDim], index[g.SparseDim+1:])
	return indexTiles("view index operands other than the gather/scatter index", dense)
}

func checkLoadView(name string, result Type, operands, returns []Type) error {
	tuple, ok := result.(*FunctionType)
	if !ok || tuple == nil || len(tuple.Inputs) != 0 || len(tuple.Results) != 2 || !astTokenType(tuple.Results[1]) {
		return astUnsupported("view load results must be a tile and a token")
	}
	return checkViewAccess(0, tuple.Results[0], operands)
}

func checkStoreView(name string, result Type, operands, returns []Type) error {
	if !astTokenType(result) {
		return astUnsupported("view store result must be a token")
	}
	if len(operands) == 0 {
		return astUnsupported("view access operand arity")
	}
	return checkViewAccess(1, operands[0], operands)
}

// checkViewAttrs refuses the memory orderings other than weak, each of
// which requires a memory scope (CudaTile.cpp:4371-4397 at cuda-tile v13.5.0),
// as the pointer operations do. The scope and the optimization hints have no
// encoding here and are refused where attributes are written and read.
func checkViewAttrs(attrs map[string]string, text string) error {
	if ordering := attrs["memory_ordering_semantics"]; ordering != "weak" {
		return astUnsupported("memory ordering %q of a view access", ordering)
	}
	if scope, ok := attrs["memory_scope"]; ok {
		return astUnsupported("memory scope %q of a weak view access", scope)
	}
	return nil
}

// A boolArray is the value of a dense bool array attribute such as
// inbounds = [false, true].
type boolArray []bool

// parseBoolArray parses the printed form of a dense bool array.
func parseBoolArray(text string) (boolArray, error) {
	elems, err := bracketed(text)
	if err != nil {
		return nil, err
	}
	a := make(boolArray, len(elems))
	for i, e := range elems {
		switch e {
		case "true":
			a[i] = true
		case "false":
		default:
			return nil, fmt.Errorf("%q is not true or false", e)
		}
	}
	return a, nil
}

func (a boolArray) String() string {
	elems := make([]string, len(a))
	for i, b := range a {
		elems[i] = fmt.Sprint(b)
	}
	return "[" + strings.Join(elems, ", ") + "]"
}
