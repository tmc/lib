package tileir

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"strings"
)

// viewOps returns the operations that make tensor views and partition
// views and that load and store tiles through them. The strided and
// gather/scatter views and their types are not encoded.
func viewOps() []astOp {
	return []astOp{
		{name: "make_tensor_view", check: checkMakeTensorView, groups: tensorViewGroups, region: outsideReduce},
		{name: "make_partition_view", check: checkMakePartitionView, region: outsideReduce},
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
// or through a view, or an atomic operation: the operations of the memory
// token chain.
func memoryAccess(name string) bool {
	return memoryOp(name) || viewAccess(name) || atomicOp(name)
}

// paddingValues are the padding values of a view in the order of the
// vendor's PaddingValue enumeration (AttrDefs.td:1150), which is their
// encoding.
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
// TensorViewType::verify (Types.cpp:608) accepts, of an element type that
// a pointer the encoder writes can point to, without a pointer
// classification.
func checkTensorView(t *TensorViewType) error {
	if t == nil {
		return astUnsupported("nil tensor view type")
	}
	elem, ok := t.ElementType.(PrimitiveType)
	if !ok || !memoryElement(elem.kind) || elem.name != elem.kind.String() {
		return astUnsupported("tensor view element type must be a canonical integer or f16, bf16, f32 or f64")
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
	return nil
}

// checkPartitionView admits the partition views the encoder writes:
// those verifyPartitionViewLike (Types.cpp:800-890) accepts whose
// dimension map is the identity.
func checkPartitionView(t *PartitionViewType) error {
	if t == nil || t.View == nil {
		return astUnsupported("nil partition view type")
	}
	if err := checkTensorView(t.View); err != nil {
		return err
	}
	if len(t.TileShape) == 0 || len(t.TileShape) != len(t.View.Shape) {
		return astUnsupported("partition view tile of rank %d over a tensor view of rank %d", len(t.TileShape), len(t.View.Shape))
	}
	for _, d := range t.TileShape {
		if d <= 0 || d > math.MaxInt32 || d&(d-1) != 0 {
			return astUnsupported("partition view tile dimensions must be positive powers of two")
		}
	}
	if !identityDimMap(t.DimMap, len(t.TileShape)) {
		return astUnsupported("partition view with a non-identity dim_map")
	}
	switch t.Padding {
	case "", PadZero:
	case PadNegZero, PadNaN, PadPosInf, PadNegInf:
		if !t.View.ElementType.IsFloat() {
			return astUnsupported("padding value %s on a view of %s, which is not floating-point", t.Padding, t.View.ElementType)
		}
	default:
		return astUnsupported("unknown padding value %q", t.Padding)
	}
	return checkASTType(t.TileType())
}

// viewType reports whether t is a view type.
func viewType(t Type) bool {
	switch t.(type) {
	case *TensorViewType, *PartitionViewType:
		return true
	}
	return false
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
	if hasOptionalParamFlags(ver, ptrAttrSinceVersion) {
		flags, err := c.uint()
		if err != nil {
			return nil, err
		}
		if flags != 0 {
			return nil, astUnsupported("tensor view pointer classification")
		}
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
	if c.off != len(payload) {
		return nil, fmt.Errorf("tileir: trailing tensor view type payload")
	}
	return &TensorViewType{Shape: shape, Strides: strides, ElementType: elem}, nil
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

// indexTiles reports an error unless types are rank-0 tiles of one
// integer type, as view indices and dynamic extents must be
// (Types.cpp:911, CudaTile.cpp:5441).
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
	if err := checkMemoryPointer(base); err != nil {
		return err
	}
	if pointee := base.ElementType.(*PointerType).Pointee; !typeEqual(pointee, view.ElementType) {
		return astUnsupported("make_tensor_view of %s from a pointer to %s", view, pointee)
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
		view, ok := operands[before].(*PartitionViewType)
		if !ok || view == nil {
			return nil, astUnsupported("view access through %s, which is not a partition view", operands[before])
		}
		rank := len(view.TileShape)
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
// store as verifyViewIndexTileMatch does (SharedVerifiers.h:103).
func checkViewAccess(before int, tile Type, operands []Type) error {
	sizes, err := viewAccessGroups(before)(nil, operands)
	if err != nil {
		return err
	}
	view := operands[before].(*PartitionViewType)
	if err := indexTiles("view index operands", operands[before+1:before+1+sizes[before+1]]); err != nil {
		return err
	}
	if want := view.TileType(); !typeEqual(tile, want) {
		return astUnsupported("view access of %s through a view of %s", tile, want)
	}
	return nil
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
// which requires a memory scope (CudaTile.cpp:3956-3984), as the pointer
// operations do. The scope and the optimization hints have no encoding
// here and are refused where attributes are written and read.
func checkViewAttrs(attrs map[string]string, text string) error {
	if ordering := attrs["memory_ordering_semantics"]; ordering != "weak" {
		return astUnsupported("memory ordering %q of a view access", ordering)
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
