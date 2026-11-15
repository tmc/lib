package tileir

import (
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// TypeKind identifies the variant of a Tile IR type.
type TypeKind uint8

const (
	// Primitive integer types (tags 0-4, 22).
	KindInt1  TypeKind = 0
	KindInt8  TypeKind = 1
	KindInt16 TypeKind = 2
	KindInt32 TypeKind = 3
	KindInt64 TypeKind = 4
	KindInt4  TypeKind = 22

	// Floating point types (tags 5-11, 18, 19, 0x82).
	KindFloat16    TypeKind = 5
	KindBFloat16   TypeKind = 6
	KindFloat32    TypeKind = 7
	KindTFloat32   TypeKind = 8
	KindFloat64    TypeKind = 9
	KindFloat8E4M3 TypeKind = 10
	KindFloat8E5M2 TypeKind = 11
	KindFloat8E8M0 TypeKind = 18
	KindFloat4E2M1 TypeKind = 19
	KindFloat8E5M3 TypeKind = 0x82

	// Structural / composite types (tags 12-17, 20-21).
	KindPointer       TypeKind = 12
	KindTile          TypeKind = 13
	KindTensorView    TypeKind = 14
	KindPartitionView TypeKind = 15
	KindFunction      TypeKind = 16
	KindToken         TypeKind = 17
	KindGatherScatter TypeKind = 20
	KindStridedView   TypeKind = 21
)

// String returns a human-readable name for the TypeKind.
func (k TypeKind) String() string {
	switch k {
	case KindInt1:
		return "i1"
	case KindInt4:
		return "i4"
	case KindInt8:
		return "i8"
	case KindInt16:
		return "i16"
	case KindInt32:
		return "i32"
	case KindInt64:
		return "i64"
	case KindFloat16:
		return "f16"
	case KindBFloat16:
		return "bf16"
	case KindFloat32:
		return "f32"
	case KindTFloat32:
		return "tf32"
	case KindFloat64:
		return "f64"
	case KindFloat8E4M3:
		return "f8E4M3FN"
	case KindFloat8E5M2:
		return "f8E5M2"
	case KindFloat8E8M0:
		return "f8E8M0FNU"
	case KindFloat4E2M1:
		return "f4E2M1FN"
	case KindFloat8E5M3:
		return "f8E5M3FNU"
	case KindPointer:
		return "ptr"
	case KindTile:
		return "tile"
	case KindTensorView:
		return "tensor_view"
	case KindPartitionView:
		return "partition_view"
	case KindFunction:
		return "function"
	case KindToken:
		return "token"
	case KindGatherScatter:
		return "gather_scatter_view"
	case KindStridedView:
		return "strided_view"
	default:
		return fmt.Sprintf("unknown(%d)", uint8(k))
	}
}

// Type represents any valid Tile IR data or structural type.
type Type interface {
	Kind() TypeKind
	String() string
	IsTile() bool
	IsNumber() bool
	IsFloat() bool
	IsInt() bool
}

// PrimitiveType represents scalar integer and floating-point types.
type PrimitiveType struct {
	kind TypeKind
	name string
}

func (p PrimitiveType) Kind() TypeKind { return p.kind }
func (p PrimitiveType) String() string { return p.name }
func (p PrimitiveType) IsTile() bool   { return false }
func (p PrimitiveType) IsNumber() bool { return true }
func (p PrimitiveType) IsFloat() bool {
	switch p.kind {
	case KindFloat16, KindBFloat16, KindFloat32, KindTFloat32, KindFloat64,
		KindFloat8E4M3, KindFloat8E5M2, KindFloat8E8M0, KindFloat4E2M1, KindFloat8E5M3:
		return true
	}
	return false
}
func (p PrimitiveType) IsInt() bool {
	switch p.kind {
	case KindInt1, KindInt4, KindInt8, KindInt16, KindInt32, KindInt64:
		return true
	}
	return false
}

// Standard primitive types.
var (
	Int1  = PrimitiveType{kind: KindInt1, name: "i1"}
	Int4  = PrimitiveType{kind: KindInt4, name: "i4"}
	Int8  = PrimitiveType{kind: KindInt8, name: "i8"}
	Int16 = PrimitiveType{kind: KindInt16, name: "i16"}
	Int32 = PrimitiveType{kind: KindInt32, name: "i32"}
	Int64 = PrimitiveType{kind: KindInt64, name: "i64"}

	Float16    = PrimitiveType{kind: KindFloat16, name: "f16"}
	BFloat16   = PrimitiveType{kind: KindBFloat16, name: "bf16"}
	Float32    = PrimitiveType{kind: KindFloat32, name: "f32"}
	TFloat32   = PrimitiveType{kind: KindTFloat32, name: "tf32"}
	Float64    = PrimitiveType{kind: KindFloat64, name: "f64"}
	Float8E4M3 = PrimitiveType{kind: KindFloat8E4M3, name: "f8E4M3FN"}
	Float8E5M2 = PrimitiveType{kind: KindFloat8E5M2, name: "f8E5M2"}
	Float8E8M0 = PrimitiveType{kind: KindFloat8E8M0, name: "f8E8M0FNU"}
	Float4E2M1 = PrimitiveType{kind: KindFloat4E2M1, name: "f4E2M1FN"}
	Float8E5M3 = PrimitiveType{kind: KindFloat8E5M3, name: "f8E5M3FNU"}
)

// PointerType represents a typed global device pointer.
type PointerType struct {
	Pointee Type

	// Attr is the pointer's classification, "none", "unicast" or
	// "multicast", or "" if it has none. "none" and "" are distinct
	// types. See [PtrAttrs].
	Attr string
}

func (p *PointerType) Kind() TypeKind { return KindPointer }
func (p *PointerType) IsTile() bool   { return false }
func (p *PointerType) IsNumber() bool { return false }
func (p *PointerType) IsFloat() bool  { return false }
func (p *PointerType) IsInt() bool    { return false }
func (p *PointerType) String() string {
	if p == nil {
		return "!cuda_tile.ptr<unknown>"
	}
	if p.Attr != "" {
		return fmt.Sprintf("!cuda_tile.ptr<%s, %s>", p.Pointee, ptrAttrText(p.Attr))
	}
	return fmt.Sprintf("!cuda_tile.ptr<%s>", p.Pointee)
}

// TileType represents a statically shaped multidimensional tile.
type TileType struct {
	Shape       []int64
	ElementType Type
}

func (t *TileType) Kind() TypeKind { return KindTile }
func (t *TileType) IsTile() bool   { return true }
func (t *TileType) IsNumber() bool { return false }
func (t *TileType) IsFloat() bool  { return false }
func (t *TileType) IsInt() bool    { return false }

// Rank returns the dimensionality of the tile.
func (t *TileType) Rank() int {
	if t == nil {
		return 0
	}
	return len(t.Shape)
}

// NumElements returns the total element count in the tile, or 1 for rank 0.
func (t *TileType) NumElements() int64 {
	if t == nil || len(t.Shape) == 0 {
		return 1
	}
	total := int64(1)
	for _, dim := range t.Shape {
		total *= dim
	}
	return total
}

func (t *TileType) String() string {
	if t == nil {
		return "!cuda_tile.tile<unknown>"
	}
	if len(t.Shape) == 0 {
		return fmt.Sprintf("!cuda_tile.tile<%s>", t.ElementType)
	}
	var b strings.Builder
	b.WriteString("!cuda_tile.tile<")
	for _, dim := range t.Shape {
		b.WriteString(strconv.FormatInt(dim, 10))
		b.WriteByte('x')
	}
	b.WriteString(t.ElementType.String())
	b.WriteByte('>')
	return b.String()
}

// TokenType represents a synchronization token for ordering asynchronous TMA transfers.
type TokenType struct{}

func (TokenType) Kind() TypeKind { return KindToken }
func (TokenType) String() string { return "!cuda_tile.token" }
func (TokenType) IsTile() bool   { return false }
func (TokenType) IsNumber() bool { return false }
func (TokenType) IsFloat() bool  { return false }
func (TokenType) IsInt() bool    { return false }

// Token is the canonical instance of TokenType.
var Token = TokenType{}

// FunctionType represents a function signature with input parameter types and result types.
type FunctionType struct {
	Inputs  []Type
	Results []Type
}

func (f *FunctionType) Kind() TypeKind { return KindFunction }
func (f *FunctionType) IsTile() bool   { return false }
func (f *FunctionType) IsNumber() bool { return false }
func (f *FunctionType) IsFloat() bool  { return false }
func (f *FunctionType) IsInt() bool    { return false }
func (f *FunctionType) String() string {
	if f == nil {
		return "() -> ()"
	}
	var inStrs []string
	for _, in := range f.Inputs {
		inStrs = append(inStrs, in.String())
	}
	var resStrs []string
	for _, res := range f.Results {
		resStrs = append(resStrs, res.String())
	}
	inPart := strings.Join(inStrs, ", ")
	if len(f.Results) == 0 {
		return fmt.Sprintf("(%s) -> ()", inPart)
	}
	if len(f.Results) == 1 {
		return fmt.Sprintf("(%s) -> %s", inPart, resStrs[0])
	}
	return fmt.Sprintf("(%s) -> (%s)", inPart, strings.Join(resStrs, ", "))
}

// DynamicDim is the shape and stride extent standing for a dynamic ("?")
// dimension. It matches MLIR's ShapedType::kDynamic, which the Tile IR
// bytecode stores verbatim as a little-endian int64.
const DynamicDim int64 = -1 << 63

// TensorViewType models an N-dimensional view into a global memory tensor.
//
// Strides has the same length as Shape when present; a nil Strides encodes as
// an empty stride list, which the assembler accepts only for a rank-0 view.
// Dynamic extents are represented by DynamicDim.
type TensorViewType struct {
	Shape       []int64
	Strides     []int64
	ElementType Type

	// Attr is the classification of the pointer the view is made from,
	// as in [PointerType].
	Attr string
}

func (v *TensorViewType) Kind() TypeKind { return KindTensorView }
func (v *TensorViewType) IsTile() bool   { return false }
func (v *TensorViewType) IsNumber() bool { return false }
func (v *TensorViewType) IsFloat() bool  { return false }
func (v *TensorViewType) IsInt() bool    { return false }
func (v *TensorViewType) String() string {
	if v == nil {
		return "!cuda_tile.tensor_view<unknown>"
	}
	return "!cuda_tile." + v.text()
}

// text returns the type as it is written inside another view type:
// tensor_view<?x16xf32, strides=[?,1]>. A dynamic extent is a "?".
func (v *TensorViewType) text() string {
	var b strings.Builder
	b.WriteString("tensor_view<")
	for _, dim := range v.Shape {
		b.WriteString(dimString(dim))
		b.WriteByte('x')
	}
	b.WriteString(v.ElementType.String())
	if len(v.Strides) > 0 {
		b.WriteString(", strides=[")
		for i, s := range v.Strides {
			if i > 0 {
				b.WriteByte(',')
			}
			b.WriteString(dimString(s))
		}
		b.WriteByte(']')
	}
	if v.Attr != "" {
		b.WriteString(", " + ptrAttrText(v.Attr))
	}
	b.WriteByte('>')
	return b.String()
}

func dimString(d int64) string {
	if d == DynamicDim {
		return "?"
	}
	return strconv.FormatInt(d, 10)
}

// The padding values of a view: what a load reads for the elements of a
// tile that lie outside the tensor view. All but PadZero are for
// floating-point element types only. The empty string is no padding
// value: the elements read are then unspecified.
const (
	PadZero    = "zero"
	PadNegZero = "neg_zero"
	PadNaN     = "nan"
	PadPosInf  = "pos_inf"
	PadNegInf  = "neg_inf"
)

// PartitionViewType is a view of a tensor view as a grid of tiles of
// TileShape that starts at the origin, without gaps or overlap. Tile
// (i, j, ...) holds elements i*TileShape[0] through (i+1)*TileShape[0]-1
// of dimension 0, and so on. A tile at the far edge may reach outside the
// tensor view: a load reads Padding there and a store writes nothing
// there.
//
// DimMap maps each tile dimension to a dimension of the tensor view; nil
// is the identity. The identity is not printed, whichever way it is
// written.
type PartitionViewType struct {
	TileShape []int64
	View      *TensorViewType
	DimMap    []int32
	Padding   string // one of the Pad constants, or ""
}

func (p *PartitionViewType) Kind() TypeKind { return KindPartitionView }
func (p *PartitionViewType) IsTile() bool   { return false }
func (p *PartitionViewType) IsNumber() bool { return false }
func (p *PartitionViewType) IsFloat() bool  { return false }
func (p *PartitionViewType) IsInt() bool    { return false }
func (p *PartitionViewType) String() string {
	if p == nil || p.View == nil {
		return "!cuda_tile.partition_view<unknown>"
	}
	var b strings.Builder
	b.WriteString("!cuda_tile.partition_view<")
	writeViewTile(&b, p.TileShape)
	b.WriteString(", ")
	if p.Padding != "" {
		b.WriteString("padding_value = " + p.Padding + ", ")
	}
	b.WriteString(p.View.text())
	writeDimMap(&b, p.DimMap, len(p.TileShape))
	b.WriteByte('>')
	return b.String()
}

// StridedViewType is a view of a tensor view as tiles of TileShape that
// start at multiples of TraversalStrides: tile (i, j, ...) starts at
// element i*TraversalStrides[0] of dimension 0, and so on. A stride
// larger than the tile leaves gaps between tiles, and a smaller one makes
// them overlap. Its index space has ceil(extent/stride) tiles along each
// dimension, and a tile at the far edge may reach outside the tensor
// view: a load reads Padding there and a store writes nothing there.
//
// DimMap maps each tile dimension to a dimension of the tensor view; nil
// is the identity. The identity is not printed, whichever way it is
// written.
type StridedViewType struct {
	TileShape        []int64
	TraversalStrides []int64
	View             *TensorViewType
	DimMap           []int32
	Padding          string // one of the Pad constants, or ""
}

func (s *StridedViewType) Kind() TypeKind { return KindStridedView }
func (s *StridedViewType) IsTile() bool   { return false }
func (s *StridedViewType) IsNumber() bool { return false }
func (s *StridedViewType) IsFloat() bool  { return false }
func (s *StridedViewType) IsInt() bool    { return false }
func (s *StridedViewType) String() string {
	if s == nil || s.View == nil {
		return "!cuda_tile.strided_view<unknown>"
	}
	var b strings.Builder
	b.WriteString("!cuda_tile.strided_view<")
	writeViewTile(&b, s.TileShape)
	b.WriteString(", traversal_strides=[")
	for i, d := range s.TraversalStrides {
		if i > 0 {
			b.WriteByte(',')
		}
		b.WriteString(strconv.FormatInt(d, 10))
	}
	b.WriteString("], ")
	if s.Padding != "" {
		b.WriteString("padding_value = " + s.Padding + ", ")
	}
	b.WriteString(s.View.text())
	writeDimMap(&b, s.DimMap, len(s.TileShape))
	b.WriteByte('>')
	return b.String()
}

// TileType returns the type of the tiles of the view: TileShape elements
// of the tensor view's element type.
func (s *StridedViewType) TileType() *TileType {
	return NewTile(s.TileShape, s.View.ElementType)
}

// dimMap returns the dimension map of s written out in full.
func (s *StridedViewType) dimMap() []int32 { return fullDimMap(s.DimMap, len(s.TileShape)) }

// GatherScatterViewType is a view of a tensor view in which one
// dimension, SparseDim, is reached by an index for each element of the
// tile and the others by a start offset and a contiguous run of
// TileShape elements. A load or store takes, for each dimension, the
// start offset of that run as a scalar and, for SparseDim, a rank-one
// tile of TileShape[SparseDim] element indices in its place.
//
// An element index outside the tensor view makes a row of padding: a load
// reads Padding for it and a store writes nothing. So does an element of
// a run that reaches outside the tensor view.
type GatherScatterViewType struct {
	TileShape []int64
	View      *TensorViewType
	SparseDim int
	Padding   string // one of the Pad constants, or ""
}

func (g *GatherScatterViewType) Kind() TypeKind { return KindGatherScatter }
func (g *GatherScatterViewType) IsTile() bool   { return false }
func (g *GatherScatterViewType) IsNumber() bool { return false }
func (g *GatherScatterViewType) IsFloat() bool  { return false }
func (g *GatherScatterViewType) IsInt() bool    { return false }
func (g *GatherScatterViewType) String() string {
	if g == nil || g.View == nil {
		return "!cuda_tile.gather_scatter_view<unknown>"
	}
	var b strings.Builder
	b.WriteString("!cuda_tile.gather_scatter_view<")
	writeViewTile(&b, g.TileShape)
	b.WriteString(", ")
	if g.Padding != "" {
		b.WriteString("padding_value = " + g.Padding + ", ")
	}
	b.WriteString(g.View.text())
	b.WriteString(", sparse_dim=" + strconv.Itoa(g.SparseDim) + ">")
	return b.String()
}

// TileType returns the type of the tiles of the view: TileShape elements
// of the tensor view's element type.
func (g *GatherScatterViewType) TileType() *TileType {
	return NewTile(g.TileShape, g.View.ElementType)
}

// writeViewTile writes the tile=(4x2) field of a view type.
func writeViewTile(b *strings.Builder, shape []int64) {
	b.WriteString("tile=(")
	for i, dim := range shape {
		if i > 0 {
			b.WriteByte('x')
		}
		b.WriteString(strconv.FormatInt(dim, 10))
	}
	b.WriteByte(')')
}

// writeDimMap writes the dim_map field of a view type of tile rank rank,
// which an identity map leaves out.
func writeDimMap(b *strings.Builder, m []int32, rank int) {
	if identityDimMap(m, rank) {
		return
	}
	b.WriteString(", dim_map=[")
	for i, d := range m {
		if i > 0 {
			b.WriteString(", ")
		}
		b.WriteString(strconv.Itoa(int(d)))
	}
	b.WriteByte(']')
}

// fullDimMap returns m, or the identity of rank rank if m is nil.
func fullDimMap(m []int32, rank int) []int32 {
	if m != nil {
		return m
	}
	m = make([]int32, rank)
	for i := range m {
		m[i] = int32(i)
	}
	return m
}

// NewTile constructs a new TileType.
func NewTile(shape []int64, elem Type) *TileType {
	cp := make([]int64, len(shape))
	copy(cp, shape)
	return &TileType{Shape: cp, ElementType: elem}
}

// NewPointer constructs a new PointerType.
func NewPointer(pointee Type) *PointerType {
	return &PointerType{Pointee: pointee}
}

// NewFunction constructs a new FunctionType.
func NewFunction(inputs, results []Type) *FunctionType {
	in := make([]Type, len(inputs))
	copy(in, inputs)
	res := make([]Type, len(results))
	copy(res, results)
	return &FunctionType{Inputs: in, Results: res}
}

// ParseType parses a Tile IR textual type specification into a Type.
func ParseType(s string) (Type, error) {
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(s, "!cuda_tile.")

	switch s {
	case "i1":
		return Int1, nil
	case "i4":
		return Int4, nil
	case "i8":
		return Int8, nil
	case "i16":
		return Int16, nil
	case "i32":
		return Int32, nil
	case "i64":
		return Int64, nil
	case "f16":
		return Float16, nil
	case "bf16":
		return BFloat16, nil
	case "f32":
		return Float32, nil
	case "tf32":
		return TFloat32, nil
	case "f64":
		return Float64, nil
	case "f8E4M3FN", "f8e4m3fn", "fp8", "fp8_e4m3", "e4m3", "e4m3fn":
		return Float8E4M3, nil
	case "f8E5M2", "f8e5m2", "fp8_e5m2", "e5m2":
		return Float8E5M2, nil
	case "f8E8M0FNU", "f8e8m0fnu", "fp8_e8m0", "e8m0":
		return Float8E8M0, nil
	case "f4E2M1FN", "f4e2m1fn", "f4", "fp4", "e2m1", "f4e2m1":
		return Float4E2M1, nil
	case "f8E5M3FNU", "f8e5m3fnu", "fp8_e5m3", "e5m3":
		return Float8E5M3, nil
	case "token":
		return Token, nil
	case "none", "()":
		return NewFunction(nil, nil), nil
	}

	if strings.HasPrefix(s, "tile<") && strings.HasSuffix(s, ">") {
		inner := s[5 : len(s)-1]
		return parseTileTypeString(inner)
	}

	if strings.HasPrefix(s, "ptr<") && strings.HasSuffix(s, ">") {
		inner := s[4 : len(s)-1]
		parts := strings.Split(inner, ",")
		pointee, err := ParseType(strings.TrimSpace(parts[0]))
		if err != nil {
			return nil, fmt.Errorf("invalid pointer target %q: %w", parts[0], err)
		}
		if len(parts) > 2 {
			return nil, fmt.Errorf("invalid pointer type %q", s)
		}
		var attr string
		if len(parts) > 1 {
			if attr, err = parsePtrAttr(parts[1]); err != nil {
				return nil, err
			}
		}
		return &PointerType{Pointee: pointee, Attr: attr}, nil
	}

	if strings.HasPrefix(s, "tensor_view<") && strings.HasSuffix(s, ">") {
		return parseTensorView(s[len("tensor_view<") : len(s)-1])
	}

	if strings.HasPrefix(s, "partition_view<") && strings.HasSuffix(s, ">") {
		return parsePartitionView(s[len("partition_view<") : len(s)-1])
	}

	if strings.HasPrefix(s, "strided_view<") && strings.HasSuffix(s, ">") {
		return parseStridedView(s[len("strided_view<") : len(s)-1])
	}

	if strings.HasPrefix(s, "gather_scatter_view<") && strings.HasSuffix(s, ">") {
		return parseGatherScatterView(s[len("gather_scatter_view<") : len(s)-1])
	}

	if strings.Contains(s, "->") {
		arrowIdx := strings.Index(s, "->")
		inPart := strings.TrimSpace(s[:arrowIdx])
		resPart := strings.TrimSpace(s[arrowIdx+2:])

		inPart = strings.TrimPrefix(inPart, "(")
		inPart = strings.TrimSuffix(inPart, ")")
		var inputs []Type
		for _, inStr := range SplitOperands(inPart) {
			inStr = strings.TrimSpace(inStr)
			if inStr != "" {
				inType, err := ParseType(inStr)
				if err != nil {
					return nil, err
				}
				inputs = append(inputs, inType)
			}
		}

		resPart = strings.TrimPrefix(resPart, "(")
		resPart = strings.TrimSuffix(resPart, ")")
		var results []Type
		for _, resStr := range SplitOperands(resPart) {
			resStr = strings.TrimSpace(resStr)
			if resStr != "" {
				resType, err := ParseType(resStr)
				if err != nil {
					return nil, err
				}
				results = append(results, resType)
			}
		}
		return NewFunction(inputs, results), nil
	}

	return nil, fmt.Errorf("unrecognized tileir type: %q", s)
}

func parseTileTypeString(s string) (*TileType, error) {
	// Look for dimension separator 'x'
	parts := strings.Split(s, "x")
	if len(parts) == 1 {
		elem, err := ParseType(parts[0])
		if err != nil {
			return nil, err
		}
		return &TileType{Shape: nil, ElementType: elem}, nil
	}

	var shape []int64
	for i := 0; i < len(parts)-1; i++ {
		dim, err := strconv.ParseInt(parts[i], 10, 64)
		if err != nil {
			// In case the element type itself had an 'x' (nested), handle fallback
			elem, errElem := ParseType(strings.Join(parts[i:], "x"))
			if errElem == nil {
				return &TileType{Shape: shape, ElementType: elem}, nil
			}
			return nil, fmt.Errorf("invalid tile dimension %q: %w", parts[i], err)
		}
		shape = append(shape, dim)
	}
	elem, err := ParseType(parts[len(parts)-1])
	if err != nil {
		return nil, err
	}
	return &TileType{Shape: shape, ElementType: elem}, nil
}

// identityDimMap reports whether m maps each of rank tile dimensions to
// the tensor view dimension of the same number, as a nil map does.
func identityDimMap(m []int32, rank int) bool {
	if m == nil {
		return true
	}
	if len(m) != rank {
		return false
	}
	for i, d := range m {
		if int(d) != i {
			return false
		}
	}
	return true
}

// parseTensorView parses the text between the angle brackets of a
// tensor_view type: a shape and element type such as ?x16xf32, and then
// an optional strides=[?,1].
func parseTensorView(s string) (*TensorViewType, error) {
	fields := SplitOperands(s)
	v := new(TensorViewType)
	if n := len(fields); n > 1 && strings.HasPrefix(strings.TrimSpace(fields[n-1]), "#") {
		attr, err := parsePtrAttr(fields[n-1])
		if err != nil {
			return nil, err
		}
		v.Attr, fields = attr, fields[:n-1]
	}
	if len(fields) == 0 || len(fields) > 2 {
		return nil, fmt.Errorf("invalid tensor view %q", s)
	}
	parts := strings.Split(strings.TrimSpace(fields[0]), "x")
	for len(parts) > 1 {
		dim, err := parseDim(parts[0])
		if err != nil {
			break // the element type has an x in it
		}
		v.Shape = append(v.Shape, dim)
		parts = parts[1:]
	}
	elem, err := ParseType(strings.Join(parts, "x"))
	if err != nil {
		return nil, fmt.Errorf("invalid tensor view element type: %w", err)
	}
	v.ElementType = elem
	if len(fields) == 1 {
		return v, nil
	}
	list, ok := keyed(fields[1], "strides")
	if !ok {
		return nil, fmt.Errorf("invalid tensor view field %q", strings.TrimSpace(fields[1]))
	}
	elems, err := bracketed(list)
	if err != nil {
		return nil, fmt.Errorf("invalid tensor view strides: %w", err)
	}
	for _, e := range elems {
		stride, err := parseDim(e)
		if err != nil {
			return nil, fmt.Errorf("invalid tensor view stride %q: %w", e, err)
		}
		v.Strides = append(v.Strides, stride)
	}
	return v, nil
}

// parsePartitionView parses the text between the angle brackets of a
// partition_view type: tile=(4x2), an optional padding_value = zero, a
// tensor_view<...> and an optional dim_map=[1, 0]. An identity dim_map
// parses as a nil DimMap.
func parsePartitionView(s string) (*PartitionViewType, error) {
	f, err := newViewFields("partition view", s)
	if err != nil {
		return nil, err
	}
	p := new(PartitionViewType)
	if p.TileShape, err = f.tile(); err != nil {
		return nil, err
	}
	if p.Padding, err = f.padding(); err != nil {
		return nil, err
	}
	if p.View, err = f.tensorView(); err != nil {
		return nil, err
	}
	if p.DimMap, err = f.dimMap(len(p.TileShape)); err != nil {
		return nil, err
	}
	return p, f.end()
}

// parseStridedView parses the text between the angle brackets of a
// strided_view type: tile=(4x2), traversal_strides=[4,3], an optional
// padding_value = zero, a tensor_view<...> and an optional
// dim_map=[1, 0].
func parseStridedView(s string) (*StridedViewType, error) {
	f, err := newViewFields("strided view", s)
	if err != nil {
		return nil, err
	}
	v := new(StridedViewType)
	if v.TileShape, err = f.tile(); err != nil {
		return nil, err
	}
	list, ok := f.next("traversal_strides")
	if !ok {
		return nil, fmt.Errorf("strided view %q has no traversal_strides=[...] after its tile", s)
	}
	if v.TraversalStrides, err = parseDims(list); err != nil {
		return nil, fmt.Errorf("invalid strided view traversal strides: %w", err)
	}
	if v.Padding, err = f.padding(); err != nil {
		return nil, err
	}
	if v.View, err = f.tensorView(); err != nil {
		return nil, err
	}
	if v.DimMap, err = f.dimMap(len(v.TileShape)); err != nil {
		return nil, err
	}
	return v, f.end()
}

// parseGatherScatterView parses the text between the angle brackets of a
// gather_scatter_view type: tile=(4x4), an optional padding_value =
// zero, a tensor_view<...> and sparse_dim=0.
func parseGatherScatterView(s string) (*GatherScatterViewType, error) {
	f, err := newViewFields("gather/scatter view", s)
	if err != nil {
		return nil, err
	}
	g := new(GatherScatterViewType)
	if g.TileShape, err = f.tile(); err != nil {
		return nil, err
	}
	if g.Padding, err = f.padding(); err != nil {
		return nil, err
	}
	if g.View, err = f.tensorView(); err != nil {
		return nil, err
	}
	dim, ok := f.next("sparse_dim")
	if !ok {
		return nil, fmt.Errorf("gather/scatter view %q has no sparse_dim after its tensor view", s)
	}
	if g.SparseDim, err = strconv.Atoi(dim); err != nil || g.SparseDim < 0 {
		return nil, fmt.Errorf("invalid gather/scatter view sparse_dim %q", dim)
	}
	return g, f.end()
}

// viewFields reads the comma-separated fields of a view type in order.
type viewFields struct {
	what   string // the kind of view, for errors
	text   string
	fields []string
}

func newViewFields(what, s string) (*viewFields, error) {
	f := &viewFields{what: what, text: s, fields: SplitOperands(s)}
	for i := range f.fields {
		f.fields[i] = strings.TrimSpace(f.fields[i])
	}
	return f, nil
}

// next consumes the next field if it is key=value and returns the value.
func (f *viewFields) next(key string) (string, bool) {
	if len(f.fields) == 0 {
		return "", false
	}
	v, ok := keyed(f.fields[0], key)
	if ok {
		f.fields = f.fields[1:]
	}
	return v, ok
}

// end returns an error if a field is left.
func (f *viewFields) end() error {
	if len(f.fields) != 0 {
		return fmt.Errorf("invalid %s field %q", f.what, f.fields[0])
	}
	return nil
}

func (f *viewFields) tile() ([]int64, error) {
	tile, ok := f.next("tile")
	if !ok || !strings.HasPrefix(tile, "(") || !strings.HasSuffix(tile, ")") {
		return nil, fmt.Errorf("%s %q does not start with tile=(...)", f.what, f.text)
	}
	var shape []int64
	for _, d := range strings.Split(tile[1:len(tile)-1], "x") {
		dim, err := strconv.ParseInt(strings.TrimSpace(d), 10, 64)
		if err != nil {
			return nil, fmt.Errorf("invalid %s tile dimension %q: %w", f.what, d, err)
		}
		shape = append(shape, dim)
	}
	return shape, nil
}

func (f *viewFields) padding() (string, error) {
	pad, ok := f.next("padding_value")
	if !ok {
		return "", nil
	}
	switch pad {
	case PadZero, PadNegZero, PadNaN, PadPosInf, PadNegInf:
		return pad, nil
	}
	return "", fmt.Errorf("invalid %s padding value %q", f.what, pad)
}

func (f *viewFields) tensorView() (*TensorViewType, error) {
	if len(f.fields) == 0 || !strings.HasPrefix(f.fields[0], "tensor_view<") || !strings.HasSuffix(f.fields[0], ">") {
		return nil, fmt.Errorf("%s %q has no tensor view", f.what, f.text)
	}
	text := f.fields[0]
	f.fields = f.fields[1:]
	return parseTensorView(text[len("tensor_view<") : len(text)-1])
}

// dimMap reads an optional dim_map of a view of tile rank rank. An
// identity map is a nil one.
func (f *viewFields) dimMap(rank int) ([]int32, error) {
	list, ok := f.next("dim_map")
	if !ok {
		return nil, nil
	}
	elems, err := bracketed(list)
	if err != nil {
		return nil, fmt.Errorf("invalid %s dim_map: %w", f.what, err)
	}
	m := make([]int32, 0, len(elems))
	for _, e := range elems {
		d, err := strconv.ParseInt(e, 10, 32)
		if err != nil {
			return nil, fmt.Errorf("invalid %s dim_map entry %q: %w", f.what, e, err)
		}
		m = append(m, int32(d))
	}
	if identityDimMap(m, rank) {
		return nil, nil
	}
	return m, nil
}

// parseDims parses a bracketed list of numbers.
func parseDims(list string) ([]int64, error) {
	elems, err := bracketed(list)
	if err != nil {
		return nil, err
	}
	dims := make([]int64, 0, len(elems))
	for _, e := range elems {
		d, err := strconv.ParseInt(e, 10, 64)
		if err != nil {
			return nil, fmt.Errorf("%q is not a number", e)
		}
		dims = append(dims, d)
	}
	return dims, nil
}

// parseDim parses one shape or stride extent: a decimal number, or "?"
// for DynamicDim.
func parseDim(s string) (int64, error) {
	s = strings.TrimSpace(s)
	if s == "?" {
		return DynamicDim, nil
	}
	return strconv.ParseInt(s, 10, 64)
}

// keyed returns the value of a "key = value" field, with or without
// spaces around the equals sign.
func keyed(field, key string) (string, bool) {
	k, v, ok := strings.Cut(field, "=")
	if !ok || strings.TrimSpace(k) != key {
		return "", false
	}
	return strings.TrimSpace(v), true
}

// bracketed returns the trimmed elements of a comma-separated list in
// square brackets. An empty list has no elements.
func bracketed(s string) ([]string, error) {
	if !strings.HasPrefix(s, "[") || !strings.HasSuffix(s, "]") {
		return nil, fmt.Errorf("%q is not a bracketed list", s)
	}
	s = strings.TrimSpace(s[1 : len(s)-1])
	if s == "" {
		return nil, nil
	}
	elems := strings.Split(s, ",")
	for i := range elems {
		elems[i] = strings.TrimSpace(elems[i])
	}
	return elems, nil
}

// PtrAttrs are the pointer classifications in the order of the vendor's
// PtrAttr enumeration (AttrDefs.td:22-27), which is their encoding:
// none, an ordinary local pointer, from Tile IR 13.4, and unicast and
// multicast, which need an NVLink fabric, from 13.5.
var PtrAttrs = []string{"none", "unicast", "multicast"}

// ptrAttrSince returns the first bytecode version with the pointer
// classification attr.
func ptrAttrSince(attr string) BytecodeVersion {
	if attr == "none" {
		return ptrAttrSinceVersion
	}
	return BytecodeVersion{Major: 13, Minor: 5}
}

// ptrAttrText returns the attribute that spells the classification attr:
// #cuda_tile.ptr_attr<multicast>.
func ptrAttrText(attr string) string { return "#cuda_tile.ptr_attr<" + attr + ">" }

// parsePtrAttr parses #cuda_tile.ptr_attr<multicast> and returns
// "multicast".
func parsePtrAttr(s string) (string, error) {
	s = strings.TrimSpace(s)
	attr, ok := strings.CutPrefix(s, "#cuda_tile.ptr_attr<")
	if attr, ok2 := strings.CutSuffix(attr, ">"); ok && ok2 && slices.Contains(PtrAttrs, attr) {
		return attr, nil
	}
	return "", fmt.Errorf("invalid pointer classification %q", s)
}
