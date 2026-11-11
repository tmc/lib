package tileir

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// reduceRegionOps returns the reductions.
func reduceRegionOps() []astRegionOp {
	return []astRegionOp{
		{name: "cuda_tile.reduce", term: "cuda_tile.yield", pure: true, encode: encodeReduce, decode: decodeReduce},
	}
}

// Attribute tags of self-contained attributes, such as the elements of
// reduce's identities array (include/cuda_tile/Dialect/CudaTile/IR/BytecodeAttrOpcodes.td:43-44).
const (
	attrTagInteger = 1
	attrTagFloat   = 2
)

// reduceTypes checks the operand and result types of cuda_tile.reduce
// along dim and returns its block argument types, the types yield must
// carry and the element type of each operand. Operands share one shape,
// each result drops dim (ReduceOp::inferReturnTypes, CudaTile.cpp:6118-6137),
// and the block takes a pair of rank-0 tiles per operand
// (verifyAggregateOpRegions, CudaTile.cpp:5921-6025).
func reduceTypes(operands, results []Type, dim uint64) (args, carried, elems []Type, err error) {
	if len(operands) == 0 || len(results) != len(operands) {
		return nil, nil, nil, astUnsupported("cuda_tile.reduce has %d operands and %d results", len(operands), len(results))
	}
	var shape []int64
	for i, t := range operands {
		if err := carriedType(t); err != nil {
			return nil, nil, nil, err
		}
		tile := t.(*TileType)
		if i == 0 {
			shape = tile.Shape
			if dim >= uint64(len(shape)) {
				return nil, nil, nil, astUnsupported("cuda_tile.reduce dim %d out of range for rank %d", dim, len(shape))
			}
		} else if !sameASTShape(tile, operands[0].(*TileType)) {
			return nil, nil, nil, astUnsupported("cuda_tile.reduce operands differ in shape")
		}
		var reduced []int64
		for d, n := range shape {
			if uint64(d) != dim {
				reduced = append(reduced, n)
			}
		}
		if !typeEqual(results[i], NewTile(reduced, tile.ElementType)) {
			return nil, nil, nil, astUnsupported("cuda_tile.reduce result %d has type %s", i, results[i])
		}
		scalar := NewTile(nil, tile.ElementType)
		args = append(args, scalar, scalar)
		carried = append(carried, scalar)
		elems = append(elems, tile.ElementType)
	}
	return args, carried, elems, nil
}

// encodeReduce appends reduce's dim, an I32Attr written as a varint, and
// identities, an ArrayAttr written as a count and one self-contained
// attribute per element (BytecodeWriter.cpp:1234-1296, 1403-1418).
func encodeReduce(e *astEncoder, body []byte, spec opSpec, attrs map[string]string, operands, results []Type) ([]byte, []Type, []Type, error) {
	for name := range attrs {
		if name != "dim" && name != "identities" {
			return nil, nil, nil, astUnsupported("unknown attribute %q", name)
		}
	}
	dimText, ok := attrs["dim"]
	if !ok {
		return nil, nil, nil, astUnsupported("missing attribute dim")
	}
	dim, err := strconv.ParseUint(dimText, 10, 31)
	if err != nil {
		return nil, nil, nil, astUnsupported("invalid dim %q", dimText)
	}
	args, carried, elems, err := reduceTypes(operands, results, dim)
	if err != nil {
		return nil, nil, nil, err
	}
	text, ok := attrs["identities"]
	if !ok || !strings.HasPrefix(text, "[") || !strings.HasSuffix(text, "]") {
		return nil, nil, nil, astUnsupported("missing or malformed attribute identities")
	}
	var parts []string
	if inner := strings.TrimSpace(text[1 : len(text)-1]); inner != "" {
		parts = SplitOperands(inner)
	}
	if len(parts) != len(elems) {
		return nil, nil, nil, astUnsupported("identities has %d values, want %d", len(parts), len(elems))
	}
	body = appendVarInt(body, dim)
	body = appendVarInt(body, uint64(len(parts)))
	for i, part := range parts {
		body, err = e.identity(body, strings.TrimSpace(part), elems[i])
		if err != nil {
			return nil, nil, nil, err
		}
	}
	return body, args, carried, nil
}

// identity appends one identity "value : type" as a self-contained
// attribute: a FloatAttr is its tag, its type index and its bits as an
// APInt, a zigzag varint up to 64 bits (BytecodeWriter.cpp:219-240,
// 1245-1255, 104-106); an IntegerAttr is its tag, its type index and its
// zero-extended value as a varint (BytecodeWriter.cpp:1234-1244).
func (e *astEncoder) identity(body []byte, text string, elem Type) ([]byte, error) {
	value, typText, ok := strings.Cut(text, ":")
	value, typText = strings.TrimSpace(value), strings.TrimSpace(typText)
	t, err := ParseType(typText)
	if !ok || err != nil || !typeEqual(t, elem) {
		return nil, astUnsupported("identity %q must have type %s", text, elem)
	}
	bits, err := identityBits(value, elem.Kind())
	if err != nil {
		return nil, err
	}
	switch k := elem.Kind(); {
	case k == KindFloat32 || k == KindFloat64:
		body = appendVarInt(body, attrTagFloat)
		body = appendVarInt(body, uint64(registerType(&e.bm.Types, elem)))
		return appendVarInt(body, bits<<1^uint64(int64(bits)>>63)), nil
	default:
		body = appendVarInt(body, attrTagInteger)
		body = appendVarInt(body, uint64(registerType(&e.bm.Types, elem)))
		return appendVarInt(body, bits), nil
	}
}

// identityBits returns the bits of an identity value of kind k: a decimal
// or hexadecimal number, or for floats "0x" followed by the bits.
func identityBits(value string, k TypeKind) (uint64, error) {
	switch k {
	case KindFloat32, KindFloat64:
		width := 32
		if k == KindFloat64 {
			width = 64
		}
		if strings.HasPrefix(value, "0x") {
			bits, err := strconv.ParseUint(value[2:], 16, width)
			if err != nil {
				return 0, astUnsupported("identity %q: %v", value, err)
			}
			return bits, nil
		}
		f, err := strconv.ParseFloat(value, width)
		if err != nil {
			return 0, astUnsupported("identity %q: %v", value, err)
		}
		if k == KindFloat32 {
			return uint64(math.Float32bits(float32(f))), nil
		}
		return math.Float64bits(f), nil
	case KindInt32, KindInt64:
		width := 32
		if k == KindInt64 {
			width = 64
		}
		v, err := strconv.ParseInt(value, 0, width)
		if err != nil {
			return 0, astUnsupported("identity %q: %v", value, err)
		}
		if width == 32 {
			return uint64(uint32(v)), nil
		}
		return uint64(v), nil
	}
	return 0, astUnsupported("identity element type %v", k)
}

// formatIdentity prints identity bits of type elem as identityBits reads
// them back.
func formatIdentity(bits uint64, elem Type) string {
	switch elem.Kind() {
	case KindFloat32:
		f := math.Float32frombits(uint32(bits))
		if f != f {
			return fmt.Sprintf("0x%08X : %s", bits, elem)
		}
		return strconv.FormatFloat(float64(f), 'e', -1, 32) + " : " + elem.String()
	case KindFloat64:
		f := math.Float64frombits(bits)
		if math.IsNaN(f) {
			return fmt.Sprintf("0x%016X : %s", bits, elem)
		}
		return strconv.FormatFloat(f, 'e', -1, 64) + " : " + elem.String()
	case KindInt32:
		return strconv.FormatInt(int64(int32(bits)), 10) + " : " + elem.String()
	}
	return strconv.FormatInt(int64(bits), 10) + " : " + elem.String()
}

// decodeReduce reads the attributes and operands of cuda_tile.reduce into
// op.
func decodeReduce(d *astDecoder, op *Operation, spec opSpec, results []Type) (args, carried []Type, err error) {
	c := &d.c
	dim, err := c.uint()
	if err != nil || dim > math.MaxInt32 {
		return nil, nil, fmt.Errorf("tileir: invalid reduce dim")
	}
	type identity struct {
		tag, typ, bits uint64
	}
	count, err := c.uint()
	if err != nil || count > uint64(len(c.data)-c.off) {
		return nil, nil, fmt.Errorf("tileir: invalid identities count")
	}
	var ids []identity
	for range count {
		var id identity
		for _, p := range []*uint64{&id.tag, &id.typ, &id.bits} {
			if *p, err = c.uint(); err != nil {
				return nil, nil, err
			}
		}
		ids = append(ids, id)
	}
	count, err = c.uint()
	if err != nil {
		return nil, nil, err
	}
	var operands, elems []Type
	if op.Operands, operands, err = d.operands(count); err != nil {
		return nil, nil, err
	}
	if args, carried, elems, err = reduceTypes(operands, results, dim); err != nil {
		return nil, nil, err
	}
	if len(ids) != len(elems) {
		return nil, nil, fmt.Errorf("tileir: reduce has %d identities, want %d", len(ids), len(elems))
	}
	var texts []string
	for i, id := range ids {
		elem := elems[i]
		isFloat := elem.Kind() == KindFloat32 || elem.Kind() == KindFloat64
		want := uint64(attrTagInteger)
		if isFloat {
			want = attrTagFloat
		}
		if id.tag != want || id.typ >= uint64(len(d.types)) || !typeEqual(d.types[id.typ], elem) {
			return nil, nil, fmt.Errorf("tileir: reduce identity %d does not have type %s", i, elem)
		}
		bits := id.bits
		if isFloat {
			bits = bits>>1 ^ -(bits & 1)
		}
		width := 64
		switch elem.Kind() {
		case KindFloat32, KindInt32:
			width = 32
		case KindFloat64, KindInt64:
		default:
			return nil, nil, astUnsupported("identity element type %s", elem)
		}
		if width < 64 && bits>>width != 0 {
			return nil, nil, fmt.Errorf("tileir: reduce identity %d does not fit %s", i, elem)
		}
		texts = append(texts, formatIdentity(bits, elem))
	}
	op.Attributes = fmt.Sprintf("{dim = %d, identities = [%s]}", dim, strings.Join(texts, ", "))
	return args, carried, nil
}
