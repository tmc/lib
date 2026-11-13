package tileir

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// reduceRegionOps returns the reductions and the scans.
func reduceRegionOps() []astRegionOp {
	return []astRegionOp{
		{name: "cuda_tile.reduce", term: "cuda_tile.yield", pure: true, encode: encodeReduce, decode: decodeReduce},
		{name: "cuda_tile.scan", term: "cuda_tile.yield", pure: true, encode: encodeScan, decode: decodeScan},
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
	return aggregateTypes("cuda_tile.reduce", operands, results, dim)
}

// scanTypes is reduceTypes for cuda_tile.scan, whose one result has the
// type of its one operand (ScanOp::inferReturnTypes; Ops.td:4653 restricts
// a scan to a single tile).
func scanTypes(operands, results []Type, dim uint64) (args, carried, elems []Type, err error) {
	if len(operands) != 1 {
		return nil, nil, nil, astUnsupported("cuda_tile.scan has %d operands, want 1", len(operands))
	}
	return aggregateTypes("cuda_tile.scan", operands, results, dim)
}

// aggregateTypes is the check that cuda_tile.reduce and cuda_tile.scan,
// the operation named name, share: a reduce drops dim from each result
// and a scan keeps it.
func aggregateTypes(name string, operands, results []Type, dim uint64) (args, carried, elems []Type, err error) {
	if len(operands) == 0 || len(results) != len(operands) {
		return nil, nil, nil, astUnsupported("%s has %d operands and %d results", name, len(operands), len(results))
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
				return nil, nil, nil, astUnsupported("%s dim %d out of range for rank %d", name, dim, len(shape))
			}
		} else if !sameASTShape(tile, operands[0].(*TileType)) {
			return nil, nil, nil, astUnsupported("%s operands differ in shape", name)
		}
		var reduced []int64
		for d, n := range shape {
			if uint64(d) != dim || name == "cuda_tile.scan" {
				reduced = append(reduced, n)
			}
		}
		if !typeEqual(results[i], NewTile(reduced, tile.ElementType)) {
			return nil, nil, nil, astUnsupported("%s result %d has type %s", name, i, results[i])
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
	return e.aggregate(body, attrs, operands, results, false)
}

// encodeScan appends scan's dim, its reverse, a BoolAttr written as one
// byte, and its identities, as encodeReduce does.
func encodeScan(e *astEncoder, body []byte, spec opSpec, attrs map[string]string, operands, results []Type) ([]byte, []Type, []Type, error) {
	return e.aggregate(body, attrs, operands, results, true)
}

// aggregate appends the attributes of a reduce, or of a scan if scan.
func (e *astEncoder) aggregate(body []byte, attrs map[string]string, operands, results []Type, scan bool) ([]byte, []Type, []Type, error) {
	for name := range attrs {
		if name != "dim" && name != "identities" && !(scan && name == "reverse") {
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
	types := reduceTypes
	if scan {
		types = scanTypes
	}
	args, carried, elems, err := types(operands, results, dim)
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
	if scan {
		switch attrs["reverse"] {
		case "false":
			body = append(body, 0)
		case "true":
			body = append(body, 1)
		default:
			return nil, nil, nil, astUnsupported("missing or invalid attribute reverse")
		}
	}
	body = appendVarInt(body, uint64(len(parts)))
	for i, part := range parts {
		body, err = e.identity(body, strings.TrimSpace(part), elems[i])
		if err != nil {
			return nil, nil, nil, err
		}
	}
	return body, args, carried, nil
}

// identityWidth returns the width in bits of an identity of the element
// kind k and whether it is a FloatAttr, or 0 if the encoder writes no
// identity of that kind: the element types are the integers i8 to i64
// and the floating-point types f16, bf16, f32 and f64.
func identityWidth(k TypeKind) (width int, float bool) {
	switch k {
	case KindInt8:
		return 8, false
	case KindInt16:
		return 16, false
	case KindInt32:
		return 32, false
	case KindInt64:
		return 64, false
	case KindFloat16, KindBFloat16:
		return 16, true
	case KindFloat32:
		return 32, true
	case KindFloat64:
		return 64, true
	}
	return 0, false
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
	if _, float := identityWidth(elem.Kind()); float {
		body = appendVarInt(body, attrTagFloat)
		body = appendVarInt(body, uint64(registerType(&e.bm.Types, elem)))
		return appendVarInt(body, bits<<1^uint64(int64(bits)>>63)), nil
	}
	body = appendVarInt(body, attrTagInteger)
	body = appendVarInt(body, uint64(registerType(&e.bm.Types, elem)))
	return appendVarInt(body, bits), nil
}

// identityBits returns the bits of an identity value of kind k: for an
// integer a decimal or hexadecimal number, and for a floating-point type
// "0x" followed by the bits or, for f32 and f64, a decimal number. An
// identity of f16 or bf16 is written as its bits only.
func identityBits(value string, k TypeKind) (uint64, error) {
	width, float := identityWidth(k)
	switch {
	case width == 0:
		return 0, astUnsupported("identity element type %v", k)
	case float && strings.HasPrefix(value, "0x"):
		bits, err := strconv.ParseUint(value[2:], 16, width)
		if err != nil {
			return 0, astUnsupported("identity %q: %v", value, err)
		}
		return bits, nil
	case float && width == 16:
		return 0, astUnsupported("identity %q of a 16-bit floating-point type must be written as its bits", value)
	case float:
		f, err := strconv.ParseFloat(value, width)
		if err != nil {
			return 0, astUnsupported("identity %q: %v", value, err)
		}
		if width == 32 {
			return uint64(math.Float32bits(float32(f))), nil
		}
		return math.Float64bits(f), nil
	}
	v, err := strconv.ParseInt(value, 0, width)
	if err != nil {
		return 0, astUnsupported("identity %q: %v", value, err)
	}
	return uint64(v) & (1<<width - 1), nil
}

// FormatIdentity returns the identity with the encoding bits of an
// operand of cuda_tile.reduce or cuda_tile.scan with elements of type
// elem, as the identities attribute holds it: "0e+00 : f32". The bits
// are two's complement for an integer and the bit pattern for a
// floating-point type.
func FormatIdentity(bits uint64, elem Type) string {
	width, float := identityWidth(elem.Kind())
	switch {
	case float && width == 16:
		return fmt.Sprintf("0x%04X : %s", bits, elem)
	case float && width == 32:
		f := math.Float32frombits(uint32(bits))
		if f != f {
			return fmt.Sprintf("0x%08X : %s", bits, elem)
		}
		return strconv.FormatFloat(float64(f), 'e', -1, 32) + " : " + elem.String()
	case float:
		f := math.Float64frombits(bits)
		if math.IsNaN(f) {
			return fmt.Sprintf("0x%016X : %s", bits, elem)
		}
		return strconv.FormatFloat(f, 'e', -1, 64) + " : " + elem.String()
	case width == 0:
		return strconv.FormatInt(int64(bits), 10) + " : " + elem.String()
	}
	// Sign-extend from the width of the type.
	return strconv.FormatInt(int64(bits<<(64-width))>>(64-width), 10) + " : " + elem.String()
}

// decodeReduce reads the attributes and operands of cuda_tile.reduce into
// op.
func decodeReduce(d *astDecoder, op *Operation, spec opSpec, results []Type) (args, carried []Type, err error) {
	return d.aggregate(op, results, false)
}

// decodeScan reads the attributes and operands of cuda_tile.scan into op.
func decodeScan(d *astDecoder, op *Operation, spec opSpec, results []Type) (args, carried []Type, err error) {
	return d.aggregate(op, results, true)
}

// aggregate reads the attributes and operands of a reduce, or of a scan
// if scan, into op.
func (d *astDecoder) aggregate(op *Operation, results []Type, scan bool) (args, carried []Type, err error) {
	c := &d.c
	name := "reduce"
	if scan {
		name = "scan"
	}
	dim, err := c.uint()
	if err != nil || dim > math.MaxInt32 {
		return nil, nil, fmt.Errorf("tileir: invalid %s dim", name)
	}
	reverse := uint64(0)
	if scan {
		if reverse, err = c.uint(); err != nil || reverse > 1 {
			return nil, nil, fmt.Errorf("tileir: invalid scan reverse")
		}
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
	types := reduceTypes
	if scan {
		types = scanTypes
	}
	if args, carried, elems, err = types(operands, results, dim); err != nil {
		return nil, nil, err
	}
	if len(ids) != len(elems) {
		return nil, nil, fmt.Errorf("tileir: %s has %d identities, want %d", name, len(ids), len(elems))
	}
	var texts []string
	for i, id := range ids {
		elem := elems[i]
		width, isFloat := identityWidth(elem.Kind())
		if width == 0 {
			return nil, nil, astUnsupported("identity element type %s", elem)
		}
		want := uint64(attrTagInteger)
		if isFloat {
			want = attrTagFloat
		}
		if id.tag != want || id.typ >= uint64(len(d.types)) || !typeEqual(d.types[id.typ], elem) {
			return nil, nil, fmt.Errorf("tileir: %s identity %d does not have type %s", name, i, elem)
		}
		bits := id.bits
		if isFloat {
			bits = bits>>1 ^ -(bits & 1)
		}
		if width < 64 && bits>>width != 0 {
			return nil, nil, fmt.Errorf("tileir: %s identity %d does not fit %s", name, i, elem)
		}
		texts = append(texts, FormatIdentity(bits, elem))
	}
	if scan {
		op.Attributes = fmt.Sprintf("{dim = %d, reverse = %t, identities = [%s]}", dim, reverse == 1, strings.Join(texts, ", "))
	} else {
		op.Attributes = fmt.Sprintf("{dim = %d, identities = [%s]}", dim, strings.Join(texts, ", "))
	}
	return args, carried, nil
}
