package tileir

import (
	"fmt"
	"math"
	"strconv"
	"strings"
)

// Region wire layout, from cuda-tile v13.5.0 (25732e3308):
//
//   - An operation is its opcode (BytecodeWriter.cpp:1124), then result
//     types, flags, attributes, operands and regions, in that order
//     (tools/cuda-tile-tblgen/BytecodeGen.cpp:760-765).
//   - Regions are a count, which the reader requires to equal the
//     operation's (BytecodeReaderGen.cpp:193-197), then each region
//     (BytecodeGen.cpp:639-645).
//   - A region is a block count, then its blocks (BytecodeWriter.cpp:1673-1688).
//   - A block is an argument count, a type index per argument, an
//     operation count, then the operations (BytecodeWriter.cpp:1691-1717).
//     It must be nonempty and end in a terminator (BytecodeReader.cpp:1543-1560).
//   - Block arguments take the next value indices; every value defined in
//     the block is dropped at its end (BytecodeWriter.cpp:1708-1733,
//     BytecodeReader.cpp:1567). The operation's own results are numbered
//     after the whole operation, regions included (BytecodeWriter.cpp:1139-1142).

// astRegionOps are the region operations the AST encoder writes. Every
// other operation with regions is refused with ErrRegions.
var astRegionOps = map[string]bool{"cuda_tile.for": true, "cuda_tile.reduce": true}

// astRegionBodyOp reports whether the operation named name (without the
// dialect prefix) may appear inside a region: the straight-line subset
// without return or new tokens, and with loads and stores only if memory
// is set. Reduce bodies must be free of memory effects
// (CudaTile.cpp:6007-6024), so memory is set only outside every reduce. A
// loop body continues the function's memory token chain through a
// loop-carried token (see checkMemoryChain).
func astRegionBodyOp(name string, memory bool) bool {
	switch name {
	case "return", "make_token", "join_tokens":
		return false
	case "load_ptr_tko", "store_ptr_tko":
		return memory
	}
	return astBodyOps[name]
}

// Attribute tags of self-contained attributes, such as the elements of
// reduce's identities array (include/cuda_tile/Dialect/CudaTile/IR/BytecodeAttrOpcodes.td:43-44).
const (
	attrTagInteger = 1
	attrTagFloat   = 2
)

// carriedType reports an error unless t may be a loop-carried or reduced
// value: a tile of numbers.
func carriedType(t Type) error {
	tile, ok := t.(*TileType)
	if !ok || tile == nil || !tile.ElementType.IsNumber() {
		return astUnsupported("region value type %s must be a numeric tile", t)
	}
	return nil
}

// forTypes checks the operand and result types of cuda_tile.for and
// returns its block argument types and the types continue must carry.
// The bounds and step are scalar integer tiles of one type
// (Ops.td:2048-2136), the block takes the induction variable of that type
// first (CudaTile.cpp:3206-3216), and the init values, iteration values and
// results agree.
func forTypes(operands, results []Type) (args, carried []Type, err error) {
	if len(operands) != 3+len(results) {
		return nil, nil, astUnsupported("cuda_tile.for has %d operands, want %d", len(operands), 3+len(results))
	}
	bound, ok := operands[0].(*TileType)
	if !ok || bound == nil || len(bound.Shape) != 0 || !bound.ElementType.IsInt() {
		return nil, nil, astUnsupported("cuda_tile.for bounds must be scalar integer tiles")
	}
	if !typeEqual(operands[1], bound) || !typeEqual(operands[2], bound) {
		return nil, nil, astUnsupported("cuda_tile.for bounds and step differ in type")
	}
	for i, t := range results {
		// Loop-carried values may be any type but a view (Ops.td:2132-2135,
		// CudaTile.cpp:3115-3150); a token
		// carries the memory chain through the body.
		if !astTokenType(t) {
			if err := carriedType(t); err != nil {
				return nil, nil, err
			}
		}
		if !typeEqual(operands[3+i], t) {
			return nil, nil, astUnsupported("cuda_tile.for init value %d has type %s, result has %s", i, operands[3+i], t)
		}
	}
	return append([]Type{bound}, results...), results, nil
}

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

// regionOp appends the encoding of a cuda_tile.for or cuda_tile.reduce
// operation and defines its results.
func (e *astEncoder) regionOp(body []byte, op *Operation, spec opSpec) ([]byte, error) {
	if !versionAtLeast(e.version, spec.Since) {
		return nil, astUnsupported("%s requires bytecode version %s, writing %s", op.OpCode, spec.Since, e.version)
	}
	if len(op.Regions) != spec.NumRegions {
		return nil, fmt.Errorf("%w: %w: %s has %d regions, want %d", ErrUnsupportedASTEncoding, ErrRegions, op.OpCode, len(op.Regions), spec.NumRegions)
	}
	attrs, err := astAttributes(op.Attributes)
	if err != nil {
		return nil, err
	}
	var results []Type
	if len(op.Results) > 0 {
		results, err = astResultTypes(op, len(op.Results))
		if err != nil {
			return nil, err
		}
	} else if op.TypeVal != nil || op.Type != "" {
		return nil, astUnsupported("result type on zero-result operation")
	}
	var operands []Type
	for _, name := range op.Operands {
		index, ok := e.values[name]
		if !ok {
			return nil, astUnsupported("undefined operand %s", name)
		}
		operands = append(operands, e.valueTypes[index])
	}
	body = appendVarInt(body, uint64(spec.Opcode))
	// Both operations have variadic results, so a count precedes the
	// result types (BytecodeGen.cpp:649-661, generateSimpleResultSerialization).
	body = appendVarInt(body, uint64(len(results)))
	for _, t := range results {
		body = appendVarInt(body, uint64(registerType(&e.bm.Types, t)))
	}
	var args, carried []Type
	var term string
	switch op.OpCode {
	case "cuda_tile.for":
		args, carried, err = forTypes(operands, results)
		if err != nil {
			return nil, err
		}
		// The flags varint holds unsignedCmp, the only attribute.
		body, err = encodeASTAttrs(body, spec, attrs, nil, e.bm, e.version)
		term = "cuda_tile.continue"
	case "cuda_tile.reduce":
		body, args, carried, err = e.reduceAttrs(body, attrs, operands, results)
		term = "cuda_tile.yield"
	}
	if err != nil {
		return nil, err
	}
	// Variadic operands: one count, then every operand (BytecodeGen.cpp:618-627).
	body = appendVarInt(body, uint64(len(op.Operands)))
	if _, body, err = e.operands(body, op.Operands); err != nil {
		return nil, err
	}
	body = appendVarInt(body, uint64(len(op.Regions)))
	if body, err = e.region(body, op, args, term, carried); err != nil {
		return nil, err
	}
	if err := e.results(op.Results, results); err != nil {
		return nil, err
	}
	return body, nil
}

// reduceAttrs appends reduce's dim, an I32Attr written as a varint, and
// identities, an ArrayAttr written as a count and one self-contained
// attribute per element (BytecodeWriter.cpp:1234-1296, 1403-1418).
func (e *astEncoder) reduceAttrs(body []byte, attrs map[string]string, operands, results []Type) ([]byte, []Type, []Type, error) {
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

// region appends op's single region: one block whose arguments have the
// types args and whose last operation is term carrying values of the
// types carried. Values defined in the block go out of scope at its end.
func (e *astEncoder) region(body []byte, op *Operation, args []Type, term string, carried []Type) ([]byte, error) {
	r := op.Regions[0]
	if r == nil || len(r.Blocks) != 1 || r.Blocks[0] == nil {
		return nil, astUnsupported("%s region must have one block", op.OpCode)
	}
	blk := r.Blocks[0]
	if len(blk.Args) != len(args) {
		return nil, astUnsupported("%s block has %d arguments, want %d", op.OpCode, len(blk.Args), len(args))
	}
	if len(blk.Operations) == 0 {
		return nil, astUnsupported("%s block is empty", op.OpCode)
	}
	mark, scopeMark := len(e.valueTypes), len(e.scope)
	e.depth++
	if op.OpCode == "cuda_tile.reduce" {
		e.reduces++
	}
	body = appendVarInt(body, 1)
	body = appendVarInt(body, uint64(len(args)))
	for i, a := range blk.Args {
		if a == nil || !strings.HasPrefix(a.Name, "%") {
			return nil, astUnsupported("nil or unnamed block argument")
		}
		if _, exists := e.values[a.Name]; exists {
			return nil, astUnsupported("duplicate block argument %s", a.Name)
		}
		t, err := astType(a.TypeVal, a.Type)
		if err != nil {
			return nil, err
		}
		if !typeEqual(t, args[i]) {
			return nil, astUnsupported("%s block argument %d has type %s, want %s", op.OpCode, i, t, args[i])
		}
		body = appendVarInt(body, uint64(registerType(&e.bm.Types, t)))
		e.define(a.Name, t)
	}
	body = appendVarInt(body, uint64(len(blk.Operations)))
	last := len(blk.Operations) - 1
	for _, inner := range blk.Operations[:last] {
		var err error
		if body, err = e.op(body, inner, false); err != nil {
			return nil, err
		}
	}
	t := blk.Operations[last]
	if t == nil || t.OpCode != term {
		return nil, astUnsupported("%s block must end in %s", op.OpCode, term)
	}
	if len(t.Results) != 0 || t.Type != "" || t.TypeVal != nil || t.Attributes != "" || t.LocRef != "" || t.Loc != (Location{}) {
		return nil, astUnsupported("%s has results, attributes or a location", term)
	}
	// A terminator has a variadic operand: a zero result count, then an
	// operand count, then the operands (BytecodeGen.cpp:558, 618-627).
	body = appendVarInt(body, uint64(opSpecs[term].Opcode))
	body = appendVarInt(body, 0)
	body = appendVarInt(body, uint64(len(t.Operands)))
	types, body, err := e.operands(body, t.Operands)
	if err != nil {
		return nil, err
	}
	if err := checkCarried(term, types, carried); err != nil {
		return nil, err
	}
	for _, name := range e.scope[scopeMark:] {
		// The memory chain follows one token through the block; any
		// other token, such as a second carried copy, must still be
		// consumed exactly once. A later value may reuse the name.
		if astTokenType(e.valueTypes[e.values[name]]) && e.tokenUses[name] != 1 {
			return nil, astUnsupported("token %s must have exactly one consumer", name)
		}
		delete(e.values, name)
		delete(e.tokenUses, name)
	}
	e.scope, e.valueTypes = e.scope[:scopeMark], e.valueTypes[:mark]
	e.depth--
	if op.OpCode == "cuda_tile.reduce" {
		e.reduces--
	}
	return body, nil
}

func checkCarried(term string, got, want []Type) error {
	if len(got) != len(want) {
		return astUnsupported("%s has %d operands, want %d", term, len(got), len(want))
	}
	for i := range got {
		if !typeEqual(got[i], want[i]) {
			return astUnsupported("%s operand %d has type %s, want %s", term, i, got[i], want[i])
		}
	}
	return nil
}

// regionOp decodes a cuda_tile.for or cuda_tile.reduce operation whose
// opcode has been read.
func (d *astDecoder) regionOp(name string) (*Operation, error) {
	c := &d.c
	spec := opSpecs[name]
	if !versionAtLeast(d.version, spec.Since) {
		return nil, astUnsupported("%s in a version %s body", name, d.version)
	}
	op := &Operation{OpCode: name}
	n, err := c.uint()
	if err != nil {
		return nil, err
	}
	results, err := d.resultTypes(n)
	if err != nil {
		return nil, err
	}
	var args, carried []Type
	var term string
	switch name {
	case "cuda_tile.for":
		flags, err := c.uint()
		if err != nil || flags>>len(spec.Flags) != 0 {
			return nil, fmt.Errorf("tileir: invalid operation flags")
		}
		if flags != 0 {
			op.Attributes = "{unsignedCmp}"
		}
		count, err := c.uint()
		if err != nil {
			return nil, err
		}
		var operands []Type
		if op.Operands, operands, err = d.operands(count); err != nil {
			return nil, err
		}
		if args, carried, err = forTypes(operands, results); err != nil {
			return nil, err
		}
		term = "cuda_tile.continue"
	case "cuda_tile.reduce":
		dim, err := c.uint()
		if err != nil || dim > math.MaxInt32 {
			return nil, fmt.Errorf("tileir: invalid reduce dim")
		}
		type identity struct {
			tag, typ, bits uint64
		}
		count, err := c.uint()
		if err != nil || count > uint64(len(c.data)-c.off) {
			return nil, fmt.Errorf("tileir: invalid identities count")
		}
		var ids []identity
		for range count {
			var id identity
			for _, p := range []*uint64{&id.tag, &id.typ, &id.bits} {
				if *p, err = c.uint(); err != nil {
					return nil, err
				}
			}
			ids = append(ids, id)
		}
		count, err = c.uint()
		if err != nil {
			return nil, err
		}
		var operands, elems []Type
		if op.Operands, operands, err = d.operands(count); err != nil {
			return nil, err
		}
		if args, carried, elems, err = reduceTypes(operands, results, dim); err != nil {
			return nil, err
		}
		if len(ids) != len(elems) {
			return nil, fmt.Errorf("tileir: reduce has %d identities, want %d", len(ids), len(elems))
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
				return nil, fmt.Errorf("tileir: reduce identity %d does not have type %s", i, elem)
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
				return nil, astUnsupported("identity element type %s", elem)
			}
			if width < 64 && bits>>width != 0 {
				return nil, fmt.Errorf("tileir: reduce identity %d does not fit %s", i, elem)
			}
			texts = append(texts, formatIdentity(bits, elem))
		}
		op.Attributes = fmt.Sprintf("{dim = %d, identities = [%s]}", dim, strings.Join(texts, ", "))
		term = "cuda_tile.yield"
	}
	nr, err := c.uint()
	if err != nil {
		return nil, err
	}
	if nr != uint64(spec.NumRegions) {
		return nil, fmt.Errorf("tileir: %s expected %d regions, got %d", name, spec.NumRegions, nr)
	}
	r, err := d.region(name, args, term, carried)
	if err != nil {
		return nil, err
	}
	op.Regions = []*Region{r}
	d.define(op, results)
	return op, nil
}

// region decodes a single-block region of the operation name.
func (d *astDecoder) region(name string, args []Type, term string, carried []Type) (*Region, error) {
	c := &d.c
	blocks, err := c.uint()
	if err != nil {
		return nil, err
	}
	if blocks != 1 {
		return nil, fmt.Errorf("tileir: %s region has %d blocks, want 1", name, blocks)
	}
	n, err := c.uint()
	if err != nil {
		return nil, err
	}
	if n != uint64(len(args)) {
		return nil, fmt.Errorf("tileir: %s block has %d arguments, want %d", name, n, len(args))
	}
	mark := len(d.values)
	d.depth++
	if name == "cuda_tile.reduce" {
		d.reduces++
	}
	blk := &RegionBlock{}
	for i := range args {
		index, err := c.uint()
		if err != nil || index >= uint64(len(d.types)) || !typeEqual(d.types[index], args[i]) {
			return nil, fmt.Errorf("tileir: %s block argument %d does not have type %s", name, i, args[i])
		}
		t := d.types[index]
		v := d.name()
		blk.Args = append(blk.Args, &Param{Name: v, Type: t.String(), TypeVal: t})
		d.values = append(d.values, t)
		d.names = append(d.names, v)
	}
	ops, err := c.uint()
	if err != nil {
		return nil, err
	}
	if ops == 0 {
		return nil, fmt.Errorf("tileir: %s block is empty", name)
	}
	if ops > uint64(len(c.data)-c.off) {
		return nil, fmt.Errorf("tileir: %s block operation count exceeds body", name)
	}
	for range ops - 1 {
		op, err := d.op()
		if err != nil {
			return nil, err
		}
		blk.Operations = append(blk.Operations, op)
	}
	code, err := c.uint()
	if err != nil {
		return nil, err
	}
	if code != uint64(opSpecs[term].Opcode) {
		return nil, fmt.Errorf("tileir: %s block ends in opcode 0x%x, want %s", name, code, term)
	}
	if count, err := c.uint(); err != nil || count != 0 {
		return nil, fmt.Errorf("tileir: invalid result count")
	}
	count, err := c.uint()
	if err != nil {
		return nil, err
	}
	t := &Operation{OpCode: term}
	var types []Type
	if t.Operands, types, err = d.operands(count); err != nil {
		return nil, err
	}
	if err := checkCarried(term, types, carried); err != nil {
		return nil, err
	}
	blk.Operations = append(blk.Operations, t)
	// As in the encoder, each token of the block has one consumer. The
	// values that follow the block reuse its indices.
	for i := mark; i < len(d.values); i++ {
		if astTokenType(d.values[i]) && d.tokenUses[uint64(i)] != 1 {
			return nil, astUnsupported("token value %d must have exactly one consumer", i)
		}
		delete(d.tokenUses, uint64(i))
	}
	d.values, d.names = d.values[:mark], d.names[:mark]
	d.depth--
	if name == "cuda_tile.reduce" {
		d.reduces--
	}
	return &Region{Blocks: []*RegionBlock{blk}}, nil
}
