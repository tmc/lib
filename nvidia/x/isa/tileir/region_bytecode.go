package tileir

import (
	"fmt"
	"slices"
	"strings"
	"sync"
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

// An astRegionOp describes one operation with a region that the AST
// encoder writes. Its region is a single block that ends in the
// terminator term.
type astRegionOp struct {
	name string // with the dialect prefix
	term string // with the dialect prefix
	pure bool   // the block must be free of memory effects

	// encode checks the operand and result types and appends the
	// attributes to body. It returns the block's argument types and the
	// types term must carry.
	encode func(e *astEncoder, body []byte, spec opSpec, attrs map[string]string, operands, results []Type) (out []byte, args, carried []Type, err error)

	// decode reads the attributes and then the operands, setting
	// op.Attributes and op.Operands. It returns what encode does.
	decode func(d *astDecoder, op *Operation, spec opSpec, results []Type) (args, carried []Type, err error)
}

// astRegionOps returns the region operations the AST encoder writes.
// Every other operation with regions is refused with ErrRegions. Each
// category of operation lists its own in its own file.
func astRegionOps() []astRegionOp {
	return slices.Concat(
		controlRegionOps(),
		reduceRegionOps(),
	)
}

// astRegionIndex is astRegionOps by name, built on first use; see
// astBodyIndex.
var astRegionIndex struct {
	once sync.Once
	ops  map[string]astRegionOp
}

// lookupRegionOp returns the astRegionOp of the operation named name, with
// the dialect prefix.
func lookupRegionOp(name string) (astRegionOp, bool) {
	astRegionIndex.once.Do(func() {
		astRegionIndex.ops = make(map[string]astRegionOp)
		for _, r := range astRegionOps() {
			astRegionIndex.ops[r.name] = r
		}
	})
	r, ok := astRegionIndex.ops[name]
	return r, ok
}

// carriedType reports an error unless t may be a loop-carried or reduced
// value: a tile of numbers.
func carriedType(t Type) error {
	tile, ok := t.(*TileType)
	if !ok || tile == nil || !tile.ElementType.IsNumber() {
		return astUnsupported("region value type %s must be a numeric tile", t)
	}
	return nil
}

// regionOp appends the encoding of op, an operation with a region, and
// defines its results.
func (e *astEncoder) regionOp(body []byte, op *Operation, spec opSpec, r astRegionOp) ([]byte, error) {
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
	// Every region operation has variadic results, so a count precedes the
	// result types (BytecodeGen.cpp:649-661, generateSimpleResultSerialization).
	body = appendVarInt(body, uint64(len(results)))
	for _, t := range results {
		body = appendVarInt(body, uint64(registerType(&e.bm.Types, t)))
	}
	body, args, carried, err := r.encode(e, body, spec, attrs, operands, results)
	if err != nil {
		return nil, err
	}
	// Variadic operands: one count, then every operand (BytecodeGen.cpp:618-627).
	body = appendVarInt(body, uint64(len(op.Operands)))
	if _, body, err = e.operands(body, op.Operands); err != nil {
		return nil, err
	}
	body = appendVarInt(body, uint64(len(op.Regions)))
	if body, err = e.region(body, op, r, args, carried); err != nil {
		return nil, err
	}
	if err := e.results(op.Results, results); err != nil {
		return nil, err
	}
	return body, nil
}

// region appends op's single region: one block whose arguments have the
// types args and whose last operation is r.term carrying values of the
// types carried. Values defined in the block go out of scope at its end.
func (e *astEncoder) region(body []byte, op *Operation, r astRegionOp, args, carried []Type) ([]byte, error) {
	region, term := op.Regions[0], r.term
	if region == nil || len(region.Blocks) != 1 || region.Blocks[0] == nil {
		return nil, astUnsupported("%s region must have one block", op.OpCode)
	}
	blk := region.Blocks[0]
	if len(blk.Args) != len(args) {
		return nil, astUnsupported("%s block has %d arguments, want %d", op.OpCode, len(blk.Args), len(args))
	}
	if len(blk.Operations) == 0 {
		return nil, astUnsupported("%s block is empty", op.OpCode)
	}
	mark, scopeMark := len(e.valueTypes), len(e.scope)
	e.depth++
	if r.pure {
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
	if r.pure {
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

// regionOp decodes an operation with a region whose opcode has been read.
func (d *astDecoder) regionOp(ro astRegionOp) (*Operation, error) {
	c := &d.c
	name := ro.name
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
	args, carried, err := ro.decode(d, op, spec, results)
	if err != nil {
		return nil, err
	}
	nr, err := c.uint()
	if err != nil {
		return nil, err
	}
	if nr != uint64(spec.NumRegions) {
		return nil, fmt.Errorf("tileir: %s expected %d regions, got %d", name, spec.NumRegions, nr)
	}
	r, err := d.region(ro, args, carried)
	if err != nil {
		return nil, err
	}
	op.Regions = []*Region{r}
	d.define(op, results)
	return op, nil
}

// region decodes the single-block region of the operation ro.
func (d *astDecoder) region(ro astRegionOp, args, carried []Type) (*Region, error) {
	c := &d.c
	name, term := ro.name, ro.term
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
	if ro.pure {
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
	if ro.pure {
		d.reduces--
	}
	return &Region{Blocks: []*RegionBlock{blk}}, nil
}
