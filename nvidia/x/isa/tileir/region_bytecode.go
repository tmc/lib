package tileir

import (
	"fmt"
	"maps"
	"math"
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
//     An if without an else branch writes its second region with no blocks.
//   - A block is an argument count, a type index per argument, an
//     operation count, then the operations (BytecodeWriter.cpp:1691-1717).
//     It must be nonempty and end in a terminator (BytecodeReader.cpp:1543-1560).
//   - Block arguments take the next value indices; every value defined in
//     the block is dropped at its end (BytecodeWriter.cpp:1708-1733,
//     BytecodeReader.cpp:1567). The operation's own results are numbered
//     after the whole operation, regions included (BytecodeWriter.cpp:1139-1142).

// An astRegionOp describes one operation with regions that the AST
// encoder writes. Each region is a single block that ends in a
// terminator: term, which hands its operands back to the operation, or,
// in a loop or an if, one that leaves the block for an operation further
// out (see terminatorTypes).
type astRegionOp struct {
	name string // with the dialect prefix
	term string // with the dialect prefix
	kind regionKind
	pure bool // the block must be free of memory effects

	// encode checks the operand and result types and appends the
	// attributes to body. It returns the block's argument types and the
	// types term must carry.
	encode func(e *astEncoder, body []byte, spec opSpec, attrs map[string]string, operands, results []Type) (out []byte, args, carried []Type, err error)

	// decode reads the attributes and then the operands, setting
	// op.Attributes and op.Operands. It returns what encode does.
	decode func(d *astDecoder, op *Operation, spec opSpec, results []Type) (args, carried []Type, err error)
}

// A regionKind says which terminators may end the blocks of an operation
// with regions.
type regionKind int

const (
	regionFold regionKind = iota // term only: a reduce
	regionFor                    // a for: continue only (Ops.td:2102)
	regionLoop                   // a loop: continue, break or return
	regionIf                     // an if: yield, or what leaves the enclosing loop or function
)

// terms returns the terminators that may end a block of r.
func (r astRegionOp) terms() []string {
	switch r.kind {
	case regionLoop:
		return []string{"cuda_tile.continue", "cuda_tile.break", "cuda_tile.return"}
	case regionIf:
		return []string{"cuda_tile.yield", "cuda_tile.continue", "cuda_tile.break", "cuda_tile.return"}
	}
	return []string{r.term}
}

// An astFrame is an operation with regions around the block being written
// or read.
type astFrame struct {
	op      astRegionOp
	carried []Type // what op.term carries
	results []Type // the operation's results, which a break of a loop carries
}

// terminatorTypes returns the types that the terminator term carries at
// the end of a block of the innermost of frames, or an error if term may
// not end that block. The operation's own terminator hands its operands
// to it. Of the others, continue and break leave every if around them for
// the nearest loop, a break for a loop only, and their operands are that
// loop's next iteration values and results (CudaTile.cpp:2341-2420); a
// return leaves every if and loop around it and no other operation, and
// its operands are the function's results (CudaTile.cpp:6182-6230).
func terminatorTypes(frames []astFrame, term string, returns []Type) ([]Type, error) {
	top := frames[len(frames)-1]
	if term == top.op.term {
		return top.carried, nil
	}
	if !slices.Contains(top.op.terms(), term) {
		return nil, astUnsupported("%s block must end in %s", top.op.name, top.op.term)
	}
	i := len(frames) - 1
	for i >= 0 && frames[i].op.kind == regionIf {
		i--
	}
	switch term {
	case "cuda_tile.continue":
		if i >= 0 && (frames[i].op.kind == regionFor || frames[i].op.kind == regionLoop) {
			return frames[i].carried, nil
		}
		return nil, astUnsupported("%s outside a loop", term)
	case "cuda_tile.break":
		if i >= 0 && frames[i].op.kind == regionLoop {
			return frames[i].results, nil
		}
		return nil, astUnsupported("%s outside a cuda_tile.loop", term)
	}
	for _, f := range frames {
		if f.op.kind != regionIf && f.op.kind != regionLoop {
			return nil, astUnsupported("%s inside %s", term, f.op.name)
		}
	}
	return returns, nil
}

// mergeTokenUses returns the token uses after an operation whose branches,
// each started from the same uses, ended with those of falls: the larger
// count of each token. A branch that left for an enclosing operation is
// not among them, since nothing after the operation is on its path.
func mergeTokenUses[K comparable](before map[K]int, falls []map[K]int) map[K]int {
	if len(falls) == 0 {
		return before
	}
	merged := falls[0]
	for _, uses := range falls[1:] {
		for k, n := range uses {
			merged[k] = max(merged[k], n)
		}
	}
	return merged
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
	// The one operand of an if is plain, and has none.
	if spec.EncodeOperandCount {
		body = appendVarInt(body, uint64(len(op.Operands)))
	}
	if _, body, err = e.operands(body, op.Operands); err != nil {
		return nil, err
	}
	body = appendVarInt(body, uint64(len(op.Regions)))
	e.frames = append(e.frames, astFrame{op: r, carried: carried, results: results})
	before := e.tokenUses
	var falls []map[string]int
	for i, region := range op.Regions {
		// Each branch of an if starts from the uses before it.
		e.tokenUses = maps.Clone(before)
		if r.kind == regionIf && i == 1 && region != nil && len(region.Blocks) == 0 {
			if len(results) != 0 {
				return nil, astUnsupported("%s has results and no else branch", op.OpCode)
			}
			body = appendVarInt(body, 0)
			falls = append(falls, e.tokenUses)
			continue
		}
		var fell bool
		if body, fell, err = e.region(body, op, r, region, args); err != nil {
			return nil, err
		}
		// A loop is left by a break or a return inside it, but what
		// follows it is still on the path of its body.
		if fell || r.kind != regionIf {
			falls = append(falls, e.tokenUses)
		}
	}
	e.tokenUses = mergeTokenUses(before, falls)
	e.frames = e.frames[:len(e.frames)-1]
	if err := e.results(op.Results, results); err != nil {
		return nil, err
	}
	return body, nil
}

// region appends region, one of op's: one block whose arguments have the
// types args and whose last operation is a terminator that
// terminatorTypes admits there, carrying values of the types it names.
// Values defined in the block go out of scope at its end. It reports
// whether the block ends in r.term, handing control back to op, rather
// than leaving for an enclosing operation.
func (e *astEncoder) region(body []byte, op *Operation, r astRegionOp, region *Region, args []Type) ([]byte, bool, error) {
	if region == nil || len(region.Blocks) != 1 || region.Blocks[0] == nil {
		return nil, false, astUnsupported("%s region must have one block", op.OpCode)
	}
	blk := region.Blocks[0]
	if len(blk.Args) != len(args) {
		return nil, false, astUnsupported("%s block has %d arguments, want %d", op.OpCode, len(blk.Args), len(args))
	}
	if len(blk.Operations) == 0 {
		return nil, false, astUnsupported("%s block is empty", op.OpCode)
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
			return nil, false, astUnsupported("nil or unnamed block argument")
		}
		if _, exists := e.values[a.Name]; exists {
			return nil, false, astUnsupported("duplicate block argument %s", a.Name)
		}
		t, err := astType(a.TypeVal, a.Type)
		if err != nil {
			return nil, false, err
		}
		if !typeEqual(t, args[i]) {
			return nil, false, astUnsupported("%s block argument %d has type %s, want %s", op.OpCode, i, t, args[i])
		}
		body = appendVarInt(body, uint64(registerType(&e.bm.Types, t)))
		e.define(a.Name, t)
	}
	body = appendVarInt(body, uint64(len(blk.Operations)))
	last := len(blk.Operations) - 1
	for _, inner := range blk.Operations[:last] {
		var err error
		if body, err = e.op(body, inner, false); err != nil {
			return nil, false, err
		}
	}
	t := blk.Operations[last]
	if t == nil {
		return nil, false, astUnsupported("%s block must end in %s", op.OpCode, r.term)
	}
	carried, err := terminatorTypes(e.frames, t.OpCode, e.returns)
	if err != nil {
		return nil, false, err
	}
	term := t.OpCode
	if len(t.Results) != 0 || t.Type != "" || t.TypeVal != nil || t.Attributes != "" {
		return nil, false, astUnsupported("%s has results or attributes", term)
	}
	if err := e.loc(t); err != nil {
		return nil, false, err
	}
	// A terminator has a variadic operand: a zero result count, then an
	// operand count, then the operands (BytecodeGen.cpp:558, 618-627).
	body = appendVarInt(body, uint64(opSpecs[term].Opcode))
	body = appendVarInt(body, 0)
	body = appendVarInt(body, uint64(len(t.Operands)))
	types, body, err := e.operands(body, t.Operands)
	if err != nil {
		return nil, false, err
	}
	if err := checkCarried(term, types, carried); err != nil {
		return nil, false, err
	}
	for _, name := range e.scope[scopeMark:] {
		// The memory chain follows one token through the block; any
		// other token, such as a second carried copy, must still be
		// consumed exactly once. A block that returns from the function
		// may leave its last token unused, as the function body may. A
		// later value may reuse the name.
		if n := e.tokenUses[name]; astTokenType(e.valueTypes[e.values[name]]) && n != 1 && !(n == 0 && term == "cuda_tile.return") {
			return nil, false, astUnsupported("token %s must have exactly one consumer", name)
		}
		delete(e.values, name)
		delete(e.tokenUses, name)
	}
	// A token from outside the block has at most one consumer on the way
	// through it.
	for name, n := range e.tokenUses {
		if n > 1 {
			return nil, false, astUnsupported("token %s must have exactly one consumer", name)
		}
	}
	e.scope, e.valueTypes = e.scope[:scopeMark], e.valueTypes[:mark]
	e.depth--
	if r.pure {
		e.reduces--
	}
	return body, term == r.term, nil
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
	d.frames = append(d.frames, astFrame{op: ro, carried: carried, results: results})
	before := d.tokenUses
	var falls []map[uint64]int
	for i := range spec.NumRegions {
		d.tokenUses = maps.Clone(before)
		r, fell, err := d.region(ro, args, i == 1 && ro.kind == regionIf && len(results) == 0)
		if err != nil {
			return nil, err
		}
		op.Regions = append(op.Regions, r)
		if fell || ro.kind != regionIf {
			falls = append(falls, d.tokenUses)
		}
	}
	d.tokenUses = mergeTokenUses(before, falls)
	d.frames = d.frames[:len(d.frames)-1]
	d.define(op, results)
	return op, nil
}

// region decodes a single-block region of the operation ro, or, if
// optional, one that may have no block. It reports whether control goes
// back to the operation at its end; see astEncoder.region.
func (d *astDecoder) region(ro astRegionOp, args []Type, optional bool) (*Region, bool, error) {
	c := &d.c
	name := ro.name
	blocks, err := c.uint()
	if err != nil {
		return nil, false, err
	}
	if blocks == 0 && optional {
		return &Region{}, true, nil
	}
	if blocks != 1 {
		return nil, false, fmt.Errorf("tileir: %s region has %d blocks, want 1", name, blocks)
	}
	n, err := c.uint()
	if err != nil {
		return nil, false, err
	}
	if n != uint64(len(args)) {
		return nil, false, fmt.Errorf("tileir: %s block has %d arguments, want %d", name, n, len(args))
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
			return nil, false, fmt.Errorf("tileir: %s block argument %d does not have type %s", name, i, args[i])
		}
		t := d.types[index]
		v := d.name()
		blk.Args = append(blk.Args, &Param{Name: v, Type: t.String(), TypeVal: t})
		d.values = append(d.values, t)
		d.names = append(d.names, v)
	}
	ops, err := c.uint()
	if err != nil {
		return nil, false, err
	}
	if ops == 0 {
		return nil, false, fmt.Errorf("tileir: %s block is empty", name)
	}
	if ops > uint64(len(c.data)-c.off) {
		return nil, false, fmt.Errorf("tileir: %s block operation count exceeds body", name)
	}
	for range ops - 1 {
		op, err := d.op()
		if err != nil {
			return nil, false, err
		}
		blk.Operations = append(blk.Operations, op)
	}
	code, err := c.uint()
	if err != nil {
		return nil, false, err
	}
	term := OpcodeNames[uint32(code)]
	if code > math.MaxUint32 || !slices.Contains(ro.terms(), term) {
		return nil, false, fmt.Errorf("tileir: %s block ends in opcode 0x%x, want %s", name, code, ro.term)
	}
	carried, err := terminatorTypes(d.frames, term, d.returns)
	if err != nil {
		return nil, false, err
	}
	if count, err := c.uint(); err != nil || count != 0 {
		return nil, false, fmt.Errorf("tileir: invalid result count")
	}
	count, err := c.uint()
	if err != nil {
		return nil, false, err
	}
	t := &Operation{OpCode: term}
	var types []Type
	if t.Operands, types, err = d.operands(count); err != nil {
		return nil, false, err
	}
	if err := checkCarried(term, types, carried); err != nil {
		return nil, false, err
	}
	blk.Operations = append(blk.Operations, t)
	// As in the encoder, each token of the block has one consumer, unless
	// the block returns, and a token from outside it at most one. The
	// values that follow the block reuse its indices.
	for i := mark; i < len(d.values); i++ {
		if n := d.tokenUses[uint64(i)]; astTokenType(d.values[i]) && n != 1 && !(n == 0 && term == "cuda_tile.return") {
			return nil, false, astUnsupported("token value %d must have exactly one consumer", i)
		}
		delete(d.tokenUses, uint64(i))
	}
	for i, n := range d.tokenUses {
		if n > 1 {
			return nil, false, astUnsupported("token value %d must have exactly one consumer", i)
		}
	}
	d.values, d.names = d.values[:mark], d.names[:mark]
	d.depth--
	if ro.pure {
		d.reduces--
	}
	return &Region{Blocks: []*RegionBlock{blk}}, term == ro.term, nil
}
