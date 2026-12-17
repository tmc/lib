package tileir

import (
	"encoding/binary"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"sync"
)

// An astOp describes one region-free operation the AST encoder writes.
// The wire form of an operation comes from opSpecs; an astOp holds what the
// generated table does not say. An opcode being in opSpecs is not an
// encoding promise.
type astOp struct {
	name string // without the dialect prefix

	// check reports an error unless the operand and result types are ones
	// the operation accepts. result is the result type, a FunctionType
	// tuple if there are several (see astResultTypes), and returns holds
	// the result types of the enclosing function.
	check func(name string, result Type, operands, returns []Type) error

	// attrs, if not nil, reports an error for attribute values that the
	// vendor verifier refuses. text is the printed dictionary that attrs
	// was parsed from.
	attrs func(attrs map[string]string, text string) error

	// groups is set for an operation whose operands are written in
	// attribute-sized segments (opSpec.AttrSegments). Given the result
	// type and the types of all the operands in order, it returns the
	// number of operands in each group of the operation's opSpec.
	groups func(result Type, operands []Type) ([]int, error)

	// typed, if not nil, reports an error for attribute values that do
	// not fit the result and operand types, such as a mode of an atomic
	// operation on an element type it does not work with: check sees
	// the types alone and attrs the values alone.
	typed func(attrs map[string]string, result Type, operands []Type) error

	// region says where the operation may appear.
	region regionUse
}

// A regionUse says whether an operation may appear inside a region.
type regionUse int

const (
	inRegion      regionUse = iota // anywhere
	outsideReduce                  // not in a reduce region, whose body has no memory effects
	outsideRegion                  // in a function body only
)

// regionBody reports whether the operation may appear inside a region,
// one outside every reduce region if memory is set. Reduce bodies must be
// free of memory effects (CudaTile.cpp:6007-6024). A loop body continues
// the function's memory token chain through a loop-carried token (see
// checkMemoryChain).
func (o astOp) regionBody(memory bool) bool {
	switch o.region {
	case outsideRegion:
		return false
	case outsideReduce:
		return memory
	}
	return true
}

// astBodyOps returns the straight-line subset whose complete wire
// representation is supported here. Each category of operation lists its
// own in its own file; an operation is added there, not here. Scalar
// pointer memory frames use the separately pinned spec in ast_memory.go.
// The region operations are in astRegionOps (region_bytecode.go).
func astBodyOps() []astOp {
	return slices.Concat(
		constantOps(),
		memoryOps(),
		atomicOps(),
		gridDependencyOps(),
		arithOps(),
		bitwiseOps(),
		mathOps(),
		convertOps(),
		compareOps(),
		shapeOps(),
		packOps(),
		utilityOps(),
		matmulOps(),
		controlOps(),
		multimemOps(),
	)
}

// astBodyIndex is astBodyOps by name. It is built on first use rather
// than by an initializer, which would be an initialization cycle as soon
// as a check reached the encoder.
var astBodyIndex struct {
	once sync.Once
	ops  map[string]astOp
}

// lookupBodyOp returns the astOp of the operation named name, without the
// dialect prefix.
func lookupBodyOp(name string) (astOp, bool) {
	astBodyIndex.once.Do(func() {
		astBodyIndex.ops = make(map[string]astOp)
		for _, o := range astBodyOps() {
			astBodyIndex.ops[o.name] = o
		}
	})
	o, ok := astBodyIndex.ops[name]
	return o, ok
}

// EncodableOps returns the names of the operations that
// [Module.EncodeBytecode] writes, such as "cuda_tile.addf", in sorted
// order. It includes the operations with regions and the terminators of
// their blocks. Encoding still refuses an operation in the list whose
// types or attributes are outside what the encoder supports.
func EncodableOps() []string {
	var names []string
	for _, o := range astBodyOps() {
		names = append(names, "cuda_tile."+o.name)
	}
	for _, r := range astRegionOps() {
		names = append(names, r.name)
		names = append(names, r.terms()...)
	}
	slices.Sort(names)
	return slices.Compact(names)
}

// checkAttributes checks the attribute values of the operations whose
// vendor verifier admits only some of them. astModule decodes every body
// it encodes, so the decoder's call is the single check for both
// directions.
func checkAttributes(o astOp, attributes string) error {
	attrs, err := astAttributes(attributes)
	if err != nil {
		return err
	}
	if o.attrs == nil {
		return nil
	}
	return o.attrs(attrs, attributes)
}

// Values and ordering come from NVIDIA/cuda-tile AttrDefs.td at 7e8e2e68.
// Unit attributes have no payload: their presence is the flags bit itself.
var astEnums = map[string][]string{
	"rounding_mode":             {"nearest_even", "zero", "negative_inf", "positive_inf", "approx", "full", "nearest_int_to_zero", "nearest_away"},
	"rounding":                  {"nearest_even", "zero", "negative_inf", "positive_inf", "approx", "full", "nearest_int_to_zero", "nearest_away"},
	"overflow":                  {"none", "no_signed_wrap", "no_unsigned_wrap", "no_wrap"},
	"signedness":                {"unsigned", "signed"},
	"signedness_lhs":            {"unsigned", "signed"},
	"signedness_rhs":            {"unsigned", "signed"},
	"comparison_predicate":      {"equal", "not_equal", "less_than", "less_than_or_equal", "greater_than", "greater_than_or_equal"},
	"comparison_ordering":       {"unordered", "ordered"},
	"memory_ordering_semantics": {"weak", "relaxed", "acquire", "release", "acq_rel"},
	"memory_scope":              memoryScopes,
	"mode":                      atomicModes,
	"reduction":                 multimemReductions,
}

func astUnsupported(format string, args ...any) error {
	return fmt.Errorf("%w: %s", ErrUnsupportedASTEncoding, fmt.Sprintf(format, args...))
}

func astAttributes(text string) (map[string]string, error) {
	text = strings.TrimSpace(text)
	attrs := make(map[string]string)
	if text == "" {
		return attrs, nil
	}
	if !strings.HasPrefix(text, "{") || !strings.HasSuffix(text, "}") {
		return nil, astUnsupported("attributes must be a dictionary")
	}
	for _, field := range SplitOperands(text[1 : len(text)-1]) {
		name, value, assigned := strings.Cut(field, "=")
		name = strings.TrimSpace(name)
		value = strings.TrimSpace(value)
		if !assigned {
			value = "unit"
		}
		if name == "" || value == "" {
			return nil, astUnsupported("empty attribute name or value")
		}
		if _, exists := attrs[name]; exists {
			return nil, astUnsupported("duplicate attribute %q", name)
		}
		attrs[name] = value
	}
	return attrs, nil
}

func astType(t Type, text string) (Type, error) {
	if t != nil {
		if err := checkASTType(t); err != nil {
			return nil, err
		}
	}
	if t == nil {
		var err error
		t, err = ParseType(text)
		if err != nil {
			return nil, astUnsupported("type %q: %v", text, err)
		}
	} else if text != "" {
		parsed, err := ParseType(text)
		if err != nil || !typeEqual(t, parsed) {
			return nil, astUnsupported("type value disagrees with %q", text)
		}
	}
	if err := checkASTType(t); err != nil {
		return nil, err
	}
	return t, nil
}

func checkASTType(t Type) error {
	switch t := t.(type) {
	case PrimitiveType:
		if t.name != t.kind.String() {
			return astUnsupported("noncanonical primitive type")
		}
		if t.Kind() == KindFloat8E5M3 {
			return astUnsupported("nonpublic primitive type %s", t)
		}
		if !t.IsInt() && !t.IsFloat() {
			return astUnsupported("unknown primitive type %s", t)
		}
	case TokenType:
	case *TileType:
		if t == nil {
			return astUnsupported("nil tile type")
		}
		if p, ok := t.ElementType.(*PointerType); ok {
			if p != nil && p.Attr != "" {
				return checkClassifiedPointer(t)
			}
			return checkMemoryPointer(t)
		}
		if _, ok := t.ElementType.(PrimitiveType); !ok {
			return astUnsupported("tile element type must be a number")
		}
		if _, err := astElements(t); err != nil {
			return err
		}
		if t.ElementType.Kind() == KindFloat4E2M1 {
			even := false
			for _, d := range t.Shape {
				if d%2 == 0 {
					even = true
					break
				}
			}
			if !even {
				return astUnsupported("4-bit floating-point tiles must have an even number of elements")
			}
		}
		return checkASTType(t.ElementType)
	case *TensorViewType:
		return checkTensorView(t)
	case *PartitionViewType:
		return checkPartitionView(t)
	case *StridedViewType:
		return checkStridedView(t)
	case *GatherScatterViewType:
		return checkGatherScatterView(t)
	default:
		return astUnsupported("structural type %T", t)
	}
	return nil
}

func astElements(t *TileType) (int, error) {
	n := 1
	for _, dim := range t.Shape {
		if dim <= 0 || uint64(dim) > uint64(int(^uint(0)>>1)/n) {
			return 0, astUnsupported("nonpositive or unrepresentable tile shape")
		}
		n *= int(dim)
	}
	return n, nil
}

func astResultType(op *Operation) (Type, error) {
	t, err := astType(op.TypeVal, op.Type)
	if err != nil {
		return nil, err
	}
	if _, ok := t.(*FunctionType); ok {
		return nil, astUnsupported("multiple result types")
	}
	return t, nil
}

// astVersions are the bytecode versions the AST encoder writes, oldest
// first. A file's version decides which operations, attributes and enum
// values it may contain, and these parts of its encoding:
//
//   - An operation whose optional fields are all newer than the file has
//     no flags varint (opSpec.flagsSince), and a required attribute newer
//     than the file is left out if it has the value an older reader
//     supplies (omittable).
//   - Before 13.3 the padding value of a partition view is preceded by its
//     own presence varint; from 13.3 presence is a bitfield after the type
//     tag (encodePartitionView), which a pointer and a tensor view gain at
//     13.4 (ptrAttrSinceVersion).
//   - Before 13.3 there is no producer section.
//   - Before 13.4 an i1 constant whose elements are all equal is one
//     byte, 0xff or 0x00 (legacyI1Constant).
//   - From 13.5 a function table entry has the form layout
//     (funcFormVersion), and a 4-bit floating-point tensor view may have
//     an odd extent along its unit-stride packing dimension
//     (f4OddViewSinceVersion).
var astVersions = []BytecodeVersion{{Major: 13, Minor: 2}, {Major: 13, Minor: 3}, {Major: 13, Minor: 4}, {Major: 13, Minor: 5}}

// f4OddViewSinceVersion is the first bytecode version whose assembler
// (tileiras 13.5, V13.5.37) accepts an f4E2M1FN tensor view with an odd
// extent along its unit-stride packing dimension; tileiras 13.3 (V13.3.36)
// and 13.4 (V13.4.59) refuse it.
var f4OddViewSinceVersion = BytecodeVersion{Major: 13, Minor: 5}

func astVersion(v BytecodeVersion) bool {
	for _, w := range astVersions {
		if v == w {
			return true
		}
	}
	return false
}

// The parser retains both a symbolic reference and its resolved location.
// Refuse a missing or stale binding instead of silently picking one.
func checkLocationRef(locations map[string]Location, ref string, loc Location) error {
	if ref == "" {
		return nil
	}
	want, ok := locations[strings.TrimPrefix(ref, "#")]
	if !ok || loc != want {
		return astUnsupported("unresolved or inconsistent location reference %s", ref)
	}
	return nil
}

func astModule(m *Module, version BytecodeVersion) (*BytecodeModule, error) {
	if m == nil {
		return nil, fmt.Errorf("tileir: nil module")
	}
	if !astVersion(version) {
		return nil, astUnsupported("bytecode version %s", version)
	}
	// The operation table is checked here, where every producer's module
	// passes on its way to tileiras, rather than by each producer.
	if err := m.CheckOpTableVersion(version); err != nil {
		return nil, fmt.Errorf("%w: %w", ErrUnsupportedASTEncoding, err)
	}
	bm := &BytecodeModule{Version: version, Producer: m.Producer}
	if !versionAtLeast(version, producerVersion) {
		// The vendor's writer drops the producer rather than refuse it
		// (BytecodeWriter.cpp:1870).
		bm.Producer = ""
	}
	if bm.Producer != "" {
		registerString(&bm.Strings, bm.Producer)
	}
	names := make(map[string]bool)
	if err := bm.addGlobals(m.Globals, names); err != nil {
		return nil, err
	}
	for _, fn := range m.Functions {
		if fn == nil || fn.Name == "" || names[fn.Name] {
			return nil, astUnsupported("nil, unnamed, or duplicate function")
		}
		names[fn.Name] = true
		if err := checkLocationRef(m.Locations, fn.LocRef, fn.Loc); err != nil {
			return nil, fmt.Errorf("function %s: %w", fn.Name, err)
		}
		if fn.OptHints != "" && !fn.Entry {
			return nil, astUnsupported("optimization hints on non-entry function %s", fn.Name)
		}
		if len(fn.Blocks) > 1 {
			return nil, astUnsupported("multiple function blocks")
		}
		if len(fn.Blocks) == 1 {
			block := fn.Blocks[0]
			if block == nil || len(block.Operations) != len(fn.Operations) {
				return nil, astUnsupported("block and function operation lists disagree")
			}
			for i, op := range block.Operations {
				if op != fn.Operations[i] {
					return nil, astUnsupported("block and function operation lists disagree")
				}
			}
		}
		e := &astEncoder{bm: bm, version: version, values: make(map[string]int), tokenUses: make(map[string]int)}
		e.locations = m.Locations
		locIndex := 0
		if fn.Loc != (Location{}) {
			if bm.debug == nil {
				bm.debug = new(debugTable)
			}
			var err error
			if e.subprogram, err = bm.debug.function(bm, fn); err != nil {
				return nil, err
			}
			locIndex = len(bm.debug.funcs)
		}
		var inputs []Type
		for _, p := range fn.Params {
			if p == nil || !strings.HasPrefix(p.Name, "%") {
				return nil, astUnsupported("nil or unnamed parameter")
			}
			if _, exists := e.values[p.Name]; exists {
				return nil, astUnsupported("duplicate parameter %s", p.Name)
			}
			t, err := astType(p.TypeVal, p.Type)
			if err != nil {
				return nil, err
			}
			if viewType(t) {
				return nil, astUnsupported("parameter %s of view type %s", p.Name, t)
			}
			e.define(p.Name, t)
			inputs = append(inputs, t)
		}
		for _, text := range fn.Returns {
			t, err := astType(nil, text)
			if err != nil {
				return nil, err
			}
			if viewType(t) {
				return nil, astUnsupported("function result of view type %s", t)
			}
			e.returns = append(e.returns, t)
		}
		returns := e.returns
		if fn.Entry && len(returns) != 0 {
			return nil, astUnsupported("kernel entry cannot return values")
		}
		sig := NewFunction(inputs, returns)
		bfn := &BytecodeFunction{Name: fn.Name, Signature: sig, SignatureIndex: registerType(&bm.Types, sig), IsEntry: fn.Entry, LocIndex: locIndex, Loc: fn.Loc}
		if fn.Entry {
			bfn.EntryFlag = FuncKindKernel
			if fn.OptHints != "" {
				hints, err := ParseOptHints(fn.OptHints)
				if err != nil {
					return nil, err
				}
				bfn.HasOptHints = true
				bfn.OptHints = hints.String()
				bfn.OptHintsBytes = encodeOptHintsSelfContained(nil, hints, bm)
				if !versionAtLeast(version, funcFormVersion) {
					bfn.EntryFlag |= FuncHasOptHints
				}
			}
		}
		registerString(&bm.Strings, fn.Name)
		if len(fn.Operations) == 0 {
			return nil, astUnsupported("function %s has no return", fn.Name)
		}
		for i, op := range fn.Operations {
			var err error
			bfn.BodyBytes, err = e.op(bfn.BodyBytes, op, i == len(fn.Operations)-1)
			if err != nil {
				return nil, fmt.Errorf("function %s op %d: %w", fn.Name, i, err)
			}
		}
		terminal, err := checkMemoryChain(fn.Operations, inputs, returns, fn.Entry)
		if err != nil {
			return nil, err
		}
		for name, index := range e.values {
			if astTokenType(e.valueTypes[index]) && e.tokenUses[name] == 0 && name != terminal {
				return nil, astUnsupported("token %s must have at least one consumer", name)
			}
		}
		bfn.Operations, err = decodeASTBody(bfn.BodyBytes, bm.Types, bm.Constants, bm.Strings, sig, version)
		if err != nil {
			return nil, err
		}
		if locIndex != 0 {
			src, dst := fn.AllOperations(), (&Function{Operations: bfn.Operations}).AllOperations()
			if len(src) != len(dst) || len(src) != len(bm.debug.funcs[locIndex-1])-1 {
				return nil, fmt.Errorf("tileir: function %s: %d operations, %d encoded, %d locations", fn.Name, len(src), len(dst), len(bm.debug.funcs[locIndex-1])-1)
			}
			for i, op := range src {
				dst[i].Loc = op.Loc
			}
		}
		bm.Functions = append(bm.Functions, bfn)
	}
	if !versionAtLeast(version, f4OddViewSinceVersion) {
		for _, t := range bm.Types {
			if tv, ok := t.(*TensorViewType); ok && hasOddF4PackingExtent(tv) {
				return nil, astUnsupported("4-bit tensor view %s with odd packing-dimension extent requires bytecode version %s, writing %s", tv, f4OddViewSinceVersion, version)
			}
		}
	}
	return bm, nil
}

// astEncoder writes one function body. values maps each value name in
// scope to its index, and valueTypes holds the type at each index; a block
// of a region adds its arguments and results and drops them on exit
// (BytecodeWriter.cpp:1691-1733).
type astEncoder struct {
	bm         *BytecodeModule
	version    BytecodeVersion
	values     map[string]int
	valueTypes []Type
	scope      []string // names in values, in definition order
	tokenUses  map[string]int
	returns    []Type
	depth      int                 // number of enclosing regions
	subprogram uint64              // debug attribute of the function, or 0 if it has no location
	locations  map[string]Location // location symbols resolved by the parser
	reduces    int                 // number of enclosing reduce regions
	frames     []astFrame          // the enclosing operations with regions, outermost first
}

func (e *astEncoder) define(name string, t Type) {
	e.values[name] = len(e.valueTypes)
	e.valueTypes = append(e.valueTypes, t)
	e.scope = append(e.scope, name)
}

// op appends the encoding of op, the last operation of its block if last,
// and defines its results.
func (e *astEncoder) op(body []byte, op *Operation, last bool) ([]byte, error) {
	bm, version, values := e.bm, e.version, e.values
	if op == nil {
		return nil, astUnsupported("nil operation")
	}
	if err := e.loc(op); err != nil {
		return nil, err
	}
	name := strings.TrimPrefix(op.OpCode, "cuda_tile.")
	if spec, ok := opSpecs[op.OpCode]; ok && spec.NumRegions > 0 {
		if r, ok := lookupRegionOp(op.OpCode); ok {
			return e.regionOp(body, op, spec, r)
		}
		return nil, fmt.Errorf("%w: %w: %s has %d regions", ErrUnsupportedASTEncoding, ErrRegions, op.OpCode, spec.NumRegions)
	}
	ao, ok := lookupBodyOp(name)
	if !ok || op.OpCode != "cuda_tile."+name {
		return nil, astUnsupported("operation %q", op.OpCode)
	}
	if e.depth > 0 && !ao.regionBody(e.reduces == 0) {
		return nil, astUnsupported("%s inside a region", op.OpCode)
	}
	spec, ok := astOpSpec(op.OpCode)
	if !ok || spec.NumRegions != 0 || (spec.AttrSegments && ao.groups == nil && !memoryOp(op.OpCode)) {
		return nil, astUnsupported("encoding shape for %q", op.OpCode)
	}
	if !versionAtLeast(version, spec.Since) {
		return nil, astUnsupported("%s requires bytecode version %s, writing %s", op.OpCode, spec.Since, version)
	}
	nres := spec.NumResults
	if spec.VariadicResults {
		nres = len(op.Results)
	}
	if len(op.Results) != nres || (name == "return") != last {
		return nil, astUnsupported("result arity or misplaced return in %s", op.OpCode)
	}
	if nres == 0 && (op.TypeVal != nil || op.Type != "") {
		return nil, astUnsupported("result type on zero-result operation")
	}
	attrs, err := astAttributes(op.Attributes)
	if err != nil {
		return nil, err
	}
	var result Type
	var results []Type
	body = appendVarInt(body, uint64(spec.Opcode))
	if astResultCountField(spec) {
		body = appendVarInt(body, uint64(nres))
	}
	if nres != 0 {
		results, err = astResultTypes(op, nres)
		if err != nil {
			return nil, err
		}
		result = resultTuple(results)
		for _, t := range results {
			body = appendVarInt(body, uint64(registerType(&bm.Types, t)))
		}
	}
	var groups []int
	if ao.groups != nil {
		types, err := e.operandTypes(op.Operands)
		if err != nil {
			return nil, err
		}
		if groups, err = operandGroups(ao, spec, result, types); err != nil {
			return nil, err
		}
	}
	if memoryOp(op.OpCode) {
		body, err = encodeMemoryAttrs(body, op, attrs, values, e.valueTypes)
	} else {
		body, err = encodeASTAttrs(body, op.OpCode, spec, attrs, result, bm, version, groups)
	}
	if err != nil {
		return nil, err
	}
	if spec.EncodeOperandCount {
		body = appendVarInt(body, uint64(len(op.Operands)))
	} else if groups == nil && !memoryOp(op.OpCode) && len(op.Operands) != len(spec.Operands) {
		return nil, astUnsupported("operand arity in %s", op.OpCode)
	}
	var operandTypes []Type
	if groups == nil {
		operandTypes, body, err = e.operands(body, op.Operands)
	} else {
		operandTypes, body, err = e.segments(body, spec, groups, op.Operands)
	}
	if err != nil {
		return nil, err
	}
	if err := ao.check(name, result, operandTypes, e.returns); err != nil {
		return nil, err
	}
	if name == "join_tokens" {
		for i, opnd := range op.Operands {
			if slices.Contains(op.Operands[:i], opnd) {
				return nil, astUnsupported("duplicate token operand %s in join_tokens", opnd)
			}
		}
	}
	if ao.typed != nil {
		if err := ao.typed(attrs, result, operandTypes); err != nil {
			return nil, err
		}
	}
	if name == "get_global" {
		if err := checkGetGlobal(bm, attrs["name"], result); err != nil {
			return nil, err
		}
	}
	if err := e.results(op.Results, results); err != nil {
		return nil, err
	}
	return body, nil
}

// operands appends the index of each named operand and returns their types.
func (e *astEncoder) operands(body []byte, names []string) ([]Type, []byte, error) {
	var types []Type
	for _, operand := range names {
		index, exists := e.values[operand]
		if !exists {
			return nil, nil, astUnsupported("undefined operand %s", operand)
		}
		body = appendVarInt(body, uint64(index))
		types = append(types, e.valueTypes[index])
		if astTokenType(e.valueTypes[index]) {
			e.tokenUses[operand]++
		}
	}
	return types, body, nil
}

// operandTypes returns the types of the named operands without writing or
// consuming them.
func (e *astEncoder) operandTypes(names []string) ([]Type, error) {
	var types []Type
	for _, operand := range names {
		index, exists := e.values[operand]
		if !exists {
			return nil, astUnsupported("undefined operand %s", operand)
		}
		types = append(types, e.valueTypes[index])
	}
	return types, nil
}

// segments appends the named operands in attribute-sized segments: each
// group of groups in turn, a variadic group after its count. The flags
// already say which optional groups are present.
func (e *astEncoder) segments(body []byte, spec opSpec, groups []int, names []string) ([]Type, []byte, error) {
	var types []Type
	for i, n := range groups {
		if spec.Operands[i] == operandVariadic {
			body = appendVarInt(body, uint64(n))
		}
		var group []Type
		var err error
		group, body, err = e.operands(body, names[:n])
		if err != nil {
			return nil, nil, err
		}
		types, names = append(types, group...), names[n:]
	}
	return types, body, nil
}

// operandGroups returns the sizes of the operand groups of an operation
// with attribute-sized segments, after checking them against its opSpec:
// a plain group has one operand and an optional group at most one.
func operandGroups(o astOp, spec opSpec, result Type, operands []Type) ([]int, error) {
	groups, err := o.groups(result, operands)
	if err != nil {
		return nil, err
	}
	total := 0
	if len(groups) != len(spec.Operands) {
		return nil, astUnsupported("%s has %d operand groups, not %d", o.name, len(spec.Operands), len(groups))
	}
	for i, n := range groups {
		switch kind := spec.Operands[i]; {
		case n < 0, kind == operandPlain && n != 1, kind == operandOptional && n > 1:
			return nil, astUnsupported("%s operand group %d of %d operands", o.name, i, n)
		}
		total += n
	}
	if total != len(operands) {
		return nil, astUnsupported("operand arity in %s", o.name)
	}
	return groups, nil
}

// variadicOperands returns the number of operands in the variadic groups
// of an operation whose group sizes are groups.
func variadicOperands(spec opSpec, groups []int) int {
	total := 0
	for i, n := range groups {
		if spec.Operands[i] == operandVariadic {
			total += n
		}
	}
	return total
}

// results defines the named results with the given types.
func (e *astEncoder) results(names []string, types []Type) error {
	for j, res := range names {
		if _, exists := e.values[res]; exists || !strings.HasPrefix(res, "%") {
			return astUnsupported("duplicate or unnamed result %s", res)
		}
		e.define(res, types[j])
	}
	return nil
}

func sameASTShape(a, b *TileType) bool {
	if len(a.Shape) != len(b.Shape) {
		return false
	}
	for i := range a.Shape {
		if a.Shape[i] != b.Shape[i] {
			return false
		}
	}
	return true
}

func astTokenType(t Type) bool {
	return t != nil && t.Kind() == KindToken
}

// BytecodeGen.cpp:558 tests Operator::isVariadic, including variadic operands,
// before writing the result count. The vendored return goldens independently
// pin its zero result count followed by its zero operand count. opSpec's
// VariadicResults alone is therefore insufficient for this field.
func astResultCountField(spec opSpec) bool {
	if spec.VariadicResults {
		return true
	}
	for _, operand := range spec.Operands {
		if operand == operandVariadic {
			return true
		}
	}
	return false
}

// astBoolArrays names the attributes that are dense bool arrays with one
// element for each operand of the operation's variadic operand groups:
// the index operands of a view access (Ops.td:3003, RequireSameOperandRank).
// One is written as an element count and then a byte for each element.
// The vendor's parser reads an absent one as all false, so that is what
// an absent one is written as, and an all-false one is not printed.
var astBoolArrays = map[string]bool{"inbounds": true}

// encodeASTAttrs appends the flags and the attributes of an operation.
// groups holds the sizes of its operand groups if they are written in
// attribute-sized segments and is nil otherwise.
func encodeASTAttrs(body []byte, opcode string, spec opSpec, attrs map[string]string, result Type, bm *BytecodeModule, version BytecodeVersion, groups []int) ([]byte, error) {
	for name, value := range attrs {
		found := false
		for _, a := range spec.Attributes {
			if a.Name == name {
				found = true
				if !versionAtLeast(version, a.Since) && !omittable(opcode, a, value) {
					return nil, astUnsupported("%s attribute %s requires bytecode version %s, writing %s", opcode, name, a.Since, version)
				}
			}
		}
		if !found {
			return nil, astUnsupported("unknown attribute %q", name)
		}
	}
	var flags uint64
	for i, flag := range spec.Flags {
		if flag.Operand {
			if groups == nil {
				return nil, astUnsupported("optional operand %s without operand segments", flag.Name)
			}
			if groups[flag.Index] != 0 {
				flags |= 1 << i
			}
			continue
		}
		value, present := attrs[flag.Name]
		if present {
			// An optional attribute other than a unit is written after
			// the flags with the others.
			if _, enum := astEnums[flag.Name]; !spec.Attributes[flag.Index].Unit && !enum && flag.Name != "optimization_hints" {
				return nil, astUnsupported("attribute representation %s", flag.Name)
			}
			if spec.Attributes[flag.Index].Unit && value != "unit" {
				return nil, astUnsupported("unit attribute %s has payload", flag.Name)
			}
			flags |= 1 << i
		}
	}
	if spec.flagsAt(version) {
		body = appendVarInt(body, flags)
	} else if flags != 0 {
		return nil, astUnsupported("%s has optional fields that require bytecode version %s, writing %s", opcode, spec.flagsSince(), version)
	}
	for _, a := range spec.Attributes {
		value, present := attrs[a.Name]
		if a.Unit || (a.Optional && !present) || !versionAtLeast(version, a.Since) {
			continue
		}
		if astBoolArrays[a.Name] {
			array := make(boolArray, variadicOperands(spec, groups))
			if present {
				var err error
				if array, err = parseBoolArray(value); err != nil {
					return nil, astUnsupported("attribute %s: %v", a.Name, err)
				}
			}
			if n := variadicOperands(spec, groups); len(array) != n {
				return nil, astUnsupported("%s has %d elements for %d index operands", a.Name, len(array), n)
			}
			body = appendVarInt(body, uint64(len(array)))
			for _, b := range array {
				body = append(body, byte(b2u(b)))
			}
			continue
		}
		if !present {
			return nil, astUnsupported("missing attribute %s", a.Name)
		}
		if a.Name == "value" {
			var err error
			body, err = encodeConstantAttr(body, bm, result, value)
			if err != nil {
				return nil, err
			}
			continue
		}
		if astSymbolAttrs[a.Name] {
			name, ok := symbolName(value)
			if !ok {
				return nil, astUnsupported("attribute %s %s is not a symbol @name", a.Name, value)
			}
			body = appendVarInt(body, uint64(registerString(&bm.Strings, name)))
			continue
		}
		quoted := strings.HasPrefix(value, "\"") || strings.HasSuffix(value, "\"")
		if quoted {
			var err error
			value, err = strconv.Unquote(value)
			if err != nil {
				return nil, astUnsupported("invalid quoted attribute %s", a.Name)
			}
		}
		if astStringAttrs[a.Name] {
			if !quoted {
				return nil, astUnsupported("attribute %s must be a quoted string", a.Name)
			}
			body = appendVarInt(body, uint64(registerString(&bm.Strings, value)))
			continue
		}
		if a.Name == "optimization_hints" {
			hints, err := ParseOptHints(value)
			if err != nil {
				return nil, err
			}
			body = encodeOptHintsInline(body, hints, bm)
			continue
		}
		if a.Name == "predicate" {
			var err error
			if body, err = encodePredicate(body, value); err != nil {
				return nil, err
			}
			continue
		}
		if astIntAttrs[a.Name] {
			var err error
			if body, err = encodeIntAttr(body, a.Name, value); err != nil {
				return nil, err
			}
			continue
		}
		choices, known := astEnums[a.Name]
		if !known {
			return nil, astUnsupported("attribute representation %s", a.Name)
		}
		index := -1
		for i, choice := range choices {
			if value == choice {
				index = i
			}
		}
		if index < 0 {
			return nil, astUnsupported("invalid %s value %q", a.Name, value)
		}
		body = appendVarInt(body, uint64(index))
	}
	return body, nil
}

type astCursor struct {
	data []byte
	off  int
}

// decodeASTPoolType checks references and lengths for the types used by the
// supported AST subset. Other structural types retain the existing inspection
// decoder; checkASTType forbids them at the AST admission boundary.
func decodeASTPoolType(tag uint64, payload []byte, pool []Type, version BytecodeVersion) (Type, error) {
	switch TypeKind(tag) {
	case KindPointer:
		return decodeMemoryPointer(payload, pool, version)
	case KindTensorView:
		return decodeTensorView(payload, pool, version)
	case KindPartitionView:
		return decodePartitionView(payload, pool, version)
	case KindStridedView:
		return decodeStridedView(payload, pool)
	case KindGatherScatter:
		return decodeGatherScatterView(payload, pool)
	}
	if TypeKind(tag) != KindTile && TypeKind(tag) != KindFunction {
		t := decodeType(tag, payload, pool, version)
		if _, primitive := t.(PrimitiveType); primitive || tag == uint64(KindToken) {
			if len(payload) != 0 {
				return nil, fmt.Errorf("tileir: trailing primitive type payload")
			}
		}
		return t, nil
	}
	c := astCursor{data: payload}
	readType := func() (Type, error) {
		index, err := c.uint()
		if err != nil || index >= uint64(len(pool)) || pool[index] == nil {
			return nil, fmt.Errorf("tileir: invalid type pool reference")
		}
		return pool[index], nil
	}
	var typ Type
	if TypeKind(tag) == KindTile {
		element, err := readType()
		if err != nil {
			return nil, err
		}
		count, err := c.uint()
		if err != nil || count > uint64((len(payload)-c.off)/8) {
			return nil, fmt.Errorf("tileir: invalid tile shape length")
		}
		var shape []int64
		for i := uint64(0); i < count; i++ {
			shape = append(shape, int64(binary.LittleEndian.Uint64(payload[c.off:c.off+8])))
			c.off += 8
		}
		typ = NewTile(shape, element)
	} else {
		var parts [2][]Type
		for i := range parts {
			count, err := c.uint()
			if err != nil || count > uint64(len(payload)-c.off) {
				return nil, fmt.Errorf("tileir: invalid function type arity")
			}
			for j := uint64(0); j < count; j++ {
				t, err := readType()
				if err != nil {
					return nil, err
				}
				parts[i] = append(parts[i], t)
			}
		}
		typ = NewFunction(parts[0], parts[1])
	}
	if c.off != len(payload) {
		return nil, fmt.Errorf("tileir: trailing type payload")
	}
	return typ, nil
}

func (c *astCursor) uint() (uint64, error) {
	value, n := binary.Uvarint(c.data[c.off:])
	if n <= 0 {
		return 0, fmt.Errorf("tileir: malformed varint at body offset %d", c.off)
	}
	c.off += n
	return value, nil
}

func decodeASTBody(body []byte, types []Type, constants [][]byte, strs []string, signature Type, version BytecodeVersion) ([]*Operation, error) {
	if !astVersion(version) {
		return nil, astUnsupported("body version %s", version)
	}
	sig, ok := signature.(*FunctionType)
	if !ok || sig == nil {
		return nil, astUnsupported("function signature type")
	}
	for _, t := range append(append([]Type(nil), sig.Inputs...), sig.Results...) {
		if err := checkASTType(t); err != nil {
			return nil, err
		}
		if viewType(t) {
			return nil, astUnsupported("signature with view type %s", t)
		}
	}
	d := &astDecoder{
		c:         astCursor{data: body},
		types:     types,
		constants: constants,
		strings:   strs,
		version:   version,
		returns:   sig.Results,
		values:    append([]Type(nil), sig.Inputs...),
		tokenUses: make(map[uint64]int),
	}
	for i := range d.values {
		d.names = append(d.names, fmt.Sprintf("%%arg%d", i))
	}
	var ops []*Operation
	for d.c.off < len(body) {
		op, err := d.op()
		if err != nil {
			return nil, err
		}
		if op.OpCode == "cuda_tile.return" && d.c.off != len(body) {
			return nil, fmt.Errorf("tileir: operations after return")
		}
		ops = append(ops, op)
	}
	if len(ops) == 0 || ops[len(ops)-1].OpCode != "cuda_tile.return" {
		return nil, fmt.Errorf("tileir: body has no return")
	}
	terminal, err := checkMemoryChain(ops, sig.Inputs, sig.Results, true)
	if err != nil {
		return nil, err
	}
	for i, t := range d.values {
		if astTokenType(t) && d.tokenUses[uint64(i)] == 0 && d.names[i] != terminal {
			return nil, astUnsupported("token value %d must have at least one consumer", i)
		}
	}
	return ops, nil
}

// astDecoder reads one function body. values and names hold the type and
// printed name of each value index in scope; a region block truncates them
// on exit (BytecodeReader.cpp:1567). Printed names come from next, which
// never goes back, so a name is never reused.
type astDecoder struct {
	c         astCursor
	types     []Type
	constants [][]byte
	strings   []string
	version   BytecodeVersion
	returns   []Type
	values    []Type
	names     []string
	next      int
	tokenUses map[uint64]int
	depth     int        // number of enclosing regions
	reduces   int        // number of enclosing reduce regions
	frames    []astFrame // the enclosing operations with regions, outermost first
}

// name returns a fresh printed value name.
func (d *astDecoder) name() string {
	n := fmt.Sprintf("%%%d", d.next)
	d.next++
	return n
}

// operands reads count value indices and returns their names and types.
func (d *astDecoder) operands(count uint64) ([]string, []Type, error) {
	if count > uint64(len(d.c.data)-d.c.off) {
		return nil, nil, fmt.Errorf("tileir: operand count exceeds body")
	}
	var names []string
	var types []Type
	for i := uint64(0); i < count; i++ {
		index, err := d.c.uint()
		if err != nil || index >= uint64(len(d.values)) {
			return nil, nil, fmt.Errorf("tileir: undefined operand index")
		}
		names = append(names, d.names[index])
		types = append(types, d.values[index])
		if astTokenType(d.values[index]) {
			d.tokenUses[index]++
		}
	}
	return names, types, nil
}

// segments reads operands written in attribute-sized segments into
// op.Operands and returns the size of each group and the operand types.
// A variadic group follows its count, and an optional group is present if
// its bit of flags is set.
func (d *astDecoder) segments(op *Operation, spec opSpec, flags uint64) ([]int, []Type, error) {
	var groups []int
	var types []Type
	for i, kind := range spec.Operands {
		count := uint64(1)
		switch kind {
		case operandVariadic:
			var err error
			if count, err = d.c.uint(); err != nil {
				return nil, nil, err
			}
		case operandOptional:
			bit := slices.IndexFunc(spec.Flags, func(f flagBit) bool { return f.Operand && f.Index == i })
			if bit < 0 || flags&(1<<bit) == 0 {
				count = 0
			}
		}
		names, group, err := d.operands(count)
		if err != nil {
			return nil, nil, err
		}
		op.Operands = append(op.Operands, names...)
		types = append(types, group...)
		groups = append(groups, int(count))
	}
	return groups, types, nil
}

// boolArray reads a dense bool array attribute: an element count and
// then a byte, 0 or 1, for each element.
func (d *astDecoder) boolArray() (boolArray, error) {
	count, err := d.c.uint()
	if err != nil || count > uint64(len(d.c.data)-d.c.off) {
		return nil, fmt.Errorf("tileir: invalid dense bool array length")
	}
	array := make(boolArray, count)
	for i := range array {
		b := d.c.data[d.c.off]
		if b > 1 {
			return nil, fmt.Errorf("tileir: invalid dense bool array element %d", b)
		}
		array[i] = b == 1
		d.c.off++
	}
	return array, nil
}

// resultTypes reads count result type indices.
func (d *astDecoder) resultTypes(count uint64) ([]Type, error) {
	if count > uint64(len(d.c.data)-d.c.off) {
		return nil, fmt.Errorf("tileir: result count exceeds body")
	}
	var results []Type
	for j := uint64(0); j < count; j++ {
		index, err := d.c.uint()
		if err != nil || index >= uint64(len(d.types)) || d.types[index] == nil {
			return nil, fmt.Errorf("tileir: invalid result type index")
		}
		t := d.types[index]
		if err := checkASTType(t); err != nil {
			return nil, err
		}
		results = append(results, t)
	}
	return results, nil
}

// define names results and brings them into scope.
func (d *astDecoder) define(op *Operation, results []Type) {
	for _, t := range results {
		n := d.name()
		op.Results = append(op.Results, n)
		d.values = append(d.values, t)
		d.names = append(d.names, n)
	}
	if len(results) != 0 {
		result := resultTuple(results)
		op.TypeVal, op.Type = result, result.String()
	}
}

func (d *astDecoder) op() (*Operation, error) {
	c := &d.c
	code, err := c.uint()
	if err != nil {
		return nil, err
	}
	name, known := OpcodeNames[uint32(code)]
	short := strings.TrimPrefix(name, "cuda_tile.")
	if r, ok := lookupRegionOp(name); code <= math.MaxUint32 && known && ok {
		return d.regionOp(r)
	}
	ao, ok := lookupBodyOp(short)
	if code > math.MaxUint32 || !known || !ok {
		return nil, astUnsupported("body opcode 0x%x at offset %d", code, c.off)
	}
	if d.depth > 0 && !ao.regionBody(d.reduces == 0) {
		return nil, astUnsupported("%s inside a region", name)
	}
	spec, _ := astOpSpec(name)
	if !versionAtLeast(d.version, spec.Since) {
		return nil, astUnsupported("%s in a version %s body", name, d.version)
	}
	nres := uint64(spec.NumResults)
	if astResultCountField(spec) {
		count, err := c.uint()
		if err != nil || (count != nres && !spec.VariadicResults) {
			return nil, fmt.Errorf("tileir: invalid result count")
		}
		nres = count
	}
	op := &Operation{OpCode: name}
	results, err := d.resultTypes(nres)
	if err != nil {
		return nil, err
	}
	var result Type
	if len(results) != 0 {
		result = resultTuple(results)
	}
	var flags uint64
	if spec.flagsAt(d.version) {
		flags, err = c.uint()
		if err != nil || flags>>len(spec.Flags) != 0 {
			return nil, fmt.Errorf("tileir: invalid operation flags")
		}
		for bit, f := range spec.Flags {
			if !f.Operand && flags&(1<<bit) != 0 && !versionAtLeast(d.version, spec.Attributes[f.Index].Since) {
				return nil, fmt.Errorf("tileir: %s flag %s in a version %s body", name, f.Name, d.version)
			}
		}
	}
	if memoryOp(name) && flags&3 != 0 {
		return nil, astUnsupported("memory scope or optimization hints")
	}
	var attrs []string
	arrays := -1 // the length of the operation's dense bool arrays, if it has any
	for i, a := range spec.Attributes {
		if a.Optional && !a.Unit && memoryOp(name) {
			continue
		}
		if !versionAtLeast(d.version, a.Since) {
			// A reader gives an attribute its file is too old to hold
			// the default.
			if def, ok := attrDefaults[name][a.Name]; ok && !a.Optional {
				attrs = append(attrs, a.Name+" = "+def)
			}
			continue
		}
		if a.Optional && !a.Unit {
			if bit := slices.IndexFunc(spec.Flags, func(f flagBit) bool { return !f.Operand && f.Index == i }); bit >= 0 {
				if _, enum := astEnums[a.Name]; flags&(1<<bit) != 0 && !enum && a.Name != "optimization_hints" {
					return nil, astUnsupported("attribute representation %s", a.Name)
				}
				if flags&(1<<bit) == 0 {
					continue
				}
			}
		}
		if astBoolArrays[a.Name] {
			array, err := d.boolArray()
			if err != nil {
				return nil, err
			}
			if arrays >= 0 && arrays != len(array) {
				return nil, fmt.Errorf("tileir: dense bool arrays of different lengths")
			}
			arrays = len(array)
			if slices.Contains(array, true) {
				attrs = append(attrs, a.Name+" = "+array.String())
			}
			continue
		}
		if a.Unit {
			for bit, f := range spec.Flags {
				if f.Index == i && flags&(1<<bit) != 0 {
					attrs = append(attrs, a.Name)
				}
			}
			continue
		}
		if astSymbolAttrs[a.Name] {
			index, err := c.uint()
			if err != nil || index >= uint64(len(d.strings)) || d.strings[index] == "" {
				return nil, fmt.Errorf("tileir: invalid symbol index for %s", a.Name)
			}
			attrs = append(attrs, a.Name+" = @"+symbolSuffix(d.strings[index]))
			continue
		}
		if astStringAttrs[a.Name] {
			index, err := c.uint()
			if err != nil || index >= uint64(len(d.strings)) {
				return nil, fmt.Errorf("tileir: invalid string index for %s", a.Name)
			}
			attrs = append(attrs, a.Name+" = "+strconv.Quote(d.strings[index]))
			continue
		}
		if a.Name == "optimization_hints" {
			hints, err := decodeOptHintsInline(c, d.strings, d.types)
			if err != nil {
				return nil, err
			}
			attrs = append(attrs, a.Name+" = "+hints.String())
			continue
		}
		if a.Name == "predicate" {
			text, err := d.predicate()
			if err != nil {
				return nil, err
			}
			attrs = append(attrs, a.Name+" = "+text)
			continue
		}
		if astIntAttrs[a.Name] {
			text, err := d.intAttr(a.Name)
			if err != nil {
				return nil, err
			}
			attrs = append(attrs, a.Name+" = "+text)
			continue
		}
		index, err := c.uint()
		if err != nil {
			return nil, err
		}
		if a.Name == "value" {
			text, err := d.constantAttr(index, result)
			if err != nil {
				return nil, err
			}
			attrs = append(attrs, text)
		} else {
			choices := astEnums[a.Name]
			if index >= uint64(len(choices)) {
				return nil, fmt.Errorf("tileir: invalid %s enum", a.Name)
			}
			attrs = append(attrs, a.Name+" = "+choices[index])
			if memoryOp(name) && !memoryOrderingAllowed(name, index) {
				return nil, fmt.Errorf("tileir: invalid memory ordering for %s", name)
			}
		}
	}
	if len(attrs) != 0 {
		op.Attributes = "{" + strings.Join(attrs, ", ") + "}"
	}
	if err := checkAttributes(ao, op.Attributes); err != nil {
		return nil, err
	}
	count := uint64(len(spec.Operands))
	if memoryOp(name) {
		count = memoryOperandCount(name, flags)
	}
	if spec.EncodeOperandCount {
		count, err = c.uint()
		if err != nil {
			return nil, err
		}
	}
	var operands []Type
	var groups []int
	if ao.groups == nil {
		op.Operands, operands, err = d.operands(count)
	} else {
		groups, operands, err = d.segments(op, spec, flags)
	}
	if err != nil {
		return nil, err
	}
	if err := ao.check(short, result, operands, d.returns); err != nil {
		return nil, err
	}
	if short == "join_tokens" {
		for i, opnd := range op.Operands {
			if slices.Contains(op.Operands[:i], opnd) {
				return nil, astUnsupported("duplicate token operand %s in join_tokens", opnd)
			}
		}
	}
	if ao.typed != nil {
		values, err := astAttributes(op.Attributes)
		if err != nil {
			return nil, err
		}
		if err := ao.typed(values, result, operands); err != nil {
			return nil, err
		}
	}
	if ao.groups != nil {
		expected, err := operandGroups(ao, spec, result, operands)
		if err != nil || !slices.Equal(expected, groups) {
			return nil, fmt.Errorf("tileir: operand groups of %s disagree with its types", name)
		}
	}
	if n := variadicOperands(spec, groups); arrays >= 0 && arrays != n {
		return nil, fmt.Errorf("tileir: dense bool array of %d elements for %d index operands", arrays, n)
	}
	if memoryOp(name) {
		expected, err := memoryFlags(name, operands)
		if err != nil || expected != flags {
			return nil, fmt.Errorf("tileir: memory operand groups disagree with flags")
		}
	}
	d.define(op, results)
	return op, nil
}
