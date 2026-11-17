package tileir

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// astBodyOps is the straight-line subset whose complete wire representation
// is supported here. Scalar pointer memory frames use the separately pinned
// spec in ast_memory.go. The region operations are in astRegionOps
// (region_bytecode.go). An opcode being in opSpecs is not an encoding
// promise.
var astBodyOps = map[string]bool{
	"constant": true, "make_token": true, "join_tokens": true, "return": true,
	"absf": true, "absi": true, "negf": true, "negi": true,
	"addf": true, "subf": true, "mulf": true, "divf": true,
	"addi": true, "subi": true, "muli": true,
	"maxf": true, "minf": true, "maxi": true, "mini": true,
	"andi": true, "ori": true, "xori": true,
	"cmpf": true, "cmpi": true, "select": true, "mmaf": true,
	"load_ptr_tko": true, "store_ptr_tko": true,
	"get_tile_block_id": true, "iota": true, "reshape": true,
	"broadcast": true, "exti": true, "offset": true, "ftof": true, "exp": true, "rsqrt": true,
}

// Values and ordering come from NVIDIA/cuda-tile AttrDefs.td at 7e8e2e68.
// Unit attributes have no payload: their presence is the flags bit itself.
var astEnums = map[string][]string{
	"rounding_mode":             {"nearest_even", "zero", "negative_inf", "positive_inf", "approx", "full", "nearest_int_to_zero", "nearest_away"},
	"overflow":                  {"none", "no_signed_wrap", "no_unsigned_wrap", "no_wrap"},
	"signedness":                {"unsigned", "signed"},
	"comparison_predicate":      {"equal", "not_equal", "less_than", "less_than_or_equal", "greater_than", "greater_than_or_equal"},
	"comparison_ordering":       {"unordered", "ordered"},
	"memory_ordering_semantics": {"weak", "relaxed", "acquire", "release", "acq_rel"},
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
		if _, ok := t.ElementType.(*PointerType); ok {
			return checkMemoryPointer(t)
		}
		if _, ok := t.ElementType.(PrimitiveType); !ok {
			return astUnsupported("tile element type must be a number")
		}
		if _, err := astElements(t); err != nil {
			return err
		}
		return checkASTType(t.ElementType)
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
// first. Function bodies in its subset are the same bytes in both; the
// function table entry differs (see funcFormVersion), and a file's version
// decides which operations and attributes it may contain.
var astVersions = []BytecodeVersion{{Major: 13, Minor: 4}, {Major: 13, Minor: 5}}

func astVersion(v BytecodeVersion) bool {
	for _, w := range astVersions {
		if v == w {
			return true
		}
	}
	return false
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
	if len(m.Globals) != 0 || len(m.Locations) != 0 {
		return nil, astUnsupported("global or debug sections")
	}
	bm := &BytecodeModule{Version: version, Producer: m.Producer}
	if m.Producer != "" {
		registerString(&bm.Strings, m.Producer)
	}
	names := make(map[string]bool)
	for _, fn := range m.Functions {
		if fn == nil || fn.Name == "" || names[fn.Name] {
			return nil, astUnsupported("nil, unnamed, or duplicate function")
		}
		names[fn.Name] = true
		if fn.OptHints != "" || fn.LocRef != "" || fn.Loc != (Location{}) {
			return nil, astUnsupported("function optimization hints or debug location")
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
			e.define(p.Name, t)
			inputs = append(inputs, t)
		}
		for _, text := range fn.Returns {
			t, err := astType(nil, text)
			if err != nil {
				return nil, err
			}
			e.returns = append(e.returns, t)
		}
		returns := e.returns
		if fn.Entry && len(returns) != 0 {
			return nil, astUnsupported("kernel entry cannot return values")
		}
		sig := NewFunction(inputs, returns)
		bfn := &BytecodeFunction{Name: fn.Name, Signature: sig, SignatureIndex: registerType(&bm.Types, sig), IsEntry: fn.Entry}
		if fn.Entry {
			bfn.EntryFlag = FuncKindKernel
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
			if astTokenType(e.valueTypes[index]) && e.tokenUses[name] != 1 && !(name == terminal && e.tokenUses[name] == 0) {
				return nil, astUnsupported("token %s must have exactly one consumer", name)
			}
		}
		bfn.Operations, err = decodeASTBody(bfn.BodyBytes, bm.Types, bm.Constants, sig, version)
		if err != nil {
			return nil, err
		}
		bm.Functions = append(bm.Functions, bfn)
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
	depth      int // number of enclosing regions
	reduces    int // number of enclosing reduce regions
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
	if op == nil || op.LocRef != "" || op.Loc != (Location{}) {
		return nil, astUnsupported("nil operation or debug location")
	}
	name := strings.TrimPrefix(op.OpCode, "cuda_tile.")
	if spec, ok := opSpecs[op.OpCode]; ok && spec.NumRegions > 0 {
		if astRegionOps[op.OpCode] {
			return e.regionOp(body, op, spec)
		}
		return nil, fmt.Errorf("%w: %w: %s has %d regions", ErrUnsupportedASTEncoding, ErrRegions, op.OpCode, spec.NumRegions)
	}
	if !astBodyOps[name] || op.OpCode != "cuda_tile."+name {
		return nil, astUnsupported("operation %q", op.OpCode)
	}
	if e.depth > 0 && !astRegionBodyOp(name, e.reduces == 0) {
		return nil, astUnsupported("%s inside a region", op.OpCode)
	}
	spec, ok := astOpSpec(op.OpCode)
	if !ok || spec.NumRegions != 0 || (spec.AttrSegments && !memoryOp(op.OpCode)) {
		return nil, astUnsupported("encoding shape for %q", op.OpCode)
	}
	if !versionAtLeast(version, spec.Since) {
		return nil, astUnsupported("%s requires bytecode version %s, writing %s", op.OpCode, spec.Since, version)
	}
	if len(op.Results) != spec.NumResults || (name == "return") != last {
		return nil, astUnsupported("result arity or misplaced return in %s", op.OpCode)
	}
	if spec.NumResults == 0 && (op.TypeVal != nil || op.Type != "") {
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
		body = appendVarInt(body, uint64(spec.NumResults))
	}
	if spec.NumResults != 0 {
		results, err = astResultTypes(op, spec.NumResults)
		if err != nil {
			return nil, err
		}
		result = resultTuple(results)
		for _, t := range results {
			body = appendVarInt(body, uint64(registerType(&bm.Types, t)))
		}
	}
	if memoryOp(op.OpCode) {
		body, err = encodeMemoryAttrs(body, op, attrs, values, e.valueTypes)
	} else {
		body, err = encodeASTAttrs(body, spec, attrs, result, bm, version)
	}
	if err != nil {
		return nil, err
	}
	if spec.EncodeOperandCount {
		body = appendVarInt(body, uint64(len(op.Operands)))
	} else if !memoryOp(op.OpCode) && len(op.Operands) != len(spec.Operands) {
		return nil, astUnsupported("operand arity in %s", op.OpCode)
	}
	operandTypes, body, err := e.operands(body, op.Operands)
	if err != nil {
		return nil, err
	}
	if err := checkASTOperands(name, result, operandTypes, e.returns); err != nil {
		return nil, err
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

func checkASTOperands(name string, result Type, operands, returns []Type) error {
	if handled, err := checkVectorOperands(name, result, operands); handled {
		return err
	}
	if name == "load_ptr_tko" || name == "store_ptr_tko" {
		return checkMemoryOperands(name, result, operands)
	}
	if name == "ftof" {
		return checkFloatConversion(result, operands)
	}
	if name == "return" {
		if len(operands) != len(returns) {
			return astUnsupported("return arity differs from function signature")
		}
		for i := range returns {
			if !typeEqual(operands[i], returns[i]) {
				return astUnsupported("return type mismatch")
			}
		}
		return nil
	}
	if name == "make_token" || name == "join_tokens" {
		if !astTokenType(result) || (name == "join_tokens" && len(operands) == 0) {
			return astUnsupported("invalid token operation")
		}
		for _, t := range operands {
			if !astTokenType(t) {
				return astUnsupported("non-token join operand")
			}
		}
		return nil
	}
	tile, ok := result.(*TileType)
	if !ok {
		return astUnsupported("numeric operation needs tile result")
	}
	if !tile.ElementType.IsNumber() {
		return astUnsupported("numeric operation has pointer element type")
	}
	if name == "constant" {
		return nil
	}
	// Ops.td:1844-1880 at NVIDIA/cuda-tile 7e8e2e68 permits full exp
	// for f32 and f64. Approximate exp is deliberately outside this codec.
	if name == "exp" && (len(operands) != 1 ||
		(tile.ElementType.Kind() != KindFloat32 && tile.ElementType.Kind() != KindFloat64)) {
		return astUnsupported("exp requires one f32 or f64 tile operand")
	}
	// The pinned Ops.td RsqrtOp schema has one same-type floating operand,
	// one result, optional flush_to_zero and no regions (opcode 0x5D).
	// Admit f32 only here; broader vendor types need separate qualification.
	if name == "rsqrt" && (len(operands) != 1 || tile.ElementType.Kind() != KindFloat32) {
		return astUnsupported("rsqrt requires one f32 tile operand")
	}

	if name == "mmaf" {
		if len(operands) != 3 || !typeEqual(result, operands[2]) || len(tile.Shape) != 2 {
			return astUnsupported("mmaf accumulator type or arity")
		}
		a, aok := operands[0].(*TileType)
		b, bok := operands[1].(*TileType)
		if !aok || !bok || len(a.Shape) != 2 || len(b.Shape) != 2 ||
			a.Shape[1] != b.Shape[0] || a.Shape[0] != tile.Shape[0] || b.Shape[1] != tile.Shape[1] ||
			!typeEqual(a.ElementType, b.ElementType) {
			return astUnsupported("mmaf tile shape or element type")
		}
		// NVIDIA Ops.td:1489-1534 requires equal input element types and
		// enumerates the accumulator/result types for each input type.
		input, output := a.ElementType.Kind(), tile.ElementType.Kind()
		supported := false
		switch input {
		case KindFloat8E4M3, KindFloat8E5M2, KindFloat16:
			supported = output == KindFloat16 || output == KindFloat32
		case KindBFloat16, KindTFloat32, KindFloat32:
			supported = output == KindFloat32
		case KindFloat64:
			supported = output == KindFloat64
		}
		if !supported {
			return astUnsupported("mmaf input/accumulator element type combination")
		}
		return nil
	}
	start := 0
	if name == "select" {
		mask, ok := operands[0].(*TileType)
		if !ok || mask.ElementType.Kind() != KindInt1 || !sameASTShape(mask, tile) {
			return astUnsupported("select predicate type")
		}
		start = 1
	}
	for _, operand := range operands[start:] {
		want := result
		if name == "cmpf" || name == "cmpi" {
			want = operands[0]
			source, ok := want.(*TileType)
			if !ok || tile.ElementType.Kind() != KindInt1 || !sameASTShape(source, tile) {
				return astUnsupported("comparison result type")
			}
		}
		if !typeEqual(operand, want) {
			return astUnsupported("operand/result type mismatch in %s", name)
		}
	}
	if strings.HasSuffix(name, "f") {
		source := tile
		if name == "cmpf" {
			source, _ = operands[0].(*TileType)
		}
		if !source.ElementType.IsFloat() {
			return astUnsupported("floating operation has integer type")
		}
	} else if strings.HasSuffix(name, "i") {
		source := tile
		if name == "cmpi" {
			source, _ = operands[0].(*TileType)
		}
		if !source.ElementType.IsInt() {
			return astUnsupported("integer operation has floating type")
		}
	}
	return nil
}

// checkFloatConversion admits only same-shape FP32 to FP64 and FP64 to FP32
// conversions. Ops.td:2198-2240 and CudaTile.cpp:2952-3010 also permit
// other float types and rounding modes; this subset pins nearest_even,
// valid for both directions there (strict widening and the f64 to f32 row).
func checkFloatConversion(result Type, operands []Type) error {
	to, ok := result.(*TileType)
	if !ok || to == nil || len(operands) != 1 {
		return astUnsupported("ftof needs one tile operand")
	}
	from, ok := operands[0].(*TileType)
	if !ok || from == nil || !sameASTShape(from, to) {
		return astUnsupported("ftof changes shape")
	}
	a, b := from.ElementType.Kind(), to.ElementType.Kind()
	if !(a == KindFloat32 && b == KindFloat64 || a == KindFloat64 && b == KindFloat32) {
		return astUnsupported("ftof supports only f32 and f64 conversion")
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

func encodeASTAttrs(body []byte, spec opSpec, attrs map[string]string, result Type, bm *BytecodeModule, version BytecodeVersion) ([]byte, error) {
	for name := range attrs {
		found := false
		for _, a := range spec.Attributes {
			if a.Name == name {
				found = true
				if !versionAtLeast(version, a.Since) {
					return nil, astUnsupported("attribute %s requires bytecode version %s, writing %s", name, a.Since, version)
				}
			}
		}
		if !found {
			return nil, astUnsupported("unknown attribute %q", name)
		}
	}
	var flags uint64
	for i, flag := range spec.Flags {
		value, present := attrs[flag.Name]
		if present {
			if value != "unit" {
				return nil, astUnsupported("unit attribute %s has payload", flag.Name)
			}
			flags |= 1 << i
		}
	}
	if spec.HasFlags() {
		body = appendVarInt(body, flags)
	}
	for _, a := range spec.Attributes {
		value, present := attrs[a.Name]
		if a.Unit || (a.Optional && !present) || !versionAtLeast(version, a.Since) {
			continue
		}
		if !present {
			return nil, astUnsupported("missing attribute %s", a.Name)
		}
		if a.Name == "value" {
			data, err := encodeASTConstant(result, value)
			if err != nil {
				return nil, err
			}
			index := len(bm.Constants)
			for i, old := range bm.Constants {
				if bytes.Equal(old, data) {
					index = i
					break
				}
			}
			if index == len(bm.Constants) {
				bm.Constants = append(bm.Constants, data)
			}
			body = appendVarInt(body, uint64(index))
			continue
		}
		if strings.HasPrefix(value, "\"") || strings.HasSuffix(value, "\"") {
			var err error
			value, err = strconv.Unquote(value)
			if err != nil {
				return nil, astUnsupported("invalid quoted attribute %s", a.Name)
			}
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

func constantWidth(kind TypeKind) int {
	switch kind {
	case KindInt1, KindInt8, KindFloat8E4M3, KindFloat8E5M2, KindFloat8E8M0:
		return 1
	case KindInt16, KindFloat16, KindBFloat16:
		return 2
	case KindTFloat32:
		return 3
	case KindInt32, KindFloat32:
		return 4
	case KindInt64, KindFloat64:
		return 8
	}
	return 0
}

func encodeASTConstant(typ Type, value string) ([]byte, error) {
	tile, ok := typ.(*TileType)
	if !ok {
		return nil, astUnsupported("constant result is not a tile")
	}
	n, err := astElements(tile)
	if err != nil {
		return nil, err
	}
	width := constantWidth(tile.ElementType.Kind())
	if width == 0 {
		return nil, astUnsupported("constant element type %s", tile.ElementType)
	}
	var data []byte
	if strings.HasPrefix(value, `dense<"0x`) && strings.HasSuffix(value, `">`) {
		data, err = hex.DecodeString(value[len(`dense<"0x`) : len(value)-2])
		if err != nil {
			return nil, astUnsupported("invalid dense hexadecimal payload")
		}
	} else {
		parts := []string{value}
		if strings.HasPrefix(value, "[") && strings.HasSuffix(value, "]") {
			parts = SplitOperands(value[1 : len(value)-1])
			if len(parts) != n {
				return nil, astUnsupported("constant list length differs from tile extent")
			}
		}
		for _, part := range parts {
			var bits uint64
			switch tile.ElementType.Kind() {
			case KindFloat32:
				f, e := strconv.ParseFloat(part, 32)
				err = e
				bits = uint64(math.Float32bits(float32(f)))
			case KindFloat64:
				f, e := strconv.ParseFloat(part, 64)
				err = e
				bits = math.Float64bits(f)
			case KindInt32, KindInt64:
				v, e := strconv.ParseInt(part, 0, width*8)
				err = e
				bits = uint64(v)
			default:
				return nil, astUnsupported("use dense hexadecimal bits for %s constants", tile.ElementType)
			}
			if err != nil {
				return nil, astUnsupported("constant %q: %v", part, err)
			}
			var raw [8]byte
			binary.LittleEndian.PutUint64(raw[:], bits)
			data = append(data, raw[:width]...)
		}
	}
	if err := checkConstantBytes(tile, n, width, data); err != nil {
		return nil, err
	}
	return append(appendVarInt(nil, uint64(len(data))), data...), nil
}

func checkConstantBytes(tile *TileType, n, width int, data []byte) error {
	if tile.ElementType.Kind() == KindInt1 {
		packed := n / 8
		if n%8 != 0 {
			packed++
		}
		if len(data) != packed && !(len(data) == 1 && (data[0] == 0 || data[0] == 0xff)) {
			return astUnsupported("invalid packed i1 constant length")
		}
	} else if len(data) != width && (n > int(^uint(0)>>1)/width || len(data) != n*width) {
		return astUnsupported("constant bytes do not match tile extent")
	}
	return nil
}

type astCursor struct {
	data []byte
	off  int
}

// decodeASTPoolType checks references and lengths for the types used by the
// supported AST subset. Other structural types retain the existing inspection
// decoder; checkASTType forbids them at the AST admission boundary.
func decodeASTPoolType(tag uint64, payload []byte, pool []Type, version BytecodeVersion) (Type, error) {
	if TypeKind(tag) == KindPointer {
		return decodeMemoryPointer(payload, pool, version)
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

func decodeASTBody(body []byte, types []Type, constants [][]byte, signature Type, version BytecodeVersion) ([]*Operation, error) {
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
	}
	d := &astDecoder{
		c:         astCursor{data: body},
		types:     types,
		constants: constants,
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
		if astTokenType(t) && d.tokenUses[uint64(i)] != 1 && !(d.names[i] == terminal && d.tokenUses[uint64(i)] == 0) {
			return nil, astUnsupported("token value %d must have exactly one consumer", i)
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
	version   BytecodeVersion
	returns   []Type
	values    []Type
	names     []string
	next      int
	tokenUses map[uint64]int
	depth     int // number of enclosing regions
	reduces   int // number of enclosing reduce regions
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
	if code <= math.MaxUint32 && known && astRegionOps[name] {
		return d.regionOp(name)
	}
	if code > math.MaxUint32 || !known || !astBodyOps[short] {
		return nil, astUnsupported("body opcode 0x%x at offset %d", code, c.off)
	}
	if d.depth > 0 && !astRegionBodyOp(short, d.reduces == 0) {
		return nil, astUnsupported("%s inside a region", name)
	}
	spec, _ := astOpSpec(name)
	if !versionAtLeast(d.version, spec.Since) {
		return nil, astUnsupported("%s in a version %s body", name, d.version)
	}
	if astResultCountField(spec) {
		count, err := c.uint()
		if err != nil || count != uint64(spec.NumResults) {
			return nil, fmt.Errorf("tileir: invalid result count")
		}
	}
	op := &Operation{OpCode: name}
	results, err := d.resultTypes(uint64(spec.NumResults))
	if err != nil {
		return nil, err
	}
	var result Type
	if len(results) != 0 {
		result = resultTuple(results)
	}
	var flags uint64
	if spec.HasFlags() {
		flags, err = c.uint()
		if err != nil || flags>>len(spec.Flags) != 0 {
			return nil, fmt.Errorf("tileir: invalid operation flags")
		}
	}
	if memoryOp(name) && flags&3 != 0 {
		return nil, astUnsupported("memory scope or optimization hints")
	}
	var attrs []string
	for i, a := range spec.Attributes {
		if a.Optional && !a.Unit && memoryOp(name) || !versionAtLeast(d.version, a.Since) {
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
		index, err := c.uint()
		if err != nil {
			return nil, err
		}
		if a.Name == "value" {
			if index >= uint64(len(d.constants)) {
				return nil, fmt.Errorf("tileir: invalid constant pool index")
			}
			pool := d.constants[index]
			length, n := binary.Uvarint(pool)
			tile, ok := result.(*TileType)
			if !ok || n <= 0 || length != uint64(len(pool)-n) {
				return nil, fmt.Errorf("tileir: malformed dense constant")
			}
			count, err := astElements(tile)
			if err != nil {
				return nil, err
			}
			width := constantWidth(tile.ElementType.Kind())
			if width == 0 {
				return nil, astUnsupported("constant type %s", tile.ElementType)
			}
			if err := checkConstantBytes(tile, count, width, pool[n:]); err != nil {
				return nil, err
			}
			attrs = append(attrs, `value = dense<"0x`+hex.EncodeToString(pool[n:])+`">`)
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
	// astModule decodes every body it encodes, so this is the single
	// rounding check for both directions.
	if short == "ftof" && op.Attributes != "{rounding_mode = nearest_even}" {
		return nil, astUnsupported("ftof requires rounding_mode = nearest_even")
	}
	if short == "exp" && op.Attributes != "{rounding_mode = full}" {
		return nil, astUnsupported("exp requires rounding_mode = full")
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
	op.Operands, operands, err = d.operands(count)
	if err != nil {
		return nil, err
	}
	if err := checkASTOperands(short, result, operands, d.returns); err != nil {
		return nil, err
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
