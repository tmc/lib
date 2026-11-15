package tileir

import (
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir/tileprintf"
)

// utilityOps returns the debugging and hinting operations: assert,
// assume and print_tko.
func utilityOps() []astOp {
	return []astOp{
		{name: "assert", check: checkAssert},
		{name: "assume", check: checkAssume, attrs: checkAssumeAttrs},
		{name: "print_tko", check: checkPrint, groups: printGroups, typed: checkPrintFormat, region: outsideReduce},
	}
}

// astStringAttrs names the attributes written as an index into the
// string table: the message of assert and the format of print_tko
// (BytecodeWriter.cpp:1228-1232).
var astStringAttrs = map[string]bool{"message": true, "str": true}

// astSymbolAttrs names the attributes that refer to a symbol of the
// module, @name, written as the index of the name in the string table
// (BytecodeReader.cpp:1939-1950).
var astSymbolAttrs = map[string]bool{"name": true}

// checkAssert checks the operand of assert (Ops.td:233): a tile of i1 of
// any shape, and no result. It has no memory token: the vendor leaves
// the order of an assert against memory operations to the compiler.
func checkAssert(name string, result Type, operands, returns []Type) error {
	if result != nil {
		return astUnsupported("assert has no result")
	}
	if len(operands) != 1 {
		return astUnsupported("assert needs one operand")
	}
	tt, ok := operands[0].(*TileType)
	if !ok || tt == nil || tt.ElementType == nil || tt.ElementType.Kind() != KindInt1 {
		return astUnsupported("assert needs a tile of i1")
	}
	return nil
}

// The predicate of assume is a self-contained attribute: its tag, and
// then the fields of the attribute (BytecodeAttrOpcodes.td:48,
// BytecodeAttrCodeGen.cpp:1269-1290). Only div_by with no every and
// along is written: its divisor, a varint, and a flags varint of zero.
// same_elements and bounded, and div_by with a group, are not.
const (
	predicateDivBy     = 8
	maxAssumedDivisor  = 1 << 62 // DivByAttr::verifyWithAssumeOp
	predicateTextStart = "div_by<"
)

// parseDivBy returns the divisor of the predicate text div_by<N>.
func parseDivBy(text string) (uint64, error) {
	rest, ok := strings.CutPrefix(text, predicateTextStart)
	if ok {
		rest, ok = strings.CutSuffix(rest, ">")
	}
	if !ok {
		return 0, astUnsupported("assume predicate %q: only div_by<N> is written", text)
	}
	if strings.Contains(rest, ",") {
		return 0, astUnsupported("assume predicate %q: only div_by<N> is written, with no every and along", text)
	}
	n, err := strconv.ParseUint(rest, 10, 63)
	if err != nil || n == 0 || n&(n-1) != 0 || n > maxAssumedDivisor {
		return 0, astUnsupported("assume predicate %q: the divisor must be a power of 2 from 1 to 2^62", text)
	}
	return n, nil
}

func encodePredicate(body []byte, text string) ([]byte, error) {
	n, err := parseDivBy(text)
	if err != nil {
		return nil, err
	}
	body = appendVarInt(body, predicateDivBy)
	body = appendVarInt(body, n)
	return appendVarInt(body, 0), nil
}

// predicate reads the predicate attribute of assume and returns its
// printed text.
func (d *astDecoder) predicate() (string, error) {
	tag, err := d.c.uint()
	if err != nil {
		return "", err
	}
	if tag != predicateDivBy {
		return "", astUnsupported("assume predicate with attribute tag %d", tag)
	}
	n, err := d.c.uint()
	if err != nil {
		return "", err
	}
	flags, err := d.c.uint()
	if err != nil {
		return "", err
	}
	if flags != 0 {
		return "", astUnsupported("div_by with every and along")
	}
	text := predicateTextStart + strconv.FormatUint(n, 10) + ">"
	if _, err := parseDivBy(text); err != nil {
		return "", err
	}
	return text, nil
}

// checkAssumeAttrs checks the predicate text of assume.
func checkAssumeAttrs(attrs map[string]string, text string) error {
	if _, err := parseDivBy(attrs["predicate"]); err != nil {
		return err
	}
	return nil
}

// checkAssume checks the operand and result types of assume: the same
// type, which the vendor verifier restricts for div_by
// (Attributes.cpp:304) to a tile of integers or pointers or a tensor
// view. An i1 element is refused: no divisor but 1 says anything of it.
func checkAssume(name string, result Type, operands, returns []Type) error {
	if len(operands) != 1 || result == nil || !typeEqual(result, operands[0]) {
		return astUnsupported("assume needs one operand and a result of its type")
	}
	switch t := operands[0].(type) {
	case *TensorViewType:
		return nil
	case *TileType:
		if t == nil {
			break
		}
		if p, ok := t.ElementType.(PrimitiveType); ok && p.IsInt() && p.Kind() != KindInt1 {
			return nil
		}
		if _, ok := t.ElementType.(*PointerType); ok {
			return nil
		}
	}
	return astUnsupported("assume div_by needs a tile of integers or pointers, or a tensor view")
}

// printGroups returns the operand groups of print_tko: its arguments, and
// the token if the last operand is one.
func printGroups(result Type, operands []Type) ([]int, error) {
	if n := len(operands); n > 0 && astTokenType(operands[n-1]) {
		return []int{n - 1, 1}, nil
	}
	return []int{len(operands), 0}, nil
}

// checkPrint checks the types of print_tko: tiles of integers or floats
// to format and the token it yields, which orders it after the token it
// takes.
func checkPrint(name string, result Type, operands, returns []Type) error {
	if !astTokenType(result) {
		return astUnsupported("print_tko yields a token")
	}
	n := len(operands)
	if n > 0 && astTokenType(operands[n-1]) {
		n--
	}
	for _, t := range operands[:n] {
		tt, ok := t.(*TileType)
		if !ok || tt == nil {
			return astUnsupported("print_tko prints tiles")
		}
		if p, ok := tt.ElementType.(PrimitiveType); !ok || !p.IsInt() && !p.IsFloat() {
			return astUnsupported("print_tko prints tiles of integers and floats, not %s", tt)
		}
	}
	return nil
}

// checkPrintFormat checks that the format of print_tko has as many
// expressions as it has arguments (PrintTkoOp::verify).
func checkPrintFormat(attrs map[string]string, result Type, operands []Type) error {
	format, err := strconv.Unquote(attrs["str"])
	if err != nil {
		return astUnsupported("print_tko format %s is not a quoted string", attrs["str"])
	}
	want, err := tileprintf.Expressions(format)
	if err != nil {
		return astUnsupported("print_tko: %v", err)
	}
	args := len(operands)
	if args > 0 && astTokenType(operands[args-1]) {
		args--
	}
	if want != args {
		return astUnsupported("print_tko format %q has %d expressions for %d arguments", format, want, args)
	}
	return nil
}
