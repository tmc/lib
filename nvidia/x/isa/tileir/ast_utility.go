package tileir

import (
	"fmt"
	"math"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir/tileprintf"
)

// utilityOps returns the debugging and hinting operations: assert,
// assume and print_tko.
func utilityOps() []astOp {
	return []astOp{
		{name: "assert", check: checkAssert},
		{name: "assume", check: checkAssume, attrs: checkAssumeAttrs, typed: checkAssumeTyped},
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
// then the fields of the attribute (BytecodeAttrOpcodes.td:45-49,
// BytecodeAttrCodeGen.cpp:960-1040). Three predicates are written:
//
//	div_by<N>, div_by<N, every K along D>   tag 8: N, flags, [K, D]
//	same_elements<[C0, C1, ...]>            tag 9: the C as a LEVarSize
//	bounded<LB, UB>, with ? for no bound    tag 12: flags, [LB], [UB]
//
// The flags are a bitmask of the optional fields that follow, in order;
// K, D, LB and UB are signed varints (zigzag). The divisor is a varint.
const (
	predicateDivBy        = 8
	predicateSameElements = 9
	predicateBounded      = 12
	maxAssumedDivisor     = 1 << 62 // DivByAttr::verifyWithAssumeOp
)

// A predicate is the predicate of an assume.
type predicate struct {
	tag uint64

	divisor      uint64 // div_by
	every, along int64  // div_by, if hasEvery
	hasEvery     bool

	groups []int64 // same_elements: the group size along each dimension

	lb, ub       int64 // bounded, if hasLB, hasUB
	hasLB, hasUB bool
}

// String returns the text of p, which is the form parsePredicate reads and
// the vendor prints.
func (p predicate) String() string {
	switch p.tag {
	case predicateDivBy:
		if p.hasEvery {
			return fmt.Sprintf("div_by<%d, every %d along %d>", p.divisor, p.every, p.along)
		}
		return fmt.Sprintf("div_by<%d>", p.divisor)
	case predicateSameElements:
		parts := make([]string, len(p.groups))
		for i, g := range p.groups {
			parts[i] = strconv.FormatInt(g, 10)
		}
		return "same_elements<[" + strings.Join(parts, ", ") + "]>"
	case predicateBounded:
		lb, ub := "?", "?"
		if p.hasLB {
			lb = strconv.FormatInt(p.lb, 10)
		}
		if p.hasUB {
			ub = strconv.FormatInt(p.ub, 10)
		}
		return "bounded<" + lb + ", " + ub + ">"
	}
	return "predicate<?>"
}

// parsePredicate returns the predicate that text, as String writes it,
// says. It refuses another spelling of one: the text is compared with
// the bytecode's, which has one.
func parsePredicate(text string) (predicate, error) {
	var p predicate
	bad := func(format string, args ...any) (predicate, error) {
		return predicate{}, astUnsupported("assume predicate %q: "+format, append([]any{text}, args...)...)
	}
	body := func(name string) (string, bool) {
		rest, ok := strings.CutPrefix(text, name+"<")
		if ok {
			rest, ok = strings.CutSuffix(rest, ">")
		}
		return rest, ok
	}
	switch {
	case strings.HasPrefix(text, "div_by<"):
		rest, _ := body("div_by")
		num, group, hasGroup := strings.Cut(rest, ",")
		n, err := strconv.ParseUint(num, 10, 63)
		if err != nil || n == 0 || n&(n-1) != 0 || n > maxAssumedDivisor {
			return bad("the divisor must be a power of 2 from 1 to 2^62")
		}
		p = predicate{tag: predicateDivBy, divisor: n}
		if hasGroup {
			if _, err := fmt.Sscanf(strings.TrimPrefix(group, " "), "every %d along %d", &p.every, &p.along); err != nil {
				return bad("want div_by<N> or div_by<N, every K along D>")
			}
			p.hasEvery = true
		}
	case strings.HasPrefix(text, "same_elements<"):
		rest, _ := body("same_elements")
		list, ok := strings.CutPrefix(rest, "[")
		if ok {
			list, ok = strings.CutSuffix(list, "]")
		}
		if !ok {
			return bad("want same_elements<[C0, C1, ...]>")
		}
		p.tag = predicateSameElements
		if list != "" {
			for _, f := range strings.Split(list, ", ") {
				v, err := strconv.ParseInt(f, 10, 64)
				if err != nil {
					return bad("want same_elements<[C0, C1, ...]>")
				}
				p.groups = append(p.groups, v)
			}
		}
	case strings.HasPrefix(text, "bounded<"):
		rest, _ := body("bounded")
		lb, ub, ok := strings.Cut(rest, ",")
		ub = strings.TrimPrefix(ub, " ")
		if !ok {
			return bad("want bounded<LB, UB>, with ? for a bound that is not given")
		}
		p.tag = predicateBounded
		var err error
		if lb != "?" {
			if p.lb, err = strconv.ParseInt(lb, 10, 64); err != nil {
				return bad("want bounded<LB, UB>, with ? for a bound that is not given")
			}
			p.hasLB = true
		}
		if ub != "?" {
			if p.ub, err = strconv.ParseInt(ub, 10, 64); err != nil {
				return bad("want bounded<LB, UB>, with ? for a bound that is not given")
			}
			p.hasUB = true
		}
	default:
		return bad("only div_by, same_elements and bounded are written")
	}
	if p.String() != text {
		return bad("write it as %s", p)
	}
	return p, nil
}

func encodePredicate(body []byte, text string) ([]byte, error) {
	p, err := parsePredicate(text)
	if err != nil {
		return nil, err
	}
	body = appendVarInt(body, p.tag)
	switch p.tag {
	case predicateDivBy:
		body = appendVarInt(body, p.divisor)
		if !p.hasEvery {
			return appendVarInt(body, 0), nil
		}
		body = appendVarInt(body, 3)
		body = appendSignedVarInt(body, p.every)
		return appendSignedVarInt(body, p.along), nil
	case predicateSameElements:
		return appendLEVarSize(body, p.groups), nil
	default:
		var flags uint64
		if p.hasLB {
			flags |= 1
		}
		if p.hasUB {
			flags |= 2
		}
		body = appendVarInt(body, flags)
		if p.hasLB {
			body = appendSignedVarInt(body, p.lb)
		}
		if p.hasUB {
			body = appendSignedVarInt(body, p.ub)
		}
		return body, nil
	}
}

// appendSignedVarInt appends v as the vendor's writeSignedVarInt does: the
// zigzag encoding of v, as a varint.
func appendSignedVarInt(b []byte, v int64) []byte {
	return appendVarInt(b, uint64(v)<<1^uint64(v>>63))
}

// signedVarInt reads a signed varint.
func (c *astCursor) signedVarInt() (int64, error) {
	u, err := c.uint()
	if err != nil {
		return 0, err
	}
	return int64(u>>1) ^ -int64(u&1), nil
}

// predicate reads the predicate attribute of assume and returns its
// printed text.
func (d *astDecoder) predicate() (string, error) {
	tag, err := d.c.uint()
	if err != nil {
		return "", err
	}
	p := predicate{tag: tag}
	switch tag {
	case predicateDivBy:
		if p.divisor, err = d.c.uint(); err != nil {
			return "", err
		}
		flags, err := d.c.uint()
		if err != nil {
			return "", err
		}
		switch flags {
		case 0:
		case 3:
			p.hasEvery = true
			if p.every, err = d.c.signedVarInt(); err != nil {
				return "", err
			}
			if p.along, err = d.c.signedVarInt(); err != nil {
				return "", err
			}
		default:
			return "", astUnsupported("div_by with flags %d: every and along are written together", flags)
		}
	case predicateSameElements:
		if p.groups, err = d.c.ints(8); err != nil {
			return "", err
		}
	case predicateBounded:
		flags, err := d.c.uint()
		if err != nil {
			return "", err
		}
		if flags > 3 {
			return "", astUnsupported("bounded with flags %d", flags)
		}
		if p.hasLB = flags&1 != 0; p.hasLB {
			if p.lb, err = d.c.signedVarInt(); err != nil {
				return "", err
			}
		}
		if p.hasUB = flags&2 != 0; p.hasUB {
			if p.ub, err = d.c.signedVarInt(); err != nil {
				return "", err
			}
		}
	default:
		return "", astUnsupported("assume predicate with attribute tag %d", tag)
	}
	text := p.String()
	if _, err := parsePredicate(text); err != nil {
		return "", err
	}
	return text, nil
}

// checkAssumeAttrs checks the predicate text of assume: that it is one
// that is written.
func checkAssumeAttrs(attrs map[string]string, text string) error {
	_, err := parsePredicate(attrs["predicate"])
	return err
}

// checkAssume checks the operand and result types of assume: the same
// type. div_by takes a tile of integers or pointers or a tensor view
// (Attributes.cpp:308); the other predicates need a tile, which
// checkAssumeTyped checks with the attribute. An i1 element is refused for
// div_by: no divisor but 1 says anything of it.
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
		if p, ok := t.ElementType.(PrimitiveType); ok && p.IsInt() {
			return nil
		}
		if _, ok := t.ElementType.(*PointerType); ok {
			return nil
		}
	}
	return astUnsupported("assume needs a tile of integers or pointers, or a tensor view")
}

// checkAssumeTyped checks the predicate of assume against the type it is
// attached to, as the vendor verifiers do (Attributes.cpp:308-461).
func checkAssumeTyped(attrs map[string]string, result Type, operands []Type) error {
	p, err := parsePredicate(attrs["predicate"])
	if err != nil {
		return err
	}
	tile, _ := operands[0].(*TileType)
	elem := ""
	isInt, isPtr := false, false
	if tile != nil {
		if pt, ok := tile.ElementType.(PrimitiveType); ok && pt.IsInt() {
			isInt = true
		}
		_, isPtr = tile.ElementType.(*PointerType)
		elem = tile.ElementType.String()
	}
	switch p.tag {
	case predicateDivBy:
		if tile != nil && tile.ElementType.Kind() == KindInt1 {
			return astUnsupported("assume div_by needs a tile of integers or pointers, not of i1, or a tensor view")
		}
		if !p.hasEvery {
			return nil
		}
		if tile == nil {
			return astUnsupported("assume div_by every and along cannot be used on a tensor view")
		}
		rank := int64(len(tile.Shape))
		switch {
		case rank == 0:
			return astUnsupported("assume div_by every and along cannot be used on a 0D tile")
		case p.along < 0 || p.along >= rank:
			return astUnsupported("assume div_by along %d is not a dimension of a tile of rank %d", p.along, rank)
		case p.every < 0 || p.every > tile.Shape[p.along]:
			return astUnsupported("assume div_by every %d is not within 0 and the %d elements of dimension %d", p.every, tile.Shape[p.along], p.along)
		}
	case predicateSameElements:
		if tile == nil || !isInt && !isPtr {
			return astUnsupported("assume same_elements needs a tile of integers or pointers")
		}
		if len(p.groups) != len(tile.Shape) {
			return astUnsupported("assume same_elements has %d values for a tile of rank %d", len(p.groups), len(tile.Shape))
		}
		for d, g := range p.groups {
			if g < 0 || g > tile.Shape[d] {
				return astUnsupported("assume same_elements value %d is not within 0 and the %d elements of dimension %d", g, tile.Shape[d], d)
			}
		}
	case predicateBounded:
		if tile == nil || !isInt {
			return astUnsupported("assume bounded needs a tile of integers")
		}
		bits := uint(bitWidth(tile.ElementType.Kind()))
		lo, hi := int64(-1)<<(bits-1), int64(1)<<(bits-1)-1
		if bits == 64 {
			lo, hi = math.MinInt64, math.MaxInt64
		}
		for _, b := range []struct {
			has  bool
			v    int64
			what string
		}{{p.hasLB, p.lb, "lower"}, {p.hasUB, p.ub, "upper"}} {
			if b.has && (b.v < lo || b.v > hi) {
				return astUnsupported("assume bounded %s bound %d is not within [%d, %d] of %s", b.what, b.v, lo, hi, elem)
			}
		}
		if p.hasLB && p.hasUB && p.lb > p.ub {
			return astUnsupported("assume bounded lower bound %d is above the upper bound %d", p.lb, p.ub)
		}
	}
	return nil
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
