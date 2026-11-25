package lower

import (
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tileprintf"
)

// utilitySteps returns assert, assume and print_tko.
func utilitySteps() []stepOp {
	return []stepOp{
		{name: "assert", step: assert, result: anyResults},
		{name: "assume", step: assume, result: someResult},
		{name: "print_tko", step: printTko, result: someResult},
	}
}

// tileIndex returns the position of element i of a tile of shape shape, as
// the index of each dimension.
func tileIndex(shape []int64, i int) []int64 {
	idx := make([]int64, len(shape))
	for d := len(shape) - 1; d >= 0; d-- {
		idx[d] = int64(i) % shape[d]
		i /= int(shape[d])
	}
	return idx
}

// assert interprets assert: an error, which a device signals to the host,
// if an element of the condition is clear. A device may run on after
// it; the interpreter stops the launch.
func assert(c *call) ([]*tileValue, error) {
	if len(c.args) != 1 || c.args[0].typ == nil || c.args[0].kind() != tileir.KindInt1 {
		return nil, fmt.Errorf("assert needs one tile of i1")
	}
	cond := c.args[0]
	message, err := strconv.Unquote(tileAttr(c.op, "message"))
	if err != nil {
		return nil, fmt.Errorf("assert: message %s is not a quoted string", tileAttr(c.op, "message"))
	}
	failed, first := 0, -1
	for i, v := range cond.i {
		if v == 0 {
			if failed == 0 {
				first = i
			}
			failed++
		}
	}
	if failed == 0 {
		return nil, nil
	}
	if len(cond.typ.Shape) == 0 {
		return nil, fmt.Errorf("assertion failed: %s", message)
	}
	return nil, fmt.Errorf("assertion failed: %s (element %v of %d false)", message, tileIndex(cond.typ.Shape, first), failed)
}

// assume interprets assume: it returns its operand, after checking the
// predicate, which a device does not: a false one is undefined there.
// The predicates div_by, same_elements and bounded of a tile of integers
// are interpreted, with their groups; div_by on a pointer tile or tensor
// view validates the divisor and passes the value through.
func assume(c *call) ([]*tileValue, error) {
	if len(c.args) != 1 {
		return nil, fmt.Errorf("assume needs one operand")
	}
	x := c.args[0]
	pred := tileAttr(c.op, "predicate")
	if x.ptr != nil || x.view != nil {
		if strings.HasPrefix(pred, "div_by<") {
			rest := strings.TrimSuffix(strings.TrimPrefix(pred, "div_by<"), ">")
			num, _, _ := strings.Cut(rest, ",")
			n, err := strconv.ParseUint(num, 10, 63)
			if err != nil || n == 0 || n&(n-1) != 0 {
				return nil, fmt.Errorf("assume: predicate %q is not interpreted", pred)
			}
			return []*tileValue{x}, nil
		}
		return nil, fmt.Errorf("assume %s of a pointer or tensor view is not interpreted", pred)
	}
	if x.typ == nil || x.i == nil {
		return nil, fmt.Errorf("assume %s of a tile that is not of integers is not interpreted", pred)
	}
	shape := x.typ.Shape
	bits := intBits(x.kind())
	switch {
	case strings.HasPrefix(pred, "div_by<"):
		var n uint64
		var every, along int64
		rest := strings.TrimSuffix(strings.TrimPrefix(pred, "div_by<"), ">")
		num, group, grouped := strings.Cut(rest, ",")
		n, err := strconv.ParseUint(num, 10, 63)
		if err == nil && grouped {
			_, err = fmt.Sscanf(strings.TrimPrefix(group, " "), "every %d along %d", &every, &along)
			if err == nil && (every < 1 || along < 0 || along >= int64(len(shape))) {
				err = fmt.Errorf("every %d along %d does not fit a tile of rank %d", every, along, len(shape))
			}
		}
		if err != nil || n == 0 || n&(n-1) != 0 {
			return nil, fmt.Errorf("assume: predicate %q is not interpreted", pred)
		}
		for i, v := range x.i {
			k := int64(0)
			if grouped {
				k = tileIndex(shape, i)[along] % every
			}
			if k == 0 {
				// A multiple of a power of two has its low bits clear in
				// the two's complement encoding of a signed or an
				// unsigned reading.
				if uint64(v)&(n-1) != 0 {
					return nil, fmt.Errorf("assumption %s is false: element %v is %d", pred, tileIndex(shape, i), v)
				}
				continue
			}
			// The element before this one along the dimension is
			// stride elements back. The elements of a group increase
			// by one, as signed integers that do not wrap.
			prev := wrap(x.i[i-stride(shape, int(along))], bits)
			if v = wrap(v, bits); v != prev+1 || prev == math.MaxInt64 {
				return nil, fmt.Errorf("assumption %s is false: element %v is %d, not one more than the %d before it", pred, tileIndex(shape, i), v, prev)
			}
		}
	case strings.HasPrefix(pred, "same_elements<["):
		var groups []int64
		list := strings.TrimSuffix(strings.TrimPrefix(pred, "same_elements<["), "]>")
		for _, f := range strings.Split(list, ", ") {
			g, err := strconv.ParseInt(f, 10, 64)
			if err != nil || g < 0 {
				return nil, fmt.Errorf("assume: predicate %q is not interpreted", pred)
			}
			groups = append(groups, g)
		}
		if len(groups) != len(shape) {
			return nil, fmt.Errorf("assume: predicate %q does not fit a tile of rank %d", pred, len(shape))
		}
		for i, v := range x.i {
			idx := tileIndex(shape, i)
			first := 0
			for d, g := range groups {
				if g > 1 {
					idx[d] -= idx[d] % g
				}
				first += int(idx[d]) * stride(shape, d)
			}
			if v != x.i[first] {
				return nil, fmt.Errorf("assumption %s is false: element %v is %d, and the first of its group, %v, is %d", pred, tileIndex(shape, i), v, tileIndex(shape, first), x.i[first])
			}
		}
	case strings.HasPrefix(pred, "bounded<"):
		lb, ub, ok := strings.Cut(strings.TrimSuffix(strings.TrimPrefix(pred, "bounded<"), ">"), ",")
		ub = strings.TrimPrefix(ub, " ")
		lo, hi := int64(math.MinInt64), int64(math.MaxInt64)
		var err1, err2 error
		if lb != "?" {
			lo, err1 = strconv.ParseInt(lb, 10, 64)
		}
		if ub != "?" {
			hi, err2 = strconv.ParseInt(ub, 10, 64)
		}
		if !ok || err1 != nil || err2 != nil {
			return nil, fmt.Errorf("assume: predicate %q is not interpreted", pred)
		}
		for i, v := range x.i {
			if w := wrap(v, bits); w < lo || w > hi {
				return nil, fmt.Errorf("assumption %s is false: element %v is %d", pred, tileIndex(shape, i), w)
			}
		}
	default:
		return nil, fmt.Errorf("assume: predicate %q is not interpreted", pred)
	}
	return []*tileValue{x}, nil
}

// stride returns the distance in elements, in row-major order, between
// two elements of a tile of the given shape that are next to each other
// along dimension d.
func stride(shape []int64, d int) int {
	n := 1
	for _, e := range shape[d+1:] {
		n *= int(e)
	}
	return n
}

// printTko interprets print_tko: the format is applied once, and each
// expression prints its argument's whole tile as a list, as
// [tileprintf.Sprintf] formats it, which is what a device was observed to
// print. A format that gives an element a conversion it does not fit is an
// error, where a device's output is undefined. The output goes to the
// writer of the evaluation, which discards it by default.
func printTko(c *call) ([]*tileValue, error) {
	args := c.args
	if n := len(args); n > 0 && args[n-1].typ == nil {
		args = args[:n-1] // the token
	}
	format, err := strconv.Unquote(tileAttr(c.op, "str"))
	if err != nil {
		return nil, fmt.Errorf("print_tko: format %s is not a quoted string", tileAttr(c.op, "str"))
	}
	tiles := make([]tileprintf.Tile, len(args))
	for i, a := range args {
		if a.typ == nil || a.ptr != nil {
			return nil, fmt.Errorf("print_tko: argument %d is not a tile of integers or floats", i)
		}
		t := tileprintf.Tile{Shape: a.typ.Shape}
		for k := range elements(a.typ) {
			if a.f != nil {
				t.Elems = append(t.Elems, tileprintf.Float(a.f[k]))
			} else {
				t.Elems = append(t.Elems, tileprintf.Int(a.i[k], intBits(a.kind())))
			}
		}
		tiles[i] = t
	}
	s, err := tileprintf.Sprintf(format, tiles...)
	if err != nil {
		return nil, fmt.Errorf("print_tko %q: %w", format, err)
	}
	if c.in.out != nil {
		if _, err := io.WriteString(c.in.out, s); err != nil {
			return nil, fmt.Errorf("print_tko: %w", err)
		}
	}
	return []*tileValue{{}}, nil
}
