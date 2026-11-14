package lower

import (
	"fmt"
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
// Only div_by<N> of integers is interpreted.
func assume(c *call) ([]*tileValue, error) {
	if len(c.args) != 1 || c.args[0].typ == nil {
		return nil, fmt.Errorf("assume needs one tile")
	}
	x := c.args[0]
	pred := tileAttr(c.op, "predicate")
	n, err := strconv.ParseUint(strings.TrimSuffix(strings.TrimPrefix(pred, "div_by<"), ">"), 10, 63)
	if err != nil || !strings.HasPrefix(pred, "div_by<") || n == 0 || n&(n-1) != 0 {
		return nil, fmt.Errorf("assume: predicate %q is not interpreted", pred)
	}
	if x.i == nil {
		return nil, fmt.Errorf("assume div_by of a tile that is not of integers is not interpreted")
	}
	for i, v := range x.i {
		// A multiple of a power of two has its low bits clear in the
		// two's complement encoding of a signed or an unsigned reading.
		if uint64(v)&(n-1) != 0 {
			return nil, fmt.Errorf("assumption div_by<%d> is false: element %v is %d", n, tileIndex(x.typ.Shape, i), v)
		}
	}
	return []*tileValue{x}, nil
}

// printTko interprets print_tko: for each element of its arguments, in
// order, one application of the format to the elements at that position.
// A device prints, per element, in an order it does not define; this is
// one that it may. The arguments must all have the same number of
// elements, and a format that gives an element a conversion it does
// not fit is an error, where a device's output is undefined. The output
// goes to the writer of the evaluation, which discards it by default.
func printTko(c *call) ([]*tileValue, error) {
	args := c.args
	if n := len(args); n > 0 && args[n-1].typ == nil {
		args = args[:n-1] // the token
	}
	format, err := strconv.Unquote(tileAttr(c.op, "str"))
	if err != nil {
		return nil, fmt.Errorf("print_tko: format %s is not a quoted string", tileAttr(c.op, "str"))
	}
	count := 1
	for i, a := range args {
		if a.typ == nil || a.ptr != nil {
			return nil, fmt.Errorf("print_tko: argument %d is not a tile of integers or floats", i)
		}
		if n := elements(a.typ); i == 0 {
			count = n
		} else if n != count {
			return nil, fmt.Errorf("print_tko: argument %d has %d elements, argument 0 has %d", i, n, count)
		}
	}
	var out strings.Builder
	for k := range count {
		vals := make([]tileprintf.Arg, len(args))
		for i, a := range args {
			if a.f != nil {
				vals[i] = tileprintf.Float(a.f[k])
			} else {
				vals[i] = tileprintf.Int(a.i[k], intBits(a.kind()))
			}
		}
		s, err := tileprintf.Sprintf(format, vals...)
		if err != nil {
			return nil, fmt.Errorf("print_tko %q: %w", format, err)
		}
		out.WriteString(s)
	}
	if c.in.out != nil {
		if _, err := c.in.out.Write([]byte(out.String())); err != nil {
			return nil, fmt.Errorf("print_tko: %w", err)
		}
	}
	return []*tileValue{{}}, nil
}
