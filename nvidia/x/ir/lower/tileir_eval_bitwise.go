package lower

import "fmt"

// bitwiseSteps returns the elementwise bitwise operations and shifts on
// integer tiles.
func bitwiseSteps() []stepOp {
	return []stepOp{
		{name: "andi", step: bitwise(func(a, b uint64) uint64 { return a & b })},
		{name: "ori", step: bitwise(func(a, b uint64) uint64 { return a | b })},
		{name: "xori", step: bitwise(func(a, b uint64) uint64 { return a ^ b })},
		{name: "shli", step: shli},
		{name: "shri", step: shri},
	}
}

// bitwise returns the step that applies f to the elements of two integer
// tiles, read as unsigned integers of the result type.
func bitwise(f func(a, b uint64) uint64) func(*call) ([]*tileValue, error) {
	return func(c *call) ([]*tileValue, error) {
		v := newValue(c.rt)
		bits := intBits(c.rt.ElementType.Kind())
		for i := range v.i {
			v.i[i] = wrap(int64(f(unsigned(c.args[0].i[i], bits), unsigned(c.args[1].i[i], bits))), bits)
		}
		return []*tileValue{v}, nil
	}
}

// shiftCount returns element i of the shift amounts of c, which shli and
// shri read as unsigned. The operation table does not say what a shift
// by the width of the element type or more gives, so it is an error.
func shiftCount(c *call, i int, bits uint) (uint, error) {
	n := unsigned(c.args[1].i[i], bits)
	if n >= uint64(bits) {
		return 0, fmt.Errorf("%s of an i%d by %d is undefined", c.name, bits, n)
	}
	return uint(n), nil
}

// shli interprets shli. It is an error for a set bit to be shifted out
// if the overflow attribute rules out unsigned wrapping, and for the
// result not to shift back to the operand if it rules out signed
// wrapping.
func shli(c *call) ([]*tileValue, error) {
	v := newValue(c.rt)
	bits := intBits(c.rt.ElementType.Kind())
	overflow := tileAttr(c.op, "overflow")
	noSigned := overflow == "no_signed_wrap" || overflow == "no_wrap"
	noUnsigned := overflow == "no_unsigned_wrap" || overflow == "no_wrap"
	for i := range v.i {
		n, err := shiftCount(c, i, bits)
		if err != nil {
			return nil, err
		}
		a := c.args[0].i[i]
		r := wrap(a<<n, bits)
		if noSigned && r>>n != a || noUnsigned && unsigned(r, bits)>>n != unsigned(a, bits) {
			return nil, fmt.Errorf("overflow in shli of %d by %d", a, n)
		}
		v.i[i] = r
	}
	return []*tileValue{v}, nil
}

// shri interprets shri: an arithmetic shift if signed, which fills with
// the sign bit, and a logical one if unsigned, which fills with zeros.
func shri(c *call) ([]*tileValue, error) {
	v := newValue(c.rt)
	bits := intBits(c.rt.ElementType.Kind())
	signed := isSigned(c)
	for i := range v.i {
		n, err := shiftCount(c, i, bits)
		if err != nil {
			return nil, err
		}
		a := c.args[0].i[i]
		if signed {
			v.i[i] = wrap(a>>n, bits)
		} else {
			v.i[i] = wrap(int64(unsigned(a, bits)>>n), bits)
		}
	}
	return []*tileValue{v}, nil
}
