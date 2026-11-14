package lower

import (
	"fmt"
	"math"
	"math/bits"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/refmath"
)

// arithSteps returns the elementwise arithmetic operations on
// floating-point and integer tiles.
func arithSteps() []stepOp {
	return []stepOp{
		{name: "addf", step: floatBinary(func(a, b float64) float64 { return a + b })},
		{name: "subf", step: floatBinary(func(a, b float64) float64 { return a - b })},
		{name: "mulf", step: floatBinary(func(a, b float64) float64 { return a * b })},
		{name: "divf", step: floatBinary(func(a, b float64) float64 { return a / b })},
		{name: "maxf", step: minMaxF},
		{name: "minf", step: minMaxF},
		{name: "negf", step: floatUnary(func(a float64) float64 { return -a })},
		{name: "absf", step: floatUnary(math.Abs)},
		{name: "addi", step: intWrap(func(a, b int64) int64 { return a + b })},
		{name: "subi", step: intWrap(func(a, b int64) int64 { return a - b })},
		{name: "muli", step: intWrap(func(a, b int64) int64 { return a * b })},
		{name: "mulhii", step: mulhii},
		{name: "divi", step: divi},
		{name: "maxi", step: minMaxI},
		{name: "mini", step: minMaxI},
		{name: "negi", step: negi},
		{name: "absi", step: absi},
		{name: "remf", step: floatBinary(math.Mod)},
		{name: "remi", step: remi},
		{name: "fma", step: fma},
	}
}

// fma interprets fma rounding to nearest even: the exact product and
// sum, rounded once to the element type. A device does that for f16 and
// bf16 too, where it computes the other operations in f32 and rounds
// again.
func fma(c *call) ([]*tileValue, error) {
	v := newValue(c.rt)
	k := c.rt.ElementType.Kind()
	for i := range v.f {
		x, y, z := c.args[0].f[i], c.args[1].f[i], c.args[2].f[i]
		if k == tileir.KindFloat64 {
			v.f[i] = math.FMA(x, y, z)
			continue
		}
		v.f[i] = round(k, refmath.FMA(x, y, z))
	}
	return []*tileValue{v}, nil
}

// mulhii interprets mulhii: the high half of the product of two
// unsigned integers, whose full product is twice the width of the
// element type.
func mulhii(c *call) ([]*tileValue, error) {
	v, err := typedResult(c)
	if err != nil {
		return nil, err
	}
	width := intBits(c.rt.ElementType.Kind())
	for i := range v.i {
		hi, lo := bits.Mul64(unsigned(c.args[0].i[i], width), unsigned(c.args[1].i[i], width))
		if width < 64 {
			hi = hi<<(64-width) | lo>>width
		}
		v.i[i] = wrap(int64(hi), width)
	}
	return []*tileValue{v}, nil
}

// remi interprets remi: the remainder of the division truncated toward
// zero, which has the sign of the dividend. It refuses a zero divisor,
// which Tile IR leaves undefined, and the most negative value over -1,
// whose quotient overflows.
func remi(c *call) ([]*tileValue, error) {
	v, err := typedResult(c)
	if err != nil {
		return nil, err
	}
	width := intBits(c.rt.ElementType.Kind())
	signed := isSigned(c)
	for i := range v.i {
		a, b := c.args[0].i[i], c.args[1].i[i]
		switch {
		case b == 0:
			return nil, fmt.Errorf("remi of %d by zero is undefined", a)
		case !signed:
			v.i[i] = wrap(int64(unsigned(a, width)%unsigned(b, width)), width)
		case b == -1 && a == wrap(1<<(width-1), width):
			return nil, fmt.Errorf("remi of %d by -1 overflows and is undefined", a)
		default:
			v.i[i] = a % b
		}
	}
	return []*tileValue{v}, nil
}

// floatBinary returns the step that applies f to the elements of two
// floating-point tiles and rounds to the result type.
func floatBinary(f func(a, b float64) float64) func(*call) ([]*tileValue, error) {
	return func(c *call) ([]*tileValue, error) {
		v := newValue(c.rt)
		k := c.rt.ElementType.Kind()
		for i := range v.f {
			v.f[i] = round(k, f(c.args[0].f[i], c.args[1].f[i]))
		}
		return []*tileValue{v}, nil
	}
}

// floatUnary returns the step that applies f to the elements of a
// floating-point tile and rounds to the result type.
func floatUnary(f func(float64) float64) func(*call) ([]*tileValue, error) {
	return func(c *call) ([]*tileValue, error) {
		v := newValue(c.rt)
		k := c.rt.ElementType.Kind()
		for i, a := range c.args[0].f {
			v.f[i] = round(k, f(a))
		}
		return []*tileValue{v}, nil
	}
}

// minMaxF interprets maxf and minf. A NaN operand gives the other operand
// unless the propagate_nan attribute is present.
func minMaxF(c *call) ([]*tileValue, error) {
	v := newValue(c.rt)
	k := c.rt.ElementType.Kind()
	nanProp := tileAttr(c.op, "propagate_nan") != ""
	for i := range v.f {
		a, b := c.args[0].f[i], c.args[1].f[i]
		var r float64
		switch {
		case math.IsNaN(a) || math.IsNaN(b):
			r = math.NaN()
			if !nanProp && !math.IsNaN(a) {
				r = a
			} else if !nanProp && !math.IsNaN(b) {
				r = b
			}
		case c.name == "maxf":
			r = math.Max(a, b)
		default:
			r = math.Min(a, b)
		}
		v.f[i] = round(k, r)
	}
	return []*tileValue{v}, nil
}

// intWrap returns the step that applies f to the elements of two integer
// tiles and wraps to the result type. It is an error for the result to
// wrap if the overflow attribute rules out signed wrapping.
func intWrap(f func(a, b int64) int64) func(*call) ([]*tileValue, error) {
	return func(c *call) ([]*tileValue, error) {
		v := newValue(c.rt)
		bits := intBits(c.rt.ElementType.Kind())
		noSignedWrap := strings.Contains(tileAttr(c.op, "overflow"), "signed_wrap") || tileAttr(c.op, "overflow") == "no_wrap"
		for i := range v.i {
			r := f(c.args[0].i[i], c.args[1].i[i])
			w := wrap(r, bits)
			if noSignedWrap && w != r {
				return nil, fmt.Errorf("signed overflow in %s: %d", c.name, r)
			}
			v.i[i] = w
		}
		return []*tileValue{v}, nil
	}
}

// isSigned reports whether the operation reads its operands as signed
// integers.
func isSigned(c *call) bool {
	return tileAttr(c.op, "signedness") != "unsigned"
}

func divi(c *call) ([]*tileValue, error) {
	v, err := typedResult(c)
	if err != nil {
		return nil, err
	}
	width := intBits(c.rt.ElementType.Kind())
	signed := isSigned(c)
	rounding := tileAttr(c.op, "rounding")
	for i := range v.i {
		a, b := c.args[0].i[i], c.args[1].i[i]
		if b == 0 {
			return nil, fmt.Errorf("divi of %d by zero is undefined", a)
		}
		if !signed {
			ua, ub := unsigned(a, width), unsigned(b, width)
			q := ua / ub
			if rounding == "positive_inf" && ua%ub != 0 {
				q++
			}
			v.i[i] = wrap(int64(q), width)
			continue
		}
		if b == -1 && a == wrap(1<<(width-1), width) {
			return nil, fmt.Errorf("divi of %d by -1 overflows and is undefined", a)
		}
		q := a / b
		if r := a % b; r != 0 {
			switch pos := (r < 0) == (b < 0); {
			case rounding == "negative_inf" && !pos:
				q--
			case rounding == "positive_inf" && pos:
				q++
			}
		}
		v.i[i] = q
	}
	return []*tileValue{v}, nil
}

// minMaxI interprets maxi and mini.
func minMaxI(c *call) ([]*tileValue, error) {
	v, err := typedResult(c)
	if err != nil {
		return nil, err
	}
	width := intBits(c.rt.ElementType.Kind())
	signed := isSigned(c)
	for i := range v.i {
		a, b := c.args[0].i[i], c.args[1].i[i]
		less := a < b
		if !signed {
			less = unsigned(a, width) < unsigned(b, width)
		}
		if less == (c.name == "maxi") {
			a = b
		}
		v.i[i] = a
	}
	return []*tileValue{v}, nil
}

func negi(c *call) ([]*tileValue, error) {
	v, err := typedResult(c)
	if err != nil {
		return nil, err
	}
	width := intBits(c.rt.ElementType.Kind())
	noWrap := strings.Contains(tileAttr(c.op, "overflow"), "no_signed_wrap") || tileAttr(c.op, "overflow") == "no_wrap"
	for i, x := range c.args[0].i {
		w := wrap(-x, width)
		if noWrap && x != 0 && w == x {
			return nil, fmt.Errorf("signed overflow in negi: %d", x)
		}
		v.i[i] = w
	}
	return []*tileValue{v}, nil
}

// absi interprets absi, whose operand is signed and whose result is
// unsigned (Ops.td:108-119): the most negative value keeps its bits.
func absi(c *call) ([]*tileValue, error) {
	v, err := typedResult(c)
	if err != nil {
		return nil, err
	}
	width := intBits(c.rt.ElementType.Kind())
	for i, x := range c.args[0].i {
		if x < 0 {
			x = wrap(-x, width)
		}
		v.i[i] = x
	}
	return []*tileValue{v}, nil
}
