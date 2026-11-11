package lower

import (
	"fmt"
	"math"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// convertSteps returns the operations that change the element type of a
// tile and keep its shape. Where Tile IR leaves a result undefined they
// return an error.
func convertSteps() []stepOp {
	return []stepOp{
		{name: "ftof", step: ftof},
		{name: "ftoi", step: ftoi},
		{name: "itof", step: itof},
		{name: "exti", step: exti},
		{name: "trunci", step: trunci},
		{name: "bitcast", step: bitcast},
	}
}

func ftof(c *call) ([]*tileValue, error) {
	v := newValue(c.rt)
	k := c.rt.ElementType.Kind()
	for i, a := range c.args[0].f {
		v.f[i] = round(k, a)
	}
	return []*tileValue{v}, nil
}

func exti(c *call) ([]*tileValue, error) {
	v := newValue(c.rt)
	bits := intBits(c.args[0].kind())
	signed := tileAttr(c.op, "signedness") == "signed"
	for i, x := range c.args[0].i {
		switch {
		case !signed:
			v.i[i] = int64(unsigned(x, bits))
		case bits == 1:
			v.i[i] = -x // an i1 is held as 0 or 1
		default:
			v.i[i] = x
		}
	}
	return []*tileValue{v}, nil
}

func trunci(c *call) ([]*tileValue, error) {
	v, err := typedResult(c)
	if err != nil {
		return nil, err
	}
	width := intBits(c.rt.ElementType.Kind())
	noSigned := strings.Contains(tileAttr(c.op, "overflow"), "no_signed_wrap") || tileAttr(c.op, "overflow") == "no_wrap"
	noUnsigned := strings.Contains(tileAttr(c.op, "overflow"), "no_unsigned_wrap") || tileAttr(c.op, "overflow") == "no_wrap"
	from := intBits(c.args[0].kind())
	for i, x := range c.args[0].i {
		w := wrap(x, width)
		if noSigned && w != x || noUnsigned && unsigned(w, width) != unsigned(x, from) {
			return nil, fmt.Errorf("trunci of %d overflows i%d", x, width)
		}
		v.i[i] = w
	}
	return []*tileValue{v}, nil
}

func itof(c *call) ([]*tileValue, error) {
	v, err := typedResult(c)
	if err != nil {
		return nil, err
	}
	rk := c.rt.ElementType.Kind()
	signed := isSigned(c)
	from := intBits(c.args[0].kind())
	for i, x := range c.args[0].i {
		var f float64
		switch {
		case !signed:
			f = oddFloat64(unsigned(x, from))
		case x < 0:
			f = -oddFloat64(-uint64(x))
		default:
			f = oddFloat64(uint64(x))
		}
		if rk == tileir.KindFloat64 {
			// Round to nearest even, not to odd.
			f = float64(x)
			if !signed {
				f = float64(unsigned(x, from))
			}
		}
		v.f[i] = round(rk, f)
	}
	return []*tileValue{v}, nil
}

func ftoi(c *call) ([]*tileValue, error) {
	v, err := typedResult(c)
	if err != nil {
		return nil, err
	}
	width := intBits(c.rt.ElementType.Kind())
	// The integers of the result type are those in [lo, lim).
	lo, lim := 0.0, math.Ldexp(1, int(width))
	greatest := int64(-1)
	if isSigned(c) {
		lo, lim = -math.Ldexp(1, int(width)-1), math.Ldexp(1, int(width)-1)
		greatest = int64(uint64(1)<<(width-1) - 1)
	}
	saturating := tileAttr(c.op, "saturating") != ""
	for i, f := range c.args[0].f {
		t := math.Trunc(f)
		if !saturating && (f != f || t < lo || t >= lim) {
			return nil, fmt.Errorf("ftoi of %v is undefined", f)
		}
		switch {
		case f != f:
			v.i[i] = 0
		case t >= lim:
			v.i[i] = wrap(greatest, width)
		case t < lo:
			v.i[i] = wrap(int64(lo), width)
		case t >= math.Ldexp(1, 63):
			v.i[i] = int64(uint64(t))
		default:
			v.i[i] = wrap(int64(t), width)
		}
	}
	return []*tileValue{v}, nil
}

func bitcast(c *call) ([]*tileValue, error) {
	v, err := typedResult(c)
	if err != nil {
		return nil, err
	}
	rk := c.rt.ElementType.Kind()
	if elemBits(c.args[0].kind()) != elemBits(rk) {
		return nil, fmt.Errorf("bitcast from %v to %v changes width", c.args[0].kind(), rk)
	}
	for i := range elements(c.rt) {
		v.setBits(i, c.args[0].bits(i))
	}
	return []*tileValue{v}, nil
}
