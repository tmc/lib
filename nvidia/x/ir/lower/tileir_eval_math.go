package lower

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/refmath"
)

// mathSteps returns the elementwise mathematical functions. Each is the
// float64 function of package refmath rounded once to the result type,
// so a device, which computes in the result type, or in f32 for f16 and
// bf16, may differ in the last places. sqrt, floor and ceil are exact.
func mathSteps() []stepOp {
	return []stepOp{
		{name: "exp", step: floatUnary(math.Exp)},
		{name: "exp2", step: floatUnary(math.Exp2)},
		{name: "log", step: floatUnary(math.Log)},
		{name: "log2", step: floatUnary(refmath.Log2)},
		{name: "rsqrt", step: floatUnary(func(a float64) float64 { return 1 / math.Sqrt(a) })},
		{name: "sqrt", step: floatUnary(math.Sqrt)},
		{name: "sin", step: floatUnary(refmath.Sin)},
		{name: "cos", step: floatUnary(refmath.Cos)},
		{name: "tan", step: floatUnary(refmath.Tan)},
		{name: "sinh", step: floatUnary(refmath.Sinh)},
		{name: "cosh", step: floatUnary(refmath.Cosh)},
		{name: "tanh", step: floatUnary(math.Tanh)},
		{name: "floor", step: floatUnary(math.Floor)},
		{name: "ceil", step: floatUnary(math.Ceil)},
		{name: "fpowf", step: floatBinary(refmath.Pow)},
		{name: "atan2", step: floatBinary(refmath.Atan2)},
		{name: "fpowi", step: fpowi},
	}
}

// fpowi interprets fpowi, whose exponent is a tile of signed integers,
// as a device computes it: by squaring and multiplying in f64 for f64
// and in f32 for the other types, every product rounded, and for a
// negative power the reciprocal of the positive one.
func fpowi(c *call) ([]*tileValue, error) {
	v := newValue(c.rt)
	if len(c.args[1].i) != len(v.f) {
		return nil, fmt.Errorf("fpowi of %d elements to %d exponents", len(v.f), len(c.args[1].i))
	}
	k := c.rt.ElementType.Kind()
	working := func(f float64) float64 { return f }
	if k != tileir.KindFloat64 {
		working = func(f float64) float64 { return float64(float32(f)) }
	}
	for i, a := range c.args[0].f {
		v.f[i] = round(k, refmath.PowI(a, c.args[1].i[i], working))
	}
	return []*tileValue{v}, nil
}
