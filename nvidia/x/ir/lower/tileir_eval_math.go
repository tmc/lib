package lower

import "math"

// mathSteps returns the elementwise mathematical functions.
func mathSteps() []stepOp {
	return []stepOp{
		{name: "exp", step: floatUnary(math.Exp)},
		{name: "rsqrt", step: floatUnary(func(a float64) float64 { return 1 / math.Sqrt(a) })},
	}
}
