package lower

// bitwiseSteps returns the elementwise bitwise operations on integer tiles.
func bitwiseSteps() []stepOp {
	return []stepOp{
		{name: "andi", step: bitwise(func(a, b uint64) uint64 { return a & b })},
		{name: "ori", step: bitwise(func(a, b uint64) uint64 { return a | b })},
		{name: "xori", step: bitwise(func(a, b uint64) uint64 { return a ^ b })},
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
