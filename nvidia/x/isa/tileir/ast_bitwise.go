package tileir

// bitwiseOps returns the elementwise bitwise operations on integer tiles.
func bitwiseOps() []astOp {
	return []astOp{
		{name: "andi", check: checkElementwise},
		{name: "ori", check: checkElementwise},
		{name: "xori", check: checkElementwise},
	}
}
