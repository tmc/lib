package tileir

// bitwiseOps returns the elementwise bitwise operations and shifts on
// integer tiles. Their operands and result have one type
// (Ops.td: AllTypesMatch<["lhs", "rhs", "result"]>), which may be i1.
func bitwiseOps() []astOp {
	return []astOp{
		{name: "andi", check: checkElementwise},
		{name: "ori", check: checkElementwise},
		{name: "xori", check: checkElementwise},
		{name: "shli", check: checkElementwise},
		{name: "shri", check: checkElementwise},
	}
}
