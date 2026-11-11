package tileir

// mathOps returns the elementwise mathematical functions. Line numbers
// are those of Ops.td at NVIDIA/cuda-tile 25732e33.
func mathOps() []astOp {
	unary, binary := checkFloats(1), checkFloats(2)
	return []astOp{
		// Ops.td:1905 permits full exp for the base floating-point types,
		// emulating f16 and bf16 in f32. Approximate exp is deliberately
		// outside this codec.
		{name: "exp", check: unary, attrs: fullRounding("exp")},
		{name: "exp2", check: unary, attrs: noAttrs("exp2")},
		{name: "log", check: unary},
		{name: "log2", check: unary},
		// Ops.td:5683: one same-type base floating-point operand, one
		// result, optional flush_to_zero and no regions (opcode 0x5D).
		// Only the f32 form has been compared with vendor output.
		{name: "rsqrt", check: unary},
		// Ops.td:5731: nearest_even is the one rounding mode every base
		// floating-point type has without emulation. approx and
		// flush_to_zero are f32 only and outside this codec.
		{name: "sqrt", check: unary, attrs: nearestEven("sqrt")},
		{name: "sin", check: unary},
		{name: "cos", check: unary},
		{name: "tan", check: unary},
		{name: "sinh", check: unary},
		{name: "cosh", check: unary},
		// Ops.td:5245: full is the default rounding mode of tanh and the
		// only one for f16, bf16 and f64. The attribute is 13.2.
		{name: "tanh", check: unary, attrs: fullRounding("tanh")},
		{name: "floor", check: unary},
		{name: "ceil", check: unary},
		{name: "fpowf", check: binary},
		// Ops.td:385: atan2 x, y is the arc tangent of x/y. 13.2.
		{name: "atan2", check: binary},
		{name: "fpowi", check: checkPowI},
	}
}

// checkFloats returns the check of a function of n base floating-point
// tiles whose result has the type of its operands.
func checkFloats(n int) func(name string, result Type, operands, returns []Type) error {
	return func(name string, result Type, operands, returns []Type) error {
		tile, err := numericResult(result)
		if err != nil {
			return err
		}
		if len(operands) != n || !baseFloat(tile.ElementType.Kind()) {
			return astUnsupported("%s requires %d f16, bf16, f32 or f64 tile operands", name, n)
		}
		for _, operand := range operands {
			if !typeEqual(operand, result) {
				return astUnsupported("operand/result type mismatch in %s", name)
			}
		}
		return nil
	}
}

// checkPowI checks fpowi (Ops.td:4158, 13.4): a base floating-point tile
// raised to a tile of signed integers of the same shape. Ops.td also
// admits an i1 exponent, read as signed; this codec does not.
func checkPowI(name string, result Type, operands, returns []Type) error {
	tile, err := numericResult(result)
	if err != nil {
		return err
	}
	if len(operands) != 2 || !baseFloat(tile.ElementType.Kind()) || !typeEqual(operands[0], result) {
		return astUnsupported("fpowi requires an f16, bf16, f32 or f64 base of the result type")
	}
	exp, ok := operands[1].(*TileType)
	if !ok {
		return astUnsupported("fpowi exponent is not a tile")
	}
	switch exp.ElementType.Kind() {
	case KindInt8, KindInt16, KindInt32:
	default:
		return astUnsupported("fpowi requires an i8, i16 or i32 exponent")
	}
	if !typeEqual(NewTile(exp.Shape, tile.ElementType), result) {
		return astUnsupported("fpowi base and exponent shapes differ")
	}
	return nil
}

// fullRounding returns the attribute check of an operation that this
// codec writes only with rounding_mode = full.
func fullRounding(name string) func(attrs map[string]string, text string) error {
	return func(attrs map[string]string, text string) error {
		if text != "{rounding_mode = full}" {
			return astUnsupported("%s requires rounding_mode = full", name)
		}
		return nil
	}
}

// nearestEven is like fullRounding for rounding_mode = nearest_even.
func nearestEven(name string) func(attrs map[string]string, text string) error {
	return func(attrs map[string]string, text string) error {
		if text != "{rounding_mode = nearest_even}" {
			return astUnsupported("%s requires rounding_mode = nearest_even", name)
		}
		return nil
	}
}

// noAttrs returns the attribute check of an operation that this codec
// writes only without its optional attributes.
func noAttrs(name string) func(attrs map[string]string, text string) error {
	return func(attrs map[string]string, text string) error {
		if len(attrs) != 0 {
			return astUnsupported("%s attributes are not supported", name)
		}
		return nil
	}
}
