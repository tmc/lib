package tileir

// mathOps returns the elementwise mathematical functions.
func mathOps() []astOp {
	return []astOp{
		// Ops.td:1844-1880 at NVIDIA/cuda-tile 7e8e2e68 permits full exp
		// for the base floating-point types, emulating f16 and bf16 in f32.
		// Approximate exp is deliberately outside this codec.
		{name: "exp", check: checkMath, attrs: checkExpAttrs},
		// The pinned Ops.td RsqrtOp schema (5522-5546) has one same-type base
		// floating-point operand, one result, optional flush_to_zero and no
		// regions (opcode 0x5D). Only the f32 form has been compared with
		// vendor output.
		{name: "rsqrt", check: checkMath},
	}
}

// checkMath checks a function of one base floating-point tile whose
// result has the type of its operand.
func checkMath(name string, result Type, operands, returns []Type) error {
	tile, err := numericResult(result)
	if err != nil {
		return err
	}
	if len(operands) != 1 || !baseFloat(tile.ElementType.Kind()) {
		return astUnsupported("%s requires one f16, bf16, f32 or f64 tile operand", name)
	}
	if !typeEqual(operands[0], result) {
		return astUnsupported("operand/result type mismatch in %s", name)
	}
	return nil
}

func checkExpAttrs(attrs map[string]string, text string) error {
	if text != "{rounding_mode = full}" {
		return astUnsupported("exp requires rounding_mode = full")
	}
	return nil
}
