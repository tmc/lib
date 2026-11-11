package tileir

// tileInt reports whether k is an element type of cuda-tile's
// CudaTile_IntTileType (Types.td:950-952 at v13.4.0).
func tileInt(k TypeKind) bool {
	switch k {
	case KindInt1, KindInt8, KindInt16, KindInt32, KindInt64:
		return true
	}
	return false
}

// baseFloat reports whether k is an element type of cuda-tile's
// CudaTile_BaseFloatTileType (Types.td:956-958).
func baseFloat(k TypeKind) bool {
	switch k {
	case KindFloat16, KindBFloat16, KindFloat32, KindFloat64:
		return true
	}
	return false
}

// memoryElement reports whether k is an element type that the pointer
// memory route loads and stores. cuda-tile lets a pointer point to any
// number (Types.td:94-123); this codec admits the integers and the base
// floating-point types and no other.
func memoryElement(k TypeKind) bool { return tileInt(k) || baseFloat(k) }

// bitWidth returns the width in bits of the integer or base
// floating-point element type k, or 0 for any other type.
func bitWidth(k TypeKind) int {
	switch k {
	case KindInt1:
		return 1
	case KindInt8:
		return 8
	case KindInt16, KindFloat16, KindBFloat16:
		return 16
	case KindInt32, KindFloat32:
		return 32
	case KindInt64, KindFloat64:
		return 64
	}
	return 0
}

// conversionOp reports whether name is one of the operations that change
// the element type of a tile and keep its shape.
func conversionOp(name string) bool {
	switch name {
	case "ftof", "ftoi", "itof", "exti", "trunci", "bitcast":
		return true
	}
	return false
}

// checkConversion checks the operand and result types of a conversion
// against the vendor verifiers (CudaTile.cpp at v13.4.0): exti widens and
// trunci narrows an integer strictly (2219-2225, 6270-6276), ftof changes
// the floating-point type (2952-2955), bitcast keeps the width
// (1804-1815). Of the floating-point types only the base ones are
// admitted.
func checkConversion(name string, result Type, operands []Type) error {
	to, ok := result.(*TileType)
	if !ok || to == nil || len(operands) != 1 {
		return astUnsupported("%s needs one tile operand", name)
	}
	from, ok := operands[0].(*TileType)
	if !ok || from == nil || !sameASTShape(from, to) {
		return astUnsupported("%s changes shape", name)
	}
	a, b := from.ElementType.Kind(), to.ElementType.Kind()
	switch name {
	case "ftof":
		if !baseFloat(a) || !baseFloat(b) || a == b {
			return astUnsupported("ftof supports only conversion between different f16, bf16, f32 and f64")
		}
	case "ftoi":
		if !baseFloat(a) || !tileInt(b) {
			return astUnsupported("ftoi needs a base floating-point operand and an integer result")
		}
	case "itof":
		if !tileInt(a) || !baseFloat(b) {
			return astUnsupported("itof needs an integer operand and a base floating-point result")
		}
	case "exti":
		if !tileInt(a) || !tileInt(b) || bitWidth(b) <= bitWidth(a) {
			return astUnsupported("exti must extend an integer to a strictly wider one")
		}
	case "trunci":
		if !tileInt(a) || !tileInt(b) || bitWidth(b) >= bitWidth(a) {
			return astUnsupported("trunci must truncate an integer to a strictly narrower one")
		}
	case "bitcast":
		if !memoryElement(a) || !memoryElement(b) || bitWidth(a) != bitWidth(b) {
			return astUnsupported("bitcast needs integer or base floating-point types of equal width")
		}
	}
	return nil
}

// checkAttributes checks the attribute values of the operations whose
// vendor verifier admits only some of them. astModule decodes every body
// it encodes, so the decoder's call is the single check for both
// directions.
func checkAttributes(name, attributes string) error {
	attrs, err := astAttributes(attributes)
	if err != nil {
		return err
	}
	switch name {
	case "ftof":
		// Nearest even is valid for every pair (Ops.td:2198-2240).
		if attributes != "{rounding_mode = nearest_even}" {
			return astUnsupported("ftof requires rounding_mode = nearest_even")
		}
	case "exp":
		if attributes != "{rounding_mode = full}" {
			return astUnsupported("exp requires rounding_mode = full")
		}
	case "itof":
		// CudaTile.cpp:2390-2401.
		if attrs["rounding_mode"] != "nearest_even" {
			return astUnsupported("itof requires rounding_mode = nearest_even")
		}
	case "ftoi":
		// CudaTile.cpp:2921-2927.
		if attrs["rounding_mode"] != "nearest_int_to_zero" {
			return astUnsupported("ftoi requires rounding_mode = nearest_int_to_zero")
		}
	case "divi":
		// CudaTile.cpp:2154-2168.
		switch attrs["rounding"] {
		case "zero", "positive_inf":
		case "negative_inf":
			if attrs["signedness"] == "unsigned" {
				return astUnsupported("divi rounding = negative_inf is not allowed with unsigned")
			}
		default:
			return astUnsupported("divi requires rounding = zero, negative_inf or positive_inf")
		}
	case "negi":
		// CudaTile.cpp:5281-5287.
		if attrs["overflow"] == "no_unsigned_wrap" {
			return astUnsupported("negi does not support overflow = no_unsigned_wrap")
		}
	}
	return nil
}
