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

// float8 reports whether k is one of the public 8-bit floating-point
// types (excluding nonpublic f8E5M3FNU).
func float8(k TypeKind) bool {
	switch k {
	case KindFloat8E4M3, KindFloat8E5M2, KindFloat8E8M0:
		return true
	}
	return false
}

func publicFloat(k TypeKind) bool { return baseFloat(k) || float8(k) }

// convFloat reports whether k is a public element type of cuda-tile's
// CudaTile_FloatTileType (Types.td:1454-1459, Ops.td:2306, 2346 at v13.5.0),
// which admits base floats, public 8-bit floats and f4E2M1FN.
func convFloat(k TypeKind) bool { return publicFloat(k) || k == KindFloat4E2M1 }

// memoryElement reports whether k is an element type that the pointer
// memory route and tensor views admit: integers, base floats, and public
// 8-bit floating-point types.
func memoryElement(k TypeKind) bool { return tileInt(k) || publicFloat(k) }

// bitWidth returns the width in bits of the integer, base float, or
// public 8-bit float element type k, or 0 for any other type.
func bitWidth(k TypeKind) int {
	switch k {
	case KindInt1:
		return 1
	case KindInt8, KindFloat8E4M3, KindFloat8E5M2, KindFloat8E8M0:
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

// convertOps returns the operations that change the element type of a
// tile and keep its shape.
func convertOps() []astOp {
	return []astOp{
		{name: "ftof", check: checkConversion, attrs: checkFtofAttrs, typed: checkFtofTyped},
		{name: "ftoi", check: checkConversion, attrs: checkFtoiAttrs},
		{name: "itof", check: checkConversion, attrs: checkItofAttrs},
		{name: "exti", check: checkConversion},
		{name: "trunci", check: checkConversion},
		{name: "bitcast", check: checkConversion},
	}
}

// checkConversion checks the operand and result types of a conversion
// against the vendor verifiers (CudaTile.cpp at v13.4.0): exti widens and
// trunci narrows an integer strictly (2219-2225, 6270-6276), ftof changes
// the floating-point type (2952-2955), bitcast keeps the width
// (1804-1815).
func checkConversion(name string, result Type, operands, returns []Type) error {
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
		// TF32 inputs to mmaf are rounded from FP32. Keep TF32 out of
		// the general float set used for integer and low-precision casts.
		if a == KindFloat32 && b == KindTFloat32 {
			break
		}
		if !convFloat(a) || !convFloat(b) || a == b {
			return astUnsupported("ftof supports only conversion between different base, 8-bit or 4-bit floats")
		}
	case "ftoi":
		// Tileiras 13.5 (Cuda compilation tools, release 13.5, V13.5.37)
		// compiles direct ftoi from f8E4M3FN, f8E5M2 and f8E8M0FNU, whereas
		// tileiras 13.4 (Cuda compilation tools, release 13.4, V13.4.59)
		// fails (exit status 5) on direct ftoi from any 8-bit float;
		// callers targeting 13.4 widen 8-bit floats through ftof to f32
		// first.
		if !convFloat(a) || !tileInt(b) {
			return astUnsupported("ftoi needs a base, 8-bit or 4-bit floating-point operand and an integer result")
		}
	case "itof":
		if !tileInt(a) || (!baseFloat(b) && b != KindFloat8E4M3 && b != KindFloat8E5M2 && b != KindFloat4E2M1) {
			return astUnsupported("itof needs an integer operand and a base float, f8E4M3FN, f8E5M2 or f4E2M1FN result")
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
			return astUnsupported("bitcast needs integer, base float, or 8-bit float types of equal width")
		}
	}
	return nil
}

// FToFOp::verify (CudaTile.cpp:2964-2983): f8E8M0FNU takes only zero or
// positive_inf; other destinations require nearest_even.
func checkFtofAttrs(attrs map[string]string, text string) error {
	if len(attrs) != 1 {
		return astUnsupported("ftof requires only rounding_mode")
	}
	switch attrs["rounding_mode"] {
	case "nearest_even", "zero", "positive_inf":
		return nil
	default:
		return astUnsupported("ftof requires rounding_mode = nearest_even, zero or positive_inf")
	}
}

// checkFtofTyped enforces FToFOp::verify rounding rules. Vendor Ops.td keeps
// ftof at 13.1 and Float8E8M0FNU at 13.2, and tileiras 13.3+ readers accept
// ftof -> f8E8M0FNU in raw 13.2 bytecode (whereas tileiras 13.2 V13.2.86
// rejects zero/positive_inf with "Only 'nearest_even' is supported").
func checkFtofTyped(attrs map[string]string, result Type, operands []Type) error {
	to, ok := result.(*TileType)
	if !ok || to == nil {
		return astUnsupported("ftof requires tile result")
	}
	rm := attrs["rounding_mode"]
	if to.ElementType.Kind() == KindFloat8E8M0 {
		if rm != "zero" && rm != "positive_inf" {
			return astUnsupported("ftof to f8E8M0FNU requires rounding_mode = zero or positive_inf")
		}
		return nil
	}
	if rm != "nearest_even" {
		return astUnsupported("ftof requires rounding_mode = nearest_even")
	}
	return nil
}

// CudaTile.cpp:2390-2401.
func checkItofAttrs(attrs map[string]string, text string) error {
	if attrs["rounding_mode"] != "nearest_even" {
		return astUnsupported("itof requires rounding_mode = nearest_even")
	}
	return nil
}

// CudaTile.cpp:2921-2927.
func checkFtoiAttrs(attrs map[string]string, text string) error {
	if attrs["rounding_mode"] != "nearest_int_to_zero" {
		return astUnsupported("ftoi requires rounding_mode = nearest_int_to_zero")
	}
	return nil
}
