package tileir

import "strings"

// arithOps returns the elementwise arithmetic operations on floating-point
// and integer tiles.
func arithOps() []astOp {
	return []astOp{
		{name: "absf", check: checkElementwise},
		{name: "absi", check: checkElementwise},
		{name: "negf", check: checkElementwise},
		{name: "negi", check: checkElementwise, attrs: checkNegiAttrs},
		{name: "addf", check: checkElementwise},
		{name: "subf", check: checkElementwise},
		{name: "mulf", check: checkElementwise},
		{name: "divf", check: checkElementwise},
		{name: "addi", check: checkElementwise},
		{name: "subi", check: checkElementwise},
		{name: "muli", check: checkElementwise},
		// Ops.td: mulhii is the high half of the product of two
		// unsigned integers, and has no attributes.
		{name: "mulhii", check: checkElementwise},
		{name: "divi", check: checkElementwise, attrs: checkDiviAttrs},
		{name: "maxf", check: checkElementwise},
		{name: "minf", check: checkElementwise},
		{name: "maxi", check: checkElementwise},
		{name: "mini", check: checkElementwise},
		// Ops.td:5645: remf is C's fmod. Ops.td:4410: remi takes a
		// signedness and is undefined for a zero divisor.
		{name: "remf", check: checkElementwise},
		{name: "remi", check: checkElementwise},
		// Ops.td:2217: the IEEE rounding modes; this codec writes the one
		// no element type emulates.
		{name: "fma", check: checkFMA, attrs: nearestEven("fma")},
	}
}

// checkFMA checks fma: three tiles of the base floating-point result
// type.
func checkFMA(name string, result Type, operands, returns []Type) error {
	return checkFloats(3)(name, result, operands, returns)
}

// numericResult returns result as a tile of numbers.
func numericResult(result Type) (*TileType, error) {
	tile, ok := result.(*TileType)
	if !ok {
		return nil, astUnsupported("numeric operation needs tile result")
	}
	if !tile.ElementType.IsNumber() {
		return nil, astUnsupported("numeric operation has pointer element type")
	}
	return tile, nil
}

// checkElementwise checks an operation whose operands all have its result
// type: a floating-point tile if name ends in f, an integer tile if it
// ends in i.
func checkElementwise(name string, result Type, operands, returns []Type) error {
	tile, err := numericResult(result)
	if err != nil {
		return err
	}
	for _, operand := range operands {
		if !typeEqual(operand, result) {
			return astUnsupported("operand/result type mismatch in %s", name)
		}
	}
	if strings.HasSuffix(name, "f") {
		if !tile.ElementType.IsFloat() {
			return astUnsupported("floating operation has integer type")
		}
		if !baseFloat(tile.ElementType.Kind()) {
			return astUnsupported("floating operation requires base floating-point type")
		}
	} else if strings.HasSuffix(name, "i") {
		if !tile.ElementType.IsInt() {
			return astUnsupported("integer operation has floating type")
		}
	}
	return nil
}

// CudaTile.cpp:2154-2168.
func checkDiviAttrs(attrs map[string]string, text string) error {
	switch attrs["rounding"] {
	case "zero", "positive_inf":
	case "negative_inf":
		if attrs["signedness"] == "unsigned" {
			return astUnsupported("divi rounding = negative_inf is not allowed with unsigned")
		}
	default:
		return astUnsupported("divi requires rounding = zero, negative_inf or positive_inf")
	}
	return nil
}

// CudaTile.cpp:5281-5287.
func checkNegiAttrs(attrs map[string]string, text string) error {
	if attrs["overflow"] == "no_unsigned_wrap" {
		return astUnsupported("negi does not support overflow = no_unsigned_wrap")
	}
	return nil
}
