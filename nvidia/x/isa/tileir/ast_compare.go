package tileir

// compareOps returns the comparisons and the selection by their result.
func compareOps() []astOp {
	return []astOp{
		{name: "cmpf", check: checkCompare},
		{name: "cmpi", check: checkCompare},
		{name: "select", check: checkSelect},
	}
}

// checkCompare checks cmpf and cmpi: operands of one floating-point or
// integer tile type, and an i1 result of their shape.
func checkCompare(name string, result Type, operands, returns []Type) error {
	tile, err := numericResult(result)
	if err != nil {
		return err
	}
	for _, operand := range operands {
		source, ok := operands[0].(*TileType)
		if !ok || tile.ElementType.Kind() != KindInt1 || !sameASTShape(source, tile) {
			return astUnsupported("comparison result type")
		}
		if !typeEqual(operand, operands[0]) {
			return astUnsupported("operand/result type mismatch in %s", name)
		}
	}
	source, _ := operands[0].(*TileType)
	if name == "cmpf" {
		if !source.ElementType.IsFloat() {
			return astUnsupported("floating operation has integer type")
		}
		if !baseFloat(source.ElementType.Kind()) {
			return astUnsupported("floating comparison requires base floating-point type")
		}
	} else if !source.ElementType.IsInt() {
		return astUnsupported("integer operation has floating type")
	}
	return nil
}

// checkSelect checks select: an i1 predicate of the result's shape, then
// values of the result type (excluding f4E2M1FN per SelectOp::verify).
func checkSelect(name string, result Type, operands, returns []Type) error {
	tile, err := numericResult(result)
	if err != nil {
		return err
	}
	if tile.ElementType.Kind() == KindFloat4E2M1 {
		return astUnsupported("select does not support sub-byte type f4E2M1FN")
	}
	mask, ok := operands[0].(*TileType)
	if !ok || mask.ElementType.Kind() != KindInt1 || !sameASTShape(mask, tile) {
		return astUnsupported("select predicate type")
	}
	for _, operand := range operands[1:] {
		if !typeEqual(operand, result) {
			return astUnsupported("operand/result type mismatch in %s", name)
		}
	}
	return nil
}
