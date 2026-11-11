package tileir

// matmulOps returns the matrix multiplications.
func matmulOps() []astOp {
	return []astOp{
		{name: "mmaf", check: checkMmaf},
	}
}

func checkMmaf(name string, result Type, operands, returns []Type) error {
	tile, err := numericResult(result)
	if err != nil {
		return err
	}
	if len(operands) != 3 || !typeEqual(result, operands[2]) || len(tile.Shape) != 2 {
		return astUnsupported("mmaf accumulator type or arity")
	}
	a, aok := operands[0].(*TileType)
	b, bok := operands[1].(*TileType)
	if !aok || !bok || len(a.Shape) != 2 || len(b.Shape) != 2 ||
		a.Shape[1] != b.Shape[0] || a.Shape[0] != tile.Shape[0] || b.Shape[1] != tile.Shape[1] ||
		!typeEqual(a.ElementType, b.ElementType) {
		return astUnsupported("mmaf tile shape or element type")
	}
	// NVIDIA Ops.td:1489-1534 requires equal input element types and
	// enumerates the accumulator/result types for each input type.
	input, output := a.ElementType.Kind(), tile.ElementType.Kind()
	supported := false
	switch input {
	case KindFloat8E4M3, KindFloat8E5M2, KindFloat16:
		supported = output == KindFloat16 || output == KindFloat32
	case KindBFloat16, KindTFloat32, KindFloat32:
		supported = output == KindFloat32
	case KindFloat64:
		supported = output == KindFloat64
	}
	if !supported {
		return astUnsupported("mmaf input/accumulator element type combination")
	}
	return nil
}
