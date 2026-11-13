package tileir

// matmulOps returns the matrix multiplications.
func matmulOps() []astOp {
	return []astOp{
		{name: "mmaf", check: checkMmaf},
	}
}

// checkMmaf checks the shapes of mmaf: M x K, K x N and M x N, or for a
// batched multiplication B x M x K, B x K x N and B x M x N
// (Ops.td:1522-1560).
func checkMmaf(name string, result Type, operands, returns []Type) error {
	tile, err := numericResult(result)
	if err != nil {
		return err
	}
	rank := len(tile.Shape)
	if len(operands) != 3 || !typeEqual(result, operands[2]) || rank != 2 && rank != 3 {
		return astUnsupported("mmaf accumulator type or arity")
	}
	a, aok := operands[0].(*TileType)
	b, bok := operands[1].(*TileType)
	if !aok || !bok || len(a.Shape) != rank || len(b.Shape) != rank || !typeEqual(a.ElementType, b.ElementType) {
		return astUnsupported("mmaf tile shape or element type")
	}
	as, bs, cs := a.Shape, b.Shape, tile.Shape
	if rank == 3 {
		if as[0] != cs[0] || bs[0] != cs[0] {
			return astUnsupported("mmaf batch extents differ")
		}
		as, bs, cs = as[1:], bs[1:], cs[1:]
	}
	if as[1] != bs[0] || as[0] != cs[0] || bs[1] != cs[1] {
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
