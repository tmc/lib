package tileir

// matmulOps returns the matrix multiplications.
func matmulOps() []astOp {
	return []astOp{
		{name: "mmaf", check: checkMmaf},
		{name: "mmaf_scaled", check: checkMmafScaled},
		{name: "mmai", check: checkMmai},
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
	a, _, err := matrixShapes("mmaf", tile, operands)
	if err != nil {
		return err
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

// matrixShapes checks that operands are the tiles of a matrix product
// with the accumulator and result tile: M x K, K x N and M x N, or B x M x K,
// B x K x N and B x M x N. It returns the tiles of the two matrices.
func matrixShapes(name string, tile *TileType, operands []Type) (a, b *TileType, err error) {
	rank := len(tile.Shape)
	if len(operands) != 3 || !typeEqual(tile, operands[2]) || rank != 2 && rank != 3 {
		return nil, nil, astUnsupported("%s accumulator type or arity", name)
	}
	a, aok := operands[0].(*TileType)
	b, bok := operands[1].(*TileType)
	if !aok || !bok || len(a.Shape) != rank || len(b.Shape) != rank || !typeEqual(a.ElementType, b.ElementType) {
		return nil, nil, astUnsupported("%s tile shape or element type", name)
	}
	as, bs, cs := a.Shape, b.Shape, tile.Shape
	if rank == 3 {
		if as[0] != cs[0] || bs[0] != cs[0] {
			return nil, nil, astUnsupported("%s batch extents differ", name)
		}
		as, bs, cs = as[1:], bs[1:], cs[1:]
	}
	if as[1] != bs[0] || as[0] != cs[0] || bs[1] != cs[1] {
		return nil, nil, astUnsupported("%s tile shape or element type", name)
	}
	return a, b, nil
}

// checkMmai checks mmai: int8 matrices multiplied into an int32
// accumulator and result (Ops.td:1729-1783).
func checkMmai(name string, result Type, operands, returns []Type) error {
	tile, err := numericResult(result)
	if err != nil {
		return err
	}
	a, _, err := matrixShapes("mmai", tile, operands)
	if err != nil {
		return err
	}
	if a.ElementType.Kind() != KindInt8 || tile.ElementType.Kind() != KindInt32 {
		return astUnsupported("mmai input/accumulator element type combination")
	}
	return nil
}

// checkMmafScaled checks mmaf_scaled (Ops.td:1622-1720; CudaTile.cpp:2919-3066):
// operands (lhs, rhs, acc, lhs_scale, rhs_scale), rank 2 or 3 with matching
// batch extent, f32 accumulator/result, matching input and scale element
// types, and vendor K/Ks ratio V (keeping nonpublic f8E5M3FNU refused).
func checkMmafScaled(name string, result Type, operands, returns []Type) error {
	tile, err := numericResult(result)
	if err != nil {
		return err
	}
	if tile.ElementType.Kind() != KindFloat32 {
		return astUnsupported("mmaf_scaled accumulator/result must be f32")
	}
	if len(operands) != 5 {
		return astUnsupported("mmaf_scaled arity")
	}
	a, _, err := matrixShapes("mmaf_scaled", tile, operands[:3])
	if err != nil {
		return err
	}
	sa, _, err := matrixShapes("mmaf_scaled scale", tile, []Type{operands[3], operands[4], operands[2]})
	if err != nil {
		return err
	}
	k, ks := a.Shape[len(a.Shape)-1], sa.Shape[len(sa.Shape)-1]
	if ks <= 0 || k%ks != 0 {
		return astUnsupported("mmaf_scaled K dimension %d must be a multiple of scale K dimension %d", k, ks)
	}
	v := k / ks
	if !validMmaFScaledTypes(a.ElementType.Kind(), sa.ElementType.Kind(), v) {
		return astUnsupported("mmaf_scaled unsupported combination of input %s, scale %s, and scale factor %d", a.ElementType, sa.ElementType, v)
	}
	return nil
}

// validMmaFScaledTypes reports whether mmaf_scaled admits input element kind
// in, scale element kind scale, and K/Ks block size v (CudaTile.cpp:2977-3063),
// keeping nonpublic f8E5M3FNU refused.
func validMmaFScaledTypes(in, scale TypeKind, v int64) bool {
	switch in {
	case KindFloat8E4M3, KindFloat8E5M2:
		return scale == KindFloat8E8M0 && v == 32
	case KindFloat4E2M1:
		switch scale {
		case KindFloat8E4M3:
			return v == 16
		case KindFloat8E8M0:
			return v == 16 || v == 32
		}
	}
	return false
}
