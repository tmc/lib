package tileir

// shapeOps returns the operations that make or rearrange a tile's shape.
func shapeOps() []astOp {
	return []astOp{
		{name: "iota", check: checkIota},
		{name: "reshape", check: checkReshape},
		{name: "broadcast", check: checkBroadcast},
	}
}

// vectorWidth admits the bounded power-of-two rank-one tiles used by this
// route. The bound is a source construction limit, not a GPU resource receipt.
func vectorWidth(shape []int64) bool {
	return len(shape) == 1 && shape[0] > 0 && shape[0] <= 1024 && shape[0]&(shape[0]-1) == 0
}

// maxTileElements is cuda-tile's maxTileNumElements (Types.h:43 at v13.5.0).
const maxTileElements = 1 << 24

// encodableWidth admits the rank-one tiles the encoder writes for iota and
// pointer tiles: a power-of-two width of at most maxTileElements lanes.
// Unlike vectorWidth it bounds nothing but what cuda-tile accepts.
func encodableWidth(shape []int64) bool {
	return len(shape) == 1 && shape[0] > 0 && shape[0] <= maxTileElements && shape[0]&(shape[0]-1) == 0
}

func checkIota(name string, result Type, operands, returns []Type) error {
	tile, ok := result.(*TileType)
	if !ok || tile == nil || !encodableWidth(tile.Shape) || tile.ElementType.Kind() != KindInt64 || len(operands) != 0 {
		return astUnsupported("vector iota requires rank-one tile<i64>")
	}
	return nil
}

// vectorTypes returns the tile types of the first operand and the result
// of an operation that derives one tile from another.
func vectorTypes(result Type, operands []Type) (from, to *TileType, err error) {
	to, ok := result.(*TileType)
	if !ok || to == nil || len(operands) == 0 {
		return nil, nil, astUnsupported("vector operation needs tile types")
	}
	from, ok = operands[0].(*TileType)
	if !ok || from == nil {
		return nil, nil, astUnsupported("vector source type")
	}
	return from, to, nil
}

func checkReshape(name string, result Type, operands, returns []Type) error {
	from, to, err := vectorTypes(result, operands)
	if err != nil {
		return err
	}
	a, err := astElements(from)
	if err != nil {
		return err
	}
	b, err := astElements(to)
	if err != nil {
		return err
	}
	if len(operands) != 1 || a != b || !typeEqual(from.ElementType, to.ElementType) {
		return astUnsupported("reshape changes elements or element type")
	}
	return nil
}

func checkBroadcast(name string, result Type, operands, returns []Type) error {
	from, to, err := vectorTypes(result, operands)
	if err != nil {
		return err
	}
	if len(operands) != 1 || len(from.Shape) != len(to.Shape) || !typeEqual(from.ElementType, to.ElementType) {
		return astUnsupported("broadcast changes rank or element type")
	}
	for i, dim := range from.Shape {
		if dim != to.Shape[i] && dim != 1 {
			return astUnsupported("broadcast incompatible dimensions")
		}
	}
	return nil
}
