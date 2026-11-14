package tileir

// packOps returns the operations that reinterpret a tile as bytes and
// bytes as a tile.
func packOps() []astOp {
	return []astOp{
		{name: "pack", check: checkPack},
		{name: "unpack", check: checkUnpack},
	}
}

// checkPack and checkUnpack check the operand and result types of pack
// and unpack against the vendor verifier (CudaTile.cpp at v13.5.0,
// verifyPackUnpackTypes): both tiles have rank one, their element types
// differ in width, and they hold the same number of bytes. pack's result
// and unpack's operand have element type i8 (Ops.td, PackOp and
// UnpackOp).
//
// The bytes are those of the elements in order, each element in
// little-endian byte order: pack of a tile<1xi32> holding 0x04030201 is
// the tile<4xi8> [1, 2, 3, 4]. Ops.td leaves the order to the
// implementation; this one is cuTile Python's (pack_to_bytes in
// _stub.py) and the one of the interpreter. Neither operation changes a
// bit.
//
// An i1 element is refused: the vendor verifier accepts it, but nothing
// says which bit of a byte holds which element.
func checkPack(name string, result Type, operands, returns []Type) error {
	from, to, err := vectorTypes(result, operands)
	if err != nil {
		return err
	}
	if len(operands) != 1 {
		return astUnsupported("pack needs one tile operand")
	}
	return checkPackTypes(name, from, to, to)
}

func checkUnpack(name string, result Type, operands, returns []Type) error {
	from, to, err := vectorTypes(result, operands)
	if err != nil {
		return err
	}
	if len(operands) != 1 {
		return astUnsupported("unpack needs one tile operand")
	}
	return checkPackTypes(name, from, to, from)
}

// checkPackTypes checks the operand and result of pack or unpack, bytes
// of which is the tile of i8.
func checkPackTypes(name string, from, to, bytes *TileType) error {
	if bytes.ElementType.Kind() != KindInt8 {
		return astUnsupported("%s needs a tile of i8 for the bytes", name)
	}
	if len(from.Shape) != 1 || len(to.Shape) != 1 {
		return astUnsupported("%s needs rank-one tiles", name)
	}
	a, b := from.ElementType.Kind(), to.ElementType.Kind()
	if a == KindInt1 || b == KindInt1 {
		return astUnsupported("%s of i1 elements has no defined bit order", name)
	}
	if !memoryElement(a) || !memoryElement(b) {
		return astUnsupported("%s needs integer or base floating-point types", name)
	}
	if bitWidth(a) == bitWidth(b) {
		return astUnsupported("%s needs element types of different widths", name)
	}
	n, err := astElements(from)
	if err != nil {
		return err
	}
	m, err := astElements(to)
	if err != nil {
		return err
	}
	if n*bitWidth(a) != m*bitWidth(b) {
		return astUnsupported("%s changes the number of bytes: %d of %v to %d of %v", name, n, from.ElementType, m, to.ElementType)
	}
	return nil
}
