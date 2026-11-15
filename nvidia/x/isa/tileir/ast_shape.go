package tileir

import (
	"encoding/binary"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// shapeOps returns the operations that make or rearrange a tile's shape.
func shapeOps() []astOp {
	return []astOp{
		{name: "iota", check: checkIota},
		{name: "reshape", check: checkReshape},
		{name: "broadcast", check: checkBroadcast},
		{name: "permute", check: checkPermute, typed: checkPermutation},
		{name: "cat", check: checkCat, typed: checkCatDim},
		{name: "extract", check: checkExtract},
		{name: "insert", check: checkInsert},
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

// numberTiles returns the tile types of the first operand and the result
// of an operation that rearranges the elements of a tile of numbers.
func numberTiles(name string, result Type, operands []Type) (from, to *TileType, err error) {
	from, to, err = vectorTypes(result, operands)
	if err != nil {
		return nil, nil, err
	}
	if !from.ElementType.IsNumber() || !typeEqual(from.ElementType, to.ElementType) {
		return nil, nil, astUnsupported("%s needs a source and a result of one numeric element type", name)
	}
	if _, err := astElements(from); err != nil {
		return nil, nil, err
	}
	if _, err := astElements(to); err != nil {
		return nil, nil, err
	}
	return from, to, nil
}

// checkPermute checks the types of permute: a source of rank two or more
// and a result of its rank and element type (CudaTile.cpp:5804-5846 at
// v13.5.0). checkPermutation checks the result's shape, which depends on
// the permutation.
func checkPermute(name string, result Type, operands, returns []Type) error {
	from, to, err := numberTiles(name, result, operands)
	if err != nil {
		return err
	}
	if len(operands) != 1 || len(from.Shape) < 2 || len(from.Shape) != len(to.Shape) {
		return astUnsupported("permute needs one source of rank two or more and a result of its rank")
	}
	return nil
}

// checkPermutation checks the permutation attribute of permute: it lists
// every dimension of the source once, and dimension i of the result is
// dimension permutation[i] of the source.
func checkPermutation(attrs map[string]string, result Type, operands []Type) error {
	from, to, err := vectorTypes(result, operands)
	if err != nil {
		return err
	}
	perm, err := parseInt32Array(attrs["permutation"])
	if err != nil {
		return astUnsupported("permutation: %v", err)
	}
	if len(perm) != len(from.Shape) {
		return astUnsupported("permutation of %d dimensions for a source of rank %d", len(perm), len(from.Shape))
	}
	seen := make([]bool, len(perm))
	for i, p := range perm {
		if p < 0 || int(p) >= len(perm) || seen[p] {
			return astUnsupported("permutation %v does not list each dimension once", perm)
		}
		seen[p] = true
		if to.Shape[i] != from.Shape[p] {
			return astUnsupported("permute result dimension %d is %d, want %d", i, to.Shape[i], from.Shape[p])
		}
	}
	return nil
}

// checkCat checks the types of cat: two tiles and a result of one rank
// and element type (Ops.td:867-869 at v13.5.0). checkCatDim checks the
// shapes, which depend on the dimension.
func checkCat(name string, result Type, operands, returns []Type) error {
	from, to, err := numberTiles(name, result, operands)
	if err != nil {
		return err
	}
	if len(operands) != 2 {
		return astUnsupported("cat needs two operands")
	}
	rhs, ok := operands[1].(*TileType)
	if !ok || rhs == nil || !typeEqual(rhs.ElementType, to.ElementType) || len(rhs.Shape) != len(to.Shape) || len(from.Shape) != len(to.Shape) {
		return astUnsupported("cat needs operands and a result of one rank and element type")
	}
	if _, err := astElements(rhs); err != nil {
		return err
	}
	return nil
}

// checkCatDim checks the dim attribute of cat against its types
// (CudaTile.cpp:2243-2280): the result's extent along dim is the sum of
// the operands', and every other extent is that of both operands.
func checkCatDim(attrs map[string]string, result Type, operands []Type) error {
	lhs, to, err := vectorTypes(result, operands)
	if err != nil {
		return err
	}
	rhs := operands[1].(*TileType)
	dim, err := strconv.ParseInt(attrs["dim"], 10, 64)
	if err != nil || dim < 0 || dim >= int64(len(to.Shape)) {
		return astUnsupported("cat dim %q is not a dimension of a rank-%d tile", attrs["dim"], len(to.Shape))
	}
	for i := range to.Shape {
		want := lhs.Shape[i]
		if int64(i) == dim {
			want += rhs.Shape[i]
		} else if rhs.Shape[i] != lhs.Shape[i] {
			return astUnsupported("cat operands differ along dimension %d: %d and %d", i, lhs.Shape[i], rhs.Shape[i])
		}
		if to.Shape[i] != want {
			return astUnsupported("cat result dimension %d is %d, want %d", i, to.Shape[i], want)
		}
	}
	return nil
}

// subtile checks that sub is a subtile of whole and that indices are its
// index: tiles of one rank and element type, every extent of whole a
// multiple of that of sub, and one scalar i32 for each dimension
// (CudaTile.cpp:2631-2700 and 2714-2745).
func subtile(name string, whole, sub *TileType, indices []Type) error {
	if !whole.ElementType.IsNumber() || !typeEqual(whole.ElementType, sub.ElementType) || len(whole.Shape) != len(sub.Shape) {
		return astUnsupported("%s needs tiles of one rank and numeric element type", name)
	}
	if _, err := astElements(whole); err != nil {
		return err
	}
	if _, err := astElements(sub); err != nil {
		return err
	}
	for i, d := range sub.Shape {
		if whole.Shape[i]%d != 0 {
			return astUnsupported("%s: extent %d of dimension %d is not a multiple of the subtile's %d", name, whole.Shape[i], i, d)
		}
	}
	if len(indices) != len(whole.Shape) {
		return astUnsupported("%s has %d indices for rank %d", name, len(indices), len(whole.Shape))
	}
	for _, t := range indices {
		index, ok := t.(*TileType)
		if !ok || index == nil || len(index.Shape) != 0 || index.ElementType.Kind() != KindInt32 {
			return astUnsupported("%s index is not a scalar i32", name)
		}
	}
	return nil
}

// checkExtract checks extract: the result is a subtile of the source.
func checkExtract(name string, result Type, operands, returns []Type) error {
	from, to, err := vectorTypes(result, operands)
	if err != nil {
		return err
	}
	return subtile(name, from, to, operands[1:])
}

// checkInsert checks insert: the result has the type of the destination,
// the second operand, and the source is a subtile of it.
func checkInsert(name string, result Type, operands, returns []Type) error {
	from, to, err := vectorTypes(result, operands)
	if err != nil {
		return err
	}
	if len(operands) < 2 || !typeEqual(operands[1], result) {
		return astUnsupported("insert result is not of the type of its destination")
	}
	return subtile(name, to, from, operands[2:])
}

// parseInt32Array parses the printed form of a dense i32 array.
func parseInt32Array(text string) ([]int32, error) {
	elems, err := bracketed(text)
	if err != nil {
		return nil, err
	}
	a := make([]int32, len(elems))
	for i, e := range elems {
		v, err := strconv.ParseInt(e, 10, 32)
		if err != nil {
			return nil, fmt.Errorf("%q is not an i32", e)
		}
		a[i] = int32(v)
	}
	return a, nil
}

// astIntAttrs names the attributes written as integers and not as an
// index into a list of choices: dim, and num_elem and alignment of
// alloca, integer attributes, are varints (BytecodeWriter.cpp:1234-1243),
// and permutation, a dense i32 array, is an element count and then four
// little-endian bytes for each element (BytecodeWriter.cpp:126-130,
// 1397-1402).
var astIntAttrs = map[string]bool{"dim": true, "num_elem": true, "alignment": true, "permutation": true}

// encodeIntAttr appends the attribute name of astIntAttrs with the
// printed value text.
func encodeIntAttr(body []byte, name, text string) ([]byte, error) {
	if name != "permutation" {
		v, err := strconv.ParseUint(text, 10, 63)
		if err != nil {
			return nil, astUnsupported("attribute %s: %q is not a nonnegative integer", name, text)
		}
		return appendVarInt(body, v), nil
	}
	array, err := parseInt32Array(text)
	if err != nil {
		return nil, astUnsupported("attribute %s: %v", name, err)
	}
	body = appendVarInt(body, uint64(len(array)))
	for _, v := range array {
		body = binary.LittleEndian.AppendUint32(body, uint32(v))
	}
	return body, nil
}

// intAttr reads the attribute name of astIntAttrs and returns its printed
// value.
func (d *astDecoder) intAttr(name string) (string, error) {
	n, err := d.c.uint()
	if err != nil {
		return "", err
	}
	if name != "permutation" {
		if n > math.MaxInt64 {
			return "", fmt.Errorf("tileir: invalid %s attribute", name)
		}
		return strconv.FormatUint(n, 10), nil
	}
	if n > uint64(len(d.c.data)-d.c.off)/4 {
		return "", fmt.Errorf("tileir: invalid dense i32 array length")
	}
	elems := make([]string, n)
	for i := range elems {
		elems[i] = strconv.Itoa(int(int32(binary.LittleEndian.Uint32(d.c.data[d.c.off:]))))
		d.c.off += 4
	}
	return "[" + strings.Join(elems, ", ") + "]", nil
}
