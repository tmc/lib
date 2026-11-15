package tileir

import (
	"bytes"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"strconv"
	"strings"
)

// constantOps returns the operations that make a value from nothing.
func constantOps() []astOp {
	return []astOp{
		{name: "constant", check: checkConstant},
		{name: "get_tile_block_id", check: checkBlockID},
		{name: "get_num_tile_blocks", check: checkBlockID},
	}
}

func checkConstant(name string, result Type, operands, returns []Type) error {
	_, err := numericResult(result)
	return err
}

// checkBlockID checks get_tile_block_id and get_num_tile_blocks: no
// operands and a scalar tile<i32> for each of the three grid dimensions.
func checkBlockID(name string, result Type, operands, returns []Type) error {
	tuple, ok := result.(*FunctionType)
	if !ok || tuple == nil || len(tuple.Results) != 3 || len(operands) != 0 {
		return astUnsupported("%s requires three results and no operands", name)
	}
	for _, typ := range tuple.Results {
		if !scalarMemoryType(typ, KindInt32) {
			return astUnsupported("%s results must be scalar tile<i32>", name)
		}
	}
	return nil
}

// encodeConstantAttr appends the constant pool index of value, a constant
// of type result, adding it to the pool of bm unless an equal one is there.
func encodeConstantAttr(body []byte, bm *BytecodeModule, result Type, value string) ([]byte, error) {
	index, err := constantIndex(bm, result, value)
	if err != nil {
		return nil, err
	}
	return appendVarInt(body, uint64(index)), nil
}

// constantIndex returns the index in the constant pool of bm of value, a
// constant of type result, adding it to the pool unless an equal one is
// there.
func constantIndex(bm *BytecodeModule, result Type, value string) (int, error) {
	data, err := encodeASTConstant(result, value)
	if err != nil {
		return 0, err
	}
	if tile := result.(*TileType); tile.ElementType.Kind() == KindInt1 && !versionAtLeast(bm.Version, canonicalI1Version) {
		length, n := binary.Uvarint(data)
		elems, _ := astElements(tile)
		legacy := legacyI1Constant(elems, data[n:n+int(length)])
		data = append(appendVarInt(nil, uint64(len(legacy))), legacy...)
	}
	index := len(bm.Constants)
	for i, old := range bm.Constants {
		if bytes.Equal(old, data) {
			index = i
			break
		}
	}
	if index == len(bm.Constants) {
		bm.Constants = append(bm.Constants, data)
	}
	return index, nil
}

// constantAttr returns the printed value attribute of a constant of type
// result whose bytes are entry index of the constant pool.
func (d *astDecoder) constantAttr(index uint64, result Type) (string, error) {
	if index >= uint64(len(d.constants)) {
		return "", fmt.Errorf("tileir: invalid constant pool index")
	}
	pool := d.constants[index]
	length, n := binary.Uvarint(pool)
	tile, ok := result.(*TileType)
	if !ok || n <= 0 || length != uint64(len(pool)-n) {
		return "", fmt.Errorf("tileir: malformed dense constant")
	}
	count, err := astElements(tile)
	if err != nil {
		return "", err
	}
	width := constantWidth(tile.ElementType.Kind())
	if width == 0 {
		return "", astUnsupported("constant type %s", tile.ElementType)
	}
	if err := checkConstantBytes(tile, count, width, pool[n:]); err != nil {
		return "", err
	}
	data := pool[n:]
	if tile.ElementType.Kind() == KindInt1 && !versionAtLeast(d.version, canonicalI1Version) {
		data = packedI1Constant(count, data)
	}
	return `value = dense<"0x` + hex.EncodeToString(data) + `">`, nil
}

// i1Splat reports whether data, the bytes of an i1 constant of n
// elements, has every element equal, and to what. The bytes are the
// elements packed, element i in bit i%8 of byte i/8, or one byte, 0xff
// or 0x00, for all true or all false.
func i1Splat(n int, data []byte) (value, ok bool) {
	if len(data) == 1 && (data[0] == 0xff || data[0] == 0) && (n != 8 || data[0] == 0) {
		return data[0] == 0xff, true
	}
	if n == 0 || len(data) != (n+7)/8 {
		return false, false
	}
	value = data[0]&1 != 0
	for i := range n {
		if (data[i/8]>>(i%8)&1 != 0) != value {
			return false, false
		}
	}
	return value, true
}

// legacyI1Constant returns the bytes of an i1 constant of n elements as
// a file older than canonicalI1Version holds them: one byte, 0xff or
// 0x00, if the elements are all equal, and data, the packed elements,
// otherwise (BytecodeWriter.cpp:596-622).
func legacyI1Constant(n int, data []byte) []byte {
	value, ok := i1Splat(n, data)
	switch {
	case !ok:
		return data
	case value:
		return []byte{0xff}
	}
	return []byte{0}
}

// packedI1Constant is the inverse of legacyI1Constant: the packed
// elements of an i1 constant of n elements read from a file older than
// canonicalI1Version.
func packedI1Constant(n int, data []byte) []byte {
	value, ok := i1Splat(n, data)
	if !ok {
		return data
	}
	packed := make([]byte, (n+7)/8)
	if value {
		for i := range n {
			packed[i/8] |= 1 << (i % 8)
		}
	}
	return packed
}

func constantWidth(kind TypeKind) int {
	switch kind {
	case KindInt1, KindInt8, KindFloat8E4M3, KindFloat8E5M2, KindFloat8E8M0:
		return 1
	case KindInt16, KindFloat16, KindBFloat16:
		return 2
	case KindTFloat32:
		return 3
	case KindInt32, KindFloat32:
		return 4
	case KindInt64, KindFloat64:
		return 8
	}
	return 0
}

func encodeASTConstant(typ Type, value string) ([]byte, error) {
	tile, ok := typ.(*TileType)
	if !ok {
		return nil, astUnsupported("constant result is not a tile")
	}
	n, err := astElements(tile)
	if err != nil {
		return nil, err
	}
	width := constantWidth(tile.ElementType.Kind())
	if width == 0 {
		return nil, astUnsupported("constant element type %s", tile.ElementType)
	}
	var data []byte
	if strings.HasPrefix(value, `dense<"0x`) && strings.HasSuffix(value, `">`) {
		data, err = hex.DecodeString(value[len(`dense<"0x`) : len(value)-2])
		if err != nil {
			return nil, astUnsupported("invalid dense hexadecimal payload")
		}
	} else {
		parts := []string{value}
		if strings.HasPrefix(value, "[") && strings.HasSuffix(value, "]") {
			parts = SplitOperands(value[1 : len(value)-1])
			if len(parts) != n {
				return nil, astUnsupported("constant list length differs from tile extent")
			}
		}
		for _, part := range parts {
			var bits uint64
			switch tile.ElementType.Kind() {
			case KindFloat32:
				f, e := strconv.ParseFloat(part, 32)
				err = e
				bits = uint64(math.Float32bits(float32(f)))
			case KindFloat64:
				f, e := strconv.ParseFloat(part, 64)
				err = e
				bits = math.Float64bits(f)
			case KindInt32, KindInt64:
				v, e := strconv.ParseInt(part, 0, width*8)
				err = e
				bits = uint64(v)
			default:
				return nil, astUnsupported("use dense hexadecimal bits for %s constants", tile.ElementType)
			}
			if err != nil {
				return nil, astUnsupported("constant %q: %v", part, err)
			}
			var raw [8]byte
			binary.LittleEndian.PutUint64(raw[:], bits)
			data = append(data, raw[:width]...)
		}
	}
	if err := checkConstantBytes(tile, n, width, data); err != nil {
		return nil, err
	}
	return append(appendVarInt(nil, uint64(len(data))), data...), nil
}

func checkConstantBytes(tile *TileType, n, width int, data []byte) error {
	if tile.ElementType.Kind() == KindInt1 {
		packed := n / 8
		if n%8 != 0 {
			packed++
		}
		if len(data) != packed && !(len(data) == 1 && (data[0] == 0 || data[0] == 0xff)) {
			return astUnsupported("invalid packed i1 constant length")
		}
	} else if len(data) != width && (n > int(^uint(0)>>1)/width || len(data) != n*width) {
		return astUnsupported("constant bytes do not match tile extent")
	}
	return nil
}
