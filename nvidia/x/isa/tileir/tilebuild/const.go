package tilebuild

import (
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"math"
	"strconv"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// ConstF32 emits an f32 constant tile of the given shape, every element val.
func (b *Builder) ConstF32(prefix string, val float32, shape []int64) string {
	res := b.Name(prefix)
	ty := tileir.NewTile(shape, tileir.Float32)
	valStr := strconv.FormatFloat(float64(val), 'e', 8, 32)
	if val == float32(int32(val)) && math.Abs(float64(val)) < 1e6 {
		valStr = fmt.Sprintf("%.1f", val)
	}
	attr := fmt.Sprintf("{value = %s}", valStr)
	b.Emit([]string{res}, "constant", nil, attr, ty)
	return res
}

// ConstF64 emits an f64 constant tile of the given shape, every element val.
func (b *Builder) ConstF64(prefix string, val float64, shape []int64) string {
	res := b.Name(prefix)
	ty := tileir.NewTile(shape, tileir.Float64)
	valStr := fmt.Sprintf("%.1f", val)
	attr := fmt.Sprintf("{value = %s}", valStr)
	b.Emit([]string{res}, "constant", nil, attr, ty)
	return res
}

// ConstI32 emits an i32 constant tile of the given shape, every element val.
func (b *Builder) ConstI32(prefix string, val int, shape []int64) string {
	res := b.Name(prefix)
	ty := tileir.NewTile(shape, tileir.Int32)
	attr := fmt.Sprintf("{value = %d}", val)
	b.Emit([]string{res}, "constant", nil, attr, ty)
	return res
}

// ConstI64 emits an i64 constant tile of the given shape, every element val.
func (b *Builder) ConstI64(prefix string, val int64, shape []int64) string {
	res := b.Name(prefix)
	b.Emit([]string{res}, "constant", nil, fmt.Sprintf("{value = %d}", val), tileir.NewTile(shape, tileir.Int64))
	return res
}

// Const emits a constant tile of the given shape whose every element has
// the encoding in the low bits of bits: two's complement for an integer
// element type, and the floating-point bit pattern for a floating-point
// one. An i1 element is true if bits is odd. The element type must be an
// integer or f8E4M3FN, f8E5M2, f8E8M0FNU, f16, bf16, f32 or f64.
func (b *Builder) Const(prefix string, elem tileir.Type, bits uint64, shape []int64) string {
	if elem.Kind() == tileir.KindInt1 {
		// One byte of all zeros or all ones is a splat.
		bits = -(bits & 1)
	}
	var raw [8]byte
	binary.LittleEndian.PutUint64(raw[:], bits)
	res := b.Name(prefix)
	attr := fmt.Sprintf(`{value = dense<"0x%s">}`, hex.EncodeToString(raw[:elemBytes(elem)]))
	b.Emit([]string{res}, "constant", nil, attr, tileir.NewTile(shape, elem))
	return res
}

// Global returns a global named name whose first elements, of type
// elem, have the bits given, as [Builder.Const] takes them, aligned to
// the size of an element. A tile's dimension is a power of two, so the
// global has len(bits) elements rounded up to one, and the elements
// after bits are zero. The global is constant, which needs Tile IR 13.3.
// The element type must be an integer of 8 bits or more, or f8E4M3FN,
// f8E5M2, f8E8M0FNU, f16, bf16, f32 or f64.
func Global(name string, elem tileir.Type, bits []uint64) *tileir.Global {
	n := elemBytes(elem)
	size := 1
	for size < len(bits) {
		size *= 2
	}
	raw := make([]byte, 0, size*n)
	for _, v := range bits {
		raw = binary.LittleEndian.AppendUint64(raw, v)[:len(raw)+n]
	}
	raw = raw[:size*n]
	t := tileir.NewTile([]int64{int64(size)}, elem)
	return &tileir.Global{
		Name:      name,
		Type:      t.String(),
		TypeVal:   t,
		Value:     `dense<"0x` + hex.EncodeToString(raw) + `">`,
		Alignment: int64(n),
		Constant:  true,
	}
}

// elemBytes returns the size in bytes of a constant element of type
// elem, or 0 if elem has no byte-sized constant encoding.
func elemBytes(elem tileir.Type) int {
	switch elem.Kind() {
	case tileir.KindInt1, tileir.KindInt8, tileir.KindFloat8E4M3, tileir.KindFloat8E5M2, tileir.KindFloat8E8M0, tileir.KindFloat8E5M3:
		return 1
	case tileir.KindInt16, tileir.KindFloat16, tileir.KindBFloat16:
		return 2
	case tileir.KindInt32, tileir.KindFloat32, tileir.KindTFloat32:
		return 4
	case tileir.KindInt64, tileir.KindFloat64:
		return 8
	case tileir.KindInt4, tileir.KindFloat4E2M1,
		tileir.KindPointer, tileir.KindTile, tileir.KindTensorView, tileir.KindPartitionView,
		tileir.KindFunction, tileir.KindToken, tileir.KindGatherScatter, tileir.KindStridedView:
		return 0
	default:
		return 0
	}
}

// BlockID emits cuda_tile.get_tile_block_id and returns the three scalar
// i32 coordinates of the running tile block in the launch grid.
func (b *Builder) BlockID() (x, y, z string) {
	i32 := tileir.NewTile(nil, tileir.Int32)
	x, y, z = b.Name("bx"), b.Name("by"), b.Name("bz")
	b.Emit([]string{x, y, z}, "get_tile_block_id", nil, "", tileir.NewFunction(nil, []tileir.Type{i32, i32, i32}))
	return x, y, z
}

// NumBlocks emits cuda_tile.get_num_tile_blocks and returns the three
// scalar i32 extents of the launch grid.
func (b *Builder) NumBlocks() (x, y, z string) {
	i32 := tileir.NewTile(nil, tileir.Int32)
	x, y, z = b.Name("nx"), b.Name("ny"), b.Name("nz")
	b.Emit([]string{x, y, z}, "get_num_tile_blocks", nil, "", tileir.NewFunction(nil, []tileir.Type{i32, i32, i32}))
	return x, y, z
}
