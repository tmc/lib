package tilebuild

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// ExtendU64 emits cuda_tile.exti zero-extending the integer tile x to i64.
func (b *Builder) ExtendU64(x string, shape []int64) string {
	return b.ExtI(x, false, tileir.NewTile(shape, tileir.Int64))
}

// FToF emits cuda_tile.ftof converting the floating-point tile x to ty,
// a tile of another floating-point type, rounding to nearest even.
func (b *Builder) FToF(x string, ty tileir.Type) string {
	res := b.Name("ftof")
	b.Emit([]string{res}, "ftof", []string{x}, "{rounding_mode = nearest_even}", ty)
	return res
}

// FToI emits a saturating cuda_tile.ftoi converting the floating-point
// tile x to the integer tile type ty, read as signed or unsigned. It
// rounds toward zero; a value out of range becomes the nearest integer
// of the type and a NaN becomes 0. The saturating form needs Tile IR
// 13.4.
func (b *Builder) FToI(x string, signed bool, ty tileir.Type) string {
	res := b.Name("ftoi")
	attr := fmt.Sprintf("{signedness = %s, rounding_mode = nearest_int_to_zero, saturating}", signedness(signed))
	b.Emit([]string{res}, "ftoi", []string{x}, attr, ty)
	return res
}

// IToF emits cuda_tile.itof converting the integer tile x, read as
// signed or unsigned, to the floating-point tile type ty, rounding to
// nearest even.
func (b *Builder) IToF(x string, signed bool, ty tileir.Type) string {
	res := b.Name("itof")
	attr := fmt.Sprintf("{signedness = %s, rounding_mode = nearest_even}", signedness(signed))
	b.Emit([]string{res}, "itof", []string{x}, attr, ty)
	return res
}

// ExtI emits cuda_tile.exti extending the integer tile x to the strictly
// wider integer tile type ty, by sign if signed and with zeros if not.
func (b *Builder) ExtI(x string, signed bool, ty tileir.Type) string {
	res := b.Name("exti")
	b.Emit([]string{res}, "exti", []string{x}, fmt.Sprintf("{signedness = %s}", signedness(signed)), ty)
	return res
}

// TruncI emits cuda_tile.trunci with overflow = none, keeping the low
// bits of the integer tile x that fit the strictly narrower integer tile
// type ty.
func (b *Builder) TruncI(x string, ty tileir.Type) string {
	res := b.Name("trunci")
	b.Emit([]string{res}, "trunci", []string{x}, "{overflow = none}", ty)
	return res
}

// Bitcast emits cuda_tile.bitcast reinterpreting the bits of x as ty, a
// tile of an element type of the same width.
func (b *Builder) Bitcast(x string, ty tileir.Type) string {
	res := b.Name("bitcast")
	b.Emit([]string{res}, "bitcast", []string{x}, "", ty)
	return res
}

// Pack emits cuda_tile.pack reinterpreting the rank-one tile x as ty, a
// rank-one tile of i8 holding its bytes: each element in order, least
// significant byte first. x does not have 8-bit elements. It needs Tile
// IR 13.3.
func (b *Builder) Pack(x string, ty tileir.Type) string {
	res := b.Name("pack")
	b.Emit([]string{res}, "pack", []string{x}, "", ty)
	return res
}

// Unpack emits cuda_tile.unpack reinterpreting the rank-one tile x of
// i8, bytes in the order Pack writes them, as ty, a rank-one tile of an
// element type that is not 8 bits wide. It needs Tile IR 13.3.
func (b *Builder) Unpack(x string, ty tileir.Type) string {
	res := b.Name("unpack")
	b.Emit([]string{res}, "unpack", []string{x}, "", ty)
	return res
}
