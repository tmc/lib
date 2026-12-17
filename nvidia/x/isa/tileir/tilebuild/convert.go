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

// ConvertFloat converts x from element type src to dst with the same shape,
// rounding to nearest even. Like [Builder.FToF], it requires different
// floating-point types that support nearest-even conversion.
func (b *Builder) ConvertFloat(x string, src, dst tileir.Type, shape []int64) string {
	if src.Kind() == tileir.KindFloat64 && (dst.Kind() == tileir.KindFloat8E4M3 || dst.Kind() == tileir.KindFloat8E5M2) {
		// On GB10 with tileiras 13.4, direct f64 -> E4M3 can lose the
		// low bits before rounding (2^-10 + 2^-40 becomes zero).
		// Keep 7 fraction bits, setting the last if any bits were
		// discarded. Every E4M3 and E5M2 midpoint needs at most 4
		// fraction bits, so exact ties remain ties and nearby values
		// stay on the correct side. The result fits exactly in f32
		// throughout both FP8 ranges. NaNs keep a nonzero fraction.
		const sticky = 1 << (52 - 7)
		i64 := tileir.NewTile(shape, tileir.Int64)
		bits := b.Bitcast(x, i64)
		high := b.BitI("andi", bits, b.ConstI64("mask", -sticky, shape), i64)
		odd := b.BitI("ori", high, b.ConstI64("sticky", sticky, shape), i64)
		exact := b.CmpI("equal", high, bits, false, shape)
		f := b.Bitcast(b.Select(exact, high, odd, i64), tileir.NewTile(shape, tileir.Float64))
		x = b.FToF(f, tileir.NewTile(shape, tileir.Float32))
	}
	return b.FToF(x, tileir.NewTile(shape, dst))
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
