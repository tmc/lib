package tilebuild

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// BinaryF emits the floating-point binary operation opCode, such as
// "addf", "subf", "mulf" or "divf", rounding to nearest even.
func (b *Builder) BinaryF(opCode, lhs, rhs string, ty tileir.Type) string {
	res := b.Name(opCode)
	b.Emit([]string{res}, opCode, []string{lhs, rhs}, "{rounding_mode = nearest_even}", ty)
	return res
}

// BinaryI emits the integer binary operation opCode, such as "addi" or
// "muli", asserting no signed wrap.
func (b *Builder) BinaryI(opCode, lhs, rhs string, ty tileir.Type) string {
	res := b.Name(opCode)
	b.Emit([]string{res}, opCode, []string{lhs, rhs}, "{overflow = no_signed_wrap}", ty)
	return res
}

// NegF emits cuda_tile.negf.
func (b *Builder) NegF(x string, ty tileir.Type) string {
	res := b.Name("negf")
	b.Emit([]string{res}, "negf", []string{x}, "", ty)
	return res
}

// AbsF emits cuda_tile.absf.
func (b *Builder) AbsF(x string, ty tileir.Type) string {
	res := b.Name("absf")
	b.Emit([]string{res}, "absf", []string{x}, "", ty)
	return res
}

// MaxF emits cuda_tile.maxf.
func (b *Builder) MaxF(lhs, rhs string, ty tileir.Type) string {
	res := b.Name("maxf")
	b.Emit([]string{res}, "maxf", []string{lhs, rhs}, "", ty)
	return res
}

// MinF emits cuda_tile.minf.
func (b *Builder) MinF(lhs, rhs string, ty tileir.Type) string {
	res := b.Name("minf")
	b.Emit([]string{res}, "minf", []string{lhs, rhs}, "", ty)
	return res
}

// MaxFNaN emits cuda_tile.maxf with propagate_nan: the result is a NaN
// if either operand is, and otherwise the greater of them, with +0
// greater than -0. It is the maximum of IEEE 754-2019, and Go's max.
func (b *Builder) MaxFNaN(lhs, rhs string, ty tileir.Type) string {
	res := b.Name("maxf")
	b.Emit([]string{res}, "maxf", []string{lhs, rhs}, "{propagate_nan}", ty)
	return res
}

// MinFNaN emits cuda_tile.minf with propagate_nan: the result is a NaN
// if either operand is, and otherwise the lesser of them, with -0 less
// than +0. It is the minimum of IEEE 754-2019, and Go's min.
func (b *Builder) MinFNaN(lhs, rhs string, ty tileir.Type) string {
	res := b.Name("minf")
	b.Emit([]string{res}, "minf", []string{lhs, rhs}, "{propagate_nan}", ty)
	return res
}

// CombineF32 emits combine ("addf" or "maxf") of lhs and rhs.
func (b *Builder) CombineF32(combine, lhs, rhs string, ty tileir.Type) string {
	if combine == "maxf" {
		return b.MaxF(lhs, rhs, ty)
	}
	return b.BinaryF(combine, lhs, rhs, ty)
}

func signedness(signed bool) string {
	if signed {
		return "signed"
	}
	return "unsigned"
}

// WrapI emits the integer binary operation opCode, "addi", "subi" or
// "muli", with overflow = none: the result wraps around, whether its
// operands are read as signed or as unsigned.
func (b *Builder) WrapI(opCode, lhs, rhs string, ty tileir.Type) string {
	res := b.Name(opCode)
	b.Emit([]string{res}, opCode, []string{lhs, rhs}, "{overflow = none}", ty)
	return res
}

// MulHiI emits cuda_tile.mulhii: the high half of the product of lhs and
// rhs read as unsigned integers, that is the product shifted right by
// the width of the element type.
func (b *Builder) MulHiI(lhs, rhs string, ty tileir.Type) string {
	res := b.Name("mulhii")
	b.Emit([]string{res}, "mulhii", []string{lhs, rhs}, "", ty)
	return res
}

// DivI emits cuda_tile.divi rounding toward zero, reading its operands
// as signed or unsigned. Division by zero, and of the most negative
// signed value by -1, is undefined.
func (b *Builder) DivI(lhs, rhs string, signed bool, ty tileir.Type) string {
	res := b.Name("divi")
	attr := fmt.Sprintf("{signedness = %s, rounding = zero}", signedness(signed))
	b.Emit([]string{res}, "divi", []string{lhs, rhs}, attr, ty)
	return res
}

// MaxI emits cuda_tile.maxi, comparing as signed or unsigned.
func (b *Builder) MaxI(lhs, rhs string, signed bool, ty tileir.Type) string {
	res := b.Name("maxi")
	b.Emit([]string{res}, "maxi", []string{lhs, rhs}, fmt.Sprintf("{signedness = %s}", signedness(signed)), ty)
	return res
}

// MinI emits cuda_tile.mini, comparing as signed or unsigned.
func (b *Builder) MinI(lhs, rhs string, signed bool, ty tileir.Type) string {
	res := b.Name("mini")
	b.Emit([]string{res}, "mini", []string{lhs, rhs}, fmt.Sprintf("{signedness = %s}", signedness(signed)), ty)
	return res
}

// NegI emits cuda_tile.negi with overflow = none: the negation of the
// most negative value wraps around to itself.
func (b *Builder) NegI(x string, ty tileir.Type) string {
	res := b.Name("negi")
	b.Emit([]string{res}, "negi", []string{x}, "{overflow = none}", ty)
	return res
}

// AbsI emits cuda_tile.absi, which reads its operand as signed and
// gives an unsigned result: the most negative value keeps its bits.
func (b *Builder) AbsI(x string, ty tileir.Type) string {
	res := b.Name("absi")
	b.Emit([]string{res}, "absi", []string{x}, "", ty)
	return res
}

// FMA emits cuda_tile.fma: x*y+z rounded once, to nearest even.
func (b *Builder) FMA(x, y, z string, ty tileir.Type) string {
	res := b.Name("fma")
	b.Emit([]string{res}, "fma", []string{x, y, z}, "{rounding_mode = nearest_even}", ty)
	return res
}

// RemF emits cuda_tile.remf: the floating-point remainder of lhs/rhs
// truncated toward zero, as math.Mod. It has the sign of lhs.
func (b *Builder) RemF(lhs, rhs string, ty tileir.Type) string {
	res := b.Name("remf")
	b.Emit([]string{res}, "remf", []string{lhs, rhs}, "", ty)
	return res
}

// RemI emits cuda_tile.remi: the remainder of lhs/rhs truncated toward
// zero, reading its operands as signed or unsigned. It has the sign of
// lhs. A zero divisor is undefined.
func (b *Builder) RemI(lhs, rhs string, signed bool, ty tileir.Type) string {
	res := b.Name("remi")
	b.Emit([]string{res}, "remi", []string{lhs, rhs}, fmt.Sprintf("{signedness = %s}", signedness(signed)), ty)
	return res
}

// FloorDivI emits cuda_tile.divi rounding toward negative infinity.
// An unsigned quotient is not negative, and Tile IR refuses that
// rounding for one: it is emitted rounding toward zero. Division by
// zero, and of the most negative signed value by -1, is undefined.
func (b *Builder) FloorDivI(lhs, rhs string, signed bool, ty tileir.Type) string {
	if !signed {
		return b.DivI(lhs, rhs, false, ty)
	}
	res := b.Name("divi")
	b.Emit([]string{res}, "divi", []string{lhs, rhs}, "{signedness = signed, rounding = negative_inf}", ty)
	return res
}

// CeilDivI emits cuda_tile.divi rounding toward positive infinity.
// Division by zero, and of the most negative signed value by -1, is
// undefined.
func (b *Builder) CeilDivI(lhs, rhs string, signed bool, ty tileir.Type) string {
	res := b.Name("divi")
	attr := fmt.Sprintf("{signedness = %s, rounding = positive_inf}", signedness(signed))
	b.Emit([]string{res}, "divi", []string{lhs, rhs}, attr, ty)
	return res
}

// ModF emits the floating-point remainder of lhs/rhs rounded toward
// negative infinity, which has the sign of rhs, as Python's % does:
// remf, plus rhs where the signs of the remainder and of rhs differ,
// and a zero remainder with the sign of rhs. ty is a tile of f16, bf16,
// f32 or f64. This is the sequence cuTile Python emits for mod.
func (b *Builder) ModF(lhs, rhs string, ty *tileir.TileType) string {
	elem, shape := ty.ElementType, ty.Shape
	rem := b.RemF(lhs, rhs, ty)
	zero := b.Const("zero", elem, 0, shape)
	var negZeroBits uint64
	if n := elemBytes(elem); n > 0 {
		negZeroBits = 1 << (8*n - 1)
	}
	negZero := b.Const("negzero", elem, negZeroBits, shape)
	remNeg := b.CmpF("less_than", rem, zero, shape)
	rhsNeg := b.CmpF("less_than", rhs, zero, shape)
	differ := b.BitI("xori", remNeg, rhsNeg, tileir.NewTile(shape, tileir.Int1))
	res := b.Select(differ, b.BinaryF("addf", rem, rhs, ty), rem, ty)
	signedZero := b.Select(rhsNeg, negZero, zero, ty)
	return b.Select(b.CmpF("equal", rem, zero, shape), signedZero, res, ty)
}

// ModI emits the integer remainder of lhs/rhs rounded toward negative
// infinity, which has the sign of rhs, as Python's % does: remi, plus
// rhs where the remainder is not zero and its sign differs from that of
// rhs. An unsigned remainder is remi. A zero divisor is undefined. This
// is the sequence cuTile Python emits for mod.
func (b *Builder) ModI(lhs, rhs string, signed bool, ty *tileir.TileType) string {
	rem := b.RemI(lhs, rhs, signed, ty)
	if !signed {
		return rem
	}
	shape := ty.Shape
	zero := b.Const("zero", ty.ElementType, 0, shape)
	remNeg := b.CmpI("less_than", rem, zero, true, shape)
	rhsNeg := b.CmpI("less_than", rhs, zero, true, shape)
	cond := tileir.NewTile(shape, tileir.Int1)
	fix := b.BitI("andi", b.BitI("xori", remNeg, rhsNeg, cond), b.CmpI("not_equal", rem, zero, true, shape), cond)
	return b.Select(fix, b.WrapI("addi", rem, rhs, ty), rem, ty)
}
