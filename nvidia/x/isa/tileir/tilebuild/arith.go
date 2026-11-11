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
