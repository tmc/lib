package tilebuild

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// BitI emits the bitwise operation opCode, "andi", "ori" or "xori", on
// two integer tiles of type ty, whose element type may be i1.
func (b *Builder) BitI(opCode, lhs, rhs string, ty tileir.Type) string {
	res := b.Name(opCode)
	b.Emit([]string{res}, opCode, []string{lhs, rhs}, "", ty)
	return res
}

// ShlI emits cuda_tile.shli with overflow = none: lhs shifted left by
// rhs, read as unsigned, with the bits shifted out discarded. A shift by
// the width of the element type or more is not defined.
func (b *Builder) ShlI(lhs, rhs string, ty tileir.Type) string {
	res := b.Name("shli")
	b.Emit([]string{res}, "shli", []string{lhs, rhs}, "{overflow = none}", ty)
	return res
}

// ShrI emits cuda_tile.shri: lhs shifted right by rhs, read as unsigned,
// filling with the sign bit if signed and with zeros if not. A shift by
// the width of the element type or more is not defined.
func (b *Builder) ShrI(lhs, rhs string, signed bool, ty tileir.Type) string {
	res := b.Name("shri")
	b.Emit([]string{res}, "shri", []string{lhs, rhs}, fmt.Sprintf("{signedness = %s}", signedness(signed)), ty)
	return res
}
