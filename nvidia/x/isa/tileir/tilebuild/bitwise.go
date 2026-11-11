package tilebuild

import "github.com/tmc/lib/nvidia/x/isa/tileir"

// BitI emits the bitwise operation opCode, "andi", "ori" or "xori", on
// two integer tiles of type ty, whose element type may be i1.
func (b *Builder) BitI(opCode, lhs, rhs string, ty tileir.Type) string {
	res := b.Name(opCode)
	b.Emit([]string{res}, opCode, []string{lhs, rhs}, "", ty)
	return res
}
