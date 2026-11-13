package tilebuild

import "github.com/tmc/lib/nvidia/x/isa/tileir"

// MmaF emits cuda_tile.mmaf: the product of the matrices lhs and rhs
// plus acc, of type ty. The tiles have rank two, or rank three for a
// batch of matrices.
func (b *Builder) MmaF(lhs, rhs, acc string, ty tileir.Type) string {
	res := b.Name("mmaf")
	b.Emit([]string{res}, "mmaf", []string{lhs, rhs, acc}, "", ty)
	return res
}
