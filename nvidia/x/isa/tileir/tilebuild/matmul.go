package tilebuild

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// MmaF emits cuda_tile.mmaf: the product of the matrices lhs and rhs
// plus acc, of type ty. The tiles have rank two, or rank three for a
// batch of matrices.
func (b *Builder) MmaF(lhs, rhs, acc string, ty tileir.Type) string {
	res := b.Name("mmaf")
	b.Emit([]string{res}, "mmaf", []string{lhs, rhs, acc}, "", ty)
	return res
}

// MmaI emits cuda_tile.mmai: the product of the int8 matrices lhs and
// rhs plus the int32 acc, of type ty. lhs and rhs are read as signed or
// as unsigned integers by the signedness of each; acc and the result are
// always signed. The tiles have rank two, or rank three for a batch of
// matrices.
func (b *Builder) MmaI(lhs, rhs, acc string, signedLHS, signedRHS bool, ty tileir.Type) string {
	res := b.Name("mmai")
	attr := fmt.Sprintf("{signedness_lhs = %s, signedness_rhs = %s}", signedness(signedLHS), signedness(signedRHS))
	b.Emit([]string{res}, "mmai", []string{lhs, rhs, acc}, attr, ty)
	return res
}

// MmaFScaled emits cuda_tile.mmaf_scaled: the block-scaled matrix
// product of lhs (scaled by lhsScale) and rhs (scaled by rhsScale) plus
// the f32 acc, of type ty. Each element of lhsScale scales V contiguous
// elements of lhs along K, and each element of rhsScale scales V of rhs,
// where V is K divided by the K dimension of the scales. The tiles have
// rank two, or rank three for a batch of matrices.
func (b *Builder) MmaFScaled(lhs, rhs, acc, lhsScale, rhsScale string, ty tileir.Type) string {
	res := b.Name("mmaf_scaled")
	b.Emit([]string{res}, "mmaf_scaled", []string{lhs, rhs, acc, lhsScale, rhsScale}, "", ty)
	return res
}
