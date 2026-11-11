package tilebuild

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// CmpF emits an ordered cuda_tile.cmpf with predicate pred, such as
// "less_than", producing an i1 tile of the given shape.
func (b *Builder) CmpF(pred, lhs, rhs string, shape []int64) string {
	res := b.Name("cmpf")
	ty := tileir.NewTile(shape, tileir.Int1)
	attr := fmt.Sprintf("{comparison_predicate = %s, comparison_ordering = ordered}", pred)
	b.Emit([]string{res}, "cmpf", []string{lhs, rhs}, attr, ty)
	return res
}

// CmpFUnordered is like [Builder.CmpF] with an unordered comparison,
// which is set wherever an operand is a NaN.
func (b *Builder) CmpFUnordered(pred, lhs, rhs string, shape []int64) string {
	res := b.Name("cmpf")
	attr := fmt.Sprintf("{comparison_predicate = %s, comparison_ordering = unordered}", pred)
	b.Emit([]string{res}, "cmpf", []string{lhs, rhs}, attr, tileir.NewTile(shape, tileir.Int1))
	return res
}

// CmpI emits cuda_tile.cmpi with predicate pred, such as "less_than",
// comparing as signed or unsigned and producing an i1 tile of the given
// shape.
func (b *Builder) CmpI(pred, lhs, rhs string, signed bool, shape []int64) string {
	res := b.Name("cmpi")
	attr := fmt.Sprintf("{comparison_predicate = %s, signedness = %s}", pred, signedness(signed))
	b.Emit([]string{res}, "cmpi", []string{lhs, rhs}, attr, tileir.NewTile(shape, tileir.Int1))
	return res
}

// Select emits cuda_tile.select: tVal where cond is set and fVal elsewhere.
func (b *Builder) Select(cond, tVal, fVal string, ty tileir.Type) string {
	res := b.Name("sel")
	b.Emit([]string{res}, "select", []string{cond, tVal, fVal}, "", ty)
	return res
}
