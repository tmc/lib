package tilebuild

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// ReduceF32 emits a cuda_tile.reduce of the rank-one f32 tile x over its
// one dimension to a tile<f32>. Its region folds with combine from
// identity, the reduction's identities attribute ("0e+00 : f32").
func (b *Builder) ReduceF32(x, combine, identity string) string {
	scalar := tileir.NewTile(nil, tileir.Float32)
	lhs, rhs := b.Name("acc"), b.Name("elem")
	outer := b.ops
	b.ops = nil
	r := b.CombineF32(combine, lhs, rhs, scalar)
	b.Emit(nil, "yield", []string{r}, "", nil)
	body := &tileir.RegionBlock{
		Args: []*tileir.Param{
			{Name: lhs, Type: scalar.String(), TypeVal: scalar},
			{Name: rhs, Type: scalar.String(), TypeVal: scalar},
		},
		Operations: b.ops,
	}
	b.ops = outer
	res := b.Name("reduce")
	op := b.Emit([]string{res}, "reduce", []string{x}, fmt.Sprintf("{dim = 0, identities = [%s]}", identity), scalar)
	op.Regions = []*tileir.Region{{Blocks: []*tileir.RegionBlock{body}}}
	return res
}

// Reduce emits a cuda_tile.reduce of the tiles xs, which have the given
// types and one shape, over dimension dim. Each result drops dim from
// the shape of its operand. Identities holds, for each operand, the
// encoding of the identity of the combining operation: two's complement
// for an integer and the bit pattern for a floating-point type.
//
// Body emits the combining operation. Its arguments are rank-0 tiles:
// lhs[i] and rhs[i] of the element type of xs[i], each an element of the
// operand, its identity or a partial result. It returns the combined
// value for each operand. Tile IR requires the operation to be
// associative and commutative and leaves the order of evaluation to the
// implementation (cuda-tile Ops.td:4308-4352).
func (b *Builder) Reduce(xs []string, types []*tileir.TileType, dim int, identities []uint64, body func(lhs, rhs []string) []string) []string {
	var results []string
	var resTypes []tileir.Type
	for _, t := range types {
		var shape []int64
		for d, n := range t.Shape {
			if d != dim {
				shape = append(shape, n)
			}
		}
		results = append(results, b.Name("reduce"))
		resTypes = append(resTypes, tileir.NewTile(shape, t.ElementType))
	}
	attrs := fmt.Sprintf("{dim = %d, identities = [%s]}", dim, identityList(types, identities))
	b.aggregate("reduce", results, resTypes, xs, types, attrs, body)
	return results
}

// Scan emits a cuda_tile.scan of the tile x of type ty along dimension
// dim: element j of the result combines elements 0 through j of x, or,
// if reverse, the last element down through j. Identity and body are
// those of [Builder.Reduce] for one operand.
func (b *Builder) Scan(x string, ty *tileir.TileType, dim int, reverse bool, identity uint64, body func(lhs, rhs string) string) string {
	res := b.Name("scan")
	types := []*tileir.TileType{ty}
	attrs := fmt.Sprintf("{dim = %d, reverse = %t, identities = [%s]}", dim, reverse, identityList(types, []uint64{identity}))
	b.aggregate("scan", []string{res}, []tileir.Type{ty}, []string{x}, types, attrs, func(lhs, rhs []string) []string {
		return []string{body(lhs[0], rhs[0])}
	})
	return res
}

// identityList returns the elements of an identities attribute.
func identityList(types []*tileir.TileType, identities []uint64) string {
	var ids []string
	for i, t := range types {
		ids = append(ids, tileir.FormatIdentity(identities[i], t.ElementType))
	}
	return strings.Join(ids, ", ")
}

// aggregate emits the reduce or scan op with its region.
func (b *Builder) aggregate(op string, results []string, resTypes []tileir.Type, xs []string, types []*tileir.TileType, attrs string, body func(lhs, rhs []string) []string) {
	var args []*tileir.Param
	var lhs, rhs []string
	for _, t := range types {
		scalar := tileir.NewTile(nil, t.ElementType)
		l, r := b.Name("lhs"), b.Name("rhs")
		lhs, rhs = append(lhs, l), append(rhs, r)
		args = append(args,
			&tileir.Param{Name: l, Type: scalar.String(), TypeVal: scalar},
			&tileir.Param{Name: r, Type: scalar.String(), TypeVal: scalar})
	}
	outer := b.ops
	b.ops = nil
	b.Emit(nil, "yield", body(lhs, rhs), "", nil)
	blk := &tileir.RegionBlock{Args: args, Operations: b.ops}
	b.ops = outer
	var ty tileir.Type = tileir.NewFunction(nil, resTypes)
	if len(resTypes) == 1 {
		ty = resTypes[0]
	}
	o := b.Emit(results, op, xs, attrs, ty)
	o.Regions = []*tileir.Region{{Blocks: []*tileir.RegionBlock{blk}}}
}
