package tilebuild

import (
	"fmt"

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
