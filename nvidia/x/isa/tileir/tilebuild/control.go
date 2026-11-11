package tilebuild

import "github.com/tmc/lib/nvidia/x/isa/tileir"

// Return emits cuda_tile.return, which ends a function body.
func (b *Builder) Return() {
	b.Emit(nil, "return", nil, "", nil)
}

// For emits a cuda_tile.for over 0, step, ... below n, as tile<i64>,
// whose iteration values start as init and have the given types. body
// emits one iteration, given the induction variable and the iteration
// values, and returns the values to continue with. forLoop returns the
// loop's results, one per iteration value.
func (b *Builder) For(n, step int64, init []string, types []tileir.Type, body func(iv string, carried []string) []string) []string {
	i64 := tileir.NewTile(nil, tileir.Int64)
	lo, hi, st := b.ConstI64("lo", 0, nil), b.ConstI64("hi", n, nil), b.ConstI64("step", step, nil)
	iv := b.Name("k0")
	args := []*tileir.Param{{Name: iv, Type: i64.String(), TypeVal: i64}}
	var carried, results []string
	for _, t := range types {
		v := b.Name("iter")
		carried = append(carried, v)
		args = append(args, &tileir.Param{Name: v, Type: t.String(), TypeVal: t})
		results = append(results, b.Name("for"))
	}
	outer := b.ops
	b.ops = nil
	b.Emit(nil, "continue", body(iv, carried), "", nil)
	blk := &tileir.RegionBlock{Args: args, Operations: b.ops}
	b.ops = outer
	var ty tileir.Type = tileir.NewFunction(nil, types)
	if len(types) == 1 {
		ty = types[0]
	}
	op := b.Emit(results, "for", append([]string{lo, hi, st}, init...), "", ty)
	op.Regions = []*tileir.Region{{Blocks: []*tileir.RegionBlock{blk}}}
	return results
}
