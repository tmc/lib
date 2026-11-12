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

// Yield emits cuda_tile.yield, which ends a branch of an [Builder.If]
// and hands vals to it as its results.
func (b *Builder) Yield(vals ...string) {
	b.Emit(nil, "yield", vals, "", nil)
}

// Continue emits cuda_tile.continue, which ends an iteration of the
// nearest enclosing loop and hands vals to it as its next iteration
// values.
func (b *Builder) Continue(vals ...string) {
	b.Emit(nil, "continue", vals, "", nil)
}

// Break emits cuda_tile.break, which ends the nearest enclosing
// [Builder.Loop] and hands vals to it as its results. Tile IR has no
// break from a cuda_tile.for.
func (b *Builder) Break(vals ...string) {
	b.Emit(nil, "break", vals, "", nil)
}

// block returns the block that body emits: the operations it adds to b,
// which become those of the block and not of what b had.
func (b *Builder) block(args []*tileir.Param, body func()) *tileir.RegionBlock {
	outer := b.ops
	b.ops = nil
	body()
	blk := &tileir.RegionBlock{Args: args, Operations: b.ops}
	b.ops = outer
	return blk
}

// results returns the type of an operation with results of the given
// types, and a new name for each.
func (b *Builder) results(prefix string, types []tileir.Type) ([]string, tileir.Type) {
	var names []string
	for range types {
		names = append(names, b.Name(prefix))
	}
	switch len(types) {
	case 0:
		return nil, nil
	case 1:
		return names, types[0]
	}
	return names, tileir.NewFunction(nil, types)
}

// If emits cuda_tile.if on cond, a tile<i1>, with results of the given
// types, and returns them. then and els emit the two branches. Each must
// end its branch: with [Builder.Yield] of one value for each result, or
// with [Builder.Continue], [Builder.Break] or [Builder.Return], which
// leave the if for the loop or the function around it.
func (b *Builder) If(cond string, types []tileir.Type, then, els func()) []string {
	regions := []*tileir.Region{
		{Blocks: []*tileir.RegionBlock{b.block(nil, then)}},
		{Blocks: []*tileir.RegionBlock{b.block(nil, els)}},
	}
	results, ty := b.results("if", types)
	op := b.Emit(results, "if", []string{cond}, "", ty)
	op.Regions = regions
	return results
}

// Loop emits cuda_tile.loop, whose iteration values start as init and
// have the given types, and returns its results, one for each. body
// emits one iteration, given the iteration values. It must end the
// iteration: with [Builder.Continue] of the next iteration values, with
// [Builder.Break] of the results, or with [Builder.Return]. The loop
// runs until a break or a return; one that reaches neither does not end.
func (b *Builder) Loop(init []string, types []tileir.Type, body func(carried []string)) []string {
	var args []*tileir.Param
	var carried []string
	for _, t := range types {
		v := b.Name("iter")
		carried = append(carried, v)
		args = append(args, Param(v, t))
	}
	blk := b.block(args, func() { body(carried) })
	results, ty := b.results("loop", types)
	op := b.Emit(results, "loop", init, "", ty)
	op.Regions = []*tileir.Region{{Blocks: []*tileir.RegionBlock{blk}}}
	return results
}

// ForRange emits a cuda_tile.for over lo, lo+step, ... below hi, which
// are values of the scalar integer tile type bound, compared as signed
// integers or, if unsigned, as unsigned ones. step must be positive. The
// iteration values start as init and have the given types. body emits
// one iteration, given the induction variable and the iteration values,
// and must end it with [Builder.Continue] of the next iteration values:
// a cuda_tile.for cannot end early. ForRange returns the loop's results,
// one for each iteration value.
func (b *Builder) ForRange(lo, hi, step string, bound tileir.Type, unsigned bool, init []string, types []tileir.Type, body func(iv string, carried []string)) []string {
	iv := b.Name("iv")
	args := []*tileir.Param{Param(iv, bound)}
	var carried []string
	for _, t := range types {
		v := b.Name("iter")
		carried = append(carried, v)
		args = append(args, Param(v, t))
	}
	blk := b.block(args, func() { body(iv, carried) })
	results, ty := b.results("for", types)
	attr := ""
	if unsigned {
		attr = "{unsignedCmp}"
	}
	op := b.Emit(results, "for", append([]string{lo, hi, step}, init...), attr, ty)
	op.Regions = []*tileir.Region{{Blocks: []*tileir.RegionBlock{blk}}}
	return results
}
