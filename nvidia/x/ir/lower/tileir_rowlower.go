package lower

import (
	"fmt"
	"math"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

const (
	// maxLanes is the widest single tile lowerRow emits. A row up to this
	// wide is lowered as one tile; wider rows iterate across W-lane tiles
	// using cuda_tile.for loops with no static unroll cap.
	maxLanes = 4096
)

// lowerRow checks k and lowers it to a module with one tile
// block per row. Every operation, attribute and type in the result is in
// the Tile IR op table ([tileir.Module.CheckOpTable]).
//
// Values are computed on tiles of W lanes, where W is the smallest power
// of two not below D, capped at maxLanes. A row up to maxLanes wide is
// lowered as one tile; a wider row lowers each reduction and the final
// store pass to a cuda_tile.for loop stepping W columns at a time,
// carrying scalar reduction accumulators and the memory token across
// iterations. Lanes at or past D load padding and store nothing.
//
// A reduction is a cuda_tile.reduce over each tile of the row, with lanes
// at or past D replaced by the reduction's identity, in FP32: addf for a
// sum, maxf for a maximum.
func lowerRow(k RowKernel) (*tileir.Module, error) {
	if err := checkRow(k); err != nil {
		return nil, err
	}
	bodies := make(map[string]lambda, len(k.Values))
	for _, v := range k.Values {
		l, err := parseTileLambda(v.Body.String())
		if err != nil {
			return nil, unsupported(k.Name, "RowValue.Body", "tileValue %s: %v", v.Name, err)
		}
		bodies[v.Name] = l
	}
	lw := &rowLowering{k: k, bodies: bodies, w: 1}
	for lw.w < int64(k.D) && lw.w < maxLanes {
		lw.w <<= 1
	}
	if err := lw.lower(); err != nil {
		return nil, fmt.Errorf("tileirlower: row kernel %s: %w", k.Name, err)
	}
	mod := &tileir.Module{
		Name: k.Name + "_module",
		Functions: []*tileir.Function{{
			Name:       k.Name,
			Entry:      true,
			Params:     lw.params,
			Operations: lw.b.Ops(),
		}},
	}
	if err := mod.CheckOpTable(); err != nil {
		return nil, fmt.Errorf("tileirlower: row kernel %s: %w", k.Name, err)
	}
	return mod, nil
}

type rowLowering struct {
	k      RowKernel
	bodies map[string]lambda
	w      int64 // lanes in a tile
	b      tilebuild.Builder
	params []*tileir.Param
	tok    string
	tiles  []*rowTile
}

// A rowTile is the W columns of this block's row starting at start.
type rowTile struct {
	start   int64
	rowCols string            // tile<Wxi64>: row*D + column
	cols    string            // tile<Wxi64>: column within the row
	valid   string            // tile<Wxi1>: column < D
	env     map[string]string // input or tileValue name -> tile<Wxf32>
}

var (
	ptrF32 = tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
	shape1 = []int64{1}
	i64x1  = tileir.NewTile(shape1, tileir.Int64)
	f32x1  = tileir.NewTile(shape1, tileir.Float32)
)

func ptrF32x(shape []int64) *tileir.TileType {
	return tileir.NewTile(shape, tileir.NewPointer(tileir.Float32))
}

func ptrOf(elem tileir.Type) *tileir.TileType {
	return tileir.NewTile(nil, tileir.NewPointer(elem))
}

func ptrOfx(elem tileir.Type, shape []int64) *tileir.TileType {
	return tileir.NewTile(shape, tileir.NewPointer(elem))
}

// checkRow admits only the default and types with a Tile IR encoding.
func rowElemType(dt DType) tileir.Type {
	if dt == 0 {
		return tileir.Float32
	}
	ty, _ := dt.TileIRType()
	return ty
}

func constZeroOf(b *tilebuild.Builder, elem tileir.Type, shape []int64) string {
	if elem.Kind() == tileir.KindFloat32 {
		return b.ConstF32("pad", 0, shape)
	}
	return b.Const("pad", elem, 0, shape)
}

func (lw *rowLowering) lower() error {
	k, b := lw.k, &lw.b
	paramElem := make(map[string]tileir.Type)
	for _, o := range k.Outputs {
		elem := rowElemType(o.DType)
		name := "%" + o.Name
		lw.params = append(lw.params, tilebuild.Param(name, ptrOf(elem)))
		paramElem[name] = elem
	}
	for _, in := range k.Inputs {
		name := "%" + in.BufferName()
		if !slices.ContainsFunc(lw.params, func(p *tileir.Param) bool { return p.Name == name }) {
			elem := rowElemType(in.DType)
			lw.params = append(lw.params, tilebuild.Param(name, ptrOf(elem)))
			paramElem[name] = elem
		}
	}

	lw.tok = b.MakeToken()
	bx, _, _ := b.BlockID()
	bx1 := b.Reshape(bx, tileir.NewTile(shape1, tileir.Int32))
	row1 := b.ExtendU64(bx1, shape1)
	rowBase := b.BinaryI("muli", row1, b.ConstI64("d", int64(k.D), shape1), i64x1)
	base1 := make(map[string]string)
	for _, p := range lw.params {
		base1[p.Name] = b.Reshape(p.Name, ptrOfx(paramElem[p.Name], shape1))
	}

	if int64(k.D) > lw.w {
		return lw.lowerLooped(row1, rowBase, base1, paramElem)
	}

	wide := []int64{lw.w}
	i64w := tileir.NewTile(wide, tileir.Int64)
	f32w := tileir.NewTile(wide, tileir.Float32)
	ptr := func(param, idx string) string {
		elem := paramElem[param]
		base := b.Broadcast(base1[param], ptrOfx(elem, wide))
		p := b.Name("ptr")
		b.Emit([]string{p}, "offset", []string{base, idx}, "", ptrOfx(elem, wide))
		return p
	}
	pads := make(map[tileir.TypeKind]string)
	for _, in := range k.Inputs {
		elem := paramElem["%"+in.BufferName()]
		if _, ok := pads[elem.Kind()]; !ok {
			pads[elem.Kind()] = constZeroOf(b, elem, wide)
		}
	}
	padFor := func(elem tileir.Type) string {
		return pads[elem.Kind()]
	}
	t := &rowTile{start: 0, env: make(map[string]string)}
	lanes := b.Name("col")
	b.Emit([]string{lanes}, "iota", nil, "", i64w)
	t.valid = b.Name("valid")
	b.Emit([]string{t.valid}, "cmpi", []string{lanes, b.ConstI64("d", int64(k.D), wide)}, "{comparison_predicate = less_than, signedness = unsigned}", tileir.NewTile(wide, tileir.Int1))
	t.cols = lanes
	t.rowCols = b.BinaryI("addi", b.Broadcast(rowBase, i64w), lanes, i64w)
	for _, in := range k.Inputs {
		pname := "%" + in.BufferName()
		elem := paramElem[pname]
		var val string
		switch in.Kind {
		case RowData:
			val, lw.tok = b.LoadMaskedOf(elem, ptr(pname, lw.masked(t, t.rowCols, in.Offset)), t.valid, padFor(elem), lw.tok, wide)
		case ColVector:
			val, lw.tok = b.LoadMaskedOf(elem, ptr(pname, lw.masked(t, lanes, in.Offset)), t.valid, padFor(elem), lw.tok, wide)
		case RowScalar:
			idx := b.BinaryI("addi", b.Broadcast(row1, i64w), b.ConstI64("off", int64(in.Offset), wide), i64w)
			val, lw.tok = b.LoadOf(elem, ptr(pname, idx), lw.tok, wide)
		case Scalar:
			val, lw.tok = b.LoadOf(elem, ptr(pname, b.ConstI64("off", int64(in.Offset), wide)), lw.tok, wide)
		default:
			return unsupported(k.Name, "RowTensor.Kind", "input %s has kind %d", in.Name, in.Kind)
		}
		if elem.Kind() != tileir.KindFloat32 {
			val = b.FToF(val, f32w)
		}
		t.env[in.Name] = val
	}
	lw.tiles = append(lw.tiles, t)

	for _, v := range k.Values {
		if v.Reduce != "" {
			red, err := lw.reduce(v)
			if err != nil {
				return fmt.Errorf("tileValue %s: %w", v.Name, err)
			}
			red1 := b.Reshape(red, f32x1)
			t.env[v.Name] = b.Broadcast(red1, f32w)
			continue
		}
		val, err := lw.tileValue(t, v)
		if err != nil {
			return err
		}
		t.env[v.Name] = val
	}
	for _, o := range k.Outputs {
		val, ok := t.env[o.Value]
		if !ok {
			return fmt.Errorf("unbound output tileValue %q", o.Value)
		}
		pname := "%" + o.Name
		elem := paramElem[pname]
		if elem.Kind() != tileir.KindFloat32 {
			val = b.FToF(val, tileir.NewTile(wide, elem))
		}
		lw.tok = b.StoreMasked(ptr(pname, lw.masked(t, t.rowCols, o.Offset)), val, t.valid, lw.tok)
	}
	b.Return()
	return nil
}

// lowerLooped lowers a row wider than lw.w using cuda_tile.for loops over
// 0, W, 2W, ... < D, carrying scalar reduction accumulators and the memory
// token across iterations.
func (lw *rowLowering) lowerLooped(row1, rowBase string, base1 map[string]string, paramElem map[string]tileir.Type) error {
	k, b := lw.k, &lw.b
	// Validate input kinds, value bindings, and output bindings upfront.
	known := make(map[string]bool, len(k.Inputs)+len(k.Values))
	for _, in := range k.Inputs {
		switch in.Kind {
		case RowData, ColVector, RowScalar, Scalar:
		default:
			return unsupported(k.Name, "RowTensor.Kind", "input %s has kind %d", in.Name, in.Kind)
		}
		known[in.Name] = true
	}
	valByName := make(map[string]RowValue, len(k.Values))
	for _, v := range k.Values {
		for _, a := range v.Args {
			if a == "col" || a == "sgn" {
				continue
			}
			name := strings.TrimPrefix(a, "~")
			if !known[name] {
				return unsupported(k.Name, "RowValue.Args", "tileValue %s argument %q is not an input or earlier tileValue", v.Name, a)
			}
		}
		known[v.Name] = true
		valByName[v.Name] = v
	}
	for _, o := range k.Outputs {
		if !known[o.Value] {
			return fmt.Errorf("unbound output tileValue %q", o.Value)
		}
	}

	wide := []int64{lw.w}
	i64Scalar := tileir.NewTile(nil, tileir.Int64)
	f32Scalar := tileir.NewTile(nil, tileir.Float32)
	i64w := tileir.NewTile(wide, tileir.Int64)
	f32w := tileir.NewTile(wide, tileir.Float32)
	i1w := tileir.NewTile(wide, tileir.Int1)

	lo := b.ConstI64("lo", 0, nil)
	hi := b.ConstI64("hi", int64(k.D), nil)
	step := b.ConstI64("step", lw.w, nil)
	dWide := b.ConstI64("d", int64(k.D), wide)
	rowBaseWide := b.Broadcast(rowBase, i64w)
	pads := make(map[tileir.TypeKind]string)
	for _, in := range k.Inputs {
		elem := paramElem["%"+in.BufferName()]
		if _, ok := pads[elem.Kind()]; !ok {
			pads[elem.Kind()] = constZeroOf(b, elem, wide)
		}
	}
	padFor := func(elem tileir.Type) string {
		return pads[elem.Kind()]
	}
	iotaW := b.Iota(lw.w)

	ptr := func(param, idx string) string {
		elem := paramElem[param]
		base := b.Broadcast(base1[param], ptrOfx(elem, wide))
		p := b.Name("ptr")
		b.Emit([]string{p}, "offset", []string{base, idx}, "", ptrOfx(elem, wide))
		return p
	}

	// deps returns the set of input and non-reduce value names transitively
	// required to evaluate roots (stopping at already-computed reductions).
	deps := func(roots []string, scalars map[string]string) map[string]bool {
		need := make(map[string]bool)
		var visit func(name string)
		visit = func(arg string) {
			name := strings.TrimPrefix(arg, "~")
			if name == "col" || name == "sgn" || need[name] {
				return
			}
			need[name] = true
			if _, isScalar := scalars[name]; isScalar {
				return
			}
			if v, ok := valByName[name]; ok {
				for _, a := range v.Args {
					visit(a)
				}
			}
		}
		for _, r := range roots {
			visit(r)
		}
		return need
	}

	// evalTile emits the tile-local loads and non-reduce values needed by
	// roots inside a cuda_tile.for body starting at column iv.
	evalTile := func(iv, tok string, need map[string]bool, scalars map[string]string, stopAt string) (*rowTile, string, error) {
		start1 := b.Reshape(iv, i64x1)
		lanes := b.BinaryI("addi", iotaW, b.Broadcast(start1, i64w), i64w)
		valid := b.Name("valid")
		b.Emit([]string{valid}, "cmpi", []string{lanes, dWide}, "{comparison_predicate = less_than, signedness = unsigned}", i1w)
		rowCols := b.BinaryI("addi", rowBaseWide, lanes, i64w)
		t := &rowTile{rowCols: rowCols, cols: lanes, valid: valid, env: make(map[string]string)}
		for _, in := range k.Inputs {
			if !need[in.Name] {
				continue
			}
			pname := "%" + in.BufferName()
			elem := paramElem[pname]
			var val string
			switch in.Kind {
			case RowData:
				val, tok = b.LoadMaskedOf(elem, ptr(pname, lw.masked(t, t.rowCols, in.Offset)), t.valid, padFor(elem), tok, wide)
			case ColVector:
				val, tok = b.LoadMaskedOf(elem, ptr(pname, lw.masked(t, lanes, in.Offset)), t.valid, padFor(elem), tok, wide)
			case RowScalar:
				idx := b.BinaryI("addi", b.Broadcast(row1, i64w), b.ConstI64("off", int64(in.Offset), wide), i64w)
				val, tok = b.LoadOf(elem, ptr(pname, idx), tok, wide)
			case Scalar:
				val, tok = b.LoadOf(elem, ptr(pname, b.ConstI64("off", int64(in.Offset), wide)), tok, wide)
			}
			if elem.Kind() != tileir.KindFloat32 {
				val = b.FToF(val, f32w)
			}
			t.env[in.Name] = val
		}
		for _, v := range k.Values {
			if v.Name == stopAt {
				break
			}
			if !need[v.Name] {
				continue
			}
			if sc, ok := scalars[v.Name]; ok {
				t.env[v.Name] = b.Broadcast(b.Reshape(sc, f32x1), f32w)
				continue
			}
			val, err := lw.tileValue(t, v)
			if err != nil {
				return nil, "", err
			}
			t.env[v.Name] = val
		}
		return t, tok, nil
	}

	scalars := make(map[string]string)
	for _, v := range k.Values {
		if v.Reduce == "" {
			continue
		}
		combine, identity, ident := "addf", float32(0), "0e+00 : f32"
		if v.Reduce == "max" {
			combine, identity, ident = "maxf", float32(math.Inf(-1)), "-Inf : f32"
		}
		acc0 := b.ConstF32("acc", identity, nil)
		identWide := b.ConstF32("identity", identity, wide)
		need := deps(v.Args, scalars)
		var bodyErr error
		out := b.ForRange(lo, hi, step, i64Scalar, false, []string{acc0, lw.tok}, []tileir.Type{f32Scalar, tileir.Token}, func(iv string, carried []string) {
			t, nextTok, err := evalTile(iv, carried[1], need, scalars, v.Name)
			if err != nil {
				bodyErr = fmt.Errorf("tileValue %s: %w", v.Name, err)
				return
			}
			term, err := lw.tileValue(t, v)
			if err != nil {
				bodyErr = fmt.Errorf("tileValue %s: %w", v.Name, err)
				return
			}
			term = b.Select(t.valid, term, identWide, f32w)
			r := b.ReduceF32(term, combine, ident)
			nextAcc := b.CombineF32(combine, carried[0], r, f32Scalar)
			b.Continue(nextAcc, nextTok)
		})
		if bodyErr != nil {
			return bodyErr
		}
		scalars[v.Name] = out[0]
		lw.tok = out[1]
	}

	outRoots := make([]string, len(k.Outputs))
	for i, o := range k.Outputs {
		outRoots[i] = o.Value
	}
	outNeed := deps(outRoots, scalars)
	var storeErr error
	out := b.ForRange(lo, hi, step, i64Scalar, false, []string{lw.tok}, []tileir.Type{tileir.Token}, func(iv string, carried []string) {
		t, nextTok, err := evalTile(iv, carried[0], outNeed, scalars, "")
		if err != nil {
			storeErr = err
			return
		}
		for _, o := range k.Outputs {
			val := t.env[o.Value]
			pname := "%" + o.Name
			elem := paramElem[pname]
			if elem.Kind() != tileir.KindFloat32 {
				val = b.FToF(val, tileir.NewTile(wide, elem))
			}
			nextTok = b.StoreMasked(ptr(pname, lw.masked(t, t.rowCols, o.Offset)), val, t.valid, nextTok)
		}
		b.Continue(nextTok)
	})
	if storeErr != nil {
		return storeErr
	}
	lw.tok = out[0]
	b.Return()
	return nil
}

// masked returns idx+off on t's lanes before D and 0 on the others.
func (lw *rowLowering) masked(t *rowTile, idx string, off int) string {
	b := &lw.b
	wide := []int64{lw.w}
	i64w := tileir.NewTile(wide, tileir.Int64)
	if off != 0 {
		idx = b.BinaryI("addi", idx, b.ConstI64("off", int64(off), wide), i64w)
	}
	return b.Select(t.valid, idx, b.ConstI64("zero", 0, wide), i64w)
}

// tileValue emits v's body on tile t.
func (lw *rowLowering) tileValue(t *rowTile, v RowValue) (string, error) {
	b := &lw.b
	wide := []int64{lw.w}
	f32 := tileir.NewTile(wide, tileir.Float32)
	i64 := tileir.NewTile(wide, tileir.Int64)
	args := make([]string, len(v.Args))
	for i, a := range v.Args {
		switch a {
		case "col":
			args[i] = b.IToF(t.cols, false, f32)
			continue
		case "sgn":
			zero, one := b.ConstI64("zero", 0, wide), b.ConstI64("one", 1, wide)
			parity := b.BitI("andi", t.cols, one, i64)
			even := b.CmpI("equal", parity, zero, false, wide)
			args[i] = b.Select(even, b.ConstF32("minus", -1, wide), b.ConstF32("plus", 1, wide), f32)
			continue
		}
		name, pair := strings.CutPrefix(a, "~")
		ssa, ok := t.env[name]
		if !ok {
			return "", unsupported(lw.k.Name, "RowValue.Args", "tileValue %s argument %q is not an input or earlier tileValue", v.Name, a)
		}
		if pair {
			ssa = lw.pair(ssa, f32)
		}
		args[i] = ssa
	}
	val, err := emitLambda(&lw.b, lw.bodies[v.Name], args, []int64{lw.w})
	if err != nil {
		return "", fmt.Errorf("tileValue %s: %w", v.Name, err)
	}
	return val, nil
}

// pair swaps columns (0,1), (2,3), and so on within the current tile.
// Tile strides and paired-row widths are even, so a pair cannot cross
// a tile boundary or include a masked lane.
func (lw *rowLowering) pair(x string, dst *tileir.TileType) string {
	b := &lw.b
	matrix := tileir.NewTile([]int64{lw.w / 2, 2}, tileir.Float32)
	column := tileir.NewTile([]int64{lw.w / 2, 1}, tileir.Float32)
	t := b.Reshape(x, matrix)
	zero, one := b.ConstI32("zero", 0, nil), b.ConstI32("one", 1, nil)
	even := b.Extract(t, []string{zero, zero}, column)
	odd := b.Extract(t, []string{zero, one}, column)
	return b.Reshape(b.Cat(odd, even, 1, matrix), dst)
}

// reduce folds v over columns 0 through D-1 and returns a tile<f32>: one
// cuda_tile.reduce per tile of the row, combined in column order.
func (lw *rowLowering) reduce(v RowValue) (string, error) {
	b := &lw.b
	wide := []int64{lw.w}
	f32w := tileir.NewTile(wide, tileir.Float32)
	combine, identity, ident := "addf", float32(0), "0e+00 : f32"
	if v.Reduce == "max" {
		combine, identity, ident = "maxf", float32(math.Inf(-1)), "-Inf : f32"
	}
	var acc string
	for _, t := range lw.tiles {
		term, err := lw.tileValue(t, v)
		if err != nil {
			return "", err
		}
		if t.start+lw.w > int64(lw.k.D) {
			term = b.Select(t.valid, term, b.ConstF32("identity", identity, wide), f32w)
		}
		r := b.ReduceF32(term, combine, ident)
		if acc == "" {
			acc = r
			continue
		}
		acc = b.CombineF32(combine, acc, r, tileir.NewTile(nil, tileir.Float32))
	}
	return acc, nil
}
