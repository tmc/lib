package tilebridge

import (
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/tileir"
)

const (
	// maxLanes is the widest vector tile our bytecode encoder admits.
	maxLanes = 1024

	// maxRowOps bounds the operations RowToTileIR emits. Reductions are
	// unrolled (see RowToTileIR), so the bound limits D times the cost of
	// one reduction term.
	maxRowOps = 1 << 18
)

// RowToTileIR lowers a RowKernel into a *tileir.Module with one tile block
// per row. Every input and output must be FP32 and every reduction a sum or
// a maximum; anything else is refused with an [*UnsupportedError]. Every
// operation, attribute and type in the result is in the Tile IR op table
// ([tileir.Module.CheckOpTable]).
//
// Elementwise values are computed on tiles of W lanes, where W is the
// smallest power of two not below D, capped at 1024; a row wider than W is
// covered by ceil(D/W) tiles in turn. Lanes at or past D load padding and
// store nothing.
//
// A reduction visits every one of the D columns: for each column it loads
// the inputs it needs as one-element tiles, recomputes the reduced value's
// arguments, and folds the result into an accumulator, in column order.
// Sums accumulate in FP64 and round once to FP32; maxima use maxf. The
// module therefore needs no region encoding. cuda_tile.reduce would express
// a reduction in one operation, but our bytecode encoder does not encode
// regions.
func RowToTileIR(k *RowKernel) (*tileir.Module, error) {
	if k == nil {
		return nil, fmt.Errorf("tilebridge: nil RowKernel")
	}
	if k.Name == "" {
		return nil, fmt.Errorf("tilebridge: row kernel Name must not be empty")
	}
	if k.D < 1 {
		return nil, fmt.Errorf("tilebridge: row kernel %s: unsupported width %d", k.Name, k.D)
	}
	if len(k.Outputs) == 0 {
		return nil, fmt.Errorf("tilebridge: row kernel %s: no outputs", k.Name)
	}
	for _, t := range append(slices.Clone(k.Inputs), k.Outputs...) {
		if t.DType != 0 && t.DType != F32 {
			return nil, unsupported(k.Name, "RowTensor.DType", "%s has dtype %d; only F32 lowers", t.Name, t.DType)
		}
	}
	for _, o := range k.Outputs {
		if o.Kind != 0 && o.Kind != RowData {
			return nil, unsupported(k.Name, "RowTensor.Kind", "output %s has kind %d; only RowData lowers", o.Name, o.Kind)
		}
	}
	for _, v := range k.Values {
		if v.Reduce != "" && v.Reduce != "sum" && v.Reduce != "max" {
			return nil, unsupported(k.Name, "RowValue.Reduce", "%q", v.Reduce)
		}
	}
	lw := &rowLowering{k: k, w: 1}
	for lw.w < int64(k.D) && lw.w < maxLanes {
		lw.w <<= 1
	}
	if err := lw.lower(); err != nil {
		return nil, fmt.Errorf("tilebridge: row kernel %s: %w", k.Name, err)
	}
	mod := &tileir.Module{
		Name: k.Name + "_module",
		Functions: []*tileir.Function{{
			Name:       k.Name,
			Entry:      true,
			Params:     lw.params,
			Operations: lw.b.ops,
		}},
	}
	if err := mod.CheckOpTable(); err != nil {
		return nil, fmt.Errorf("tilebridge: row kernel %s: %w", k.Name, err)
	}
	return mod, nil
}

type rowLowering struct {
	k      *RowKernel
	w      int64 // lanes in an elementwise tile
	b      tileBuilder
	params []*tileir.Param
	tok    string

	row1    string            // tile<1xi64>: this block's row
	rowBase string            // tile<1xi64>: row * D
	base1   map[string]string // parameter -> tile<1xptr<f32>>
	reduced map[string]string // reduction value -> tile<1xf32>
}

var (
	ptrF32 = tileir.NewTile(nil, tileir.NewPointer(tileir.Float32))
	shape1 = []int64{1}
	i64x1  = tileir.NewTile(shape1, tileir.Int64)
	f32x1  = tileir.NewTile(shape1, tileir.Float32)
	f64x1  = tileir.NewTile(shape1, tileir.Float64)
)

func ptrF32x(shape []int64) *tileir.TileType {
	return tileir.NewTile(shape, tileir.NewPointer(tileir.Float32))
}

func (lw *rowLowering) constI64(name string, v int64, shape []int64) string {
	res := lw.b.ssa(name)
	lw.b.emit([]string{res}, "constant", nil, fmt.Sprintf("{value = %d}", v), tileir.NewTile(shape, tileir.Int64))
	return res
}

func (lw *rowLowering) budget() error {
	if len(lw.b.ops) > maxRowOps {
		return unsupported(lw.k.Name, "RowKernel.D", "more than %d operations at D=%d", maxRowOps, lw.k.D)
	}
	return nil
}

func (lw *rowLowering) lower() error {
	k, b := lw.k, &lw.b
	for _, o := range k.Outputs {
		lw.params = append(lw.params, &tileir.Param{Name: "%" + o.Name, Type: ptrF32.String(), TypeVal: ptrF32})
	}
	for _, in := range k.Inputs {
		name := "%" + in.buffer()
		if !slices.ContainsFunc(lw.params, func(p *tileir.Param) bool { return p.Name == name }) {
			lw.params = append(lw.params, &tileir.Param{Name: name, Type: ptrF32.String(), TypeVal: ptrF32})
		}
	}

	lw.tok = b.ssa("tok")
	b.emit([]string{lw.tok}, "make_token", nil, "", tileir.Token)
	i32 := tileir.NewTile(nil, tileir.Int32)
	bx, by, bz := b.ssa("bx"), b.ssa("by"), b.ssa("bz")
	b.emit([]string{bx, by, bz}, "get_tile_block_id", nil, "", tileir.NewFunction(nil, []tileir.Type{i32, i32, i32}))
	bx1 := b.reshape(bx, tileir.NewTile(shape1, tileir.Int32))
	lw.row1 = b.extiU64(bx1, shape1)
	lw.rowBase = b.binOpI("muli", lw.row1, lw.constI64("d", int64(k.D), shape1), i64x1)
	lw.base1 = make(map[string]string)
	for _, p := range lw.params {
		lw.base1[p.Name] = b.reshape(p.Name, ptrF32x(shape1))
	}

	lw.reduced = make(map[string]string)
	for _, v := range k.Values {
		if v.Reduce == "" {
			continue
		}
		red, err := lw.reduce(v)
		if err != nil {
			return fmt.Errorf("value %s: %w", v.Name, err)
		}
		lw.reduced[v.Name] = red
	}
	for start := int64(0); start < int64(k.D); start += lw.w {
		if err := lw.chunk(start); err != nil {
			return err
		}
		if err := lw.budget(); err != nil {
			return err
		}
	}
	b.emit(nil, "return", nil, "", nil)
	return nil
}

// chunk computes and stores columns start through start+W-1 of every output.
func (lw *rowLowering) chunk(start int64) error {
	k, b := lw.k, &lw.b
	wide := []int64{lw.w}
	i64w := tileir.NewTile(wide, tileir.Int64)
	lanes := b.ssa("col")
	b.emit([]string{lanes}, "iota", nil, "", i64w)
	if start != 0 {
		lanes = b.binOpI("addi", lanes, lw.constI64("start", start, wide), i64w)
	}
	valid := b.ssa("valid")
	b.emit([]string{valid}, "cmpi", []string{lanes, lw.constI64("d", int64(k.D), wide)}, "{comparison_predicate = less_than, signedness = unsigned}", tileir.NewTile(wide, tileir.Int1))
	zero := lw.constI64("zero", 0, wide)
	masked := func(idx string, off int) string {
		if off != 0 {
			idx = b.binOpI("addi", idx, lw.constI64("off", int64(off), wide), i64w)
		}
		return b.selectF(valid, idx, zero, i64w)
	}
	rowBase := b.broadcast(lw.rowBase, i64w)
	rowCols := b.binOpI("addi", rowBase, lanes, i64w)
	pad := b.constF32("pad", 0, wide)
	ptr := func(param, idx string) string {
		base := b.broadcast(lw.base1[param], ptrF32x(wide))
		p := b.ssa("ptr")
		b.emit([]string{p}, "offset", []string{base, idx}, "", ptrF32x(wide))
		return p
	}

	env := make(map[string]string)
	for _, in := range k.Inputs {
		var val string
		switch in.Kind {
		case RowData:
			val, lw.tok = b.loadMasked(ptr("%"+in.buffer(), masked(rowCols, in.Offset)), valid, pad, lw.tok, wide)
		case ColVector:
			val, lw.tok = b.loadMasked(ptr("%"+in.buffer(), masked(lanes, in.Offset)), valid, pad, lw.tok, wide)
		case RowScalar:
			idx := b.binOpI("addi", b.broadcast(lw.row1, i64w), lw.constI64("off", int64(in.Offset), wide), i64w)
			val, lw.tok = b.loadTile(ptr("%"+in.buffer(), idx), lw.tok, wide)
		case Scalar:
			val, lw.tok = b.loadTile(ptr("%"+in.buffer(), lw.constI64("off", int64(in.Offset), wide)), lw.tok, wide)
		default:
			return unsupported(k.Name, "RowTensor.Kind", "input %s has kind %d", in.Name, in.Kind)
		}
		env[in.Name] = val
	}
	for _, v := range k.Values {
		if v.Reduce != "" {
			env[v.Name] = b.broadcast(lw.reduced[v.Name], tileir.NewTile(wide, tileir.Float32))
			continue
		}
		args := make([]string, len(v.Args))
		for i, a := range v.Args {
			ssa, ok := env[a]
			if !ok {
				return unsupported(k.Name, "RowValue.Args", "value %s argument %q is not an input or earlier value", v.Name, a)
			}
			args[i] = ssa
		}
		val, err := b.emitLambda(v.Body, args, wide)
		if err != nil {
			return fmt.Errorf("value %s: %w", v.Name, err)
		}
		env[v.Name] = val
	}
	for _, o := range k.Outputs {
		val, ok := env[o.Value]
		if !ok {
			return fmt.Errorf("unbound output value %q", o.Value)
		}
		lw.tok = b.storeMasked(ptr("%"+o.Name, masked(rowCols, o.Offset)), val, valid, lw.tok)
	}
	return nil
}

// reduce folds v over columns 0 through D-1 and returns a tile<1xf32>.
func (lw *rowLowering) reduce(v RowValue) (string, error) {
	b := &lw.b
	var acc string
	for c := 0; c < lw.k.D; c++ {
		term, err := lw.term(v.Name, c, make(map[string]string))
		if err != nil {
			return "", err
		}
		switch {
		case v.Reduce == "max" && acc == "":
			acc = term
		case v.Reduce == "max":
			acc = b.maxF(acc, term, f32x1)
		case acc == "":
			acc = b.ftof(term, f64x1)
		default:
			acc = b.binOpF("addf", acc, b.ftof(term, f64x1), f64x1)
		}
		if err := lw.budget(); err != nil {
			return "", err
		}
	}
	if v.Reduce == "sum" {
		acc = b.ftof(acc, f32x1)
	}
	return acc, nil
}

// term returns a tile<1xf32> holding name at column c of this block's row:
// for a reduction value already lowered, its result; for any other value,
// its body at c; for an input, a load of element c. memo holds the terms
// already computed for c.
func (lw *rowLowering) term(name string, c int, memo map[string]string) (string, error) {
	if t, ok := memo[name]; ok {
		return t, nil
	}
	if r, ok := lw.reduced[name]; ok {
		return r, nil
	}
	b := &lw.b
	if i := slices.IndexFunc(lw.k.Inputs, func(t RowTensor) bool { return t.Name == name }); i >= 0 {
		in := lw.k.Inputs[i]
		var idx string
		switch in.Kind {
		case RowData:
			idx = b.binOpI("addi", lw.rowBase, lw.constI64("col", int64(c+in.Offset), shape1), i64x1)
		case ColVector:
			idx = lw.constI64("col", int64(c+in.Offset), shape1)
		case RowScalar:
			idx = b.binOpI("addi", lw.row1, lw.constI64("off", int64(in.Offset), shape1), i64x1)
		case Scalar:
			idx = lw.constI64("off", int64(in.Offset), shape1)
		default:
			return "", unsupported(lw.k.Name, "RowTensor.Kind", "input %s has kind %d", in.Name, in.Kind)
		}
		ptr := b.ssa("ptr")
		b.emit([]string{ptr}, "offset", []string{lw.base1["%"+in.buffer()], idx}, "", ptrF32x(shape1))
		val, tok := b.loadTile(ptr, lw.tok, shape1)
		lw.tok = tok
		memo[name] = val
		return val, nil
	}
	i := slices.IndexFunc(lw.k.Values, func(v RowValue) bool { return v.Name == name })
	if i < 0 {
		return "", unsupported(lw.k.Name, "RowValue.Args", "argument %q is not an input or earlier value", name)
	}
	v := lw.k.Values[i]
	args := make([]string, len(v.Args))
	for i, a := range v.Args {
		t, err := lw.term(a, c, memo)
		if err != nil {
			return "", err
		}
		args[i] = t
	}
	t, err := b.emitLambda(v.Body, args, shape1)
	if err != nil {
		return "", fmt.Errorf("value %s: %w", v.Name, err)
	}
	memo[name] = t
	return t, nil
}
