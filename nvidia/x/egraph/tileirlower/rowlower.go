package tileirlower

import (
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
	"github.com/tmc/lib/nvidia/x/tileir"
)

const (
	// maxLanes is the widest tile lowerRow emits. A row up to this wide is
	// one tile, so each of its reductions is one cuda_tile.reduce over the
	// whole row.
	maxLanes = 4096

	// maxRowOps bounds the operations a lowering emits.
	maxRowOps = 1 << 18
)

// lowerRow lowers k, which has passed checkRow, to a module with one tile
// block per row. Every operation, attribute and type in the result is in
// the Tile IR op table ([tileir.Module.CheckOpTable]).
//
// Values are computed on tiles of W lanes, where W is the smallest power
// of two not below D, capped at maxLanes; a row wider than W is covered by
// ceil(D/W) tiles. Lanes at or past D load padding and store nothing.
//
// A reduction is a cuda_tile.reduce over each tile of the row, with lanes
// at or past D replaced by the reduction's identity, in FP32: addf for a
// sum, maxf for a maximum. A row of more than one tile combines the
// per-tile results in column order.
func lowerRow(k cudalower.RowKernel) (*tileir.Module, error) {
	bodies := make(map[string]lambda, len(k.Values))
	for _, v := range k.Values {
		l, err := parseLambda(v.Body.String())
		if err != nil {
			return nil, unsupported(k.Name, "RowValue.Body", "value %s: %v", v.Name, err)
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
			Operations: lw.b.ops,
		}},
	}
	if err := mod.CheckOpTable(); err != nil {
		return nil, fmt.Errorf("tileirlower: row kernel %s: %w", k.Name, err)
	}
	return mod, nil
}

type rowLowering struct {
	k      cudalower.RowKernel
	bodies map[string]lambda
	w      int64 // lanes in a tile
	b      tileBuilder
	params []*tileir.Param
	tok    string
	tiles  []*rowTile
}

// A rowTile is the W columns of this block's row starting at start.
type rowTile struct {
	start   int64
	rowCols string            // tile<Wxi64>: row*D + column
	valid   string            // tile<Wxi1>: column < D
	env     map[string]string // input or value name -> tile<Wxf32>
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
		name := "%" + in.BufferName()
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
	row1 := b.extiU64(bx1, shape1)
	rowBase := b.binOpI("muli", row1, lw.constI64("d", int64(k.D), shape1), i64x1)
	base1 := make(map[string]string)
	for _, p := range lw.params {
		base1[p.Name] = b.reshape(p.Name, ptrF32x(shape1))
	}

	wide := []int64{lw.w}
	i64w := tileir.NewTile(wide, tileir.Int64)
	ptr := func(param, idx string) string {
		base := b.broadcast(base1[param], ptrF32x(wide))
		p := b.ssa("ptr")
		b.emit([]string{p}, "offset", []string{base, idx}, "", ptrF32x(wide))
		return p
	}
	for start := int64(0); start < int64(k.D); start += lw.w {
		t := &rowTile{start: start, env: make(map[string]string)}
		lanes := b.ssa("col")
		b.emit([]string{lanes}, "iota", nil, "", i64w)
		if start != 0 {
			lanes = b.binOpI("addi", lanes, lw.constI64("start", start, wide), i64w)
		}
		t.valid = b.ssa("valid")
		b.emit([]string{t.valid}, "cmpi", []string{lanes, lw.constI64("d", int64(k.D), wide)}, "{comparison_predicate = less_than, signedness = unsigned}", tileir.NewTile(wide, tileir.Int1))
		t.rowCols = b.binOpI("addi", b.broadcast(rowBase, i64w), lanes, i64w)
		pad := b.constF32("pad", 0, wide)
		for _, in := range k.Inputs {
			var val string
			switch in.Kind {
			case cudalower.RowData:
				val, lw.tok = b.loadMasked(ptr("%"+in.BufferName(), lw.masked(t, t.rowCols, in.Offset)), t.valid, pad, lw.tok, wide)
			case cudalower.ColVector:
				val, lw.tok = b.loadMasked(ptr("%"+in.BufferName(), lw.masked(t, lanes, in.Offset)), t.valid, pad, lw.tok, wide)
			case cudalower.RowScalar:
				idx := b.binOpI("addi", b.broadcast(row1, i64w), lw.constI64("off", int64(in.Offset), wide), i64w)
				val, lw.tok = b.loadTile(ptr("%"+in.BufferName(), idx), lw.tok, wide)
			case cudalower.Scalar:
				val, lw.tok = b.loadTile(ptr("%"+in.BufferName(), lw.constI64("off", int64(in.Offset), wide)), lw.tok, wide)
			default:
				return unsupported(k.Name, "RowTensor.Kind", "input %s has kind %d", in.Name, in.Kind)
			}
			t.env[in.Name] = val
		}
		lw.tiles = append(lw.tiles, t)
	}

	for _, v := range k.Values {
		if v.Reduce != "" {
			red, err := lw.reduce(v)
			if err != nil {
				return fmt.Errorf("value %s: %w", v.Name, err)
			}
			red1 := b.reshape(red, f32x1)
			for _, t := range lw.tiles {
				t.env[v.Name] = b.broadcast(red1, tileir.NewTile(wide, tileir.Float32))
			}
			continue
		}
		for _, t := range lw.tiles {
			val, err := lw.value(t, v)
			if err != nil {
				return err
			}
			t.env[v.Name] = val
		}
		if err := lw.budget(); err != nil {
			return err
		}
	}
	for _, t := range lw.tiles {
		for _, o := range k.Outputs {
			val, ok := t.env[o.Value]
			if !ok {
				return fmt.Errorf("unbound output value %q", o.Value)
			}
			lw.tok = b.storeMasked(ptr("%"+o.Name, lw.masked(t, t.rowCols, o.Offset)), val, t.valid, lw.tok)
		}
	}
	b.emit(nil, "return", nil, "", nil)
	return lw.budget()
}

// masked returns idx+off on t's lanes before D and 0 on the others.
func (lw *rowLowering) masked(t *rowTile, idx string, off int) string {
	b := &lw.b
	wide := []int64{lw.w}
	i64w := tileir.NewTile(wide, tileir.Int64)
	if off != 0 {
		idx = b.binOpI("addi", idx, lw.constI64("off", int64(off), wide), i64w)
	}
	return b.selectF(t.valid, idx, lw.constI64("zero", 0, wide), i64w)
}

// value emits v's body on tile t.
func (lw *rowLowering) value(t *rowTile, v cudalower.RowValue) (string, error) {
	args := make([]string, len(v.Args))
	for i, a := range v.Args {
		ssa, ok := t.env[a]
		if !ok {
			return "", unsupported(lw.k.Name, "RowValue.Args", "value %s argument %q is not an input or earlier value", v.Name, a)
		}
		args[i] = ssa
	}
	val, err := lw.b.emitLambda(lw.bodies[v.Name], args, []int64{lw.w})
	if err != nil {
		return "", fmt.Errorf("value %s: %w", v.Name, err)
	}
	return val, nil
}

// reduce folds v over columns 0 through D-1 and returns a tile<f32>: one
// cuda_tile.reduce per tile of the row, combined in column order.
func (lw *rowLowering) reduce(v cudalower.RowValue) (string, error) {
	b := &lw.b
	wide := []int64{lw.w}
	f32w := tileir.NewTile(wide, tileir.Float32)
	combine, identity, ident := "addf", float32(0), "0e+00 : f32"
	if v.Reduce == "max" {
		combine, identity, ident = "maxf", float32(math.Inf(-1)), "-Inf : f32"
	}
	var acc string
	for _, t := range lw.tiles {
		term, err := lw.value(t, v)
		if err != nil {
			return "", err
		}
		if t.start+lw.w > int64(lw.k.D) {
			term = b.selectF(t.valid, term, b.constF32("identity", identity, wide), f32w)
		}
		r := b.reduceF32(term, combine, ident)
		if acc == "" {
			acc = r
			continue
		}
		acc = b.combineF32(combine, acc, r, tileir.NewTile(nil, tileir.Float32))
	}
	return acc, nil
}
