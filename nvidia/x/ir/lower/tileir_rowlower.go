package lower

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
	"math"
	"slices"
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
func lowerRow(k RowKernel) (*tileir.Module, error) {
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

func (lw *rowLowering) budget() error {
	if lw.b.Len() > maxRowOps {
		return unsupported(lw.k.Name, "RowKernel.D", "more than %d operations at D=%d", maxRowOps, lw.k.D)
	}
	return nil
}

func (lw *rowLowering) lower() error {
	k, b := lw.k, &lw.b
	for _, o := range k.Outputs {
		lw.params = append(lw.params, tilebuild.Param("%"+o.Name, ptrF32))
	}
	for _, in := range k.Inputs {
		name := "%" + in.BufferName()
		if !slices.ContainsFunc(lw.params, func(p *tileir.Param) bool { return p.Name == name }) {
			lw.params = append(lw.params, tilebuild.Param(name, ptrF32))
		}
	}

	lw.tok = b.MakeToken()
	bx, _, _ := b.BlockID()
	bx1 := b.Reshape(bx, tileir.NewTile(shape1, tileir.Int32))
	row1 := b.ExtendU64(bx1, shape1)
	rowBase := b.BinaryI("muli", row1, b.ConstI64("d", int64(k.D), shape1), i64x1)
	base1 := make(map[string]string)
	for _, p := range lw.params {
		base1[p.Name] = b.Reshape(p.Name, ptrF32x(shape1))
	}

	wide := []int64{lw.w}
	i64w := tileir.NewTile(wide, tileir.Int64)
	ptr := func(param, idx string) string {
		base := b.Broadcast(base1[param], ptrF32x(wide))
		p := b.Name("ptr")
		b.Emit([]string{p}, "offset", []string{base, idx}, "", ptrF32x(wide))
		return p
	}
	for start := int64(0); start < int64(k.D); start += lw.w {
		t := &rowTile{start: start, env: make(map[string]string)}
		lanes := b.Name("col")
		b.Emit([]string{lanes}, "iota", nil, "", i64w)
		if start != 0 {
			lanes = b.BinaryI("addi", lanes, b.ConstI64("start", start, wide), i64w)
		}
		t.valid = b.Name("valid")
		b.Emit([]string{t.valid}, "cmpi", []string{lanes, b.ConstI64("d", int64(k.D), wide)}, "{comparison_predicate = less_than, signedness = unsigned}", tileir.NewTile(wide, tileir.Int1))
		t.rowCols = b.BinaryI("addi", b.Broadcast(rowBase, i64w), lanes, i64w)
		pad := b.ConstF32("pad", 0, wide)
		for _, in := range k.Inputs {
			var val string
			switch in.Kind {
			case RowData:
				val, lw.tok = b.LoadMasked(ptr("%"+in.BufferName(), lw.masked(t, t.rowCols, in.Offset)), t.valid, pad, lw.tok, wide)
			case ColVector:
				val, lw.tok = b.LoadMasked(ptr("%"+in.BufferName(), lw.masked(t, lanes, in.Offset)), t.valid, pad, lw.tok, wide)
			case RowScalar:
				idx := b.BinaryI("addi", b.Broadcast(row1, i64w), b.ConstI64("off", int64(in.Offset), wide), i64w)
				val, lw.tok = b.Load(ptr("%"+in.BufferName(), idx), lw.tok, wide)
			case Scalar:
				val, lw.tok = b.Load(ptr("%"+in.BufferName(), b.ConstI64("off", int64(in.Offset), wide)), lw.tok, wide)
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
				return fmt.Errorf("tileValue %s: %w", v.Name, err)
			}
			red1 := b.Reshape(red, f32x1)
			for _, t := range lw.tiles {
				t.env[v.Name] = b.Broadcast(red1, tileir.NewTile(wide, tileir.Float32))
			}
			continue
		}
		for _, t := range lw.tiles {
			val, err := lw.tileValue(t, v)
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
				return fmt.Errorf("unbound output tileValue %q", o.Value)
			}
			lw.tok = b.StoreMasked(ptr("%"+o.Name, lw.masked(t, t.rowCols, o.Offset)), val, t.valid, lw.tok)
		}
	}
	b.Return()
	return lw.budget()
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
	args := make([]string, len(v.Args))
	for i, a := range v.Args {
		ssa, ok := t.env[a]
		if !ok {
			return "", unsupported(lw.k.Name, "RowValue.Args", "tileValue %s argument %q is not an input or earlier tileValue", v.Name, a)
		}
		args[i] = ssa
	}
	val, err := emitLambda(&lw.b, lw.bodies[v.Name], args, []int64{lw.w})
	if err != nil {
		return "", fmt.Errorf("tileValue %s: %w", v.Name, err)
	}
	return val, nil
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
