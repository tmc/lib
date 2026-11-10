package tileirlower

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/tileir"
)

// A Matmul is the product C = A B of row-major FP32 matrices: A is M by
// K, B is K by N and C is M by N.
type Matmul struct {
	Name    string
	M, N, K int

	// Each tile block computes a BM by BN tile of C, stepping through K
	// BK columns at a time. The tile sizes must be powers of two; zero
	// means 16, 64 and 32.
	BM, BN, BK int

	// Unroll writes the K steps out one after another instead of as a
	// cuda_tile.for loop that carries the accumulator and memory token.
	Unroll bool
}

func (m Matmul) norm() (Matmul, error) {
	if m.BM == 0 {
		m.BM = 16
	}
	if m.BN == 0 {
		m.BN = 64
	}
	if m.BK == 0 {
		m.BK = 32
	}
	if m.Name == "" {
		return m, unsupported("matmul", "Matmul.Name", "empty")
	}
	if m.M < 1 || m.N < 1 || m.K < 1 {
		return m, unsupported(m.Name, "Matmul.M", "shape %dx%dx%d", m.M, m.N, m.K)
	}
	for _, t := range []int{m.BM, m.BN, m.BK} {
		if t < 1 || t&(t-1) != 0 || t > 1024 {
			return m, unsupported(m.Name, "Matmul.BM", "tile %dx%dx%d is not powers of two up to 1024", m.BM, m.BN, m.BK)
		}
	}
	return m, nil
}

// Grid returns the launch grid of m's module: one tile block per BM by BN
// tile of C, ceil(M/BM) by ceil(N/BN).
func (m Matmul) Grid() ([3]int, error) {
	m, err := m.norm()
	if err != nil {
		return [3]int{}, err
	}
	return [3]int{(m.M + m.BM - 1) / m.BM, (m.N + m.BN - 1) / m.BN, 1}, nil
}

// LowerMatmul lowers m to a module with one entry function, m.Name, whose
// parameters are C, A and B. Tile block (i, j) holds a BM by BN
// accumulator for tile (i, j) of C, initially zero, and for each of the
// ceil(K/BK) steps along K, in order, loads a BM by BK tile of A and a BK
// by BN tile of B and adds their product with cuda_tile.mmaf, in FP32. The
// steps are one cuda_tile.for loop unless m.Unroll is set.
// Elements outside the matrices load as zero and are not stored, so no
// dimension need be a multiple of its tile.
func LowerMatmul(m Matmul) (*tileir.Module, error) {
	m, err := m.norm()
	if err != nil {
		return nil, err
	}
	var b tileBuilder
	params := make([]*tileir.Param, 3)
	for i, name := range []string{"%C", "%A", "%B"} {
		params[i] = &tileir.Param{Name: name, Type: ptrF32.String(), TypeVal: ptrF32}
	}
	tok := b.ssa("tok")
	b.emit([]string{tok}, "make_token", nil, "", tileir.Token)
	i32 := tileir.NewTile(nil, tileir.Int32)
	bx, by, bz := b.ssa("bx"), b.ssa("by"), b.ssa("bz")
	b.emit([]string{bx, by, bz}, "get_tile_block_id", nil, "", tileir.NewFunction(nil, []tileir.Type{i32, i32, i32}))
	blockIdx := func(id string) string {
		return b.extiU64(b.reshape(id, tileir.NewTile(shape1, tileir.Int32)), shape1)
	}
	bi, bj := blockIdx(bx), blockIdx(by)

	// Each operand tile is R by C, flattened to R*C lanes for its pointers.
	// The row and column of every lane, as i64 tiles of R*C lanes, are
	// rowStart+r and colStart+c.
	type tile struct {
		rows, cols string // tile<R*Cxi64>: r and c for lane (r, c)
		base       string // tile<R*Cxptr<f32>>: the matrix's base pointer
		lanes      []int64
		i64, i1    *tileir.TileType
		f32, f2d   *tileir.TileType // R*C lanes and R by C
	}
	scalarTimes := func(x string, k int64) string {
		return b.binOpI("muli", x, b.constI64("k", k, shape1), i64x1)
	}
	newTile := func(param string, r, c int64) *tile {
		t := &tile{lanes: []int64{r * c}}
		t.i64 = tileir.NewTile(t.lanes, tileir.Int64)
		t.i1 = tileir.NewTile(t.lanes, tileir.Int1)
		t.f32 = tileir.NewTile(t.lanes, tileir.Float32)
		t.f2d = tileir.NewTile([]int64{r, c}, tileir.Float32)
		grid := tileir.NewTile([]int64{r, c}, tileir.Int64)
		ri := b.ssa("iota")
		b.emit([]string{ri}, "iota", nil, "", tileir.NewTile([]int64{r}, tileir.Int64))
		t.rows = b.reshape(b.broadcast(b.reshape(ri, tileir.NewTile([]int64{r, 1}, tileir.Int64)), grid), t.i64)
		ci := b.ssa("iota")
		b.emit([]string{ci}, "iota", nil, "", tileir.NewTile([]int64{c}, tileir.Int64))
		t.cols = b.reshape(b.broadcast(b.reshape(ci, tileir.NewTile([]int64{1, c}, tileir.Int64)), grid), t.i64)
		t.base = b.broadcast(b.reshape(param, ptrF32x(shape1)), ptrF32x(t.lanes))
		return t
	}
	// at returns start+v for the lanes of t, start a tile<1xi64>.
	at := func(t *tile, v, start string) string {
		return b.binOpI("addi", v, b.broadcast(start, t.i64), t.i64)
	}
	less := func(t *tile, v string, n int) string {
		res := b.ssa("lt")
		b.emit([]string{res}, "cmpi", []string{v, b.constI64("n", int64(n), t.lanes)}, "{comparison_predicate = less_than, signedness = unsigned}", t.i1)
		return res
	}
	and := func(t *tile, x, y string) string {
		res := b.ssa("and")
		b.emit([]string{res}, "andi", []string{x, y}, "", t.i1)
		return res
	}
	// ptr returns the pointers to (row, col) of a matrix with ld columns,
	// with masked-off lanes pointing at element 0.
	ptr := func(t *tile, row, col, mask string, ld int) string {
		idx := b.binOpI("addi", b.binOpI("muli", row, b.constI64("ld", int64(ld), t.lanes), t.i64), col, t.i64)
		idx = b.selectF(mask, idx, b.constI64("zero", 0, t.lanes), t.i64)
		p := b.ssa("ptr")
		b.emit([]string{p}, "offset", []string{t.base, idx}, "", ptrF32x(t.lanes))
		return p
	}

	bm, bn, bk := int64(m.BM), int64(m.BN), int64(m.BK)
	ta, tb, tc := newTile("%A", bm, bk), newTile("%B", bk, bn), newTile("%C", bm, bn)
	rowStart := scalarTimes(bi, bm)
	colStart := scalarTimes(bj, bn)
	aRow := at(ta, ta.rows, rowStart)
	aRowOK := less(ta, aRow, m.M)
	bCol := at(tb, tb.cols, colStart)
	bColOK := less(tb, bCol, m.N)
	padA, padB := b.constF32("pad", 0, ta.lanes), b.constF32("pad", 0, tb.lanes)
	acc0 := b.constF32("acc", 0, []int64{bm, bn})

	// step emits the K step starting at column start, a tile<1xi64>, and
	// returns the new accumulator and token.
	step := func(start, sum, tok string) (string, string) {
		aCol := at(ta, ta.cols, start)
		aOK := and(ta, aRowOK, less(ta, aCol, m.K))
		var aVal, bVal string
		aVal, tok = b.loadMasked(ptr(ta, aRow, aCol, aOK, m.K), aOK, padA, tok, ta.lanes)
		bRow := at(tb, tb.rows, start)
		bOK := and(tb, less(tb, bRow, m.K), bColOK)
		bVal, tok = b.loadMasked(ptr(tb, bRow, bCol, bOK, m.N), bOK, padB, tok, tb.lanes)
		next := b.ssa("mma")
		b.emit([]string{next}, "mmaf", []string{b.reshape(aVal, ta.f2d), b.reshape(bVal, tb.f2d), sum}, "", tc.f2d)
		return next, tok
	}
	sum := acc0
	if m.Unroll {
		for k0 := int64(0); k0 < int64(m.K); k0 += bk {
			sum, tok = step(b.constI64("k0", k0, shape1), sum, tok)
			if len(b.ops) > maxRowOps {
				return nil, unsupported(m.Name, "Matmul.K", "more than %d operations at K=%d, BK=%d", maxRowOps, m.K, m.BK)
			}
		}
	} else {
		out := b.forLoop(int64(m.K), bk, []string{sum, tok}, []tileir.Type{tc.f2d, tileir.Token}, func(k0 string, carried []string) []string {
			next, t := step(b.reshape(k0, i64x1), carried[0], carried[1])
			return []string{next, t}
		})
		sum, tok = out[0], out[1]
	}

	cRow, cCol := at(tc, tc.rows, rowStart), at(tc, tc.cols, colStart)
	cOK := and(tc, less(tc, cRow, m.M), less(tc, cCol, m.N))
	b.storeMasked(ptr(tc, cRow, cCol, cOK, m.N), b.reshape(sum, tc.f32), cOK, tok)
	b.emit(nil, "return", nil, "", nil)

	mod := &tileir.Module{
		Name: m.Name + "_module",
		Functions: []*tileir.Function{{
			Name:       m.Name,
			Entry:      true,
			Params:     params,
			Operations: b.ops,
		}},
	}
	if err := mod.CheckOpTable(); err != nil {
		return nil, fmt.Errorf("tileirlower: matmul %s: %w", m.Name, err)
	}
	return mod, nil
}
