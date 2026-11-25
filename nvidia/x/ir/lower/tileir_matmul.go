package lower

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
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

	// RuntimeK passes K as a runtime tile<i64> parameter (%K) after %C, %A, %B
	// and uses it directly as the upper bound of cuda_tile.for. When RuntimeK
	// is true, K may be 0 and Unroll must be false.
	RuntimeK bool
}

const maxUnrollMatmulOps = 1 << 18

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
	if m.M < 1 || m.N < 1 || (!m.RuntimeK && m.K < 1) || (m.RuntimeK && m.K < 0) {
		return m, unsupported(m.Name, "Matmul.M", "shape %dx%dx%d", m.M, m.N, m.K)
	}
	if m.RuntimeK && m.Unroll {
		return m, unsupported(m.Name, "Matmul.Unroll", "cannot statically unroll runtime K")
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
	var b tilebuild.Builder
	i64Scalar := tileir.NewTile(nil, tileir.Int64)
	params := make([]*tileir.Param, 3, 4)
	for i, name := range []string{"%C", "%A", "%B"} {
		params[i] = tilebuild.Param(name, ptrF32)
	}
	if m.RuntimeK {
		params = append(params, tilebuild.Param("%K", i64Scalar))
	}
	tok := b.MakeToken()
	bx, by, _ := b.BlockID()
	blockIdx := func(id string) string {
		return b.ExtendU64(b.Reshape(id, tileir.NewTile(shape1, tileir.Int32)), shape1)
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
		return b.BinaryI("muli", x, b.ConstI64("k", k, shape1), i64x1)
	}
	newTile := func(param string, r, c int64) *tile {
		t := &tile{lanes: []int64{r * c}}
		t.i64 = tileir.NewTile(t.lanes, tileir.Int64)
		t.i1 = tileir.NewTile(t.lanes, tileir.Int1)
		t.f32 = tileir.NewTile(t.lanes, tileir.Float32)
		t.f2d = tileir.NewTile([]int64{r, c}, tileir.Float32)
		grid := tileir.NewTile([]int64{r, c}, tileir.Int64)
		ri := b.Iota(r)
		t.rows = b.Reshape(b.Broadcast(b.Reshape(ri, tileir.NewTile([]int64{r, 1}, tileir.Int64)), grid), t.i64)
		ci := b.Iota(c)
		t.cols = b.Reshape(b.Broadcast(b.Reshape(ci, tileir.NewTile([]int64{1, c}, tileir.Int64)), grid), t.i64)
		t.base = b.Broadcast(b.Reshape(param, ptrF32x(shape1)), ptrF32x(t.lanes))
		return t
	}
	// at returns start+v for the lanes of t, start a tile<1xi64>.
	at := func(t *tile, v, start string) string {
		return b.BinaryI("addi", v, b.Broadcast(start, t.i64), t.i64)
	}
	lessVal := func(t *tile, v, lim string) string {
		res := b.Name("lt")
		b.Emit([]string{res}, "cmpi", []string{v, lim}, "{comparison_predicate = less_than, signedness = unsigned}", t.i1)
		return res
	}
	less := func(t *tile, v string, n int) string {
		return lessVal(t, v, b.ConstI64("n", int64(n), t.lanes))
	}
	and := func(t *tile, x, y string) string {
		res := b.Name("and")
		b.Emit([]string{res}, "andi", []string{x, y}, "", t.i1)
		return res
	}
	// ptrVal returns the pointers to (row, col) of a matrix with ldVec columns,
	// with masked-off lanes pointing at element 0.
	ptrVal := func(t *tile, row, col, mask, ldVec string) string {
		idx := b.BinaryI("addi", b.BinaryI("muli", row, ldVec, t.i64), col, t.i64)
		idx = b.Select(mask, idx, b.ConstI64("zero", 0, t.lanes), t.i64)
		p := b.Name("ptr")
		b.Emit([]string{p}, "offset", []string{t.base, idx}, "", ptrF32x(t.lanes))
		return p
	}
	ptr := func(t *tile, row, col, mask string, ld int) string {
		return ptrVal(t, row, col, mask, b.ConstI64("ld", int64(ld), t.lanes))
	}

	bm, bn, bk := int64(m.BM), int64(m.BN), int64(m.BK)
	ta, tb, tc := newTile("%A", bm, bk), newTile("%B", bk, bn), newTile("%C", bm, bn)
	rowStart := scalarTimes(bi, bm)
	colStart := scalarTimes(bj, bn)
	aRow := at(ta, ta.rows, rowStart)
	aRowOK := less(ta, aRow, m.M)
	bCol := at(tb, tb.cols, colStart)
	bColOK := less(tb, bCol, m.N)
	padA, padB := b.ConstF32("pad", 0, ta.lanes), b.ConstF32("pad", 0, tb.lanes)
	acc0 := b.ConstF32("acc", 0, []int64{bm, bn})

	var kLimA, kLimB string
	if m.RuntimeK {
		k1 := b.Reshape("%K", i64x1)
		kLimA = b.Broadcast(k1, ta.i64)
		kLimB = b.Broadcast(k1, tb.i64)
	} else {
		kLimA = b.ConstI64("k", int64(m.K), ta.lanes)
		kLimB = b.ConstI64("k", int64(m.K), tb.lanes)
	}

	// step emits the K step starting at column start, a tile<1xi64>, and
	// returns the new accumulator and token.
	step := func(start, sum, tok string) (string, string) {
		aCol := at(ta, ta.cols, start)
		aOK := and(ta, aRowOK, lessVal(ta, aCol, kLimA))
		var aVal, bVal string
		aVal, tok = b.LoadMasked(ptrVal(ta, aRow, aCol, aOK, kLimA), aOK, padA, tok, ta.lanes)
		bRow := at(tb, tb.rows, start)
		bOK := and(tb, lessVal(tb, bRow, kLimB), bColOK)
		bVal, tok = b.LoadMasked(ptr(tb, bRow, bCol, bOK, m.N), bOK, padB, tok, tb.lanes)
		next := b.Name("mma")
		b.Emit([]string{next}, "mmaf", []string{b.Reshape(aVal, ta.f2d), b.Reshape(bVal, tb.f2d), sum}, "", tc.f2d)
		return next, tok
	}
	sum := acc0
	switch {
	case m.Unroll:
		for k0 := int64(0); k0 < int64(m.K); k0 += bk {
			sum, tok = step(b.ConstI64("k0", k0, shape1), sum, tok)
			if b.Len() > maxUnrollMatmulOps {
				return nil, unsupported(m.Name, "Matmul.K", "more than %d operations at K=%d, BK=%d", maxUnrollMatmulOps, m.K, m.BK)
			}
		}
	case m.RuntimeK:
		lo := b.ConstI64("lo", 0, nil)
		st := b.ConstI64("step", bk, nil)
		out := b.ForRange(lo, "%K", st, i64Scalar, false, []string{sum, tok}, []tileir.Type{tc.f2d, tileir.Token}, func(k0 string, carried []string) {
			next, t := step(b.Reshape(k0, i64x1), carried[0], carried[1])
			b.Continue(next, t)
		})
		sum, tok = out[0], out[1]
	default:
		out := b.For(int64(m.K), bk, []string{sum, tok}, []tileir.Type{tc.f2d, tileir.Token}, func(k0 string, carried []string) []string {
			next, t := step(b.Reshape(k0, i64x1), carried[0], carried[1])
			return []string{next, t}
		})
		sum, tok = out[0], out[1]
	}

	cRow, cCol := at(tc, tc.rows, rowStart), at(tc, tc.cols, colStart)
	cOK := and(tc, less(tc, cRow, m.M), less(tc, cCol, m.N))
	b.StoreMasked(ptr(tc, cRow, cCol, cOK, m.N), b.Reshape(sum, tc.f32), cOK, tok)
	b.Return()

	mod := &tileir.Module{
		Name: m.Name + "_module",
		Functions: []*tileir.Function{{
			Name:       m.Name,
			Entry:      true,
			Params:     params,
			Operations: b.Ops(),
		}},
	}
	if err := mod.CheckOpTable(); err != nil {
		return nil, fmt.Errorf("tileirlower: matmul %s: %w", m.Name, err)
	}
	return mod, nil
}
