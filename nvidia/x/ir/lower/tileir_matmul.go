package lower

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// A Matmul is the product C = A B of row-major matrices: A is M by K,
// B is K by N and C is M by N. When Scale is nil, A, B and C are FP32.
// When Scale is set, A and B use Scale.DataDType (BF16, FP8 E4M3/E5M2,
// MXFP8, or NVFP4), accumulation is always FP32, and OutputDType selects
// the stored element type of C (defaulting to FP32).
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

	// RuntimeK passes K as a runtime tile<i64> parameter (%K) after the
	// matrix/scale parameters and uses it directly as the upper bound of
	// cuda_tile.for. When RuntimeK is true, K may be 0 and Unroll must be false.
	RuntimeK bool

	// Scale optionally specifies the data, block-scale, and accumulation
	// dtypes (BF16, FP8 E4M3/E5M2, MXFP8, NVFP4). Nil means unscaled FP32.
	Scale *egraph.ScaleSpec

	// OutputDType optionally specifies the stored element type of C
	// (0 means FP32). For BF16 production matmuls, OutputDType may be BF16
	// while accumulation remains FP32.
	OutputDType DType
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
	if m.Scale != nil {
		if err := m.Scale.Validate(); err != nil {
			return m, unsupported(m.Name, "Matmul.Scale", "%v", err)
		}
		if m.Scale.IsScaled() {
			if m.BK < m.Scale.BlockSize || m.BK%m.Scale.BlockSize != 0 {
				return m, unsupported(m.Name, "Matmul.BK", "BK=%d must be a positive multiple of BlockSize=%d", m.BK, m.Scale.BlockSize)
			}
			if !m.RuntimeK && m.K%m.Scale.BlockSize != 0 {
				return m, unsupported(m.Name, "Matmul.K", "K=%d must be a multiple of BlockSize=%d", m.K, m.Scale.BlockSize)
			}
			if m.Scale.DataDType == egraph.DTypeE2M1 && m.N%2 != 0 {
				return m, unsupported(m.Name, "Matmul.N", "N=%d must be even for 4-bit E2M1 storage", m.N)
			}
		}
	}
	if m.OutputDType != 0 && m.OutputDType != F32 && m.OutputDType != BF16 && m.OutputDType != F16 && m.OutputDType != E4M3 && m.OutputDType != E5M2 {
		return m, unsupported(m.Name, "Matmul.OutputDType", "unsupported output dtype %v", m.OutputDType)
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

// LowerMatmul lowers m to a module with one entry function, m.Name.
//
// For unscaled matmuls (FP32, BF16, FP8 E4M3/E5M2), the parameters are
// %C, %A, %B (and %K when RuntimeK is set), emitting cuda_tile.mmaf with
// FP32 accumulation.
//
// For block-scaled matmuls (MXFP8 E4M3/E5M2 + UE8M0/32, NVFP4 E2M1 + UE4M3/16),
// the parameters are %C, %A, %B, %SA, %SB (plus scalar f32 %GS when
// HasGlobalScale is set, and %K when RuntimeK is set), emitting
// cuda_tile.mmaf_scaled with FP32 accumulation and non-zero OOB scale padding
// (0x7F for UE8M0, 0x38 for UE4M3).
func LowerMatmul(m Matmul) (*tileir.Module, error) {
	m, err := m.norm()
	if err != nil {
		return nil, err
	}

	inDType := F32
	var scaleDType DType
	var blockSize int
	var isScaled, hasGlobalScale bool
	if m.Scale != nil {
		inDType = FromEGraphDType(m.Scale.DataDType)
		isScaled = m.Scale.IsScaled()
		if isScaled {
			scaleDType = FromEGraphDType(m.Scale.ScaleDType)
			blockSize = m.Scale.BlockSize
			hasGlobalScale = m.Scale.HasGlobalScale
		}
	}
	outDType := m.OutputDType
	if outDType == 0 {
		outDType = F32
	}
	inElem, ok := inDType.TileIRType()
	if !ok {
		return nil, unsupported(m.Name, "Matmul.Scale", "unsupported input dtype %v", inDType)
	}
	outElem, ok := outDType.TileIRType()
	if !ok {
		return nil, unsupported(m.Name, "Matmul.OutputDType", "unsupported output dtype %v", outDType)
	}
	var scaleElem tileir.Type
	if isScaled {
		scaleElem, ok = scaleDType.TileIRType()
		if !ok {
			return nil, unsupported(m.Name, "Matmul.Scale", "unsupported scale dtype %v", scaleDType)
		}
	}

	var b tilebuild.Builder
	i64Scalar := tileir.NewTile(nil, tileir.Int64)
	f32Scalar := tileir.NewTile(nil, tileir.Float32)

	params := []*tileir.Param{
		tilebuild.Param("%C", ptrOf(outElem)),
		tilebuild.Param("%A", ptrOf(inElem)),
		tilebuild.Param("%B", ptrOf(inElem)),
	}
	if isScaled {
		params = append(params,
			tilebuild.Param("%SA", ptrOf(scaleElem)),
			tilebuild.Param("%SB", ptrOf(scaleElem)),
		)
		if hasGlobalScale {
			params = append(params, tilebuild.Param("%GS", f32Scalar))
		}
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

	type tile struct {
		elem       tileir.Type
		rows, cols string // tile<R*Cxi64>: r and c for lane (r, c)
		base       string // tile<R*Cxptr<elem>>: the matrix's base pointer
		lanes      []int64
		i64, i1    *tileir.TileType
		val1d      *tileir.TileType // R*C lanes of elem
		val2d      *tileir.TileType // R by C of elem
		f322d      *tileir.TileType // R by C of f32
	}
	scalarTimes := func(x string, k int64) string {
		return b.BinaryI("muli", x, b.ConstI64("k", k, shape1), i64x1)
	}
	newTile := func(param string, elem tileir.Type, r, c int64, needPtr bool) *tile {
		t := &tile{elem: elem, lanes: []int64{r * c}}
		t.i64 = tileir.NewTile(t.lanes, tileir.Int64)
		t.i1 = tileir.NewTile(t.lanes, tileir.Int1)
		t.val1d = tileir.NewTile(t.lanes, elem)
		t.val2d = tileir.NewTile([]int64{r, c}, elem)
		t.f322d = tileir.NewTile([]int64{r, c}, tileir.Float32)
		grid := tileir.NewTile([]int64{r, c}, tileir.Int64)
		ri := b.Iota(r)
		t.rows = b.Reshape(b.Broadcast(b.Reshape(ri, tileir.NewTile([]int64{r, 1}, tileir.Int64)), grid), t.i64)
		ci := b.Iota(c)
		t.cols = b.Reshape(b.Broadcast(b.Reshape(ci, tileir.NewTile([]int64{1, c}, tileir.Int64)), grid), t.i64)
		if needPtr {
			t.base = b.Broadcast(b.Reshape(param, ptrOfx(elem, shape1)), ptrOfx(elem, t.lanes))
		}
		return t
	}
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
	ptrVal := func(t *tile, row, col, mask, ldVec string) string {
		idx := b.BinaryI("addi", b.BinaryI("muli", row, ldVec, t.i64), col, t.i64)
		idx = b.Select(mask, idx, b.ConstI64("zero", 0, t.lanes), t.i64)
		p := b.Name("ptr")
		b.Emit([]string{p}, "offset", []string{t.base, idx}, "", ptrOfx(t.elem, t.lanes))
		return p
	}
	ptr := func(t *tile, row, col, mask string, ld int) string {
		return ptrVal(t, row, col, mask, b.ConstI64("ld", int64(ld), t.lanes))
	}

	bm, bn, bk := int64(m.BM), int64(m.BN), int64(m.BK)
	useViewForAB := inElem.Kind() == tileir.KindFloat4E2M1

	ta := newTile("%A", inElem, bm, bk, !useViewForAB)
	tb := newTile("%B", inElem, bk, bn, !useViewForAB)
	tc := newTile("%C", outElem, bm, bn, true)

	rowStart := scalarTimes(bi, bm)
	colStart := scalarTimes(bj, bn)
	acc0 := b.ConstF32("acc", 0, []int64{bm, bn})

	var aRow, aRowOK, bCol, bColOK, padA, padB, kLimA, kLimB string
	var pvA, pvB *tileir.PartitionViewType
	var pviewA, pviewB string
	if useViewForAB {
		var aShape, aStrides, bShape []int64
		var dynA, dynB []string
		if m.RuntimeK {
			aShape = []int64{int64(m.M), tileir.DynamicDim}
			aStrides = []int64{tileir.DynamicDim, 1}
			dynA = []string{"%K", "%K"}
			bShape = []int64{tileir.DynamicDim, int64(m.N)}
			dynB = []string{"%K"}
		} else {
			aShape = []int64{int64(m.M), int64(m.K)}
			aStrides = []int64{int64(m.K), 1}
			bShape = []int64{int64(m.K), int64(m.N)}
		}
		tvA := &tileir.TensorViewType{Shape: aShape, Strides: aStrides, ElementType: inElem}
		pvA = &tileir.PartitionViewType{TileShape: []int64{bm, bk}, View: tvA, Padding: tileir.PadZero}
		pviewA = b.MakePartitionView(b.MakeTensorView("%A", tvA, dynA), pvA)

		tvB := &tileir.TensorViewType{Shape: bShape, Strides: []int64{int64(m.N), 1}, ElementType: inElem}
		pvB = &tileir.PartitionViewType{TileShape: []int64{bk, bn}, View: tvB, Padding: tileir.PadZero}
		pviewB = b.MakePartitionView(b.MakeTensorView("%B", tvB, dynB), pvB)
	} else {
		aRow = at(ta, ta.rows, rowStart)
		aRowOK = less(ta, aRow, m.M)
		bCol = at(tb, tb.cols, colStart)
		bColOK = less(tb, bCol, m.N)
		padA = constZeroOf(&b, inElem, ta.lanes)
		padB = constZeroOf(&b, inElem, tb.lanes)
		if m.RuntimeK {
			k1 := b.Reshape("%K", i64x1)
			kLimA = b.Broadcast(k1, ta.i64)
			kLimB = b.Broadcast(k1, tb.i64)
		} else {
			kLimA = b.ConstI64("k", int64(m.K), ta.lanes)
			kLimB = b.ConstI64("k", int64(m.K), tb.lanes)
		}
	}

	var tsa, tsb *tile
	var saRow, saRowOK, sbCol, sbColOK, padSA, padSB, ksLimA, ksLimB string
	if isScaled {
		bks := bk / int64(blockSize)
		tsa = newTile("%SA", scaleElem, bm, bks, true)
		tsb = newTile("%SB", scaleElem, bks, bn, true)
		saRow = at(tsa, tsa.rows, rowStart)
		saRowOK = less(tsa, saRow, m.M)
		sbCol = at(tsb, tsb.cols, colStart)
		sbColOK = less(tsb, sbCol, m.N)
		// Enforce non-zero OOB scale padding (0x7F for UE8M0, 0x38 for UE4M3).
		padByte := uint64(scaleDType.OOBPadByte())
		padSA = b.Const("pad_sa", scaleElem, padByte, tsa.lanes)
		padSB = b.Const("pad_sb", scaleElem, padByte, tsb.lanes)
		if m.RuntimeK {
			blk1 := b.ConstI64("blk", int64(blockSize), shape1)
			ks1 := b.DivI(b.Reshape("%K", i64x1), blk1, false, i64x1)
			ksLimA = b.Broadcast(ks1, tsa.i64)
			ksLimB = b.Broadcast(ks1, tsb.i64)
		} else {
			ks := int64(m.K / blockSize)
			ksLimA = b.ConstI64("ks", ks, tsa.lanes)
			ksLimB = b.ConstI64("ks", ks, tsb.lanes)
		}
	}

	// step emits the K step starting at column start (tile<1xi64>) and
	// returns the new FP32 accumulator and token.
	step := func(start, sum, tok string) (string, string) {
		var a2d, b2d string
		if useViewForAB {
			kTile64 := b.DivI(b.Reshape(start, i64Scalar), b.ConstI64("bk", bk, nil), false, i64Scalar)
			kTile32 := b.TruncI(kTile64, tileir.NewTile(nil, tileir.Int32))
			a2d, tok = b.LoadView(pviewA, pvA, []string{bx, kTile32}, tok)
			b2d, tok = b.LoadView(pviewB, pvB, []string{kTile32, by}, tok)
		} else {
			aCol := at(ta, ta.cols, start)
			aOK := and(ta, aRowOK, lessVal(ta, aCol, kLimA))
			var aVal, bVal string
			aVal, tok = b.LoadMaskedOf(inElem, ptrVal(ta, aRow, aCol, aOK, kLimA), aOK, padA, tok, ta.lanes)
			bRow := at(tb, tb.rows, start)
			bOK := and(tb, lessVal(tb, bRow, kLimB), bColOK)
			bVal, tok = b.LoadMaskedOf(inElem, ptr(tb, bRow, bCol, bOK, m.N), bOK, padB, tok, tb.lanes)
			a2d = b.Reshape(aVal, ta.val2d)
			b2d = b.Reshape(bVal, tb.val2d)
		}

		if isScaled {
			sStart := b.DivI(start, b.ConstI64("blk", int64(blockSize), shape1), false, i64x1)
			saCol := at(tsa, tsa.cols, sStart)
			saOK := and(tsa, saRowOK, lessVal(tsa, saCol, ksLimA))
			var saVal, sbVal string
			saVal, tok = b.LoadMaskedOf(scaleElem, ptrVal(tsa, saRow, saCol, saOK, ksLimA), saOK, padSA, tok, tsa.lanes)
			sbRow := at(tsb, tsb.rows, sStart)
			sbOK := and(tsb, lessVal(tsb, sbRow, ksLimB), sbColOK)
			sbVal, tok = b.LoadMaskedOf(scaleElem, ptr(tsb, sbRow, sbCol, sbOK, m.N), sbOK, padSB, tok, tsb.lanes)
			next := b.MmaFScaled(a2d, b2d, sum, b.Reshape(saVal, tsa.val2d), b.Reshape(sbVal, tsb.val2d), tc.f322d)
			return next, tok
		}

		next := b.Name("mma")
		b.Emit([]string{next}, "mmaf", []string{a2d, b2d, sum}, "", tc.f322d)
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
		out := b.ForRange(lo, "%K", st, i64Scalar, false, []string{sum, tok}, []tileir.Type{tc.f322d, tileir.Token}, func(k0 string, carried []string) {
			next, t := step(b.Reshape(k0, i64x1), carried[0], carried[1])
			b.Continue(next, t)
		})
		sum, tok = out[0], out[1]
	default:
		out := b.For(int64(m.K), bk, []string{sum, tok}, []tileir.Type{tc.f322d, tileir.Token}, func(k0 string, carried []string) []string {
			next, t := step(b.Reshape(k0, i64x1), carried[0], carried[1])
			return []string{next, t}
		})
		sum, tok = out[0], out[1]
	}

	if hasGlobalScale {
		gs1 := b.Reshape("%GS", tileir.NewTile([]int64{1, 1}, tileir.Float32))
		gs2d := b.Broadcast(gs1, tc.f322d)
		sum = b.BinaryF("mulf", sum, gs2d, tc.f322d)
	}

	outVal := sum
	if outElem.Kind() != tileir.KindFloat32 {
		outVal = b.FToF(sum, tc.val2d)
	}
	cRow, cCol := at(tc, tc.rows, rowStart), at(tc, tc.cols, colStart)
	cOK := and(tc, less(tc, cRow, m.M), less(tc, cCol, m.N))
	b.StoreMasked(ptr(tc, cRow, cCol, cOK, m.N), b.Reshape(outVal, tc.val1d), cOK, tok)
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
