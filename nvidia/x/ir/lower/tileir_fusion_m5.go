package lower

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

func m5TMALoadAttrs() string {
	return m5TMALoadAttrsLatency(4)
}

func m5TMALoadAttrsLatency(latency int64) string {
	return fmt.Sprintf("{memory_ordering_semantics = weak, optimization_hints = %s}", tileir.OptHints{
		"sm_103": {
			"allow_tma": {Kind: tileir.OptHintBool, Bool: true},
			"latency":   {Kind: tileir.OptHintInt, Int: latency},
		},
	}.String())
}

func m5NoTMALoadAttrs() string {
	return fmt.Sprintf("{memory_ordering_semantics = weak, optimization_hints = %s}", tileir.OptHints{
		"sm_103": {
			"allow_tma": {Kind: tileir.OptHintBool, Bool: false},
		},
	}.String())
}

func m5LoadView(b *tilebuild.Builder, view string, ty tilebuild.TileView, index []string, tokIn, attrs string) (string, string) {
	if attrs == "" {
		return b.LoadView(view, ty, index, tokIn)
	}
	val := b.Name("ld")
	tokOut := b.Name("tok")
	operands := append(append([]string{view}, index...), tokIn)
	b.Emit([]string{val, tokOut}, "load_view_tko", operands, attrs, tileir.NewFunction(nil, []tileir.Type{ty.TileType(), tileir.Token}))
	return val, tokOut
}

func m5ViewTMAEligible(dt egraph.DType, shape, strides, tileShape []int64) bool {
	return egraph.CheckViewTMALegality(dt, shape, strides, tileShape, 16) == nil
}

func m5ElemBits(dt egraph.DType) int64 {
	switch dt {
	case egraph.DTypeBF16, egraph.DTypeF16:
		return 16
	case egraph.DTypeE4M3, egraph.DTypeE5M2, egraph.DTypeUE8M0, egraph.DTypeUE4M3:
		return 8
	case egraph.DTypeE2M1:
		return 4
	default:
		return 32
	}
}

// FusedAddRMSNormProj describes a fused residual-add + RMSNorm + linear/QKV
// projection kernel:
//
//	res_out = X + Res
//	norm    = RMSNorm(res_out, NormW, Eps)
//	Out     = norm @ ProjW   (or norm @ ProjW^T when TransposeW is true)
//
// SumPrecision defaults to [egraph.SumPrecisionBF16] (stock PL20 exact: rounds
// X + Res to BF16 before RMSNorm) and may be set to [egraph.SumPrecisionFP32]
// to keep the residual sum in FP32 throughout RMSNorm.
type FusedAddRMSNormProj struct {
	Name    string
	M, N, K int

	// Tile dimensions; zero defaults to 64x32x64 for BF16 and 16x64x32 for F32.
	BM, BN, BK int

	// Eps is added to mean(x^2) before rsqrt. Zero defaults to 1e-6.
	Eps float32

	// InputDType is BF16 or F32 (zero defaults to BF16).
	InputDType DType

	// OutputDType is BF16 or F32 (zero defaults to InputDType).
	OutputDType DType

	// TransposeW treats %ProjW as row-major [N, K]:(K, 1) and computes
	// norm @ ProjW^T via register tile permute.
	TransposeW bool

	// SumPrecision selects bf16 (default) or fp32 residual-add precision.
	SumPrecision egraph.RMSNormSumPrecision

	// ReductionOrder records the target RMSNorm reduction order (default
	// xor_shuffle_32_strided).
	ReductionOrder egraph.RMSNormReductionOrder
}

func (s FusedAddRMSNormProj) norm() (FusedAddRMSNormProj, error) {
	if s.Name == "" {
		return s, unsupported("fused_add_rmsnorm_proj", "Name", "empty")
	}
	if s.M < 1 || s.N < 1 || s.K < 1 {
		return s, unsupported(s.Name, "Shape", "invalid shape %dx%dx%d", s.M, s.N, s.K)
	}
	if s.InputDType == 0 {
		s.InputDType = BF16
	}
	if s.InputDType != BF16 && s.InputDType != F32 {
		return s, unsupported(s.Name, "InputDType", "unsupported input dtype %v", s.InputDType)
	}
	if s.OutputDType == 0 {
		s.OutputDType = s.InputDType
	}
	if s.OutputDType != BF16 && s.OutputDType != F32 {
		return s, unsupported(s.Name, "OutputDType", "unsupported output dtype %v", s.OutputDType)
	}
	if s.Eps == 0 {
		s.Eps = 1e-6
	}
	if s.Eps < 0 {
		return s, unsupported(s.Name, "Eps", "negative eps %g", s.Eps)
	}
	spec := egraph.AddRMSNormSpec{
		SumPrecision:   s.SumPrecision,
		ReductionOrder: s.ReductionOrder,
	}.Normalize()
	if err := spec.Validate(); err != nil {
		return s, unsupported(s.Name, "Spec", "%v", err)
	}
	s.SumPrecision = spec.SumPrecision
	s.ReductionOrder = spec.ReductionOrder

	defM, defN, defK := 16, 64, 32
	if s.InputDType == BF16 {
		defM, defN, defK = 64, 32, 64
	}
	if s.BM == 0 {
		s.BM = defM
	}
	if s.BN == 0 {
		s.BN = defN
	}
	if s.BK == 0 {
		s.BK = defK
	}
	for _, t := range []int{s.BM, s.BN, s.BK} {
		if t < 1 || t&(t-1) != 0 || t > 1024 {
			return s, unsupported(s.Name, "Tile", "tile %dx%dx%d must be powers of two up to 1024", s.BM, s.BN, s.BK)
		}
	}
	return s, nil
}

// Grid returns the 3D launch grid for s: ceil(M/BM) x ceil(N/BN) x 1.
func (s FusedAddRMSNormProj) Grid() ([3]int, error) {
	s, err := s.norm()
	if err != nil {
		return [3]int{}, err
	}
	return [3]int{(s.M + s.BM - 1) / s.BM, (s.N + s.BN - 1) / s.BN, 1}, nil
}

// LowerFusedAddRMSNormProj lowers s to a Tile IR module with one entry function
// taking (%Out, %ResOut, %X, %Res, %NormW, %ProjW). It eliminates intermediate
// HBM writes/reads of the normalized activations by running a two-pass K-loop
// over tensor_view tiles: pass 1 accumulates sum-of-squares (and writes %ResOut
// for by == 0), pass 2 normalizes in registers and feeds cuda_tile.mmaf.
func LowerFusedAddRMSNormProj(s FusedAddRMSNormProj) (*tileir.Module, error) {
	s, err := s.norm()
	if err != nil {
		return nil, err
	}
	inElem, ok := s.InputDType.TileIRType()
	if !ok {
		return nil, unsupported(s.Name, "InputDType", "unsupported %v", s.InputDType)
	}
	outElem, ok := s.OutputDType.TileIRType()
	if !ok {
		return nil, unsupported(s.Name, "OutputDType", "unsupported %v", s.OutputDType)
	}

	var b tilebuild.Builder
	i32Scalar := tileir.NewTile(nil, tileir.Int32)
	f32Scalar := tileir.NewTile(nil, tileir.Float32)

	params := []*tileir.Param{
		tilebuild.Param("%Out", ptrOf(outElem)),
		tilebuild.Param("%ResOut", ptrOf(inElem)),
		tilebuild.Param("%X", ptrOf(inElem)),
		tilebuild.Param("%Res", ptrOf(inElem)),
		tilebuild.Param("%NormW", ptrOf(inElem)),
		tilebuild.Param("%ProjW", ptrOf(inElem)),
	}

	tok := b.MakeToken()
	bx, by, _ := b.BlockID()

	bm, bn, bk := int64(s.BM), int64(s.BN), int64(s.BK)
	f32MK := tileir.NewTile([]int64{bm, bk}, tileir.Float32)
	f32MN := tileir.NewTile([]int64{bm, bn}, tileir.Float32)
	f32M := tileir.NewTile([]int64{bm}, tileir.Float32)
	f32M1 := tileir.NewTile([]int64{bm, 1}, tileir.Float32)
	f321K := tileir.NewTile([]int64{1, bk}, tileir.Float32)
	f32K := tileir.NewTile([]int64{bk}, tileir.Float32)
	inMK := tileir.NewTile([]int64{bm, bk}, inElem)
	bf16MK := tileir.NewTile([]int64{bm, bk}, tileir.BFloat16)
	outMN := tileir.NewTile([]int64{bm, bn}, outElem)

	xPtr := "%X"
	resPtr := "%Res"
	resOutPtr := "%ResOut"
	normWPtr := "%NormW"
	projWPtr := "%ProjW"
	outPtr := "%Out"

	inEGDT := s.InputDType.ToEGraphDType()
	outEGDT := s.OutputDType.ToEGraphDType()
	xShape, xStrides, xTile := []int64{int64(s.M), int64(s.K)}, []int64{int64(s.K), 1}, []int64{bm, bk}
	nwShape, nwStrides, nwTile := []int64{int64(s.K)}, []int64{1}, []int64{bk}
	var pwShape, pwStrides, pwTileShape []int64
	if s.TransposeW {
		pwShape, pwStrides, pwTileShape = []int64{int64(s.N), int64(s.K)}, []int64{int64(s.K), 1}, []int64{bn, bk}
	} else {
		pwShape, pwStrides, pwTileShape = []int64{int64(s.K), int64(s.N)}, []int64{int64(s.N), 1}, []int64{bk, bn}
	}
	outShape, outStrides, outTile := []int64{int64(s.M), int64(s.N)}, []int64{int64(s.N), 1}, []int64{bm, bn}

	xTMA := m5ViewTMAEligible(inEGDT, xShape, xStrides, xTile)
	nwTMA := m5ViewTMAEligible(inEGDT, nwShape, nwStrides, nwTile)
	pwTMA := m5ViewTMAEligible(inEGDT, pwShape, pwStrides, pwTileShape)
	outTMA := m5ViewTMAEligible(outEGDT, outShape, outStrides, outTile)

	tmaAttrs := m5TMALoadAttrs()
	var xLoadAttrs, nwLoadAttrs, pwLoadAttrs string
	if xTMA {
		xPtr = b.AssumeDivBy(xPtr, 16, ptrOf(inElem))
		resPtr = b.AssumeDivBy(resPtr, 16, ptrOf(inElem))
		resOutPtr = b.AssumeDivBy(resOutPtr, 16, ptrOf(inElem))
		xLoadAttrs = tmaAttrs
	}
	if nwTMA {
		normWPtr = b.AssumeDivBy(normWPtr, 16, ptrOf(inElem))
		nwLoadAttrs = tmaAttrs
	}
	if pwTMA {
		projWPtr = b.AssumeDivBy(projWPtr, 16, ptrOf(inElem))
		pwLoadAttrs = tmaAttrs
	}
	if outTMA {
		outPtr = b.AssumeDivBy(outPtr, 16, ptrOf(outElem))
	}

	tvX := &tileir.TensorViewType{Shape: xShape, Strides: xStrides, ElementType: inElem}
	pvX := &tileir.PartitionViewType{TileShape: xTile, View: tvX, Padding: tileir.PadZero}
	pviewX := b.MakePartitionView(b.MakeTensorView(xPtr, tvX, nil), pvX)

	pviewRes := b.MakePartitionView(b.MakeTensorView(resPtr, tvX, nil), pvX)
	pviewResOut := b.MakePartitionView(b.MakeTensorView(resOutPtr, tvX, nil), pvX)

	tvNW := &tileir.TensorViewType{Shape: nwShape, Strides: nwStrides, ElementType: inElem}
	pvNW := &tileir.PartitionViewType{TileShape: nwTile, View: tvNW, Padding: tileir.PadZero}
	pviewNW := b.MakePartitionView(b.MakeTensorView(normWPtr, tvNW, nil), pvNW)

	tvPW := &tileir.TensorViewType{Shape: pwShape, Strides: pwStrides, ElementType: inElem}
	pvPW := &tileir.PartitionViewType{TileShape: pwTileShape, View: tvPW, Padding: tileir.PadZero}
	pviewPW := b.MakePartitionView(b.MakeTensorView(projWPtr, tvPW, nil), pvPW)

	tvOut := &tileir.TensorViewType{Shape: outShape, Strides: outStrides, ElementType: outElem}
	pvOut := &tileir.PartitionViewType{TileShape: outTile, View: tvOut, Padding: tileir.PadZero}
	pviewOut := b.MakePartitionView(b.MakeTensorView(outPtr, tvOut, nil), pvOut)

	lo := b.ConstI32("lo", 0, nil)
	hi := b.ConstI32("hi", s.K, nil)
	bkScalar := b.ConstI32("bk", s.BK, nil)
	zero32 := b.ConstI32("zero", 0, nil)
	isBy0 := b.CmpI("equal", by, zero32, false, nil)

	// computeResSum loads x and res tiles in parallel and computes residual sum respecting SumPrecision.
	computeResSum := func(kTile32, tokIn string) (sumF32, sumStored, tX, tR string) {
		var xTileVal, rTileVal string
		xTileVal, tX = m5LoadView(&b, pviewX, pvX, []string{bx, kTile32}, tokIn, xLoadAttrs)
		rTileVal, tR = m5LoadView(&b, pviewRes, pvX, []string{bx, kTile32}, tokIn, xLoadAttrs)
		xF32, rF32 := xTileVal, rTileVal
		if inElem.Kind() != tileir.KindFloat32 {
			xF32 = b.FToF(xTileVal, f32MK)
			rF32 = b.FToF(rTileVal, f32MK)
		}
		rawSum := b.BinaryF("addf", xF32, rF32, f32MK)
		if s.SumPrecision == egraph.SumPrecisionBF16 {
			// Stock PL20: round residual sum to BF16 before RMSNorm.
			sBF16 := b.FToF(rawSum, bf16MK)
			sumF32 = b.FToF(sBF16, f32MK)
			if inElem.Kind() == tileir.KindBFloat16 {
				sumStored = sBF16
			} else {
				sumStored = sumF32
			}
			return sumF32, sumStored, tX, tR
		}
		// FP32 sum precision: keep FP32 sum for RMSNorm, store rounded sum to ResOut.
		sumF32 = rawSum
		if inElem.Kind() != tileir.KindFloat32 {
			sumStored = b.FToF(rawSum, inMK)
		} else {
			sumStored = rawSum
		}
		return sumF32, sumStored, tX, tR
	}

	// Pass 1: accumulate per-row sum of squares across K and write %ResOut once (by == 0).
	sumSq0 := b.ConstF32("sumsq0", 0, []int64{bm})
	p1Out := b.ForRange(lo, hi, bkScalar, i32Scalar, false, []string{sumSq0, tok}, []tileir.Type{f32M, tileir.Token}, func(k0 string, carried []string) {
		kTile32 := b.DivI(k0, bkScalar, false, i32Scalar)
		sF32, sStored, tX, tR := computeResSum(kTile32, carried[1])
		t := b.JoinTokens(tX, tR)
		// Only column block 0 writes %ResOut to avoid redundant global stores.
		tBranch := b.If(isBy0, []tileir.Type{tileir.Token}, func() {
			tW := b.StoreView(pviewResOut, sStored, []string{bx, kTile32}, t)
			b.Yield(tW)
		}, func() {
			b.Yield(t)
		})
		t = tBranch[0]
		sq := b.BinaryF("mulf", sF32, sF32, f32MK)
		partSq := b.Reduce([]string{sq}, []*tileir.TileType{f32MK}, 1, []uint64{0}, func(lhs, rhs []string) []string {
			return []string{b.BinaryF("addf", lhs[0], rhs[0], f32Scalar)}
		})
		nextSq := b.BinaryF("addf", carried[0], partSq[0], f32M)
		b.Continue(nextSq, t)
	})
	sumSq, tok := p1Out[0], p1Out[1]

	invK := b.ConstF32("inv_k", float32(1.0/float64(s.K)), []int64{bm})
	epsV := b.ConstF32("eps", s.Eps, []int64{bm})
	meanSq := b.BinaryF("mulf", sumSq, invK, f32M)
	invRMS := b.Rsqrt(b.BinaryF("addf", meanSq, epsV, f32M), []int64{bm})
	invRMS2d := b.Broadcast(b.Reshape(invRMS, f32M1), f32MK)

	// Pass 2: fuse normalization with linear/QKV matmul in registers.
	acc0 := b.ConstF32("acc0", 0, []int64{bm, bn})
	p2Out := b.ForRange(lo, hi, bkScalar, i32Scalar, false, []string{acc0, tok}, []tileir.Type{f32MN, tileir.Token}, func(k0 string, carried []string) {
		kTile32 := b.DivI(k0, bkScalar, false, i32Scalar)
		sF32, _, tX, tR := computeResSum(kTile32, carried[1])
		wRaw, tNW := m5LoadView(&b, pviewNW, pvNW, []string{kTile32}, carried[1], nwLoadAttrs)
		wF32 := wRaw
		if inElem.Kind() != tileir.KindFloat32 {
			wF32 = b.FToF(wRaw, f32K)
		}
		w2d := b.Broadcast(b.Reshape(wF32, f321K), f32MK)
		normF32 := b.BinaryF("mulf", b.BinaryF("mulf", sF32, invRMS2d, f32MK), w2d, f32MK)
		normTile := normF32
		if inElem.Kind() != tileir.KindFloat32 {
			normTile = b.FToF(normF32, inMK)
		}

		var pwTile, tPW string
		if s.TransposeW {
			var pwRaw string
			pwRaw, tPW = m5LoadView(&b, pviewPW, pvPW, []string{by, kTile32}, carried[1], pwLoadAttrs)
			pwTile = b.Permute(pwRaw, []int{1, 0}, tileir.NewTile([]int64{bk, bn}, inElem))
		} else {
			pwTile, tPW = m5LoadView(&b, pviewPW, pvPW, []string{kTile32, by}, carried[1], pwLoadAttrs)
		}
		t := b.JoinTokens(tX, tR, tNW, tPW)
		nextAcc := b.MmaF(normTile, pwTile, carried[0], f32MN)
		b.Continue(nextAcc, t)
	})
	acc, tok := p2Out[0], p2Out[1]

	outVal := acc
	if outElem.Kind() != tileir.KindFloat32 {
		outVal = b.FToF(acc, outMN)
	}
	b.StoreView(pviewOut, outVal, []string{bx, by}, tok)
	b.Return()

	mod := &tileir.Module{
		Name: s.Name + "_module",
		Functions: []*tileir.Function{{
			Name:       s.Name,
			Entry:      true,
			Params:     params,
			Operations: b.Ops(),
		}},
	}
	if err := mod.CheckOpTable(); err != nil {
		return nil, fmt.Errorf("tileirlower: fused_add_rmsnorm_proj %s: %w", s.Name, err)
	}
	return mod, nil
}

// FusedGateUpSwiGLU describes a fused gate/up projection + SwiGLU activation:
//
//	Out = silu(X @ WGate) * (X @ WUp)
//
// eliminating intermediate HBM writes/reads of gate and up projections and
// reading X only once per K-tile.
type FusedGateUpSwiGLU struct {
	Name    string
	M, N, K int

	// Tile dimensions; zero defaults to 64x32x64 for BF16, 128x32x128 for MXFP8,
	// and 16x64x32 for F32 so dual gate+up FP32 accumulators stay within the
	// sm_103a single-matmul register budget without spilling.
	BM, BN, BK int

	// Scale optionally selects BF16 or MXFP8 inputs. Nil means FP32.
	Scale *egraph.ScaleSpec

	// OutputDType selects the stored element type of Out (zero defaults to F32,
	// or BF16 when Scale is unscaled BF16).
	OutputDType DType

	// TransposeW treats %WGate and %WUp as row-major [N, K]:(K, 1).
	TransposeW bool

	// PairedWeight, when true, takes a single %W1 parameter of shape [2*N, K]
	// (requires TransposeW=true) and slices gate at offset 0 and up at offset
	// N*K via non-copying pointer offsets.
	PairedWeight bool
}

func (s FusedGateUpSwiGLU) norm() (FusedGateUpSwiGLU, error) {
	if s.Name == "" {
		return s, unsupported("fused_gate_up_swiglu", "Name", "empty")
	}
	if s.M < 1 || s.N < 1 || s.K < 1 {
		return s, unsupported(s.Name, "Shape", "invalid shape %dx%dx%d", s.M, s.N, s.K)
	}
	if s.PairedWeight && !s.TransposeW {
		return s, unsupported(s.Name, "PairedWeight", "PairedWeight requires TransposeW=true")
	}
	defM, defN, defK := 16, 64, 32
	if s.Scale != nil {
		if err := s.Scale.Validate(); err != nil {
			return s, unsupported(s.Name, "Scale", "%v", err)
		}
		if s.Scale.IsScaled() {
			defM, defN, defK = 128, 32, 128
		} else {
			defM, defN, defK = 64, 32, 64
		}
	}
	if s.BM == 0 {
		s.BM = defM
	}
	if s.BN == 0 {
		s.BN = defN
	}
	if s.BK == 0 {
		s.BK = defK
	}
	for _, t := range []int{s.BM, s.BN, s.BK} {
		if t < 1 || t&(t-1) != 0 || t > 1024 {
			return s, unsupported(s.Name, "Tile", "tile %dx%dx%d must be powers of two up to 1024", s.BM, s.BN, s.BK)
		}
	}
	if s.Scale != nil && s.Scale.IsScaled() {
		if s.BK < s.Scale.BlockSize || s.BK%s.Scale.BlockSize != 0 {
			return s, unsupported(s.Name, "BK", "BK=%d must be a multiple of BlockSize=%d", s.BK, s.Scale.BlockSize)
		}
		if s.K%s.Scale.BlockSize != 0 {
			return s, unsupported(s.Name, "K", "K=%d must be a multiple of BlockSize=%d", s.K, s.Scale.BlockSize)
		}
	}
	if s.OutputDType == 0 {
		if s.Scale != nil && !s.Scale.IsScaled() && s.Scale.DataDType == egraph.DTypeBF16 {
			s.OutputDType = BF16
		} else {
			s.OutputDType = F32
		}
	}
	if s.OutputDType != BF16 && s.OutputDType != F32 && s.OutputDType != F16 {
		return s, unsupported(s.Name, "OutputDType", "unsupported output dtype %v", s.OutputDType)
	}
	return s, nil
}

// Grid returns the 3D launch grid for s: ceil(M/BM) x ceil(N/BN) x 1.
func (s FusedGateUpSwiGLU) Grid() ([3]int, error) {
	s, err := s.norm()
	if err != nil {
		return [3]int{}, err
	}
	return [3]int{(s.M + s.BM - 1) / s.BM, (s.N + s.BN - 1) / s.BN, 1}, nil
}

// LowerFusedGateUpSwiGLU lowers s to a Tile IR module.
//
// For unscaled separate weights, parameters are (%Out, %X, %WGate, %WUp).
// When PairedWeight is true, parameters are (%Out, %X, %W1).
// For MXFP8 block-scaled weights, scale parameters (%SX, %SWGate, %SWUp) or
// (%SX, %SW1) are appended.
func LowerFusedGateUpSwiGLU(s FusedGateUpSwiGLU) (*tileir.Module, error) {
	s, err := s.norm()
	if err != nil {
		return nil, err
	}

	inDType := F32
	var scaleDType DType
	var blockSize int
	var isScaled bool
	if s.Scale != nil {
		inDType = FromEGraphDType(s.Scale.DataDType)
		isScaled = s.Scale.IsScaled()
		if isScaled {
			scaleDType = FromEGraphDType(s.Scale.ScaleDType)
			blockSize = s.Scale.BlockSize
		}
	}
	inElem, ok := inDType.TileIRType()
	if !ok {
		return nil, unsupported(s.Name, "Scale", "unsupported input dtype %v", inDType)
	}
	outElem, ok := s.OutputDType.TileIRType()
	if !ok {
		return nil, unsupported(s.Name, "OutputDType", "unsupported output dtype %v", s.OutputDType)
	}
	var scaleElem tileir.Type
	if isScaled {
		scaleElem, ok = scaleDType.TileIRType()
		if !ok {
			return nil, unsupported(s.Name, "Scale", "unsupported scale dtype %v", scaleDType)
		}
	}

	var b tilebuild.Builder
	i32Scalar := tileir.NewTile(nil, tileir.Int32)

	params := []*tileir.Param{
		tilebuild.Param("%Out", ptrOf(outElem)),
		tilebuild.Param("%X", ptrOf(inElem)),
	}
	if s.PairedWeight {
		params = append(params, tilebuild.Param("%W1", ptrOf(inElem)))
	} else {
		params = append(params,
			tilebuild.Param("%WGate", ptrOf(inElem)),
			tilebuild.Param("%WUp", ptrOf(inElem)),
		)
	}
	if isScaled {
		params = append(params, tilebuild.Param("%SX", ptrOf(scaleElem)))
		if s.PairedWeight {
			params = append(params, tilebuild.Param("%SW1", ptrOf(scaleElem)))
		} else {
			params = append(params,
				tilebuild.Param("%SWGate", ptrOf(scaleElem)),
				tilebuild.Param("%SWUp", ptrOf(scaleElem)),
			)
		}
	}

	tok := b.MakeToken()
	bx, by, _ := b.BlockID()

	bm, bn, bk := int64(s.BM), int64(s.BN), int64(s.BK)
	f32MN := tileir.NewTile([]int64{bm, bn}, tileir.Float32)
	outMN := tileir.NewTile([]int64{bm, bn}, outElem)

	xPtr := "%X"
	outPtr := "%Out"
	wgPtr := "%WGate"
	wuPtr := "%WUp"
	sxPtr := "%SX"
	swgPtr := "%SWGate"
	swuPtr := "%SWUp"
	if s.PairedWeight {
		wgPtr = "%W1"
		wuPtr = b.OffsetPtrOf(inElem, "%W1", b.ConstI64("up_off", int64(s.N)*int64(s.K), nil), nil)
		if isScaled {
			ksStride := int64(AlignScaleStride(s.K / blockSize))
			swgPtr = "%SW1"
			swuPtr = b.OffsetPtrOf(scaleElem, "%SW1", b.ConstI64("up_scale_off", int64(s.N)*ksStride, nil), nil)
		}
	}

	inEGDT := inDType.ToEGraphDType()
	outEGDT := s.OutputDType.ToEGraphDType()
	xShape, xStrides, xTile := []int64{int64(s.M), int64(s.K)}, []int64{int64(s.K), 1}, []int64{bm, bk}
	var wShape, wStrides, wTile []int64
	if s.TransposeW {
		wShape, wStrides, wTile = []int64{int64(s.N), int64(s.K)}, []int64{int64(s.K), 1}, []int64{bn, bk}
	} else {
		wShape, wStrides, wTile = []int64{int64(s.K), int64(s.N)}, []int64{int64(s.N), 1}, []int64{bk, bn}
	}
	outShape, outStrides, outTile := []int64{int64(s.M), int64(s.N)}, []int64{int64(s.N), 1}, []int64{bm, bn}

	xTMA := m5ViewTMAEligible(inEGDT, xShape, xStrides, xTile)
	wgTMA := m5ViewTMAEligible(inEGDT, wShape, wStrides, wTile)
	wuTMA := wgTMA && (!s.PairedWeight || (int64(s.N)*int64(s.K)*m5ElemBits(inEGDT))%128 == 0)
	outTMA := m5ViewTMAEligible(outEGDT, outShape, outStrides, outTile)

	tmaAttrs := m5TMALoadAttrs()
	var xLoadAttrs, wgLoadAttrs, wuLoadAttrs string
	if xTMA {
		xPtr = b.AssumeDivBy(xPtr, 16, ptrOf(inElem))
		xLoadAttrs = tmaAttrs
	}
	if wgTMA {
		wgPtr = b.AssumeDivBy(wgPtr, 16, ptrOf(inElem))
		wgLoadAttrs = tmaAttrs
	}
	if wuTMA {
		wuPtr = b.AssumeDivBy(wuPtr, 16, ptrOf(inElem))
		wuLoadAttrs = tmaAttrs
	}
	if outTMA {
		outPtr = b.AssumeDivBy(outPtr, 16, ptrOf(outElem))
	}

	tvX := &tileir.TensorViewType{Shape: xShape, Strides: xStrides, ElementType: inElem}
	pvX := &tileir.PartitionViewType{TileShape: xTile, View: tvX, Padding: tileir.PadZero}
	pviewX := b.MakePartitionView(b.MakeTensorView(xPtr, tvX, nil), pvX)

	tvW := &tileir.TensorViewType{Shape: wShape, Strides: wStrides, ElementType: inElem}
	pvW := &tileir.PartitionViewType{TileShape: wTile, View: tvW, Padding: tileir.PadZero}
	pviewWG := b.MakePartitionView(b.MakeTensorView(wgPtr, tvW, nil), pvW)
	pviewWU := b.MakePartitionView(b.MakeTensorView(wuPtr, tvW, nil), pvW)

	tvOut := &tileir.TensorViewType{Shape: outShape, Strides: outStrides, ElementType: outElem}
	pvOut := &tileir.PartitionViewType{TileShape: outTile, View: tvOut, Padding: tileir.PadZero}
	pviewOut := b.MakePartitionView(b.MakeTensorView(outPtr, tvOut, nil), pvOut)

	var pviewSX, pviewSWG, pviewSWU string
	var pvSX, pvSW *tileir.PartitionViewType
	var sxLoadAttrs, swgLoadAttrs, swuLoadAttrs string
	var bks int64
	if isScaled {
		bks = bk / int64(blockSize)
		ks := int64(s.K / blockSize)
		mStride := int64(AlignScaleStride(s.M))
		ksStride := int64(AlignScaleStride(int(ks)))
		nStride := int64(AlignScaleStride(s.N))
		scaleEGDT := scaleDType.ToEGraphDType()

		// SX is stored transposed as [K/BlockSize, AlignScaleStride(M)]
		// (matching LowerMatmul's SA layout) so TMA loads [bks, bm] with a
		// 16-byte-aligned leading dimension and permutes to [bm, bks].
		sxShape, sxStrides, sxTile := []int64{ks, int64(s.M)}, []int64{mStride, 1}, []int64{bks, bm}
		if m5ViewTMAEligible(scaleEGDT, sxShape, sxStrides, sxTile) {
			sxPtr = b.AssumeDivBy(sxPtr, 16, ptrOf(scaleElem))
			sxLoadAttrs = tmaAttrs
		}
		tvSX := &tileir.TensorViewType{Shape: sxShape, Strides: sxStrides, ElementType: scaleElem}
		pvSX = &tileir.PartitionViewType{TileShape: sxTile, View: tvSX, Padding: tileir.PadZero}
		pviewSX = b.MakePartitionView(b.MakeTensorView(sxPtr, tvSX, nil), pvSX)

		var swShape, swStrides, swTile []int64
		if s.TransposeW {
			swShape, swStrides, swTile = []int64{int64(s.N), ks}, []int64{ksStride, 1}, []int64{bn, bks}
		} else {
			swShape, swStrides, swTile = []int64{ks, int64(s.N)}, []int64{nStride, 1}, []int64{bks, bn}
		}
		if m5ViewTMAEligible(scaleEGDT, swShape, swStrides, swTile) {
			swgPtr = b.AssumeDivBy(swgPtr, 16, ptrOf(scaleElem))
			swuPtr = b.AssumeDivBy(swuPtr, 16, ptrOf(scaleElem))
			swgLoadAttrs = tmaAttrs
			swuLoadAttrs = tmaAttrs
		}
		tvSW := &tileir.TensorViewType{Shape: swShape, Strides: swStrides, ElementType: scaleElem}
		pvSW = &tileir.PartitionViewType{TileShape: swTile, View: tvSW, Padding: tileir.PadZero}
		pviewSWG = b.MakePartitionView(b.MakeTensorView(swgPtr, tvSW, nil), pvSW)
		pviewSWU = b.MakePartitionView(b.MakeTensorView(swuPtr, tvSW, nil), pvSW)
	}

	gateAcc0 := b.ConstF32("gate_acc", 0, []int64{bm, bn})
	upAcc0 := b.ConstF32("up_acc", 0, []int64{bm, bn})
	lo := b.ConstI32("lo", 0, nil)
	hi := b.ConstI32("hi", s.K, nil)
	bkScalar := b.ConstI32("bk", s.BK, nil)

	// Sequence gate MMA before loading/permuting up weights so only one weight
	// tile is live at a time while still reading X once per K-tile.
	out := b.ForRange(lo, hi, bkScalar, i32Scalar, false, []string{gateAcc0, upAcc0, tok}, []tileir.Type{f32MN, f32MN, tileir.Token}, func(k0 string, carried []string) {
		kTile32 := b.DivI(k0, bkScalar, false, i32Scalar)
		tokIn := carried[2]
		x2d, tX := m5LoadView(&b, pviewX, pvX, []string{bx, kTile32}, tokIn, xLoadAttrs)

		var wg2d, tWG string
		if s.TransposeW {
			var wgRaw string
			wgRaw, tWG = m5LoadView(&b, pviewWG, pvW, []string{by, kTile32}, tokIn, wgLoadAttrs)
			wg2d = b.Permute(wgRaw, []int{1, 0}, tileir.NewTile([]int64{bk, bn}, inElem))
		} else {
			wg2d, tWG = m5LoadView(&b, pviewWG, pvW, []string{kTile32, by}, tokIn, wgLoadAttrs)
		}

		if isScaled {
			sxRaw, tSX := m5LoadView(&b, pviewSX, pvSX, []string{kTile32, bx}, tokIn, sxLoadAttrs)
			sx2d := b.Permute(sxRaw, []int{1, 0}, tileir.NewTile([]int64{bm, bks}, scaleElem))
			var swg2d, tSWG string
			if s.TransposeW {
				var swgRaw string
				swgRaw, tSWG = m5LoadView(&b, pviewSWG, pvSW, []string{by, kTile32}, tokIn, swgLoadAttrs)
				swg2d = b.Permute(swgRaw, []int{1, 0}, tileir.NewTile([]int64{bks, bn}, scaleElem))
			} else {
				swg2d, tSWG = m5LoadView(&b, pviewSWG, pvSW, []string{kTile32, by}, tokIn, swgLoadAttrs)
			}
			tGate := b.JoinTokens(tX, tWG, tSX, tSWG)
			nextGate := b.MmaFScaled(x2d, wg2d, carried[0], sx2d, swg2d, f32MN)

			var wu2d, tWU, swu2d, tSWU string
			if s.TransposeW {
				var wuRaw, swuRaw string
				wuRaw, tWU = m5LoadView(&b, pviewWU, pvW, []string{by, kTile32}, tGate, wuLoadAttrs)
				wu2d = b.Permute(wuRaw, []int{1, 0}, tileir.NewTile([]int64{bk, bn}, inElem))
				swuRaw, tSWU = m5LoadView(&b, pviewSWU, pvSW, []string{by, kTile32}, tGate, swuLoadAttrs)
				swu2d = b.Permute(swuRaw, []int{1, 0}, tileir.NewTile([]int64{bks, bn}, scaleElem))
			} else {
				wu2d, tWU = m5LoadView(&b, pviewWU, pvW, []string{kTile32, by}, tGate, wuLoadAttrs)
				swu2d, tSWU = m5LoadView(&b, pviewSWU, pvSW, []string{kTile32, by}, tGate, swuLoadAttrs)
			}
			tUp := b.JoinTokens(tWU, tSWU)
			nextUp := b.MmaFScaled(x2d, wu2d, carried[1], sx2d, swu2d, f32MN)
			b.Continue(nextGate, nextUp, tUp)
			return
		}

		tGate := b.JoinTokens(tX, tWG)
		nextGate := b.MmaF(x2d, wg2d, carried[0], f32MN)

		var wu2d, tUp string
		if s.TransposeW {
			var wuRaw string
			wuRaw, tUp = m5LoadView(&b, pviewWU, pvW, []string{by, kTile32}, tGate, wuLoadAttrs)
			wu2d = b.Permute(wuRaw, []int{1, 0}, tileir.NewTile([]int64{bk, bn}, inElem))
		} else {
			wu2d, tUp = m5LoadView(&b, pviewWU, pvW, []string{kTile32, by}, tGate, wuLoadAttrs)
		}
		nextUp := b.MmaF(x2d, wu2d, carried[1], f32MN)
		b.Continue(nextGate, nextUp, tUp)
	})
	gateAcc, upAcc, tok := out[0], out[1], out[2]

	// Fused SwiGLU epilogue in registers: silu(gate) * up.
	siluGate := b.SiLU(gateAcc, []int64{bm, bn})
	resF32 := b.BinaryF("mulf", siluGate, upAcc, f32MN)
	outVal := resF32
	if outElem.Kind() != tileir.KindFloat32 {
		outVal = b.FToF(resF32, outMN)
	}
	b.StoreView(pviewOut, outVal, []string{bx, by}, tok)
	b.Return()

	mod := &tileir.Module{
		Name: s.Name + "_module",
		Functions: []*tileir.Function{{
			Name:       s.Name,
			Entry:      true,
			Params:     params,
			Operations: b.Ops(),
		}},
	}
	if err := mod.CheckOpTable(); err != nil {
		return nil, fmt.Errorf("tileirlower: fused_gate_up_swiglu %s: %w", s.Name, err)
	}
	return mod, nil
}

// GroupedMatmul describes an MoE expert-dispatched grouped GEMM looping over
// ActiveExperts using %ExpertOffsets (length ActiveExperts+1, i32) and
// %ExpertIDs (length ActiveExperts, i32):
//
//	for e in 0..ActiveExperts:
//	    start = ExpertOffsets[e], end = ExpertOffsets[e+1], eid = ExpertIDs[e]
//	    Out[start:end, :] = X[start:end, :] @ W[eid]   (or W[eid]^T if TransposeW)
//
// Supports BF16 (unscaled) and MXFP8 (E4M3/E5M2 + UE8M0 block=32).
type GroupedMatmul struct {
	Name          string
	ActiveExperts int
	N, K          int

	// Tile dimensions; zero defaults to 64x32x64 for BF16 and 128x32x128 for MXFP8.
	BM, BN, BK int

	// Scale specifies BF16 or MXFP8. Nil defaults to ScaleSpecBF16.
	Scale *egraph.ScaleSpec

	// OutputDType selects the stored element type of Out (zero defaults to BF16
	// for BF16 inputs and F32 for MXFP8 inputs).
	OutputDType DType

	// TransposeW treats each expert weight slice W[eid] as [N, K]:(K, 1).
	TransposeW bool
}

func (g GroupedMatmul) norm() (GroupedMatmul, error) {
	if g.Name == "" {
		return g, unsupported("grouped_matmul", "Name", "empty")
	}
	if g.ActiveExperts < 1 || g.N < 1 || g.K < 1 {
		return g, unsupported(g.Name, "Shape", "invalid E=%d N=%d K=%d", g.ActiveExperts, g.N, g.K)
	}
	if g.Scale == nil {
		spec := egraph.ScaleSpecBF16()
		g.Scale = &spec
	}
	if err := g.Scale.Validate(); err != nil {
		return g, unsupported(g.Name, "Scale", "%v", err)
	}
	defM, defN, defK := 64, 32, 64
	if g.Scale.IsScaled() {
		if g.Scale.ScaleDType != egraph.DTypeUE8M0 || g.Scale.BlockSize != 32 {
			return g, unsupported(g.Name, "Scale", "grouped_matmul scaled mode requires MXFP8 (UE8M0, block 32)")
		}
		defM, defN, defK = 128, 32, 128
	} else if g.Scale.DataDType != egraph.DTypeBF16 && g.Scale.DataDType != egraph.DTypeF32 {
		return g, unsupported(g.Name, "Scale", "grouped_matmul unscaled mode requires BF16 or F32")
	}
	if g.BM == 0 {
		g.BM = defM
	}
	if g.BN == 0 {
		g.BN = defN
	}
	if g.BK == 0 {
		g.BK = defK
	}
	for _, t := range []int{g.BM, g.BN, g.BK} {
		if t < 1 || t&(t-1) != 0 || t > 1024 {
			return g, unsupported(g.Name, "Tile", "tile %dx%dx%d must be powers of two up to 1024", g.BM, g.BN, g.BK)
		}
	}
	if g.Scale.IsScaled() {
		if g.BK < g.Scale.BlockSize || g.BK%g.Scale.BlockSize != 0 {
			return g, unsupported(g.Name, "BK", "BK=%d must be a multiple of BlockSize=%d", g.BK, g.Scale.BlockSize)
		}
		if g.K%g.Scale.BlockSize != 0 {
			return g, unsupported(g.Name, "K", "K=%d must be a multiple of BlockSize=%d", g.K, g.Scale.BlockSize)
		}
	}
	if g.OutputDType == 0 {
		if g.Scale.IsScaled() {
			g.OutputDType = F32
		} else {
			g.OutputDType = FromEGraphDType(g.Scale.DataDType)
		}
	}
	if g.OutputDType != BF16 && g.OutputDType != F32 {
		return g, unsupported(g.Name, "OutputDType", "unsupported output dtype %v", g.OutputDType)
	}
	return g, nil
}

// Grid returns the launch grid for g: 1 x ceil(N/BN) x 1. Each CTA sweeps all
// ActiveExperts for its column strip by, looping over each expert's dynamic
// token slice [start, end).
func (g GroupedMatmul) Grid() ([3]int, error) {
	g, err := g.norm()
	if err != nil {
		return [3]int{}, err
	}
	return [3]int{1, (g.N + g.BN - 1) / g.BN, 1}, nil
}

// LowerGroupedMatmul lowers g to a Tile IR module with parameters:
//   - unscaled (BF16/F32): (%Out, %X, %W, %ExpertOffsets, %ExpertIDs)
//   - MXFP8: (%Out, %X, %W, %SX, %SW, %ExpertOffsets, %ExpertIDs)
func LowerGroupedMatmul(g GroupedMatmul) (*tileir.Module, error) {
	g, err := g.norm()
	if err != nil {
		return nil, err
	}
	inDType := FromEGraphDType(g.Scale.DataDType)
	isScaled := g.Scale.IsScaled()
	inElem, ok := inDType.TileIRType()
	if !ok {
		return nil, unsupported(g.Name, "Scale", "unsupported input dtype %v", inDType)
	}
	outElem, ok := g.OutputDType.TileIRType()
	if !ok {
		return nil, unsupported(g.Name, "OutputDType", "unsupported output dtype %v", g.OutputDType)
	}
	var scaleElem tileir.Type
	var blockSize int
	if isScaled {
		scaleDType := FromEGraphDType(g.Scale.ScaleDType)
		scaleElem, ok = scaleDType.TileIRType()
		if !ok {
			return nil, unsupported(g.Name, "Scale", "unsupported scale dtype %v", scaleDType)
		}
		blockSize = g.Scale.BlockSize
	}

	var b tilebuild.Builder
	i32Scalar := tileir.NewTile(nil, tileir.Int32)
	i64Scalar := tileir.NewTile(nil, tileir.Int64)

	params := []*tileir.Param{
		tilebuild.Param("%Out", ptrOf(outElem)),
		tilebuild.Param("%X", ptrOf(inElem)),
		tilebuild.Param("%W", ptrOf(inElem)),
	}
	if isScaled {
		params = append(params,
			tilebuild.Param("%SX", ptrOf(scaleElem)),
			tilebuild.Param("%SW", ptrOf(scaleElem)),
		)
	}
	params = append(params,
		tilebuild.Param("%ExpertOffsets", ptrOf(tileir.Int32)),
		tilebuild.Param("%ExpertIDs", ptrOf(tileir.Int32)),
	)

	tok := b.MakeToken()
	_, by, _ := b.BlockID()

	bm, bn, bk := int64(g.BM), int64(g.BN), int64(g.BK)
	f32MN := tileir.NewTile([]int64{bm, bn}, tileir.Float32)
	outMN := tileir.NewTile([]int64{bm, bn}, outElem)

	zero32 := b.ConstI32("zero", 0, nil)
	one32 := b.ConstI32("one", 1, nil)
	eHi := b.ConstI32("active_experts", g.ActiveExperts, nil)
	bmScalar := b.ConstI32("bm", g.BM, nil)
	bkScalar := b.ConstI32("bk", g.BK, nil)
	kHi := b.ConstI32("k_hi", g.K, nil)
	kI64 := b.ConstI64("k64", int64(g.K), nil)
	nI64 := b.ConstI64("n64", int64(g.N), nil)
	wExpertElems := b.ConstI64("w_expert_elems", int64(g.N)*int64(g.K), nil)

	var bks, ks, ksStride, nStride int64
	var ksStride64, swExpertElems64 string
	var scaleEGDT egraph.DType
	if isScaled {
		bks = bk / int64(blockSize)
		ks = int64(g.K / blockSize)
		ksStride = int64(AlignScaleStride(int(ks)))
		nStride = int64(AlignScaleStride(g.N))
		scaleEGDT = g.Scale.ScaleDType
		ksStride64 = b.ConstI64("ks_stride64", ksStride, nil)
		if g.TransposeW {
			swExpertElems64 = b.ConstI64("sw_expert_elems", int64(g.N)*ksStride, nil)
		} else {
			swExpertElems64 = b.ConstI64("sw_expert_elems", ks*nStride, nil)
		}
	}

	inEGDT := g.Scale.DataDType
	outEGDT := g.OutputDType.ToEGraphDType()
	xShape, xStrides, xTile := []int64{tileir.DynamicDim, int64(g.K)}, []int64{int64(g.K), 1}, []int64{bm, bk}
	var wShape, wStrides, wTile []int64
	if g.TransposeW {
		wShape, wStrides, wTile = []int64{int64(g.N), int64(g.K)}, []int64{int64(g.K), 1}, []int64{bn, bk}
	} else {
		wShape, wStrides, wTile = []int64{int64(g.K), int64(g.N)}, []int64{int64(g.N), 1}, []int64{bk, bn}
	}
	outShape, outStrides, outTile := []int64{tileir.DynamicDim, int64(g.N)}, []int64{int64(g.N), 1}, []int64{bm, bn}

	xTMA := m5ViewTMAEligible(inEGDT, xShape, xStrides, xTile) && (int64(g.K)*m5ElemBits(inEGDT))%128 == 0
	wTMA := m5ViewTMAEligible(inEGDT, wShape, wStrides, wTile) && (int64(g.N)*int64(g.K)*m5ElemBits(inEGDT))%128 == 0
	outTMA := m5ViewTMAEligible(outEGDT, outShape, outStrides, outTile) && (int64(g.N)*m5ElemBits(outEGDT))%128 == 0

	tmaAttrs := m5TMALoadAttrs()
	if isScaled {
		// Use 2-stage TMA double buffering for MXFP8 grouped matmul so
		// register-resident scale tiles (SX/SW) and permute temporaries stay
		// within the sm_103a register budget alongside the FP32 accumulator.
		tmaAttrs = m5TMALoadAttrsLatency(2)
	}
	noTMAAttrs := m5NoTMALoadAttrs()
	var xLoadAttrs, wLoadAttrs, sxLoadAttrs, swLoadAttrs string
	xRootPtr, wRootPtr, outRootPtr := "%X", "%W", "%Out"
	sxRootPtr, swRootPtr := "%SX", "%SW"
	if xTMA {
		xRootPtr = b.AssumeDivBy(xRootPtr, 16, ptrOf(inElem))
		xLoadAttrs = tmaAttrs
	}
	if wTMA {
		wRootPtr = b.AssumeDivBy(wRootPtr, 16, ptrOf(inElem))
		wLoadAttrs = tmaAttrs
	}
	if outTMA {
		outRootPtr = b.AssumeDivBy(outRootPtr, 16, ptrOf(outElem))
	}
	var sxShape, sxStrides, sxTile, swShape, swStrides, swTile []int64
	var sxTMA, swTMA bool
	if isScaled {
		sxShape, sxStrides, sxTile = []int64{tileir.DynamicDim, ks}, []int64{ksStride, 1}, []int64{bm, bks}
		if g.TransposeW {
			swShape, swStrides, swTile = []int64{int64(g.N), ks}, []int64{ksStride, 1}, []int64{bn, bks}
		} else {
			swShape, swStrides, swTile = []int64{ks, int64(g.N)}, []int64{nStride, 1}, []int64{bks, bn}
		}
		sxTMA = m5ViewTMAEligible(scaleEGDT, sxShape, sxStrides, sxTile)
		swTMA = m5ViewTMAEligible(scaleEGDT, swShape, swStrides, swTile)
		if sxTMA {
			sxRootPtr = b.AssumeDivBy(sxRootPtr, 16, ptrOf(scaleElem))
			sxLoadAttrs = tmaAttrs
		} else {
			sxLoadAttrs = noTMAAttrs
		}
		if swTMA {
			swRootPtr = b.AssumeDivBy(swRootPtr, 16, ptrOf(scaleElem))
			swLoadAttrs = tmaAttrs
		} else {
			swLoadAttrs = noTMAAttrs
		}
	}

	// Derive runtime-opaque upper bounds for the expert and K loops from
	// %ExpertOffsets (whose entries are non-negative token indices, so
	// min(offset, 0) == 0). Static bounds (e.g. ActiveExperts=4, K=960/BK=128
	// -> 8 K-iterations) cause tileiras to fully unroll both loops (4*8*2 = 64
	// UTMALDG) and spill hundreds of registers on sm_103a.
	eOff0, tok := b.LoadOf(tileir.Int32, "%ExpertOffsets", tok, nil)
	eHiDyn := b.BinaryI("addi", eHi, b.MinI(eOff0, zero32, true, i32Scalar), i32Scalar)

	// Outer loop over active experts e in [0, ActiveExperts).
	eOut := b.ForRange(zero32, eHiDyn, one32, i32Scalar, false, []string{tok}, []tileir.Type{tileir.Token}, func(e string, eCarried []string) {
		t := eCarried[0]
		e64 := b.ExtI(e, true, i64Scalar)
		eNext64 := b.ExtI(b.BinaryI("addi", e, one32, i32Scalar), true, i64Scalar)

		startPtr := b.OffsetPtrOf(tileir.Int32, "%ExpertOffsets", e64, nil)
		endPtr := b.OffsetPtrOf(tileir.Int32, "%ExpertOffsets", eNext64, nil)
		idPtr := b.OffsetPtrOf(tileir.Int32, "%ExpertIDs", e64, nil)

		start32, tStart := b.LoadOf(tileir.Int32, startPtr, t, nil)
		end32, tEnd := b.LoadOf(tileir.Int32, endPtr, t, nil)
		eid32, tID := b.LoadOf(tileir.Int32, idPtr, t, nil)
		t = b.JoinTokens(tStart, tEnd, tID)

		mExpert := b.BinaryI("subi", end32, start32, i32Scalar)
		hasTokens := b.CmpI("greater_than", mExpert, zero32, true, nil)

		branch := b.If(hasTokens, []tileir.Type{tileir.Token}, func() {
			lb := int64(0)
			ub := int64(math.MaxInt32)
			mBound := b.AssumeBounded(mExpert, &lb, &ub, i32Scalar)
			start64 := b.ExtI(start32, true, i64Scalar)
			eid64 := b.ExtI(eid32, true, i64Scalar)

			xBase := b.OffsetPtrOf(inElem, xRootPtr, b.BinaryI("muli", start64, kI64, i64Scalar), nil)
			outBase := b.OffsetPtrOf(outElem, outRootPtr, b.BinaryI("muli", start64, nI64, i64Scalar), nil)
			wBase := b.OffsetPtrOf(inElem, wRootPtr, b.BinaryI("muli", eid64, wExpertElems, i64Scalar), nil)
			if xTMA {
				xBase = b.AssumeDivBy(xBase, 16, ptrOf(inElem))
			}
			if outTMA {
				outBase = b.AssumeDivBy(outBase, 16, ptrOf(outElem))
			}
			if wTMA {
				wBase = b.AssumeDivBy(wBase, 16, ptrOf(inElem))
			}

			tvX := &tileir.TensorViewType{Shape: xShape, Strides: xStrides, ElementType: inElem}
			pvX := &tileir.PartitionViewType{TileShape: xTile, View: tvX, Padding: tileir.PadZero}
			pviewX := b.MakePartitionView(b.MakeTensorView(xBase, tvX, []string{mBound}), pvX)

			tvW := &tileir.TensorViewType{Shape: wShape, Strides: wStrides, ElementType: inElem}
			pvW := &tileir.PartitionViewType{TileShape: wTile, View: tvW, Padding: tileir.PadZero}
			pviewW := b.MakePartitionView(b.MakeTensorView(wBase, tvW, nil), pvW)

			tvOut := &tileir.TensorViewType{Shape: outShape, Strides: outStrides, ElementType: outElem}
			pvOut := &tileir.PartitionViewType{TileShape: outTile, View: tvOut, Padding: tileir.PadZero}
			pviewOut := b.MakePartitionView(b.MakeTensorView(outBase, tvOut, []string{mBound}), pvOut)

			var pviewSX, pviewSW string
			var pvSX, pvSW *tileir.PartitionViewType
			if isScaled {
				sxBase := b.OffsetPtrOf(scaleElem, sxRootPtr, b.BinaryI("muli", start64, ksStride64, i64Scalar), nil)
				swBase := b.OffsetPtrOf(scaleElem, swRootPtr, b.BinaryI("muli", eid64, swExpertElems64, i64Scalar), nil)
				if sxTMA {
					sxBase = b.AssumeDivBy(sxBase, 16, ptrOf(scaleElem))
				}
				if swTMA {
					swBase = b.AssumeDivBy(swBase, 16, ptrOf(scaleElem))
				}

				tvSX := &tileir.TensorViewType{Shape: sxShape, Strides: sxStrides, ElementType: scaleElem}
				pvSX = &tileir.PartitionViewType{TileShape: sxTile, View: tvSX, Padding: tileir.PadZero}
				pviewSX = b.MakePartitionView(b.MakeTensorView(sxBase, tvSX, []string{mBound}), pvSX)

				tvSW := &tileir.TensorViewType{Shape: swShape, Strides: swStrides, ElementType: scaleElem}
				pvSW = &tileir.PartitionViewType{TileShape: swTile, View: tvSW, Padding: tileir.PadZero}
				pviewSW = b.MakePartitionView(b.MakeTensorView(swBase, tvSW, nil), pvSW)
			}

			// Runtime-opaque K upper bound (start32 >= 0 => min(start32, 0) == 0)
			// prevents tileiras from statically unrolling the K-loop into register spills.
			kHiDyn := b.BinaryI("addi", kHi, b.MinI(start32, zero32, true, i32Scalar), i32Scalar)

			// Loop over M-tiles of this expert's assigned tokens.
			mOut := b.ForRange(zero32, mBound, bmScalar, i32Scalar, false, []string{t}, []tileir.Type{tileir.Token}, func(m0 string, mCarried []string) {
				mTile := b.DivI(m0, bmScalar, false, i32Scalar)
				acc0 := b.ConstF32("acc0", 0, []int64{bm, bn})
				kOut := b.ForRange(zero32, kHiDyn, bkScalar, i32Scalar, false, []string{acc0, mCarried[0]}, []tileir.Type{f32MN, tileir.Token}, func(k0 string, kCarried []string) {
					kTile := b.DivI(k0, bkScalar, false, i32Scalar)
					ktIn := kCarried[1]
					x2d, tX := m5LoadView(&b, pviewX, pvX, []string{mTile, kTile}, ktIn, xLoadAttrs)
					var w2d, tW string
					if g.TransposeW {
						var wRaw string
						wRaw, tW = m5LoadView(&b, pviewW, pvW, []string{by, kTile}, ktIn, wLoadAttrs)
						w2d = b.Permute(wRaw, []int{1, 0}, tileir.NewTile([]int64{bk, bn}, inElem))
					} else {
						w2d, tW = m5LoadView(&b, pviewW, pvW, []string{kTile, by}, ktIn, wLoadAttrs)
					}
					if isScaled {
						sx2d, tSX := m5LoadView(&b, pviewSX, pvSX, []string{mTile, kTile}, ktIn, sxLoadAttrs)
						var sw2d, tSW string
						if g.TransposeW {
							var swRaw string
							swRaw, tSW = m5LoadView(&b, pviewSW, pvSW, []string{by, kTile}, ktIn, swLoadAttrs)
							sw2d = b.Permute(swRaw, []int{1, 0}, tileir.NewTile([]int64{bks, bn}, scaleElem))
						} else {
							sw2d, tSW = m5LoadView(&b, pviewSW, pvSW, []string{kTile, by}, ktIn, swLoadAttrs)
						}
						kt := b.JoinTokens(tX, tW, tSX, tSW)
						nextAcc := b.MmaFScaled(x2d, w2d, kCarried[0], sx2d, sw2d, f32MN)
						b.Continue(nextAcc, kt)
						return
					}
					kt := b.JoinTokens(tX, tW)
					nextAcc := b.MmaF(x2d, w2d, kCarried[0], f32MN)
					b.Continue(nextAcc, kt)
				})
				acc, mt := kOut[0], kOut[1]
				outVal := acc
				if outElem.Kind() != tileir.KindFloat32 {
					outVal = b.FToF(acc, outMN)
				}
				mt = b.StoreView(pviewOut, outVal, []string{mTile, by}, mt)
				b.Continue(mt)
			})
			b.Yield(mOut[0])
		}, func() {
			b.Yield(t)
		})
		b.Continue(branch[0])
	})
	_ = eOut[0]
	b.Return()

	mod := &tileir.Module{
		Name: g.Name + "_module",
		Functions: []*tileir.Function{{
			Name:       g.Name,
			Entry:      true,
			Params:     params,
			Operations: b.Ops(),
		}},
	}
	if err := mod.CheckOpTable(); err != nil {
		return nil, fmt.Errorf("tileirlower: grouped_matmul %s: %w", g.Name, err)
	}
	return mod, nil
}

// RefAddRMSNormProjBF16 computes the unfused CPU reference for add_rmsnorm -> proj
// on BF16 inputs, respecting sumPrec (SumPrecisionBF16 vs SumPrecisionFP32).
func RefAddRMSNormProjBF16(
	xBits, resBits, normWBits, projWBits []uint16,
	m, n, k int,
	eps float32,
	sumPrec egraph.RMSNormSumPrecision,
	transposeW bool,
) (outF64 []float64, resOutBits []uint16) {
	if sumPrec == "" {
		sumPrec = egraph.SumPrecisionBF16
	}
	normBits := make([]uint16, m*k)
	resOutBits = make([]uint16, m*k)

	for r := range m {
		sRow := make([]float32, k)
		var sumSq float64
		for l := range k {
			xv := cuda.BF16frombits(xBits[r*k+l])
			rv := cuda.BF16frombits(resBits[r*k+l])
			sum := xv + rv
			if sumPrec == egraph.SumPrecisionBF16 {
				sb := cuda.BF16bits(sum)
				resOutBits[r*k+l] = sb
				sum = cuda.BF16frombits(sb)
			} else {
				resOutBits[r*k+l] = cuda.BF16bits(sum)
			}
			sRow[l] = sum
			sumSq += float64(sum) * float64(sum)
		}
		invRMS := float32(1.0 / math.Sqrt(sumSq/float64(k)+float64(eps)))
		for l := range k {
			nw := cuda.BF16frombits(normWBits[l])
			normBits[r*k+l] = cuda.BF16bits(sRow[l] * invRMS * nw)
		}
	}

	outF64 = make([]float64, m*n)
	for r := range m {
		for c := range n {
			var acc float64
			for l := range k {
				av := float64(cuda.BF16frombits(normBits[r*k+l]))
				var bv float64
				if transposeW {
					bv = float64(cuda.BF16frombits(projWBits[c*k+l]))
				} else {
					bv = float64(cuda.BF16frombits(projWBits[l*n+c]))
				}
				acc += av * bv
			}
			outF64[r*n+c] = acc
		}
	}
	return outF64, resOutBits
}

// RefGateUpSwiGLUBF16 computes the unfused CPU reference for
// silu(X @ WGate) * (X @ WUp) on BF16 inputs.
func RefGateUpSwiGLUBF16(xBits, wgBits, wuBits []uint16, m, n, k int, transposeW bool) []float64 {
	out := make([]float64, m*n)
	for r := range m {
		for c := range n {
			var gate, up float64
			for l := range k {
				av := float64(cuda.BF16frombits(xBits[r*k+l]))
				var gv, uv float64
				if transposeW {
					gv = float64(cuda.BF16frombits(wgBits[c*k+l]))
					uv = float64(cuda.BF16frombits(wuBits[c*k+l]))
				} else {
					gv = float64(cuda.BF16frombits(wgBits[l*n+c]))
					uv = float64(cuda.BF16frombits(wuBits[l*n+c]))
				}
				gate += av * gv
				up += av * uv
			}
			silu := gate / (1.0 + math.Exp(-gate))
			out[r*n+c] = silu * up
		}
	}
	return out
}

// RefGroupedMatmulBF16 computes the unfused CPU reference for BF16 grouped_matmul.
func RefGroupedMatmulBF16(xBits, wBits []uint16, offsets, ids []int32, totalTokens, n, k int, transposeW bool) []float64 {
	out := make([]float64, totalTokens*n)
	for e := range ids {
		start := int(offsets[e])
		end := int(offsets[e+1])
		eid := int(ids[e])
		wOff := eid * n * k
		for r := start; r < end; r++ {
			for c := range n {
				var acc float64
				for l := range k {
					av := float64(cuda.BF16frombits(xBits[r*k+l]))
					var bv float64
					if transposeW {
						bv = float64(cuda.BF16frombits(wBits[wOff+c*k+l]))
					} else {
						bv = float64(cuda.BF16frombits(wBits[wOff+l*n+c]))
					}
					acc += av * bv
				}
				out[r*n+c] = acc
			}
		}
	}
	return out
}

// RefGroupedMatmulMXFP8 computes the unfused CPU reference for MXFP8 grouped_matmul.
func RefGroupedMatmulMXFP8(x, w, sx, sw []uint8, offsets, ids []int32, totalTokens, n, k int, transposeW bool) []float64 {
	const blk = 32
	ks := k / blk
	ksStride := AlignScaleStride(ks)
	nStride := AlignScaleStride(n)
	out := make([]float64, totalTokens*n)
	for e := range ids {
		start := int(offsets[e])
		end := int(offsets[e+1])
		eid := int(ids[e])
		wOff := eid * n * k
		var swOff int
		if transposeW {
			swOff = eid * n * ksStride
		} else {
			swOff = eid * ks * nStride
		}
		for r := start; r < end; r++ {
			for c := range n {
				var acc float64
				for l := range k {
					kb := l / blk
					av := float64(cuda.E4M3frombits(x[r*k+l])) * float64(cuda.E8M0frombits(sx[r*ksStride+kb]))
					var bv float64
					if transposeW {
						bv = float64(cuda.E4M3frombits(w[wOff+c*k+l])) * float64(cuda.E8M0frombits(sw[swOff+c*ksStride+kb]))
					} else {
						bv = float64(cuda.E4M3frombits(w[wOff+l*n+c])) * float64(cuda.E8M0frombits(sw[swOff+kb*nStride+c]))
					}
					acc += av * bv
				}
				out[r*n+c] = acc
			}
		}
	}
	return out
}
