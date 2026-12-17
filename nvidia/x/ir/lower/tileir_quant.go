package lower

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
)

// QuantizeUE8M0 encodes a block scale factor into a UE8M0 biased exponent byte
// strictly within [1, 254] (0x01..0xFE). Non-positive or subnormal inputs clamp
// to 1 (never 0); NaN, +Inf, and >= 2^127 clamp to 254 (0xFE, 2^127), which is
// confirmed non-zero on GB300 silicon and must never be flushed to zero.
func QuantizeUE8M0(scale float32) uint8 {
	if math.IsNaN(float64(scale)) || math.IsInf(float64(scale), 1) {
		return 0xFE
	}
	if scale <= 0 {
		return 1
	}
	return egraph.ClampUE8M0Exponent(ToUE8M0(scale))
}

// LowerQuantize lowers an explicit (quantize x) expression carrying a
// [egraph.ScaleSpec] to a Tile IR module converting n FP32 elements to the
// target data dtype (BF16, E4M3, E5M2, or F16).
func LowerQuantize(expr *egraph.Expr, name string, n int) (*tileir.Module, error) {
	q, err := egraph.ParseQuantize(expr)
	if err != nil {
		return nil, fmt.Errorf("tileirlower: %w", err)
	}
	if q.Spec.IsScaled() {
		return nil, unsupported(name, "ScaleSpec.ScaleDType", "block-scaled quantize %v requires explicit scale output buffer", q.Spec.ScaleDType)
	}
	dstElem, err := egraphDataTileIRType(q.Spec.DataDType)
	if err != nil {
		return nil, unsupported(name, "ScaleSpec.DataDType", "%v", err)
	}
	if name == "" {
		name = "quantize_" + q.Spec.DataDType.String()
	}
	return lowerElementCast(name, n, tileir.Float32, dstElem)
}

// LowerDequantize lowers an explicit (dequantize x) expression carrying a
// [egraph.ScaleSpec] to a Tile IR module converting n elements from the source
// data dtype (BF16, E4M3, E5M2, or F16) to FP32.
func LowerDequantize(expr *egraph.Expr, name string, n int) (*tileir.Module, error) {
	dq, err := egraph.ParseDequantize(expr)
	if err != nil {
		return nil, fmt.Errorf("tileirlower: %w", err)
	}
	if dq.Spec.IsScaled() {
		return nil, unsupported(name, "ScaleSpec.ScaleDType", "block-scaled dequantize %v requires explicit scale input buffer", dq.Spec.ScaleDType)
	}
	srcElem, err := egraphDataTileIRType(dq.Spec.DataDType)
	if err != nil {
		return nil, unsupported(name, "ScaleSpec.DataDType", "%v", err)
	}
	if name == "" {
		name = "dequantize_" + dq.Spec.DataDType.String()
	}
	return lowerElementCast(name, n, srcElem, tileir.Float32)
}

func egraphDataTileIRType(dt egraph.DType) (tileir.Type, error) {
	ld := FromEGraphDType(dt)
	ty, ok := ld.TileIRType()
	if !ok || ld.IsUnsignedScale() || ld == U8 || ld == I32 || ld == I64 {
		return nil, fmt.Errorf("unsupported cast dtype %v", dt)
	}
	return ty, nil
}

func lowerElementCast(name string, n int, srcElem, dstElem tileir.Type) (*tileir.Module, error) {
	if n < 1 {
		return nil, unsupported(name, "n", "length %d must be positive", n)
	}
	w := int64(1)
	for w < int64(n) && w < maxLanes {
		w <<= 1
	}
	wide := []int64{w}
	i64Scalar := tileir.NewTile(nil, tileir.Int64)
	i64w := tileir.NewTile(wide, tileir.Int64)
	i1w := tileir.NewTile(wide, tileir.Int1)

	var b tilebuild.Builder
	params := []*tileir.Param{
		tilebuild.Param("%X", tileir.NewTile(nil, tileir.NewPointer(srcElem))),
		tilebuild.Param("%Out", tileir.NewTile(nil, tileir.NewPointer(dstElem))),
	}
	tok := b.MakeToken()
	iotaW := b.Iota(w)
	nWide := b.ConstI64("n", int64(n), wide)
	zeroIdx := b.ConstI64("zero", 0, wide)
	pad := constZeroOf(&b, srcElem, wide)

	emitTile := func(lanes, tok string) string {
		valid := b.Name("valid")
		b.Emit([]string{valid}, "cmpi", []string{lanes, nWide}, "{comparison_predicate = less_than, signedness = unsigned}", i1w)
		safe := b.Select(valid, lanes, zeroIdx, i64w)
		pIn := b.OffsetPtrOf(srcElem, "%X", safe, wide)
		val, tok := b.LoadMaskedOf(srcElem, pIn, valid, pad, tok, wide)
		if srcElem.Kind() != dstElem.Kind() {
			val = b.ConvertFloat(val, srcElem, dstElem, wide)
		}
		pOut := b.OffsetPtrOf(dstElem, "%Out", safe, wide)
		return b.StoreMasked(pOut, val, valid, tok)
	}

	if int64(n) <= w {
		tok = emitTile(iotaW, tok)
	} else {
		lo := b.ConstI64("lo", 0, nil)
		hi := b.ConstI64("hi", int64(n), nil)
		step := b.ConstI64("step", w, nil)
		out := b.ForRange(lo, hi, step, i64Scalar, false, []string{tok}, []tileir.Type{tileir.Token}, func(iv string, carried []string) {
			start1 := b.Reshape(iv, i64x1)
			lanes := b.BinaryI("addi", iotaW, b.Broadcast(start1, i64w), i64w)
			nextTok := emitTile(lanes, carried[0])
			b.Continue(nextTok)
		})
		tok = out[0]
	}
	_ = tok
	b.Return()

	mod := &tileir.Module{
		Name: name + "_module",
		Functions: []*tileir.Function{{
			Name:       name,
			Entry:      true,
			Params:     params,
			Operations: b.Ops(),
		}},
	}
	if err := mod.CheckOpTable(); err != nil {
		return nil, fmt.Errorf("tileirlower: %s: %w", name, err)
	}
	return mod, nil
}
