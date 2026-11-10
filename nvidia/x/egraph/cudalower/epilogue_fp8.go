package cudalower

import (
	"fmt"
	"strconv"

	"github.com/tmc/lib/nvidia/x/egraph"
)

// fp8Quant are the values that quantize vector y to float8_e4m3fn with one
// scale per row, as llama-infer's serve.cu does: q = y·448/m and
// scale = m/448, where m = max(amax(y), 1e-12).
func fp8Quant(y string) []RowValue {
	return []RowValue{
		{Name: "amax", Reduce: "max", Body: MustLambda("(abs $0)"), Args: []string{y}},
		{Name: "m", Body: MustLambda("(max $0 1e-12)"), Args: []string{"amax"}},
		{Name: "q", Body: MustLambda("(mul $0 (div 448 $1))"), Args: []string{y, "m"}},
		{Name: "s", Body: MustLambda("(mul $0 (div 1 448))"), Args: []string{"m"}},
	}
}

func fp8Outputs() []RowTensor {
	return []RowTensor{
		{Name: "out", DType: E4M3, Kind: RowData, Value: "q"},
		{Name: "scale", DType: F32, Kind: RowScalar, Value: "s"},
	}
}

// AddRMSNormFP8 returns the row kernel for quant_fp8(rmsnorm(x + res, w, eps))
// over rows of d values. It writes the sum to x_out, the normalized row
// quantized to float8_e4m3fn to out, and the row's dequantization scale to
// scale. Its inputs are x and res (F32 rows) and w (a BF16 column vector).
//
// With dequant, res is the unscaled output of an FP8 GEMM and the sum is
// x + res·res_x_scale·res_w_scale, with res_x_scale an F32 row scalar and
// res_w_scale an F32 column vector.
//
// The kernel evaluates each value in the order ServeRMSNormFP8 in
// examples/llama-infer/serve.cu does; only the order of the two reductions
// differs. On targets with thread-block clusters (sm_90 and later), set
// Cluster to split each row over 8 CTAs when there are few rows (see
// [RowKernel.Launch]).
func AddRMSNormFP8(name string, d int, eps float32, dequant bool) (RowKernel, error) {
	if !(eps > 0) {
		return RowKernel{}, fmt.Errorf("add rmsnorm fp8 %s: eps %g is not positive", name, eps)
	}
	k := RowKernel{Name: name, D: d}
	k.Inputs = []RowTensor{
		{Name: "x", DType: F32, Kind: RowData},
		{Name: "res", DType: F32, Kind: RowData},
	}
	sum := RowValue{Name: "h", Body: MustLambda("(add $0 $1)"), Args: []string{"x", "res"}}
	if dequant {
		k.Inputs = append(k.Inputs,
			RowTensor{Name: "res_x_scale", DType: F32, Kind: RowScalar},
			RowTensor{Name: "res_w_scale", DType: F32, Kind: ColVector})
		sum = RowValue{Name: "h", Body: MustLambda("(add $0 (mul (mul $1 $2) $3))"), Args: []string{"x", "res", "res_x_scale", "res_w_scale"}}
	}
	k.Inputs = append(k.Inputs, RowTensor{Name: "w", DType: BF16, Kind: ColVector})
	k.Values = append([]RowValue{
		sum,
		{Name: "ss", Reduce: "sum", Body: MustLambda("(mul $0 $0)"), Args: []string{"h"}},
		{Name: "rs", Body: MustLambda(fmt.Sprintf("(rsqrt (add (div $0 %d) %s))", d, strconv.FormatFloat(float64(eps), 'g', -1, 32))), Args: []string{"ss"}},
		{Name: "y", Body: MustLambda("(mul $0 (mul $1 $2))"), Args: []string{"h", "rs", "w"}},
	}, fp8Quant("y")...)
	k.Outputs = append([]RowTensor{{Name: "x_out", DType: F32, Kind: RowData, Value: "h"}}, fp8Outputs()...)
	if _, err := k.check(); err != nil {
		return RowKernel{}, fmt.Errorf("add rmsnorm fp8: %w", err)
	}
	return k, nil
}

// SwiGLUFP8 returns the row kernel for quant_fp8(swiglu(gu)) over rows of
// inter values. Row r of gu (F32) holds inter gate values then inter up
// values; the kernel writes silu(gate)·up quantized to float8_e4m3fn to out
// and the row's dequantization scale to scale.
//
// With dequant, gu is the unscaled output of an FP8 GEMM: gate and up column c
// are first multiplied by x_scale[r] (an F32 row scalar) and by w_scale[c]
// and w_scale[inter+c] (an F32 vector of 2·inter values).
//
// The kernel evaluates each value in the order ServeSwiGLUFP8 in
// examples/llama-infer/serve.cu does; only the order of the reduction
// differs. As for [AddRMSNormFP8], Cluster splits few rows over 8 CTAs.
func SwiGLUFP8(name string, inter int, dequant bool) (RowKernel, error) {
	k := RowKernel{Name: name, D: inter}
	k.Inputs = []RowTensor{
		{Name: "gate", Buffer: "gu", DType: F32, Kind: RowData, GroupStride: 2 * inter},
		{Name: "up", Buffer: "gu", DType: F32, Kind: RowData, Offset: inter, GroupStride: 2 * inter},
	}
	g, u := "gate", "up"
	if dequant {
		k.Inputs = append(k.Inputs,
			RowTensor{Name: "x_scale", DType: F32, Kind: RowScalar},
			RowTensor{Name: "w_gate", Buffer: "w_scale", DType: F32, Kind: ColVector},
			RowTensor{Name: "w_up", Buffer: "w_scale", DType: F32, Kind: ColVector, Offset: inter})
		k.Values = []RowValue{
			{Name: "gx", Body: MustLambda("(mul $0 (mul $1 $2))"), Args: []string{"gate", "x_scale", "w_gate"}},
			{Name: "ux", Body: MustLambda("(mul $0 (mul $1 $2))"), Args: []string{"up", "x_scale", "w_up"}},
		}
		g, u = "gx", "ux"
	}
	k.Values = append(k.Values, RowValue{Name: "y", Body: MustLambda("(mul (div $0 (add 1 (exp (neg $0)))) $1)"), Args: []string{g, u}})
	k.Values = append(k.Values, fp8Quant("y")...)
	k.Outputs = fp8Outputs()
	if _, err := k.check(); err != nil {
		return RowKernel{}, fmt.Errorf("swiglu fp8: %w", err)
	}
	return k, nil
}

// LowerFP8Epilogue returns the row kernel for a term extracted after
// [egraph.EpilogueFP8Rules]: (fused_add_rmsnorm_fp8 h r w eps), lowered by
// [AddRMSNormFP8] over rows of d values, or (fused_swiglu_fp8 gu), lowered by
// [SwiGLUFP8] with inter = d. eps must be a numeric leaf.
func LowerFP8Epilogue(e *egraph.Expr, name string, d int) (RowKernel, error) {
	if e == nil {
		return RowKernel{}, fmt.Errorf("lower fp8 epilogue %s: nil term", name)
	}
	switch e.Op {
	case "fused_add_rmsnorm_fp8":
		if len(e.Children) != 4 {
			return RowKernel{}, fmt.Errorf("lower fp8 epilogue %s: %s has %d operands, want 4", name, e.Op, len(e.Children))
		}
		eps, err := leafFloat(e.Children[3])
		if err != nil {
			return RowKernel{}, fmt.Errorf("lower fp8 epilogue %s: eps: %w", name, err)
		}
		return AddRMSNormFP8(name, d, eps, false)
	case "fused_swiglu_fp8":
		if len(e.Children) != 1 {
			return RowKernel{}, fmt.Errorf("lower fp8 epilogue %s: %s has %d operands, want 1", name, e.Op, len(e.Children))
		}
		return SwiGLUFP8(name, d, false)
	}
	return RowKernel{}, fmt.Errorf("lower fp8 epilogue %s: no row kernel for %q", name, e.Op)
}

func leafFloat(e *egraph.Expr) (float32, error) {
	if len(e.Children) != 0 {
		return 0, fmt.Errorf("%s is not a leaf", e)
	}
	switch v := e.Data.(type) {
	case float32:
		return v, nil
	case float64:
		return float32(v), nil
	}
	f, err := strconv.ParseFloat(e.Op, 32)
	if err != nil {
		return 0, fmt.Errorf("%q is not a number", e.Op)
	}
	return float32(f), nil
}
