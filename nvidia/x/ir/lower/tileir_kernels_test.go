package lower

import (
	"errors"
	"fmt"
	"os"
	"testing"

	cudahostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
)

// skipNoCompiler skips t if err reports that cudahostemu found no C++
// compiler, so the CUDA side of VerifyTileIR did not run. When the CI
// environment variable is set it fails t instead: a CI run that skipped
// every VerifyTileIR checked nothing.
func skipNoCompiler(t testing.TB, err error) {
	t.Helper()
	if !errors.Is(err, cudahostemu.ErrNoCompiler) {
		return
	}
	if os.Getenv("CI") != "" {
		t.Fatalf("CI is set and cudahostemu has no C++ compiler, so VerifyTileIR cannot run: %v", err)
		return
	}
	t.Skipf("cudahostemu has no C++ compiler; VerifyTileIR did not run: %v", err)
}

// rmsNormKernel returns an RMSNorm row kernel of width d:
//
//	out[m, c] = x[m, c] * rsqrt(mean(x[m, :]^2) + eps) * weight[c]
func rmsNormKernel(name string, d int, eps float32) RowKernel {
	return RowKernel{
		Name: name,
		D:    d,
		Inputs: []RowTensor{
			{Name: "x", DType: F32, Kind: RowData},
			{Name: "weight", DType: F32, Kind: ColVector},
		},
		Values: []RowValue{
			{Name: "ss", Reduce: "sum", Body: MustLambda("(mul $0 $0)"), Args: []string{"x"}},
			{Name: "y", Body: normBody(d, eps), Args: []string{"x", "ss", "weight"}},
		},
		Outputs: []RowTensor{{Name: "out", DType: F32, Kind: RowData, Value: "y"}},
	}
}

// residualRMSNormKernel returns a fused residual add and RMSNorm:
//
//	h[m, c]   = x[m, c] + residual[m, c]
//	out[m, c] = h[m, c] * rsqrt(mean(h[m, :]^2) + eps) * weight[c]
func residualRMSNormKernel(name string, d int, eps float32) RowKernel {
	return RowKernel{
		Name: name,
		D:    d,
		Inputs: []RowTensor{
			{Name: "x", DType: F32, Kind: RowData},
			{Name: "residual", DType: F32, Kind: RowData},
			{Name: "weight", DType: F32, Kind: ColVector},
		},
		Values: []RowValue{
			{Name: "h", Body: MustLambda("(add $0 $1)"), Args: []string{"x", "residual"}},
			{Name: "ss", Reduce: "sum", Body: MustLambda("(mul $0 $0)"), Args: []string{"h"}},
			{Name: "y", Body: normBody(d, eps), Args: []string{"h", "ss", "weight"}},
		},
		Outputs: []RowTensor{{Name: "out", DType: F32, Kind: RowData, Value: "y"}},
	}
}

// swiGLUKernel returns an elementwise SwiGLU:
//
//	out[m, c] = silu(gate[m, c]) * up[m, c]
func swiGLUKernel(name string, d int) RowKernel {
	return RowKernel{
		Name: name,
		D:    d,
		Inputs: []RowTensor{
			{Name: "gate", DType: F32, Kind: RowData},
			{Name: "up", DType: F32, Kind: RowData},
		},
		Values: []RowValue{
			{Name: "y", Body: MustLambda("(mul (silu $0) $1)"), Args: []string{"gate", "up"}},
		},
		Outputs: []RowTensor{{Name: "out", DType: F32, Kind: RowData, Value: "y"}},
	}
}

func normBody(d int, eps float32) Lambda {
	return MustLambda(fmt.Sprintf("(mul (mul $0 (rsqrt (add (div $1 %d) %.9g))) $2)", d, eps))
}

// rowKernel returns k as a plan kernel over rows rows.
func rowKernel(k RowKernel, rows int) PlanKernel {
	return PlanKernel{Row: &k, Rows: rows}
}
