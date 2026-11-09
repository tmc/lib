package hoppertileir

import (
	"errors"
	"fmt"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/egraph/hopper"
)

// skipNoCompiler skips t if err reports that cudahostemu found no C++
// compiler, so the CUDA side of Verify did not run. When the CI
// environment variable is set it fails t instead: a CI run that skipped
// every Verify checked nothing.
func skipNoCompiler(t testing.TB, err error) {
	t.Helper()
	if !errors.Is(err, cudahostemu.ErrNoCompiler) {
		return
	}
	if os.Getenv("CI") != "" {
		t.Fatalf("CI is set and cudahostemu has no C++ compiler, so Verify cannot run: %v", err)
		return
	}
	t.Skipf("cudahostemu has no C++ compiler; Verify did not run: %v", err)
}

// rmsNormKernel returns an RMSNorm row kernel of width d:
//
//	out[m, c] = x[m, c] * rsqrt(mean(x[m, :]^2) + eps) * weight[c]
func rmsNormKernel(name string, d int, eps float32) hopper.RowKernel {
	return hopper.RowKernel{
		Name: name,
		D:    d,
		Inputs: []hopper.RowTensor{
			{Name: "x", DType: hopper.F32, Kind: hopper.RowData},
			{Name: "weight", DType: hopper.F32, Kind: hopper.ColVector},
		},
		Values: []hopper.RowValue{
			{Name: "ss", Reduce: "sum", Body: hopper.MustLambda("(mul $0 $0)"), Args: []string{"x"}},
			{Name: "y", Body: normBody(d, eps), Args: []string{"x", "ss", "weight"}},
		},
		Outputs: []hopper.RowTensor{{Name: "out", DType: hopper.F32, Kind: hopper.RowData, Value: "y"}},
	}
}

// residualRMSNormKernel returns a fused residual add and RMSNorm:
//
//	h[m, c]   = x[m, c] + residual[m, c]
//	out[m, c] = h[m, c] * rsqrt(mean(h[m, :]^2) + eps) * weight[c]
func residualRMSNormKernel(name string, d int, eps float32) hopper.RowKernel {
	return hopper.RowKernel{
		Name: name,
		D:    d,
		Inputs: []hopper.RowTensor{
			{Name: "x", DType: hopper.F32, Kind: hopper.RowData},
			{Name: "residual", DType: hopper.F32, Kind: hopper.RowData},
			{Name: "weight", DType: hopper.F32, Kind: hopper.ColVector},
		},
		Values: []hopper.RowValue{
			{Name: "h", Body: hopper.MustLambda("(add $0 $1)"), Args: []string{"x", "residual"}},
			{Name: "ss", Reduce: "sum", Body: hopper.MustLambda("(mul $0 $0)"), Args: []string{"h"}},
			{Name: "y", Body: normBody(d, eps), Args: []string{"h", "ss", "weight"}},
		},
		Outputs: []hopper.RowTensor{{Name: "out", DType: hopper.F32, Kind: hopper.RowData, Value: "y"}},
	}
}

// swiGLUKernel returns an elementwise SwiGLU:
//
//	out[m, c] = silu(gate[m, c]) * up[m, c]
func swiGLUKernel(name string, d int) hopper.RowKernel {
	return hopper.RowKernel{
		Name: name,
		D:    d,
		Inputs: []hopper.RowTensor{
			{Name: "gate", DType: hopper.F32, Kind: hopper.RowData},
			{Name: "up", DType: hopper.F32, Kind: hopper.RowData},
		},
		Values: []hopper.RowValue{
			{Name: "y", Body: hopper.MustLambda("(mul (silu $0) $1)"), Args: []string{"gate", "up"}},
		},
		Outputs: []hopper.RowTensor{{Name: "out", DType: hopper.F32, Kind: hopper.RowData, Value: "y"}},
	}
}

func normBody(d int, eps float32) hopper.Lambda {
	return hopper.MustLambda(fmt.Sprintf("(mul (mul $0 (rsqrt (add (div $1 %d) %.9g))) $2)", d, eps))
}

// rowKernel returns k as a plan kernel over rows rows.
func rowKernel(k hopper.RowKernel, rows int) hopper.PlanKernel {
	return hopper.PlanKernel{Row: &k, Rows: rows}
}
