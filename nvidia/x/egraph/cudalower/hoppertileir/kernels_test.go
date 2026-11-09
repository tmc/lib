package hoppertileir

import (
	"errors"
	"fmt"
	"os"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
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
func rmsNormKernel(name string, d int, eps float32) cudalower.RowKernel {
	return cudalower.RowKernel{
		Name: name,
		D:    d,
		Inputs: []cudalower.RowTensor{
			{Name: "x", DType: cudalower.F32, Kind: cudalower.RowData},
			{Name: "weight", DType: cudalower.F32, Kind: cudalower.ColVector},
		},
		Values: []cudalower.RowValue{
			{Name: "ss", Reduce: "sum", Body: cudalower.MustLambda("(mul $0 $0)"), Args: []string{"x"}},
			{Name: "y", Body: normBody(d, eps), Args: []string{"x", "ss", "weight"}},
		},
		Outputs: []cudalower.RowTensor{{Name: "out", DType: cudalower.F32, Kind: cudalower.RowData, Value: "y"}},
	}
}

// residualRMSNormKernel returns a fused residual add and RMSNorm:
//
//	h[m, c]   = x[m, c] + residual[m, c]
//	out[m, c] = h[m, c] * rsqrt(mean(h[m, :]^2) + eps) * weight[c]
func residualRMSNormKernel(name string, d int, eps float32) cudalower.RowKernel {
	return cudalower.RowKernel{
		Name: name,
		D:    d,
		Inputs: []cudalower.RowTensor{
			{Name: "x", DType: cudalower.F32, Kind: cudalower.RowData},
			{Name: "residual", DType: cudalower.F32, Kind: cudalower.RowData},
			{Name: "weight", DType: cudalower.F32, Kind: cudalower.ColVector},
		},
		Values: []cudalower.RowValue{
			{Name: "h", Body: cudalower.MustLambda("(add $0 $1)"), Args: []string{"x", "residual"}},
			{Name: "ss", Reduce: "sum", Body: cudalower.MustLambda("(mul $0 $0)"), Args: []string{"h"}},
			{Name: "y", Body: normBody(d, eps), Args: []string{"h", "ss", "weight"}},
		},
		Outputs: []cudalower.RowTensor{{Name: "out", DType: cudalower.F32, Kind: cudalower.RowData, Value: "y"}},
	}
}

// swiGLUKernel returns an elementwise SwiGLU:
//
//	out[m, c] = silu(gate[m, c]) * up[m, c]
func swiGLUKernel(name string, d int) cudalower.RowKernel {
	return cudalower.RowKernel{
		Name: name,
		D:    d,
		Inputs: []cudalower.RowTensor{
			{Name: "gate", DType: cudalower.F32, Kind: cudalower.RowData},
			{Name: "up", DType: cudalower.F32, Kind: cudalower.RowData},
		},
		Values: []cudalower.RowValue{
			{Name: "y", Body: cudalower.MustLambda("(mul (silu $0) $1)"), Args: []string{"gate", "up"}},
		},
		Outputs: []cudalower.RowTensor{{Name: "out", DType: cudalower.F32, Kind: cudalower.RowData, Value: "y"}},
	}
}

func normBody(d int, eps float32) cudalower.Lambda {
	return cudalower.MustLambda(fmt.Sprintf("(mul (mul $0 (rsqrt (add (div $1 %d) %.9g))) $2)", d, eps))
}

// rowKernel returns k as a plan kernel over rows rows.
func rowKernel(k cudalower.RowKernel, rows int) cudalower.PlanKernel {
	return cudalower.PlanKernel{Row: &k, Rows: rows}
}
