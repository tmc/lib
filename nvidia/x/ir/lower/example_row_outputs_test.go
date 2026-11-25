package lower_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/ir/lower"
)

func ExampleBuilder_ResidualRMSNormOutputs() {
	b := lower.NewBuilder()
	x := b.Input("x", lower.BF16, 2, 64)
	residual := b.Input("residual", lower.BF16, 2, 64)
	weight := b.Input("weight", lower.BF16, 64)
	root := b.ResidualRMSNormOutputs(x, residual, weight, 64, 1e-5, lower.BF16)

	expr, err := lower.Optimize(b.G, root)
	if err != nil {
		panic(err)
	}
	plan, err := lower.Compile(expr, "res_norm", lower.BF16)
	if err != nil {
		panic(err)
	}
	fmt.Println("kernels:", len(plan.Kernels))
	for _, out := range plan.AllOutputs() {
		fmt.Printf("output: %s %v %v\n", out.Name, out.DType, out.Shape)
	}
	// Output:
	// kernels: 1
	// output: residual_out bf16 [2 64]
	// output: norm_out bf16 [2 64]
}

func ExampleBuilder_DualResidualRMSNormOutputs() {
	b := lower.NewBuilder()
	sub := b.Input("sub", lower.BF16, 2, 64)
	residual := b.Input("residual", lower.BF16, 2, 64)
	wPost := b.Input("w_post", lower.BF16, 64)
	wNext := b.Input("w_next", lower.BF16, 64)
	root := b.DualResidualRMSNormOutputs(sub, residual, wPost, wNext, 64, 1e-5, 1e-5, lower.BF16)

	expr, err := lower.Optimize(b.G, root)
	if err != nil {
		panic(err)
	}
	plan, err := lower.CompileWithOptions(expr, "dual_res_norm", lower.BF16, lower.CompileOptions{
		SumPrecision:   lower.SumPrecisionBF16,
		ReductionOrder: lower.RowOrderFlashInfer0618,
	})
	if err != nil {
		panic(err)
	}
	fmt.Println("kernels:", len(plan.Kernels))
	fmt.Println("fi0618:", plan.Kernels[0].Row.ReductionOrder == lower.RowOrderFlashInfer0618)
	// Output:
	// kernels: 1
	// fi0618: true
}

func ExampleCompileWithOptions() {
	b := lower.NewBuilder()
	x := b.Input("x", lower.BF16, 4, 960)
	residual := b.Input("residual", lower.BF16, 4, 960)
	weight := b.Input("weight", lower.BF16, 960)
	root := b.ResidualRMSNormOutputsWithPrecision(x, residual, weight, 960, 1e-5, lower.BF16, lower.SumPrecisionBF16)

	expr, err := lower.Optimize(b.G, root)
	if err != nil {
		panic(err)
	}
	plan, err := lower.CompileWithOptions(expr, "add_norm_pdl", lower.BF16, lower.CompileOptions{
		Target:         "sm_103a",
		PDL:            true,
		SumPrecision:   lower.SumPrecisionBF16,
		ReductionOrder: lower.RowOrderFlashInfer0618,
	})
	if err != nil {
		panic(err)
	}
	rk := plan.Kernels[0].Row
	grid, block := rk.Grid(4)
	fmt.Println("pdl:", rk.PDL)
	fmt.Println("grid:", grid, "block:", block)
	// Output:
	// pdl: true
	// grid: [1 1 1] block: [128 1 1]
}
