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
