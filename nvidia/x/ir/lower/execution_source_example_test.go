package lower_test

import (
	"fmt"
	cudair "github.com/tmc/lib/nvidia/x/ir/graph"
	cudafuse "github.com/tmc/lib/nvidia/x/ir/lower"
)

func ExampleMaterializedPlan_ExecutionKernels() {
	ctx := cudafuse.NewLazyContext()
	a := cudafuse.NewLazyArray(ctx, []int{1000}, cudair.Float32)
	p := cudafuse.NewLazyArray(ctx, []int{1000}, cudair.Float32)
	plan, err := a.Map("neg").Filter(p).Scan("sum")
	if err != nil {
		fmt.Println(err)
		return
	}
	// Suppose the Filter selects 400 of the 1000 elements.
	ks, err := plan.ExecutionKernels(false, 400)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, k := range ks {
		fmt.Printf("%s n=%d grid=%d block=%d\n", k.Name, k.N, k.Grid, k.Block)
	}
	// Output:
	// lazy_filter_count_0 n=1000 grid=4 block=256
	// lazy_filter_scatter_0 n=1000 grid=4 block=256
	// lazy_execution_1 n=400 grid=2 block=256
}
