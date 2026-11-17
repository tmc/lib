package kernel_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func ExampleInspect() {
	_, err := kernel.Inspect(nil)
	fmt.Println(err)
	// Output: cudaheadroom: kernel has no device
}
func ExampleCheckPlan() {
	_, err := kernel.CheckPlan(nil, nil, 0)
	fmt.Println(err)
	// Output: cudaheadroom: kernel has no device
}
func ExamplePreparePlan() {
	_, err := kernel.PreparePlan(nil, nil, 0)
	fmt.Println(err)
	// Output: cudaheadroom: kernel has no device
}
func ExampleBudget() {
	var b kernel.Budget
	fmt.Println(b.Reserved == nil)
	// Output: true
}
