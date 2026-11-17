package kernel_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func ExampleNewSpecRegistry() {
	reg := kernel.NewSpecRegistry()
	_ = reg.Register(kernel.KernelSpec{
		Name: "sample/argmax_f32",
		Op:   "argmax",
		Source: func(any) (string, error) {
			return "extern \"C\" __global__ void argmax_f32(const float* x, int* out, int n) {}", nil
		},
		Budget: func(any) kernel.SpecBudget {
			return kernel.SpecBudget{MinSM: 80, MaxRegisters: 32}
		},
	})

	cands := reg.Candidates("argmax")
	fmt.Println(len(cands), cands[0].Name, cands[0].SupportsTarget(nil, "sm_90a"))
	// Output: 1 sample/argmax_f32 true
}
