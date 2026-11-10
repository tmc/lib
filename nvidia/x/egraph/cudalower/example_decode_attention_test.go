package cudalower_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

// Plan a decode step of the Llama-3.2-1B attention for one request of
// 8192 tokens on an L4: the split goes in the launch, and the signature
// and modeled time go on the kernel's span.
func ExampleDecodeAttention_Plan() {
	a := cudalower.DecodeAttention{Name: "llama_attn_decode", NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16}
	p, err := a.Plan([]int32{8192}, cudalower.CostConfig{Device: "NVIDIA L4"})
	if err != nil {
		fmt.Println(err)
		return
	}
	grid, _ := a.Grid(1, p.Splits)
	fmt.Println(p.Signature(a.Name), grid, a.WorkspaceBytes(1, p.Splits))
	// Output: llama_attn_decode/splits=43/chunk=192 [43 8 1] 363296
}
