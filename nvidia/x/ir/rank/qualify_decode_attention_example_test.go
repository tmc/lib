package rank_test

import (
	"fmt"

	cudalower "github.com/tmc/lib/nvidia/x/ir/lower"
	qualify "github.com/tmc/lib/nvidia/x/ir/rank"
)

// A decode attention receipt's span attributes carry the plan the cost
// model picked and its modeled time, for a span whose measured duration
// is set against them.
func ExampleDecodeAttentionReceipt_SpanAttributes() {
	a := cudalower.DecodeAttention{Name: "llama_attn_decode", NumHeads: 32, KVHeads: 8, HeadDim: 64, PageSize: 16}
	p, err := a.Plan([]int32{8192}, cudalower.CostConfig{Device: "NVIDIA L4"})
	if err != nil {
		fmt.Println(err)
		return
	}
	r := qualify.DecodeAttentionReceipt{Name: a.Name, Plan: p, Signature: p.Signature(a.Name)}
	fmt.Println(r.SpanAttributes())
	// Output: map[egraph.plan_name:llama_attn_decode egraph.plan_signature:llama_attn_decode/splits=43/chunk=192 egraph.predicted_ns:69663]
}
