package ckpt_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
	nnckpt "github.com/tmc/lib/nvidia/x/nn/ckpt"
)

func ExampleBind() {
	bf16 := []safetensors.Dtype{safetensors.BF16}
	slots := []nnckpt.Slot{
		{Name: "model.norm.weight", Dtypes: bf16, Shape: []int{8}},
		{Name: "lm_head.weight", Dtypes: bf16, Shape: []int{32, 8}},
	}
	ignore := []nnckpt.Ignore{{Pattern: "*.rotary_emb.inv_freq", Reason: "computed from rope_theta"}}
	tensors := []nnckpt.Tensor{
		{Name: "model.norm.weight", Dtype: safetensors.BF16, Shape: []int{8}},
		{Name: "lm_head.weight", Dtype: safetensors.BF16, Shape: []int{8, 32}},
		{Name: "model.layers.0.self_attn.rotary_emb.inv_freq", Dtype: safetensors.F32, Shape: []int{4}},
	}
	r, err := nnckpt.Bind(slots, ignore, tensors)
	for _, e := range r.Entries {
		fmt.Println(e.Name, e.State)
	}
	fmt.Println(err)
	// Output:
	// lm_head.weight mismatched
	// model.layers.0.self_attn.rotary_emb.inv_freq ignored
	// model.norm.weight bound
	// ckptbind: lm_head.weight is BF16 [8 32], want BF16 [32 8]
}
