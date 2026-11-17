// SPDX-License-Identifier: Apache-2.0

package ckpt_test

import (
	"fmt"
	"log"

	nnckpt "github.com/tmc/lib/nvidia/x/nn/ckpt"
)

func ExampleQuantConfig_Excluded() {
	c, err := nnckpt.ParseQuantConfig([]byte(`{
		"producer": {"name": "modelopt", "version": "0.46.0"},
		"quantization": {"quant_algo": "NVFP4", "kv_cache_quant_algo": "FP8", "group_size": 16,
			"exclude_modules": ["lm_head", "model.layers.0.self_attn*"]}}`))
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(c.Excluded("model.layers.0.self_attn.q_proj"))
	fmt.Println(c.Excluded("model.layers.0.mlp.experts.7.down_proj"))
	// Output:
	// true
	// false
}
