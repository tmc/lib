package egraphfacts_test

import (
	"fmt"

	"github.com/tmc/lib/examples/internal/egraphfacts"
)

func ExampleFromConfig() {
	m, err := egraphfacts.FromConfig([]byte(`{
		"model_type": "llama", "hidden_act": "silu", "torch_dtype": "bfloat16",
		"hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 2,
		"num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
		"rms_norm_eps": 1e-5, "rope_theta": 10000, "vocab_size": 512
	}`))
	if err != nil {
		fmt.Println(err)
		return
	}
	l := m.Layers[1]
	fmt.Println(len(m.Layers), l.Heads, l.KVHeads, l.Q.Weight, l.RoPE.Theta)

	_, err = egraphfacts.FromConfig([]byte(`{"model_type": "qwen3"}`))
	fmt.Println(err)
	// Output:
	// 2 4 2 model.layers.1.self_attn.q_proj.weight 10000
	// egraphfacts: model type qwen3 needs QK-norm, which modelir does not resolve
}
