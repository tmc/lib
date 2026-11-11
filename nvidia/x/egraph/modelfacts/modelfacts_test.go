package modelfacts

import (
	"bytes"
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"
)

func llama() *Model {
	l := Layer{
		Heads: 4, KVHeads: 2, HeadDim: 64,
		AttnNorm: Norm{Weight: "model.layers.0.input_layernorm.weight", Eps: 1e-5},
		MLPNorm:  Norm{Weight: "model.layers.0.post_attention_layernorm.weight", Eps: 1e-5},
		Q:        Projection{Weight: "model.layers.0.self_attn.q_proj.weight"},
		K:        Projection{Weight: "model.layers.0.self_attn.k_proj.weight"},
		V:        Projection{Weight: "model.layers.0.self_attn.v_proj.weight"},
		O:        Projection{Weight: "model.layers.0.self_attn.o_proj.weight"},
		RoPE: RoPE{Theta: 500000, RotaryDim: 64, Scaling: &RoPEScaling{
			Type: "llama3", Factor: 32, LowFreqFactor: 1, HighFreqFactor: 4, OriginalMaxPos: 8192}},
		Attention: Attention{Scale: 0.125},
		Residual:  1,
		MLP: MLP{Activation: "silu", Intermediate: 512,
			Gate: Projection{Weight: "model.layers.0.mlp.gate_proj.weight"},
			Up:   Projection{Weight: "model.layers.0.mlp.up_proj.weight"},
			Down: Projection{Weight: "model.layers.0.mlp.down_proj.weight"}},
	}
	return &Model{Hidden: 256, Vocab: 1024, Weights: "bf16", KVCache: "bf16", Layers: []Layer{l}}
}

func TestRoundTrip(t *testing.T) {
	m := llama()
	var buf bytes.Buffer
	if err := Encode(&buf, m); err != nil {
		t.Fatal(err)
	}
	back, err := Decode(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(back, m) {
		t.Errorf("Decode(Encode(m)) = %+v, want %+v", back, m)
	}
}

func TestDecodeRejects(t *testing.T) {
	var buf bytes.Buffer
	if err := Encode(&buf, llama()); err != nil {
		t.Fatal(err)
	}
	good := buf.String()
	tests := []struct {
		name, data, want string
	}{
		{"unknown field", strings.Replace(good, `"hidden": 256`, `"hidden": 256, "rope_scaling": null`, 1), "unknown field"},
		{"trailing data", good + "{}", "trailing data"},
		{"invalid", strings.Replace(good, `"hidden": 256`, `"hidden": 0`, 1), "hidden 0"},
	}
	for _, tt := range tests {
		if _, err := Decode(strings.NewReader(tt.data)); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: Decode = %v, want error containing %q", tt.name, err, tt.want)
		}
	}
}

func TestValidate(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*Model)
		want   string
	}{
		{"weights format", func(m *Model) { m.Weights = "int4" }, "weights format"},
		{"kv cache nvfp4", func(m *Model) { m.KVCache = "nvfp4" }, "kv cache format"},
		{"no layers", func(m *Model) { m.Layers = nil }, "no layers"},
		{"gqa ratio", func(m *Model) { m.Layers[0].KVHeads = 3 }, "do not divide"},
		{"norm eps", func(m *Model) { m.Layers[0].MLPNorm.Eps = 0 }, "mlp norm"},
		{"qk norm weight", func(m *Model) { m.Layers[0].QKNorm = &QKNorm{Q: Norm{Weight: "q", Eps: 1e-6}, K: Norm{Eps: 1e-6}} }, "k norm"},
		{"projection", func(m *Model) { m.Layers[0].O.Weight = "" }, "o projection"},
		{"theta", func(m *Model) { m.Layers[0].RoPE.Theta = 0 }, "rope theta"},
		{"rotary dim odd", func(m *Model) { m.Layers[0].RoPE.RotaryDim = 63 }, "rotary dim"},
		{"rotary dim wide", func(m *Model) { m.Layers[0].RoPE.RotaryDim = 128 }, "rotary dim"},
		{"scaling type", func(m *Model) { m.Layers[0].RoPE.Scaling.Type = "yarn" }, "rope scaling type"},
		{"llama3 factors", func(m *Model) { m.Layers[0].RoPE.Scaling.HighFreqFactor = 0.5 }, "llama3"},
		{"scale", func(m *Model) { m.Layers[0].Attention.Scale = 0 }, "attention scale"},
		{"softcap", func(m *Model) { m.Layers[0].Attention.Softcap = -30 }, "softcap"},
		{"softcap nan", func(m *Model) { m.Layers[0].Attention.Softcap = math.NaN() }, "softcap"},
		{"residual", func(m *Model) { m.Layers[0].Residual = 0 }, "residual"},
		{"activation", func(m *Model) { m.Layers[0].MLP.Activation = "relu" }, "activation"},
		{"mlp partial", func(m *Model) { m.Layers[0].MLP.Up.Weight = "" }, "gate, up and down"},
		{"no mlp", func(m *Model) { m.Layers[0].MLP = MLP{Activation: "silu"} }, "neither"},
		{"experts", func(m *Model) {
			m.Layers[0].MLP.Experts = &Experts{Count: 8, TopK: 9, Intermediate: 64, Router: "r", Score: ScoreSoftmax, Scale: 1}
		}, "experts"},
		{"expert score", func(m *Model) {
			m.Layers[0].MLP.Experts = &Experts{Count: 8, TopK: 2, Intermediate: 64, Router: "r", Scale: 1}
		}, "expert score"},
		{"expert scale", func(m *Model) {
			m.Layers[0].MLP.Experts = &Experts{Count: 8, TopK: 2, Intermediate: 64, Router: "r", Score: ScoreSigmoid}
		}, "expert scale"},
	}
	for _, tt := range tests {
		m := llama()
		tt.mutate(m)
		if err := m.Validate(); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: Validate = %v, want error containing %q", tt.name, err, tt.want)
		}
	}
	if err := llama().Validate(); err != nil {
		t.Errorf("Validate(llama) = %v", err)
	}
}

func ExampleDecode() {
	m, err := Decode(strings.NewReader(`{
		"hidden": 256, "weights": "bf16", "kv_cache": "bf16",
		"layers": [{
			"heads": 4, "kv_heads": 2, "head_dim": 64,
			"attn_norm": {"weight": "in.w", "eps": 1e-5},
			"mlp_norm": {"weight": "post.w", "eps": 1e-5},
			"q": {"weight": "q.w"}, "k": {"weight": "k.w"}, "v": {"weight": "v.w"}, "o": {"weight": "o.w"},
			"rope": {"theta": 10000, "rotary_dim": 64},
			"attention": {"scale": 0.125},
			"residual": 1,
			"mlp": {"activation": "silu", "intermediate": 512,
				"gate": {"weight": "g.w"}, "up": {"weight": "u.w"}, "down": {"weight": "d.w"}}
		}]
	}`))
	if err != nil {
		fmt.Println(err)
		return
	}
	l := m.Layers[0]
	fmt.Println(len(m.Layers), l.Heads, l.KVHeads, l.HeadDim, l.MLP.Activation)
	// Output: 1 4 2 64 silu
}
