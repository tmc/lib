package graph

import (
	"bytes"
	"fmt"
	"math"
	"reflect"
	"strings"
	"testing"
)

func TestQwen35HybridFacts(t *testing.T) {
	// Qwen3.5-122B-A10B text configuration and GDN weights are tracked in
	// examples/nvidia/llama-infer/testdata/qwen35/config.json and
	// examples/nvidia/llama-infer/qwen35_inventory.go.
	m := &Model{Hidden: 3072, Weights: "bf16", KVCache: "bf16"}
	for i := range 48 {
		prefix := fmt.Sprintf("model.layers.%d.", i)
		weight := func(name string) Projection {
			return Projection{Weight: prefix + name}
		}
		sharedGate := weight("mlp.shared_expert_gate.weight")
		layer := Layer{
			AttnNorm: Norm{Weight: prefix + "input_layernorm.weight", Eps: 1e-6, Offset: 1},
			MLPNorm:  Norm{Weight: prefix + "post_attention_layernorm.weight", Eps: 1e-6, Offset: 1},
			Residual: 1,
			MLP: MLP{
				Activation: ActivationSiLU, Intermediate: 1024,
				Gate:             weight("mlp.shared_expert.gate_proj.weight"),
				Up:               weight("mlp.shared_expert.up_proj.weight"),
				Down:             weight("mlp.shared_expert.down_proj.weight"),
				SharedExpertGate: &sharedGate,
				Experts:          &Experts{Count: 256, TopK: 8, Intermediate: 1024, Router: prefix + "mlp.gate.weight", Score: ScoreSoftmax, Normalize: true, Scale: 1, WeightFormat: "nvfp4", TensorPrefix: prefix + "mlp.experts."},
			},
		}
		if i%4 == 3 {
			layer.Kind = LayerAttention
			layer.Heads, layer.KVHeads, layer.HeadDim = 32, 2, 256
			layer.Q = weight("self_attn.q_proj.weight")
			layer.K = weight("self_attn.k_proj.weight")
			layer.V = weight("self_attn.v_proj.weight")
			layer.O = weight("self_attn.o_proj.weight")
			layer.QKNorm = &QKNorm{
				Q: Norm{Weight: prefix + "self_attn.q_norm.weight", Eps: 1e-6, Offset: 1},
				K: Norm{Weight: prefix + "self_attn.k_norm.weight", Eps: 1e-6, Offset: 1},
			}
			layer.RoPE = &RoPE{Theta: 1e7, RotaryDim: 64}
			layer.Attention = Attention{Scale: 1.0 / 16, OutputGate: true, PackedQGate: true}
		} else {
			layer.Kind = LayerGatedDeltaNet
			layer.GatedDeltaNet = &GatedDeltaNet{
				KeyHeads: 16, ValueHeads: 64, KeyHeadDim: 128, ValueHeadDim: 128, ConvKernel: 4,
				QKV: weight("linear_attn.in_proj_qkv.weight"), Z: weight("linear_attn.in_proj_z.weight"),
				A: weight("linear_attn.in_proj_a.weight"), B: weight("linear_attn.in_proj_b.weight"),
				Output: weight("linear_attn.out_proj.weight"), ConvWeight: prefix + "linear_attn.conv1d.weight",
				ALog: prefix + "linear_attn.A_log", DTBias: prefix + "linear_attn.dt_bias",
				OutputNorm:       Norm{Weight: prefix + "linear_attn.norm.weight", Eps: 1e-6},
				ConvHistoryDType: "f32", StateDType: "f32",
			}
		}
		m.Layers = append(m.Layers, layer)
	}
	var b bytes.Buffer
	if err := Encode(&b, m); err != nil {
		t.Fatal(err)
	}
	back, err := Decode(&b)
	if err != nil {
		t.Fatal(err)
	}
	if !reflect.DeepEqual(back, m) {
		t.Fatal("hybrid model facts changed on round trip")
	}
	if got, err := back.Layers[0].GatedDeltaNet.Layout(); err != nil || got != (GatedDeltaLayout{
		QKVChannels: 12288, ConvHistory: [2]int{12288, 3}, RecurrentState: [3]int{64, 128, 128},
	}) {
		t.Fatalf("layout = %+v, %v", got, err)
	}
	caps := lowerAll(map[string]Cap{"layers.kind": Only(LayerKind(""), LayerAttention), "layers.gated_delta_net": Only()})
	if err := caps.Check(m); err == nil || !strings.Contains(err.Error(), "layers.gated_delta_net is not lowered") {
		t.Fatalf("attention-only capability accepted hybrid facts: %v", err)
	}
}

func TestGatedDeltaRejectsBadLayout(t *testing.T) {
	valid := GatedDeltaNet{KeyHeads: 16, ValueHeads: 64, KeyHeadDim: 128, ValueHeadDim: 128, ConvKernel: 4}
	for _, tc := range []struct {
		name string
		set  func(*GatedDeltaNet)
	}{
		{"uneven group", func(g *GatedDeltaNet) { g.ValueHeads = 63 }},
		{"zero kernel", func(g *GatedDeltaNet) { g.ConvKernel = 0 }},
		{"projection overflow", func(g *GatedDeltaNet) { g.KeyHeadDim = math.MaxInt }},
		{"convolution overflow", func(g *GatedDeltaNet) { g.ConvKernel = math.MaxInt }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			g := valid
			tc.set(&g)
			if _, err := g.Layout(); err == nil {
				t.Fatal("accepted invalid layout")
			}
		})
	}
	m := llama()
	if m.Layers[0].DecoderKind() != LayerAttention {
		t.Fatal("legacy layer is not attention")
	}
	m.Layers[0].GatedDeltaNet = &valid
	if err := m.Validate(); err == nil || !strings.Contains(err.Error(), "attention layer has gated delta net facts") {
		t.Fatalf("mixed facts not rejected: %v", err)
	}
	m.Layers[0].Kind = LayerGatedDeltaNet
	if err := m.Validate(); err == nil || !strings.Contains(err.Error(), "gated delta net layer has full attention facts") {
		t.Fatalf("mixed facts not rejected: %v", err)
	}
}

func ExampleGatedDeltaNet_Layout() {
	g := GatedDeltaNet{KeyHeads: 16, ValueHeads: 64, KeyHeadDim: 128, ValueHeadDim: 128, ConvKernel: 4}
	cache, err := g.Layout()
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(cache.ConvHistory, cache.RecurrentState)
	// Output: [12288 3] [64 128 128]
}

func ExampleLayer_DecoderKind() {
	var layer Layer
	fmt.Println(layer.DecoderKind())
	// Output: attention
}
