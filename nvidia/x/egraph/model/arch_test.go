package model

import (
	"fmt"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/egraph/modelfacts"
)

// testFacts returns a dense GQA model record with layers identical layers.
func testFacts(hidden, inter, layers, heads, kv, headDim int) *modelfacts.Model {
	m := &modelfacts.Model{Hidden: hidden, Weights: "bf16", KVCache: "bf16"}
	for i := range layers {
		p := fmt.Sprintf("model.layers.%d.", i)
		m.Layers = append(m.Layers, modelfacts.Layer{
			Heads: heads, KVHeads: kv, HeadDim: headDim,
			AttnNorm:  modelfacts.Norm{Weight: p + "input_layernorm.weight", Eps: 1e-5},
			MLPNorm:   modelfacts.Norm{Weight: p + "post_attention_layernorm.weight", Eps: 1e-5},
			Q:         modelfacts.Projection{Weight: p + "self_attn.q_proj.weight"},
			K:         modelfacts.Projection{Weight: p + "self_attn.k_proj.weight"},
			V:         modelfacts.Projection{Weight: p + "self_attn.v_proj.weight"},
			O:         modelfacts.Projection{Weight: p + "self_attn.o_proj.weight"},
			RoPE:      modelfacts.RoPE{Theta: 500000, RotaryDim: headDim},
			Attention: modelfacts.Attention{Scale: 1 / math.Sqrt(float64(headDim))},
			Residual:  1,
			MLP: modelfacts.MLP{Activation: "silu", Intermediate: inter,
				Gate: modelfacts.Projection{Weight: p + "mlp.gate_proj.weight"},
				Up:   modelfacts.Projection{Weight: p + "mlp.up_proj.weight"},
				Down: modelfacts.Projection{Weight: p + "mlp.down_proj.weight"}},
		})
	}
	return m
}

// moeFacts is testFacts with routed experts, gated attention and QK norm
// on every layer.
func moeFacts(weights, kv string) *modelfacts.Model {
	m := testFacts(4096, 14336, 4, 32, 4, 64)
	m.Weights, m.KVCache = weights, kv
	for i := range m.Layers {
		l := &m.Layers[i]
		l.MLP.Gate, l.MLP.Up, l.MLP.Down = modelfacts.Projection{}, modelfacts.Projection{}, modelfacts.Projection{}
		l.MLP.Experts = &modelfacts.Experts{Count: 64, TopK: 8, Intermediate: 2048, Router: fmt.Sprintf("model.layers.%d.mlp.gate.weight", i),
			Score: modelfacts.ScoreSigmoid, SelectionBias: fmt.Sprintf("model.layers.%d.mlp.expert_bias", i), Normalize: true, Scale: 1}
		l.Attention.OutputGate = true
		l.QKNorm = &modelfacts.QKNorm{Q: modelfacts.Norm{Weight: "q_norm", Eps: 1e-5}, K: modelfacts.Norm{Weight: "k_norm", Eps: 1e-5}}
	}
	return m
}

func TestArchConfigFromFacts(t *testing.T) {
	cfg, err := ArchConfigFromFacts(testFacts(4096, 14336, 32, 32, 8, 128))
	if err != nil {
		t.Fatal(err)
	}
	if cfg.HiddenSize != 4096 || cfg.IntermediateSize != 14336 || cfg.NumHiddenLayers != 32 {
		t.Errorf("dims = (%d, %d, %d layers), want (4096, 14336, 32)", cfg.HiddenSize, cfg.IntermediateSize, cfg.NumHiddenLayers)
	}
	if cfg.NumAttentionHeads != 32 || cfg.NumKeyValueHeads != 8 || cfg.HeadDim != 128 || cfg.RMSNormEps != 1e-5 {
		t.Errorf("heads = (%d, %d, d=%d) eps %v, want (32, 8, 128) 1e-5", cfg.NumAttentionHeads, cfg.NumKeyValueHeads, cfg.HeadDim, cfg.RMSNormEps)
	}
	if cfg.IsMoE() || cfg.AttentionKind() != AttentionGQA || cfg.FFNKind() != FFNSwiGLU {
		t.Errorf("kinds = (moe %v, %v, %v), want dense gqa swiglu", cfg.IsMoE(), cfg.AttentionKind(), cfg.FFNKind())
	}
	if cfg.WeightDType != cudadtype.BF16 || cfg.KVDType != cudadtype.BF16 || cfg.WeightFormat() != WeightBF16 {
		t.Errorf("dtypes = (w=%v, kv=%v, wf=%v), want bf16", cfg.WeightDType, cfg.KVDType, cfg.WeightFormat())
	}

	cfg, err = ArchConfigFromFacts(moeFacts("nvfp4", "e4m3"))
	if err != nil {
		t.Fatal(err)
	}
	if !cfg.IsMoE() || cfg.FFNKind() != FFNRoutedMoE || cfg.AttentionKind() != AttentionGatedGQA || !cfg.QKNorm {
		t.Errorf("moe kinds = (moe %v, %v, %v, qk %v)", cfg.IsMoE(), cfg.FFNKind(), cfg.AttentionKind(), cfg.QKNorm)
	}
	if cfg.NumExperts != 64 || cfg.NumLocalExperts != 64 || cfg.NumExpertsPerTok != 8 || cfg.MoEIntermediateSize != 2048 {
		t.Errorf("experts = (%d/%d top-%d, %d), want (64/64 top-8, 2048)", cfg.NumLocalExperts, cfg.NumExperts, cfg.NumExpertsPerTok, cfg.MoEIntermediateSize)
	}
	if cfg.WeightFormat() != WeightNVFP4 || cfg.KVDType != cudadtype.E4M3 {
		t.Errorf("formats = (%v, %v), want nvfp4, e4m3", cfg.WeightFormat(), cfg.KVDType)
	}
	if cfg, err = ArchConfigFromFacts(moeFacts("e4m3", "e4m3")); err != nil || cfg.WeightFormat() != WeightE4M3 {
		t.Errorf("fp8 = %v, %v; want e4m3 weights", cfg.WeightFormat(), err)
	}
}

func TestArchConfigFromFactsRefuses(t *testing.T) {
	norm := &modelfacts.Norm{Weight: "post", Eps: 1e-5}
	tests := []struct {
		name   string
		mutate func(*modelfacts.Model)
		want   string
	}{
		{"invalid", func(m *modelfacts.Model) { m.Layers[1].KVHeads = 3 }, "do not divide"},
		{"heads differ", func(m *modelfacts.Model) { m.Layers[1].KVHeads = 2 }, "differ from layer 0"},
		{"post norm", func(m *modelfacts.Model) { m.Layers[0].PostMLPNorm = norm }, "post-norms"},
		{"offset", func(m *modelfacts.Model) { m.Layers[0].AttnNorm.Offset = 1 }, "offsets"},
		{"bias", func(m *modelfacts.Model) { m.Layers[0].Q.Bias = "q.bias" }, "biases"},
		{"residual", func(m *modelfacts.Model) { m.Layers[0].Residual = 0.22 }, "residual"},
		{"activation", func(m *modelfacts.Model) { m.Layers[0].MLP.Activation = "gelu_tanh" }, "activation"},
		{"eps", func(m *modelfacts.Model) { m.Layers[1].MLPNorm.Eps = 1e-6 }, "eps"},
		{"sliding window", func(m *modelfacts.Model) { m.Layers[0].Attention.SlidingWindow = 2048 }, "sliding window"},
		{"softmax experts", func(m *modelfacts.Model) { m.Layers[0].MLP.Experts.Score = modelfacts.ScoreSoftmax }, "softmax expert scores"},
		{"unnormalized experts", func(m *modelfacts.Model) { m.Layers[0].MLP.Experts.Normalize = false }, "unnormalized"},
		{"expert scale", func(m *modelfacts.Model) { m.Layers[0].MLP.Experts.Scale = 2.826 }, "expert scale"},
		{"shared experts", func(m *modelfacts.Model) {
			m.Layers[0].MLP.Gate = modelfacts.Projection{Weight: "shared.gate"}
			m.Layers[0].MLP.Up = modelfacts.Projection{Weight: "shared.up"}
			m.Layers[0].MLP.Down = modelfacts.Projection{Weight: "shared.down"}
		}, "shared experts"},
	}
	for _, tt := range tests {
		m := moeFacts("bf16", "bf16")
		tt.mutate(m)
		if _, err := ArchConfigFromFacts(m); err == nil || !strings.Contains(err.Error(), tt.want) {
			t.Errorf("%s: ArchConfigFromFacts = %v, want error containing %q", tt.name, err, tt.want)
		}
	}
}

func TestBuildLayerProgramAndCost(t *testing.T) {
	cfg := ArchConfig{
		HiddenSize:        4096,
		IntermediateSize:  14336,
		NumHiddenLayers:   32,
		NumAttentionHeads: 32,
		NumKeyValueHeads:  8,
		HeadDim:           128,
		RMSNormEps:        1e-5,
		WeightDType:       cudadtype.E2M1,
		KVDType:           cudadtype.E4M3,
	}
	prog, err := BuildLayerProgram(cfg, 4, 1024)
	if err != nil {
		t.Fatalf("BuildLayerProgram: %v", err)
	}
	if len(prog.Ops) == 0 {
		t.Fatalf("expected non-empty Ops")
	}

	breakdown, err := EstimateLayerCost(cfg, 4, 1024, "NVIDIA H200")
	if err != nil {
		t.Fatalf("EstimateLayerCost: %v", err)
	}
	if breakdown.Mode != ModePersistentMegakernel {
		t.Errorf("Mode = %q, want %q", breakdown.Mode, ModePersistentMegakernel)
	}
	if breakdown.TotalNs <= 0 || breakdown.TotalBytes == 0 || breakdown.TotalFLOPs == 0 {
		t.Errorf("unexpected zero cost totals: %+v", breakdown)
	}
}

func TestBuildMultiBucketDispatcherSource(t *testing.T) {
	buckets, err := ValidateBuckets([]int{128, 1, 16, 1})
	if err != nil {
		t.Fatalf("ValidateBuckets: %v", err)
	}
	if len(buckets) != 3 || buckets[0] != 1 || buckets[1] != 16 || buckets[2] != 128 {
		t.Fatalf("ValidateBuckets = %v, want [1 16 128]", buckets)
	}
	plans := []BucketPlanSpec{
		{M: 1, PlanName: "layer_m1", Mode: ModePersistentMegakernel, TotalNs: 100, PlanSource: "__global__ void k1() {}\n"},
		{M: 16, PlanName: "layer_m16", Mode: ModeMultiLaunch, TotalNs: 200, PlanSource: "__global__ void k16() {}\n"},
		{M: 128, PlanName: "layer_m128", Mode: ModeStreamKWarpSpec, TotalNs: 500, PlanSource: "__global__ void k128() {}\n"},
	}
	src := BuildMultiBucketDispatcherSource("// prelude\n", plans, []string{"const uint16_t* x", "uint16_t* out"}, []string{"x", "out"})
	for _, want := range []string{
		"inline void dispatch_layer_m(int M, const uint16_t* x, uint16_t* out, cudaStream_t stream)",
		"if (M <= 1) {",
		"layer_m1_run(x, out, stream);",
		"if (M <= 16) {",
		"layer_m16_run(x, out, stream);",
		"layer_m128_run(x, out, stream);",
	} {
		if !strings.Contains(src, want) {
			t.Errorf("dispatcher source missing %q", want)
		}
	}
}

func ExampleArchConfigFromFacts() {
	cfg, err := ArchConfigFromFacts(moeFacts("nvfp4", "e4m3"))
	if err != nil {
		panic(err)
	}
	fmt.Println(cfg.HiddenSize, cfg.HeadDim, cfg.WeightFormat(), cfg.FFNKind(), SelectLayerExecutionMode(4))
	// Output:
	// 4096 64 nvfp4 routed_moe persistent_megakernel
}
