package main

import (
	"fmt"
	"strings"
	"testing"
)

// hfShapes is a checkpoint's tensor shapes as Transformers writes them,
// spelled out rather than derived from a ModelConfig, so the audit is
// checked against the checkpoint and not against itself.
type hfShapes struct {
	layers, vocab, hidden, inter int
	q, kv, headDim               int // q_proj and k_proj output widths, q_norm width
	qkNorm, lmHead               bool
}

func (s hfShapes) manifest() map[string]checkpointTensor {
	m := map[string]checkpointTensor{
		"model.embed_tokens.weight": {DType: "BF16", Shape: []int{s.vocab, s.hidden}},
		"model.norm.weight":         {DType: "BF16", Shape: []int{s.hidden}},
	}
	if s.lmHead {
		m["lm_head.weight"] = checkpointTensor{DType: "BF16", Shape: []int{s.vocab, s.hidden}}
	}
	for i := 0; i < s.layers; i++ {
		p := fmt.Sprintf("model.layers.%d.", i)
		for name, shape := range map[string][]int{
			"input_layernorm.weight":          {s.hidden},
			"post_attention_layernorm.weight": {s.hidden},
			"self_attn.q_proj.weight":         {s.q, s.hidden},
			"self_attn.k_proj.weight":         {s.kv, s.hidden},
			"self_attn.v_proj.weight":         {s.kv, s.hidden},
			"self_attn.o_proj.weight":         {s.hidden, s.q},
			"mlp.gate_proj.weight":            {s.inter, s.hidden},
			"mlp.up_proj.weight":              {s.inter, s.hidden},
			"mlp.down_proj.weight":            {s.hidden, s.inter},
		} {
			m[p+name] = checkpointTensor{DType: "BF16", Shape: shape}
		}
		if s.qkNorm {
			m[p+"self_attn.q_norm.weight"] = checkpointTensor{DType: "BF16", Shape: []int{s.headDim}}
			m[p+"self_attn.k_norm.weight"] = checkpointTensor{DType: "BF16", Shape: []int{s.headDim}}
		}
	}
	return m
}

var (
	// Qwen3-0.6B's shapes are those of mlx-community/Qwen3-0.6B-bf16's
	// safetensors header: q_proj [2048 1024], o_proj [1024 2048], q_norm [128].
	qwen3_06BShapes = hfShapes{layers: 28, vocab: 151936, hidden: 1024, inter: 3072, q: 2048, kv: 1024, headDim: 128, qkNorm: true}
	qwen3_17BShapes = hfShapes{layers: 28, vocab: 151936, hidden: 2048, inter: 6144, q: 2048, kv: 1024, headDim: 128, qkNorm: true}
	llama32_1BHF    = hfShapes{layers: 16, vocab: 128256, hidden: 2048, inter: 8192, q: 2048, kv: 512, headDim: 64}
)

// qwen3_17BConfig is Qwen/Qwen3-1.7B's config.json as LoadModelConfig reads
// it, with the QK-norm its checkpoint carries.
func qwen3_17BConfig() *ModelConfig {
	f := false
	return &ModelConfig{
		ModelType: "qwen3", HiddenSize: 2048, IntermediateSize: 6144, NumHiddenLayers: 28,
		NumAttentionHeads: 16, NumKeyValueHeads: 8, ExplicitHeadDim: 128, VocabSize: 151936,
		RmsNormEps: 1e-6, RopeTheta: 1e6, MaxSeqLen: 40960, TieWordEmbeddings: true,
		AttentionBias: &f, QKNorm: true,
	}
}

func loadConfig(t *testing.T, dir string) *ModelConfig {
	t.Helper()
	t.Setenv("LLAMA_INFER_MODELIR", "1") // and check it against modelir
	cfg, err := LoadModelConfig(dir)
	if err != nil {
		t.Fatal(err)
	}
	return cfg
}

// Each architecture's facts accept its own checkpoint, with the query
// projection and the attention output sized by heads*head_dim and the
// output head tied to the embedding.
func TestAuditArchShapes(t *testing.T) {
	tests := []struct {
		name   string
		cfg    func(t *testing.T) *ModelConfig
		shapes hfShapes
		qDim   int
		qkNorm int // q_norm and k_norm tensors loaded
	}{
		{"qwen3-0.6b", func(t *testing.T) *ModelConfig { return loadConfig(t, qwen3Fixture) }, qwen3_06BShapes, 2048, 56},
		{"qwen3-1.7b", func(*testing.T) *ModelConfig { return qwen3_17BConfig() }, qwen3_17BShapes, 2048, 56},
		{"llama-3.2-1b", func(t *testing.T) *ModelConfig { return loadConfig(t, modelirFixture) }, llama32_1BHF, 2048, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := tt.cfg(t)
			if got := cfg.QDim(); got != tt.qDim {
				t.Errorf("QDim = %d, want %d", got, tt.qDim)
			}
			receipt, err := auditCheckpoint(cfg, tt.shapes.manifest(), "F32")
			if err != nil {
				t.Fatal(err)
			}
			var norms int
			for _, e := range receipt.Tensors {
				switch {
				case strings.HasSuffix(e.Name, "_norm.weight") && strings.Contains(e.Name, "self_attn"):
					if e.Action != "loaded" && e.Action != "converted" {
						t.Errorf("%s: %s", e.Name, e.Action)
					}
					norms++
				case e.Name == "lm_head.weight" && e.Action != "tied":
					t.Errorf("lm_head: %s, want tied", e.Action)
				}
			}
			if norms != tt.qkNorm {
				t.Errorf("%d q_norm and k_norm tensors loaded, want %d", norms, tt.qkNorm)
			}
		})
	}
}

// A wrong fact fails at binding, before any weight reaches a device.
func TestAuditRefusesWrongFact(t *testing.T) {
	tests := []struct {
		name   string
		edit   func(*ModelConfig)
		shapes hfShapes
		want   string
	}{
		{"head_dim from hidden/heads", func(c *ModelConfig) { c.ExplicitHeadDim = 0 }, qwen3_06BShapes,
			"model.layers.0.self_attn.q_proj.weight: shape [2048 1024], want [1024 1024]"},
		{"qk_norm off", func(c *ModelConfig) { c.QKNorm = false }, qwen3_06BShapes,
			"model.layers.0.self_attn.q_norm.weight: unused"},
		{"qk_norm on llama", func(c *ModelConfig) { c.QKNorm = true }, qwen3_06BShapes.withoutQKNorm(),
			"model.layers.0.self_attn.k_norm.weight: missing"},
		{"untied", func(c *ModelConfig) { c.TieWordEmbeddings = false }, qwen3_06BShapes,
			"lm_head.weight: missing"},
		{"attention_bias unstated", func(c *ModelConfig) { c.AttentionBias = nil }, qwen3_06BShapes,
			"model.layers.0.self_attn.q_proj.bias: missing"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cfg := loadConfig(t, qwen3Fixture)
			if !cfg.QKNorm {
				t.Fatal("fixture has no qk_norm")
			}
			tt.edit(cfg)
			_, err := auditCheckpoint(cfg, tt.shapes.manifest(), "F32")
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("err = %v, want %q", err, tt.want)
			}
		})
	}
}

func (s hfShapes) withoutQKNorm() hfShapes { s.qkNorm = false; return s }
