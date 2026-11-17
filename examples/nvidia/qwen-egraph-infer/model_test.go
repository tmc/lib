package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/safetensors"
)

// writeCheckpoint writes a model.safetensors of F32 tensors and a
// config.json holding config to a new directory, and returns it.
func writeCheckpoint(t *testing.T, config string, tensors map[string][]float32) string {
	t.Helper()
	dir := t.TempDir()
	var ts []safetensors.Tensor
	for name, v := range tensors {
		data, err := safetensors.EncodeFloat32(safetensors.F32, v)
		if err != nil {
			t.Fatal(err)
		}
		ts = append(ts, safetensors.Tensor{Name: name, Dtype: safetensors.F32, Shape: []int{len(v)}, Data: data})
	}
	if err := safetensors.WriteFile(filepath.Join(dir, "model.safetensors"), ts, nil); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(config), 0o644); err != nil {
		t.Fatal(err)
	}
	return dir
}

// TestLMHead checks the LM head LoadGPUModel uploads for fake
// checkpoints: lm_head.weight as stored when the checkpoint has it, the
// embedding matrix when it does not and the config ties them, and an
// error naming the missing tensor otherwise. No head is ever a constant.
func TestLMHead(t *testing.T) {
	embed := []float32{1, 2, 3, 4, 5, 6}
	head := []float32{-0.5, 0.25, 7, 8, -9, 10}
	const (
		untied     = `{"hidden_size": 2, "vocab_size": 3}`
		tiedTop    = `{"hidden_size": 2, "vocab_size": 3, "tie_word_embeddings": true}`
		tiedFalse  = `{"hidden_size": 2, "vocab_size": 3, "tie_word_embeddings": false}`
		tiedNested = `{"tie_word_embeddings": true, "text_config": {"hidden_size": 2, "vocab_size": 3}}`
		tiedInText = `{"text_config": {"hidden_size": 2, "vocab_size": 3, "tie_word_embeddings": true}}`
	)
	tests := []struct {
		name    string
		config  string
		tensors map[string][]float32
		want    []float32 // lm_head data; nil when tied
		tied    bool
		err     string // substring of the error; "" for none
	}{
		{"present", untied, map[string][]float32{embedName: embed, lmHeadName: head}, head, false, ""},
		{"present-tied", tiedTop, map[string][]float32{embedName: embed, lmHeadName: head}, head, false, ""},
		{"tied", tiedTop, map[string][]float32{embedName: embed}, nil, true, ""},
		{"tied-text-config-top", tiedNested, map[string][]float32{embedName: embed}, nil, true, ""},
		{"tied-text-config", tiedInText, map[string][]float32{embedName: embed}, nil, true, ""},
		{"untied", untied, map[string][]float32{embedName: embed}, nil, false, lmHeadName},
		{"untied-explicit", tiedFalse, map[string][]float32{embedName: embed}, nil, false, lmHeadName},
		{"tied-no-embedding", tiedTop, map[string][]float32{"model.norm.weight": {1, 1}}, nil, false, embedName},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			dir := writeCheckpoint(t, tt.config, tt.tensors)
			cfg, err := LoadConfig(filepath.Join(dir, "config.json"))
			if err != nil {
				t.Fatal(err)
			}
			sw, err := safetensors.OpenSharded(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer sw.Close()
			data, tied, err := lmHead(sw, cfg.TieWordEmbeddings)
			if tt.err != "" {
				if err == nil || !strings.Contains(err.Error(), tt.err) {
					t.Fatalf("lmHead: data %v, tied %v, err %v; want an error naming %s", data, tied, err, tt.err)
				}
				return
			}
			if err != nil {
				t.Fatalf("lmHead: %v", err)
			}
			if tied != tt.tied || !slices.Equal(data, tt.want) {
				t.Errorf("lmHead = %v, tied %v; want %v, tied %v", data, tied, tt.want, tt.tied)
			}
		})
	}
}

func TestLoadConfigTieWordEmbeddings(t *testing.T) {
	tests := []struct {
		config string
		want   bool
	}{
		{`{"hidden_size": 896}`, false},
		{`{"hidden_size": 896, "tie_word_embeddings": true}`, true},
		{`{"hidden_size": 896, "tie_word_embeddings": false}`, false},
		{`{"tie_word_embeddings": true, "text_config": {"hidden_size": 896}}`, true},
		{`{"text_config": {"hidden_size": 896, "tie_word_embeddings": true}}`, true},
		{`{"text_config": {"hidden_size": 896}}`, false},
	}
	for _, tt := range tests {
		path := filepath.Join(t.TempDir(), "config.json")
		if err := os.WriteFile(path, []byte(tt.config), 0o644); err != nil {
			t.Fatal(err)
		}
		cfg, err := LoadConfig(path)
		if err != nil {
			t.Fatal(err)
		}
		if cfg.TieWordEmbeddings != tt.want {
			t.Errorf("%s: TieWordEmbeddings %v, want %v", tt.config, cfg.TieWordEmbeddings, tt.want)
		}
	}
}

// tinyConfig is a two-layer config small enough to write as a fake
// checkpoint.
const tinyConfig = `{"hidden_size": 4, "intermediate_size": 6, "num_hidden_layers": 2,
	"num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 2, "vocab_size": 5}`

// fullCheckpoint returns a value for every tensor modelTensors lists
// for cfg, each with its own fill so no two are alike.
func fullCheckpoint(cfg *QwenConfig) map[string][]float32 {
	m := make(map[string][]float32)
	for i, s := range modelTensors(cfg) {
		v := make([]float32, s.n)
		for j := range v {
			v[j] = float32(i) + float32(j)/100
		}
		m[s.name] = v
	}
	return m
}

func TestModelTensors(t *testing.T) {
	var cfg QwenConfig
	if err := json.Unmarshal([]byte(tinyConfig), &cfg); err != nil {
		t.Fatal(err)
	}
	want := []tensorSpec{
		{"model.embed_tokens.weight", 5 * 4},
		{"model.norm.weight", 4},
	}
	for _, p := range []string{"model.layers.0.", "model.layers.1."} {
		want = append(want,
			tensorSpec{p + "input_layernorm.weight", 4},
			tensorSpec{p + "post_attention_layernorm.weight", 4},
			tensorSpec{p + "self_attn.q_proj.weight", 4 * 4},
			tensorSpec{p + "self_attn.k_proj.weight", 4 * 2},
			tensorSpec{p + "self_attn.v_proj.weight", 4 * 2},
			tensorSpec{p + "self_attn.o_proj.weight", 4 * 4},
			tensorSpec{p + "mlp.gate_proj.weight", 4 * 6},
			tensorSpec{p + "mlp.up_proj.weight", 4 * 6},
			tensorSpec{p + "mlp.down_proj.weight", 6 * 4},
		)
	}
	if got := modelTensors(&cfg); !slices.Equal(got, want) {
		t.Errorf("modelTensors =\n%v\nwant\n%v", got, want)
	}
}

// TestCheckTensors checks the tensors LoadGPUModel requires of fake
// checkpoints: a complete one passes, with or without the biases of
// Qwen2 or the q/k norms of Qwen3, which no kernel reads; one missing a
// layer weight, or holding one of the wrong size, fails with its name.
func TestCheckTensors(t *testing.T) {
	const down1 = "model.layers.1.mlp.down_proj.weight"
	tests := []struct {
		name string
		edit func(m map[string][]float32)
		err  string // substring of the error; "" for none
	}{
		{"complete", func(map[string][]float32) {}, ""},
		{"qwen2-biases", func(m map[string][]float32) {
			for _, p := range []string{"q", "k", "v"} {
				m["model.layers.0.self_attn."+p+"_proj.bias"] = []float32{1, 2, 3, 4}
			}
		}, ""},
		{"qwen3-qk-norm", func(m map[string][]float32) {
			m["model.layers.0.self_attn.q_norm.weight"] = []float32{1, 1}
			m["model.layers.0.self_attn.k_norm.weight"] = []float32{1, 1}
		}, ""},
		{"missing-layer-weight", func(m map[string][]float32) { delete(m, down1) }, "missing tensor " + down1},
		{"missing-o-proj", func(m map[string][]float32) { delete(m, "model.layers.0.self_attn.o_proj.weight") },
			"missing tensor model.layers.0.self_attn.o_proj.weight"},
		{"missing-norm", func(m map[string][]float32) { delete(m, "model.norm.weight") }, "missing tensor model.norm.weight"},
		{"missing-embed", func(m map[string][]float32) { delete(m, embedName) }, "missing tensor " + embedName},
		{"short", func(m map[string][]float32) { m[down1] = m[down1][1:] }, "tensor " + down1 + " has 23 elements, want 24"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var cfg QwenConfig
			if err := json.Unmarshal([]byte(tinyConfig), &cfg); err != nil {
				t.Fatal(err)
			}
			m := fullCheckpoint(&cfg)
			tt.edit(m)
			dir := writeCheckpoint(t, tinyConfig, m)
			sw, err := safetensors.OpenSharded(dir)
			if err != nil {
				t.Fatal(err)
			}
			defer sw.Close()
			err = checkTensors(sw, modelTensors(&cfg))
			if tt.err == "" {
				if err != nil {
					t.Fatalf("checkTensors: %v", err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Fatalf("checkTensors: %v; want an error containing %q", err, tt.err)
			}
		})
	}
}

func TestCheckTensorsDtype(t *testing.T) {
	specs := []tensorSpec{{"w", 2}}
	dir := t.TempDir()
	ts := []safetensors.Tensor{{Name: "w", Dtype: safetensors.I32, Shape: []int{2}, Data: make([]byte, 8)}}
	if err := safetensors.WriteFile(filepath.Join(dir, "model.safetensors"), ts, nil); err != nil {
		t.Fatal(err)
	}
	sw, err := safetensors.OpenSharded(dir)
	if err != nil {
		t.Fatal(err)
	}
	defer sw.Close()
	const want = "tensor w has dtype I32"
	if err := checkTensors(sw, specs); err == nil || !strings.Contains(err.Error(), want) {
		t.Fatalf("checkTensors: %v; want an error containing %q", err, want)
	}
}
