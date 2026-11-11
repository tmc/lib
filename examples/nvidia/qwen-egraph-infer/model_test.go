package main

import (
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/safetensors"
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
