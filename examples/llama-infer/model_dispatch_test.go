package main

import (
	"os"
	"path/filepath"
	"testing"
)

func TestCheckpointFamily(t *testing.T) {
	for _, tt := range []struct {
		name, config string
		want         modelFamily
	}{
		{"llama", `{"model_type":"llama"}`, modelLlama},
		{"qwen2", `{"model_type":"qwen2"}`, modelQwen2},
		{"qwen3", `{"model_type":"qwen3"}`, modelQwen3},
		{"qwen35", `{"model_type":"qwen3_5","text_config":{"model_type":"qwen3_5_text"}}`, modelQwen35},
		{"hybrid", `{"model_type":"qwen3_5_moe","text_config":{"model_type":"qwen3_5_moe_text"}}`, modelQwen35MoE},
		{"coder-next", `{"model_type":"qwen3_next"}`, modelQwen3Next},
		{"nested", `{"text_config":{"model_type":"qwen3_5_moe"}}`, modelQwen35MoE},
		{"afmoe", `{"model_type":"afmoe"}`, modelAFMoE},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := t.TempDir()
			if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte(tt.config), 0600); err != nil {
				t.Fatal(err)
			}
			got, err := checkpointFamily(dir)
			if err != nil || got != tt.want {
				t.Fatalf("checkpointFamily: got (%q, %v), want %q", got, err, tt.want)
			}
		})
	}
}
