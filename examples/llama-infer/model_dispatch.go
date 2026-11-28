package main

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
)

type modelFamily string

const (
	modelLlama     modelFamily = "llama"
	modelQwen2     modelFamily = "qwen2"
	modelQwen3     modelFamily = "qwen3"
	modelQwen3Next modelFamily = "qwen3_next"
	modelQwen35    modelFamily = "qwen3_5"
	modelQwen35MoE modelFamily = "qwen3_5_moe"
	modelAFMoE     modelFamily = "afmoe"
)

// checkpointFamily reads only the architecture selector. The selected engine
// still validates its own full checkpoint configuration.
func checkpointFamily(dir string) (modelFamily, error) {
	if dir == "" {
		return "", nil
	}
	data, err := os.ReadFile(filepath.Join(dir, "config.json"))
	if err != nil {
		return "", fmt.Errorf("read checkpoint configuration: %w", err)
	}
	var cfg struct {
		ModelType  modelFamily `json:"model_type"`
		TextConfig struct {
			ModelType modelFamily `json:"model_type"`
		} `json:"text_config"`
	}
	if err := json.Unmarshal(data, &cfg); err != nil {
		return "", fmt.Errorf("decode checkpoint configuration: %w", err)
	}
	switch cfg.TextConfig.ModelType {
	case modelQwen35, modelQwen35MoE, modelQwen3Next:
		return cfg.TextConfig.ModelType, nil
	}
	return cfg.ModelType, nil
}
