package egraphfacts

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
)

const (
	qwen35Repository = "nvidia/Qwen3.5-122B-A10B-NVFP4"
	qwen35Revision   = "98915d837c4e7c87ac8296d02e89de19b3207e6d"
	qwen35ConfigSHA  = "4bbd5a6e8662d412cb6e57efeee5dfd4f8e13dc07e2b43398994f85a58f9993d"
)

// Qwen35Inventory describes the text layer sequence of the pinned NVIDIA
// Qwen3.5 checkpoint. AttentionKinds is indexed by checkpoint layer number.
// The inventory describes architecture metadata and cannot be lowered as a
// graph.Model.
type Qwen35Inventory struct {
	Repository     string
	Revision       string
	ConfigSHA256   string
	HiddenSize     int
	AttentionKinds []Qwen35AttentionKind
}

// Qwen35AttentionKind identifies a Qwen3.5 text layer's attention operation.
type Qwen35AttentionKind string

const (
	// Qwen35GDN is a gated delta network with convolution and recurrent state.
	Qwen35GDN Qwen35AttentionKind = "linear_attention"
	// Qwen35FullAttention is full attention with a learned output gate.
	Qwen35FullAttention Qwen35AttentionKind = "full_attention"
)

// Qwen35InventoryFromConfig reads the text layer sequence from the config
// for NVIDIA's Qwen3.5-122B-A10B-NVFP4 checkpoint. It verifies the SHA256
// before interpreting the config and requires the explicit layer list.
// The pin matches examples/nvidia/llama-infer/testdata/qwen35/config.json.
func Qwen35InventoryFromConfig(data []byte) (*Qwen35Inventory, error) {
	if digest := fmt.Sprintf("%x", sha256.Sum256(data)); digest != qwen35ConfigSHA {
		return nil, fmt.Errorf("egraphfacts: %s@%s config sha256 %s, want %s", qwen35Repository, qwen35Revision, digest, qwen35ConfigSHA)
	}
	var config struct {
		TextConfig struct {
			ModelType      string                `json:"model_type"`
			HiddenSize     int                   `json:"hidden_size"`
			NumLayers      int                   `json:"num_hidden_layers"`
			AttentionKinds []Qwen35AttentionKind `json:"layer_types"`
		} `json:"text_config"`
	}
	if err := json.Unmarshal(data, &config); err != nil {
		return nil, fmt.Errorf("egraphfacts: read Qwen3.5 inventory: %w", err)
	}
	text := config.TextConfig
	if text.ModelType != "qwen3_5_moe_text" || text.HiddenSize <= 0 || text.NumLayers <= 0 || len(text.AttentionKinds) != text.NumLayers {
		return nil, fmt.Errorf("egraphfacts: invalid Qwen3.5 text layer inventory")
	}
	for i, kind := range text.AttentionKinds {
		switch kind {
		case Qwen35GDN, Qwen35FullAttention:
		default:
			return nil, fmt.Errorf("egraphfacts: Qwen3.5 text layer %d has unsupported attention kind %q", i, kind)
		}
	}
	return &Qwen35Inventory{
		Repository:     qwen35Repository,
		Revision:       qwen35Revision,
		ConfigSHA256:   qwen35ConfigSHA,
		HiddenSize:     text.HiddenSize,
		AttentionKinds: text.AttentionKinds,
	}, nil
}
