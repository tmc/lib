package main

import (
	"errors"
	"fmt"
	"path/filepath"
	"strings"
)

// LoadCheckpointTopology returns the Topology that executes a checkpoint
// directory: the native topology JSON or config.json at configPath when it
// is non-empty, otherwise dir/config.json. An external producer of
// Topology JSON plugs in here: execution then never reads dir/config.json.
func LoadCheckpointTopology(dir, configPath string) (*Topology, error) {
	path := strings.TrimSpace(configPath)
	if path == "" {
		if strings.TrimSpace(dir) == "" {
			return nil, errors.New("load checkpoint topology: no config path and no checkpoint directory")
		}
		path = filepath.Join(dir, "config.json")
	}
	t, err := LoadTopologyFile(path)
	if err != nil {
		return nil, fmt.Errorf("load checkpoint topology: %w", err)
	}
	if err := t.Validate(); err != nil {
		return nil, fmt.Errorf("load checkpoint topology %s: %w", path, err)
	}
	return t, nil
}

// checkServeStepTopology reports the first Topology field that the device
// serving step cannot execute. The step runs one fixed body: a dense,
// pre-norm decoder with full causal grouped-query attention, RoPE, RMSNorm
// and a SwiGLU feed-forward, over weights it dequantizes to bfloat16.
//
// The step reads these fields: hidden_size, intermediate_size,
// num_layers, num_attention_heads, num_key_value_heads, head_dim,
// vocab_size, max_seq_len (when no limit is given), rope_theta,
// rope_scaling, norm_eps, tie_word_embeddings, eos_token_ids, dtype and
// quant (to refuse what it cannot run and to choose how checkpoint
// tensors are decoded), and layers[i].attn and layers[i].ffn (only to
// refuse what it cannot run). It ignores draft.
func checkServeStepTopology(t *Topology) error {
	if t.MoE != nil {
		return errors.New("moe: the device step runs dense feed-forward layers only")
	}
	if t.SlidingWindow > 0 {
		return fmt.Errorf("sliding_window %d: the device step runs full causal attention only", t.SlidingWindow)
	}
	if t.GlobalAttnEveryN > 0 {
		return fmt.Errorf("global_attn_every_n %d: the device step runs full causal attention only", t.GlobalAttnEveryN)
	}
	for i, l := range t.Layers {
		if l.Attn != "" && l.Attn != AttnFull {
			return fmt.Errorf("layers[%d].attn %q: the device step runs full causal attention only", i, l.Attn)
		}
		if l.FFN != "" && l.FFN != FFNDense {
			return fmt.Errorf("layers[%d].ffn %q: the device step runs dense feed-forward layers only", i, l.FFN)
		}
	}
	if t.Activation != "" && t.Activation != ActSiLU {
		return fmt.Errorf("activation %q: the device step runs SwiGLU (silu) only", t.Activation)
	}
	if t.DType != DTypeBF16 && t.DType != DTypeMXFP8 {
		return fmt.Errorf("dtype %q: the device step stores bf16 or mxfp8 weights and computes in bfloat16 or float32", t.DType)
	}
	compute := DTypeBF16
	if t.ComputeDType == DTypeF32 {
		compute = DTypeF32
	}
	if kv := t.EffectiveKVDType(); kv != compute {
		return fmt.Errorf("kv_dtype %q: the device step holds the KV cache in its compute dtype, %s", kv, compute)
	}
	if t.Quant != nil && !strings.EqualFold(t.Quant.Method, "mxfp8") {
		return fmt.Errorf("quant.method %q: the device step dequantizes only mxfp8 block-scaled weights", t.Quant.Method)
	}
	hd := t.HeadDim
	if hd <= 0 || hd > 128 || hd%8 != 0 {
		return fmt.Errorf("head_dim %d: the device step needs a multiple of 8 up to 128", hd)
	}
	group := t.NumAttentionHeads / max(t.NumKeyValueHeads, 1)
	if t.NumKeyValueHeads <= 0 || group < 1 || group > 8 || group*t.NumKeyValueHeads != t.NumAttentionHeads {
		return fmt.Errorf("num_attention_heads %d, num_key_value_heads %d: the device step needs a query group of 1 to 8 heads",
			t.NumAttentionHeads, t.NumKeyValueHeads)
	}
	return nil
}
