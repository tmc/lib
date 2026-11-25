// Package qwen35 implements pure-Go inference for Qwen3.5 / Qwen3.8 hybrid
// Gated DeltaNet (linear_attention) + full-attention language models with
// native compressed GPU weights (block-scaled FP8, per-tensor FP8, NVFP4, and
// BF16).
//
// Supported checkpoints include Qwen/Qwen3.8-27B-FP8 (128x128 block-scaled
// FP8 E4M3FN) and RadixArk/Qwen3.8-27B-NVFP4 (mixed-precision NVFP4
// group_size=16 + per-tensor FP8 + BF16).
package qwen35
