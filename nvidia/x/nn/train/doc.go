// Package train provides reverse-mode autograd, optimizer state update kernels
// (AdamW, Muon/Newton-Schulz, RL policy updates), block/multi-GPU reductions,
// sparse-teacher distillation, DualPipe bidirectional schedules, activation
// rematerialization, and float64 finite-difference gradient checking.
//
// For training a Llama-style model in FP32 it also emits the forwards
// [RMSNorm] and [SwiGLU], [Embedding] and [EmbeddingBackward], [RoPE]
// (whose transpose is its backward), and causal grouped-query attention,
// [CausalGQAAttention] and [CausalGQAAttentionBackward]. GEMMs are left to
// the caller.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package train
