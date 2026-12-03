// Package attn provides scaled dot-product, paged GQA, Multi-head Latent
// Attention (MLA), split-K decode, Gated DeltaNet, Kimi Delta Attention (KDA),
// tree attention, manifold-constrained hyper-connections (mHC), attention
// residuals, context-parallel 3D pipelines, and fused transformer layers.
//
// [CausalFlashAttentionTemplate] includes both CausalFlashAttentionDecode and
// CausalFlashAttentionDecodeDevicePos, which reads the decode position from
// device memory for launches captured in a CUDA graph.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package attn
