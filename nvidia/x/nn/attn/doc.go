// Package attn provides scaled dot-product, paged GQA, Multi-head Latent
// Attention (MLA), split-K decode, Gated DeltaNet, Kimi Delta Attention (KDA),
// tree attention, manifold-constrained hyper-connections (mHC), attention
// residuals, context-parallel 3D pipelines, and fused transformer layers.
//
// [CausalFlashAttentionTemplate] includes both CausalFlashAttentionDecode and
// CausalFlashAttentionDecodeDevicePos, which reads the decode position from
// device memory for launches captured in a CUDA graph.
package attn
