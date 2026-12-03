// SPDX-License-Identifier: Apache-2.0

// Package paralleldraft implements the model-agnostic parts of parallel
// ("diffusion") speculative drafters such as DFlash, DSpark and DNeo.
//
// A parallel drafter proposes a whole block of draft tokens in one forward
// pass. The block holds the last emitted token (the anchor) followed by mask
// tokens. The drafter conditions on features the target model already
// computed: the hidden states of chosen target layers at every committed
// position. After the target verifies the block, the accepted rows join the
// prefix, and the rejected rows can be kept as rejection memory for the next
// round.
//
// The package provides:
//
//   - [Journal]: per-sequence target features at chosen layers, with
//     append, truncate and [Journal.Commit], which grows the prefix by the
//     accepted rows and keeps the rejected tail as memory;
//   - feature encoders: [DenseEncode] (DFlash, DSpark) and [MoFA] with
//     [MoFAWeights] (DNeo);
//   - block layout: [BlockTokens], [BlockPositions] and [Mask], with
//     prefix-only, causal or bidirectional attention inside the block;
//   - [Conv2], the two-tap causal convolution of DFlash-2 and DNeo,
//     static or with input-dependent coefficients;
//   - [Attend], grouped-query attention under such a mask;
//   - causal heads: [MarkovHead] (DSpark) and [FoldedHead] (DNeo);
//   - [Layer], a reference for the Qwen3-style drafter layer of DFlash,
//     DFlash-2 and DNeo, with [RoPE];
//   - [Backbone], the stack of such layers with a final norm, and
//     [LoadDNeo], which reads a released DNeo checkpoint into one.
//
// Everything above is a CPU reference in Go. [KernelSource] holds the
// CUDA kernels; [Load] compiles them with NVRTC and [Module] launches
// them: every operator above, a bfloat16 [Module.BackboneForward] over
// [UploadBackbone] weights and a [DeviceContext] of context keys and
// values, and [DeviceDNeo], a whole DNeo drafter for one sequence that
// takes the target's tapped features ([DeviceDNeo.Stage],
// [DeviceDNeo.Commit]) and returns a block of drafts ([DeviceDNeo.Draft]).
// The package tests check each kernel against its reference on sm_121,
// bit for bit where the kernel says so.
//
// Verification uses the verifiers of package spec,
// [github.com/tmc/lib/nvidia/x/nn/spec.VerifyGreedy] and
// [github.com/tmc/lib/nvidia/x/nn/spec.VerifyStochastic]; their accepted
// count goes to [Journal.Commit].
//
// Other drafter backbones are model-specific and stay with their models:
// DSpark's for DeepSeek-V4, for one, uses hyper-connections and a mixture
// of experts. Callers run them between the encoder and the head.
//
// DNeo semantics follow the released checkpoint and code
// (J-sandler/Qwen3-4B-DNeo), which differ from the paper (arXiv
// 2611.21925):
//
//   - the feature of target layer i is that layer's input after its input
//     RMSNorm, not the raw hidden state;
//   - the target layer ids (0, 17, 21, 24, 28, 31 and 35 for Qwen3-4B) are
//     configuration; the paper's selection formula does not give them;
//   - MoFA is one router shared by every drafter layer: an fp32 softmax of
//     learned logits over all target layers, masked to the chosen ones,
//     with no projection after the mixture;
//   - context keys are k_norm(k_proj(f)) with RoPE and values v_proj(f),
//     with no input norm on f;
//   - each convolution has input-dependent coefficients (base kernel plus a
//     projection of the normalized input, one value per group of channels)
//     and two stages, before the sublayer and after it, and never crosses
//     blocks;
//   - block queries see the prefix, the valid memory rows and only block
//     key 0, the anchor;
//   - rejection memory is the rejected verification rows' features, keys
//     and values only, valid for the next block alone;
//   - RoPE inverse frequencies are rounded to bfloat16;
//   - the head is the folded DSpark/DFlash-2 head, logits
//     (a+b)·lm_head(h) + W_out·latent, with the target's lm_head.
//
// The released code mixes MoFA features in bfloat16; [MoFA] mixes in
// float32.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package paralleldraft
