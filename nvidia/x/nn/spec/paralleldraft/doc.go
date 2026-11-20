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
//     DFlash-2 and DNeo, with [RoPE].
//
// Everything above is a CPU reference in Go.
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
// DNeo semantics follow the released DNeo checkpoint and code, which differ
// from the paper (arXiv 2611.21925) in places: the feature tap is the
// target's normalized input to each chosen layer, the layer ids are
// configuration rather than the paper's formula, MoFA takes an fp32 softmax
// over all target layers with a candidate mask, the convolution
// coefficients are input-dependent, and rejection memory supplies keys and
// values only.
package paralleldraft
