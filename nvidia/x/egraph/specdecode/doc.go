// Package specdecode generates Hopper and Blackwell CUDA C++ kernels for
// speculative decoding, tree draft verification, grammar-constrained token
// sampling, and adaptive-depth early exit.
//
// Speculative decoding and verification:
//   - [SpeculativeDecodeController] verifies a linear chain of draft tokens
//     against target tokens on the device and sets a CUDA graph conditional
//     handle to continue or terminate the decode loop without CPU round-trips.
//   - [DraftTreeTopology] and [BuildDraftTreeTopology] validate a draft token
//     tree and compute the ancestor masks for [cudalower.MTPPagedAttention].
//   - [AcceptDraftTreeGreedy] and [AcceptDraftTreeSampled] verify draft trees
//     under greedy decoding and multi-candidate speculative sampling
//     (SpecInfer), using [Philox4x32] for reproducible device-matching draws.
//   - [TreeSpecVerify] emits device-resident page reservation and draft-tree
//     verification kernels for a conditional WHILE graph loop.
//
// Grammar-constrained sampling and adaptive early exit:
//   - [GrammarBitmask], [SamplingParams], [SampleTokenFused], and
//     [GrammarSampler] sample tokens under a packed XGrammar/llguidance
//     vocabulary bitmask with repetition penalty, temperature, min-p, and
//     rejection-sampled top-k/top-p using the Gumbel-max trick.
//   - [EarlyExitConfig] and [SimulateAdaptiveDepthLayer] implement
//     token-adaptive early exit (hidden-state cosine similarity, probe entropy,
//     or top-2 logit margin) with warp-ballot token compaction and optional
//     Blackwell Cluster Launch Control tile cancellation.
//
// Megakernel integration:
//   - [AdaptiveBucketController] selects a draft batch size M from observed
//     acceptance rates, and [MultiBucketMegakernelTable] holds one prebuilt
//     megakernel per M.
//   - [BuildFinalHeadVerifySampleMegakernel] fuses the final layer, the LM
//     head, and grammar-masked tree verification into one megakernel.
//   - [BuildFusedEAGLE3TargetDraftMegakernel] appends an EAGLE-3 draft block
//     to a target plan. [ReasoningMCTSTree] and
//     [PruneReasoningBranchesOnDevice] score and prune reasoning branches on
//     the host.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia.
package specdecode
