// Package sample provides GPU token-sampling kernels including argmax,
// temperature scaling, top-k, top-p (nucleus), min-p, and Philox Gumbel-max.
//
// [SampleArgmaxCPU] selects a token from host logits without loading CUDA.
// It ignores NaNs, selects the first maximum on ties, and returns -1 when no
// value exceeds negative infinity.
//
// [Compile] uses NVRTC to compile [ArgmaxKernelTemplate] for a specified compute
// capability. It returns a compiled artifact; callers must load it into their
// CUDA context and launch ArgmaxLogits themselves. The kernel takes a float32
// logits pointer, an int32 output pointer, and an int32 vocabulary size. Launch
// [ArgmaxBlocks] blocks of [ArgmaxBlockDim] threads, keep both buffers alive
// through completion, and synchronize before reading the output on the host.
// The blocks combine their results through scratch in the loaded module, so
// launches of one module must not overlap; a launch is one kernel node and
// can be captured in a CUDA graph.
//
// [CompileArgmax] compiles [ArgmaxSource] for an [ArgmaxConfig]. With Fault
// set, ArgmaxLogits takes an int32 fault word as a fourth argument and sets
// [kernel.FaultNonFinite] in it when a logit is NaN or ±Inf; the token
// it writes is unchanged. With Rows set, the kernel is ArgmaxLogitsRows,
// which takes a batch of rows, one per grid row, and writes a token for
// each. The zero config is [ArgmaxKernelTemplate].
//
// # Sampling
//
// [CompileSampler] compiles [SamplerKernelSource], whose SampleRows kernel
// draws one token for each row of a batch whose [SampleRowParams] has a
// temperature above 0, and leaves the other rows' tokens as the argmax
// wrote them. It runs as [SamplePasses] launches of a grid of
// [SampleBlocks](vocab) by rows blocks, with every parameter in device
// memory, so the launches can be captured in a CUDA graph once and
// replayed for any mix of parameters. [SampleSeededCPU] is its reference.
//
// For row r, with value v_i = logit_i (times x_scale[r]*w_scale[i] when the
// FP8 scales are given), NaNs and negative infinities excluded, the
// probability of token i is proportional to exp((v_i - max v)/T) over the
// tokens that pass three filters, each applied to the whole distribution:
//
//   - top_k > 0 keeps the tokens with fewer than top_k tokens of larger value;
//   - 0 < top_p < 1 keeps the tokens whose larger-valued tokens hold at most
//     top_p of the probability;
//   - min_p > 0 keeps the tokens of probability at least min_p times the
//     largest.
//
// Each filter is a threshold on the value, so tokens of equal value pass
// or fail together: ties at a boundary are kept. The top token always
// passes. This is SGLang's joint top-k/top-p rule, except that SGLang
// breaks boundary ties by sort order.
//
// The draw is the Gumbel-max trick: the token of largest
// (v_i - max v)/T - log(-log(u_i)), lowest index on ties, where u_i is
// [PhiloxUniformFloat32](seed, step, i). The kernel finds the thresholds
// by an exact radix select whose probability masses are integers in units
// of 2^-40 of the top token's, so they sum to the same totals in any order.
//
// # Determinism
//
// A row's token is a function of its logits, its scales and its
// (seed, step, T, top_k, top_p, min_p) only. It does not depend on the
// row's position in the batch, on the other rows, or on the order in which
// blocks run, and the same inputs give the same token on every run. Two
// requests with the same seed draw the same tokens from the same logits.
// The logits themselves can change with batch composition, since a
// projection's kernel and summation order can depend on the batch size; so
// same seed and same batch composition give the same tokens.
//
// The kernel and [SampleSeededCPU] agree token for token except where the
// last bit of an exp or log decides a near tie in the Gumbel scores or a
// top-p boundary; the device's expf and logf may round differently from
// the host's.
//
// [SampleSeededCPU], [SampleBatchSeededCPU], and [VerifySpeculativeSeededCPU]
// also provide CPU sampling with a grammar bitmask and speculative rejection
// verification keyed by (SeqSeed, StepOffset) via [Philox4x32_10].
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package sample
