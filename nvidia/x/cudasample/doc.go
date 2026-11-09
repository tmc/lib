// Package cudasample provides a CUDA greedy-argmax kernel and its CPU reference.
//
// [SampleArgmaxCPU] selects a token from host logits without loading CUDA.
// It ignores NaNs, selects the first maximum on ties, and returns -1 when no
// value exceeds negative infinity. It does not apply temperature or top-k sampling.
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
// [SampleSeededCPU], [SampleBatchSeededCPU], and [VerifySpeculativeSeededCPU]
// provide batch-invariant per-sequence deterministic sampling and speculative
// rejection verification keyed by (SeqSeed, StepOffset) via [Philox4x32_10],
// [PhiloxUniformFloat32], and sorting-free [SumSmallerProbsCPU].
// [SeededSampleKernelSource] emits the corresponding NVRTC CUDA C++ kernel
// source.
package cudasample
