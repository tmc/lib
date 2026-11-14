// Package cudaattn provides causal attention CUDA source and JIT compilation.
//
// CausalFlashAttentionTemplate is a single-sequence decode kernel. Launch it
// with one block per query head, any block width, and shared memory from
// [DecodeSharedMemoryBytes]. It does not implement batch addressing. Its
// CausalFlashAttentionDecodeDevicePos entry point reads the position from
// device memory, for launches captured in a CUDA graph.
//
// BatchedPagedAttentionTemplate provides multi-sequence paged attention. Callers
// must satisfy [Config.Validate], use a positive power-of-two thread block size,
// allocate [PagedSharedMemoryBytes], and inspect the device status after
// synchronization. The llama-infer CUDA serving path reaches this kernel only
// under LLAMA_INFER_PAGED_KV=1; by default it decodes with
// CausalFlashAttentionTemplate.
//
// TreeAttentionCUDA and TreeAttentionReference execute 2D Causal Tree Attention
// with 64-bit row bitmasks for speculative candidate tree verification.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudaattn
