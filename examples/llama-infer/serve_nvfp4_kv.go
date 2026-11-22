//go:build !tpu

package main

import "fmt"

const (
	// nvfp4KVPageTokens is the number of consecutive sequence tokens per
	// co-located NVFP4 KV page (matches mma.sync.m16n8k64 K=64 and
	// kvquant.DefaultAttentionConfig.TileSize).
	nvfp4KVPageTokens = 64

	// nvfp4KVBlockElems is the NVFP4 microscaling block width (16 E2M1 elements
	// sharing one unsigned FP8 E4M3FN scale byte).
	nvfp4KVBlockElems = 16

	// nvfp4KVDefaultSinkTokens is the default number of initial attention-sink
	// tokens retained in BF16 per sequence slot.
	nvfp4KVDefaultSinkTokens = 16

	// nvfp4KVSinkCapacity is the fixed per-slot BF16 sink buffer capacity.
	nvfp4KVSinkCapacity = 16

	// nvfp4KVMinComputeMajor is the minimum CUDA compute capability required
	// for hardware block-scaled mma.sync kind::mxf4nvf4 (sm_120a/sm_121a).
	nvfp4KVMinComputeMajor = 12
)

// Planted mutant bitmask bits for serve_nvfp4_kv.cu. Production steps always
// pass 0; only tests set non-zero masks to verify that qualification gates
// reject broken kernels.
const (
	nvfp4MutantPerTensorScale int32 = 1 << 0
	nvfp4MutantDropResidualQ  int32 = 1 << 1
	nvfp4MutantOffByOneBlock  int32 = 1 << 2
	nvfp4MutantDropProbScaleC int32 = 1 << 3
)

// nvfp4KVPageBytes returns the byte size of one 64-token co-located NVFP4 page
// for one KV head of dimension headDim:
//   - K packed E2M1:  64 * (headDim/2)  = 32 * headDim bytes
//   - K UE4M3 scales: 64 * (headDim/16) =  4 * headDim bytes
//   - V^T packed:     headDim * 32      = 32 * headDim bytes
//   - V^T scales:     headDim * 4       =  4 * headDim bytes
//
// Total: 72 * headDim bytes (0.5625 bytes/elem vs BF16's 2.0 bytes/elem).
func nvfp4KVPageBytes(headDim int) int64 {
	return 72 * int64(headDim)
}

// nvfp4KVPagesPerHead returns the number of 64-token pages covering maxSeq
// positions.
func nvfp4KVPagesPerHead(maxSeq int) int {
	if maxSeq <= 0 {
		return 0
	}
	return (maxSeq + nvfp4KVPageTokens - 1) / nvfp4KVPageTokens
}

// nvfp4KVPageOffsets returns the byte offsets of K data, K scales, V^T data,
// and V^T scales within one 64-token NVFP4 page of width headDim.
func nvfp4KVPageOffsets(headDim int) (kData, kScales, vData, vScales int64) {
	hd := int64(headDim)
	return 0, 32 * hd, 36 * hd, 68 * hd
}

// nvfp4KVPoolBytes returns the device bytes of the NVFP4 page pool for slots
// sequences, layers layers, kvHeads KV heads, headDim dimensions, and maxSeq
// positions.
func nvfp4KVPoolBytes(slots, layers, kvHeads, headDim, maxSeq int) int64 {
	pages := int64(nvfp4KVPagesPerHead(maxSeq))
	return int64(slots) * int64(layers) * int64(kvHeads) * pages * nvfp4KVPageBytes(headDim)
}

// nvfp4KVRecentElems returns the uint16 (BF16) element count of the per-slot
// 64-token recent K+V staging buffer: [slots, layers, kvHeads, 2, 64, headDim].
func nvfp4KVRecentElems(slots, layers, kvHeads, headDim int) int64 {
	return int64(slots) * int64(layers) * int64(kvHeads) * 2 * nvfp4KVPageTokens * int64(headDim)
}

// nvfp4KVSinkElems returns the uint16 (BF16) element count of the per-slot
// 16-token BF16 attention-sink buffer: [slots, layers, kvHeads, 2, 16, headDim].
func nvfp4KVSinkElems(slots, layers, kvHeads, headDim int) int64 {
	return int64(slots) * int64(layers) * int64(kvHeads) * 2 * nvfp4KVSinkCapacity * int64(headDim)
}

// nvfp4KVTotalBytes returns the total device KV bytes (NVFP4 pages plus BF16
// recent and sink buffers) for the given shape.
func nvfp4KVTotalBytes(slots, layers, kvHeads, headDim, maxSeq int) int64 {
	return nvfp4KVPoolBytes(slots, layers, kvHeads, headDim, maxSeq) +
		2*nvfp4KVRecentElems(slots, layers, kvHeads, headDim) +
		2*nvfp4KVSinkElems(slots, layers, kvHeads, headDim)
}

// checkServeNVFP4Shape validates that cfg's attention geometry is supported by
// the NVFP4 block-scaled mma.sync kernels (head_dim in {64, 128}, group in 1..8).
func checkServeNVFP4Shape(cfg ModelConfig) error {
	hd := cfg.HeadDim()
	if hd != 64 && hd != 128 {
		return fmt.Errorf("nvfp4 kv requires head_dim 64 or 128, got %d", hd)
	}
	if cfg.NumKeyValueHeads <= 0 || cfg.NumAttentionHeads%cfg.NumKeyValueHeads != 0 {
		return fmt.Errorf("nvfp4 kv: invalid head counts q=%d kv=%d", cfg.NumAttentionHeads, cfg.NumKeyValueHeads)
	}
	group := cfg.NumAttentionHeads / cfg.NumKeyValueHeads
	if group < 1 || group > 8 {
		return fmt.Errorf("nvfp4 kv requires query group in 1..8, got %d", group)
	}
	// The NVFP4 RoPE-and-commit kernel ropes and quantizes raw key heads;
	// it has no QK-norm, so a qk_norm model would run without it.
	if cfg.QKNorm {
		return fmt.Errorf("nvfp4 kv: qk_norm is not implemented; serve qk_norm models with the bfloat16 kv cache")
	}
	return nil
}

// checkServeNVFP4ComputeCapability verifies that the GPU supports Blackwell
// sm_120+ warp-level block-scaled mma.sync kind::mxf4nvf4.
func checkServeNVFP4ComputeCapability(major, minor int) error {
	if major < nvfp4KVMinComputeMajor {
		return fmt.Errorf("nvfp4 kv requires compute capability >= %d.0 (sm_120a/sm_121a block-scaled mma.sync), device is %d.%d",
			nvfp4KVMinComputeMajor, major, minor)
	}
	return nil
}
