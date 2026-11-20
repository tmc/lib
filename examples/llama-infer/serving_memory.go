//go:build !tpu

package main

import "fmt"

// serveStepBytes returns what a serve step of cfg allocates besides KV
// cache, given one and two, the non-KV bytes measured for steps of one and
// two layers. The step's allocations are either per layer or fixed, so it
// extrapolates two-one per layer, and it adds the prefix-cache pool, which
// the step allocates lazily and so neither measurement holds.
func serveStepBytes(cfg ModelConfig, one, two int64) int64 {
	return serveStepBytesFor(cfg, one, two, false)
}

func serveStepBytesFor(cfg ModelConfig, one, two int64, nvfp4 bool) int64 {
	perLayer := max(0, two-one)
	step := max(0, one+int64(cfg.NumHiddenLayers-1)*perLayer)
	if nvfp4 {
		// NVFP4 KV refuses prefix caching, so the BF16 prefix pool is never allocated.
		return step
	}
	// The pool holds servePrefixPoolBlocks blocks of every layer's keys
	// and values.
	block := cfg
	block.MaxSeqLen = servePrefixBlockTokens
	return step + int64(servePrefixPoolBlocks)*serveKVBytes(block, 1)
}

// serveKVBytes returns the bytes of keys and values a serve step of cfg
// allocates for slots sequences.
func serveKVBytes(cfg ModelConfig, slots int) int64 {
	return serveKVBytesFor(cfg, slots, false)
}

func serveKVBytesFor(cfg ModelConfig, slots int, nvfp4 bool) int64 {
	if nvfp4 {
		return nvfp4KVTotalBytes(slots, cfg.NumHiddenLayers, cfg.NumKeyValueHeads, cfg.HeadDim(), cfg.MaxSeqLen)
	}
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim()
	// Keys and values, two bytes each.
	return 2 * int64(slots) * int64(cfg.NumHiddenLayers) * int64(cfg.MaxSeqLen) * int64(kvDim) * 2
}

// tpWeightBytes divides a model's weights for tensor_parallel=2: each rank
// holds the replicated tensors (embedding, norms, an untied lm_head) whole
// and half of the sharded projections.
type tpWeightBytes struct {
	Replicated int64
	Sharded    int64
}

// rank returns the weight bytes one rank holds.
func (b tpWeightBytes) rank() int64 { return b.Replicated + (b.Sharded+1)/2 }

// tpDeviceMemory returns the memory serving slots can use under
// tensor_parallel=2. The engine's device has free bytes with the unsharded
// weights w resident, which the step frees before uploading rank 0. Rank 1
// runs on peer, or on the engine's device too if peer is nil. Each rank's
// step allocates rankStep besides KV cache and its weights, transiently
// unpacked beside their packed copies, which rankStep holds.
func tpDeviceMemory(ordinal int, free int64, peer *deviceMemory, rankStep int64, w tpWeightBytes, perSlot int64) []deviceMemory {
	free += w.Replicated + w.Sharded
	step := rankStep + w.rank()
	if peer == nil {
		// Both ranks, with all the key and value heads, on one device.
		return []deviceMemory{{Ordinal: ordinal, Free: free, Step: 2 * step, PerSlot: perSlot}}
	}
	// Each rank holds half the key and value heads.
	return []deviceMemory{
		{Ordinal: ordinal, Free: free, Step: step, PerSlot: perSlot / 2},
		{Ordinal: peer.Ordinal, Free: peer.Free, Step: step, PerSlot: perSlot / 2},
	}
}

// checkedFree returns the free bytes a device reported, or an error if
// reading them failed: unknown free memory must not size slots.
func checkedFree(ordinal int, free uint, err error) (int64, error) {
	if err != nil {
		return 0, fmt.Errorf("device %d free memory: %w", ordinal, err)
	}
	return int64(free), nil
}
