//go:build !tpu

package main

import "fmt"

// A serveKVRange is a run of bfloat16 elements in a serve step's K or V
// cache, which hold the same layout.
type serveKVRange struct {
	off, n int
}

// serveKVRanges returns the cache ranges that hold the first positions
// positions of slot, one per layer in layer order. The serve step stores
// position p of slot s in layer l at element ((s*layers+l)*maxSeq+p)*kvDim
// (ServeRoPEStore), so each layer's positions are one contiguous run.
func serveKVRanges(cfg ModelConfig, slots, slot, positions int) ([]serveKVRange, error) {
	if slot < 0 || slot >= slots {
		return nil, fmt.Errorf("kv slot %d outside [0, %d)", slot, slots)
	}
	if positions <= 0 || positions > cfg.MaxSeqLen {
		return nil, fmt.Errorf("kv positions %d outside [1, %d]", positions, cfg.MaxSeqLen)
	}
	layers, kvDim := cfg.NumHiddenLayers, cfg.NumKeyValueHeads*cfg.HeadDim()
	ranges := make([]serveKVRange, layers)
	for l := range ranges {
		ranges[l] = serveKVRange{off: ((slot*layers + l) * cfg.MaxSeqLen) * kvDim, n: positions * kvDim}
	}
	return ranges, nil
}

// serveKVHandoffBytes returns the bytes a hand-off of positions positions moves:
// K and V, bfloat16, every layer.
func serveKVHandoffBytes(cfg ModelConfig, positions int) int {
	return 2 * 2 * cfg.NumHiddenLayers * positions * cfg.NumKeyValueHeads * cfg.HeadDim()
}
