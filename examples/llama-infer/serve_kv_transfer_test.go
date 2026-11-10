//go:build !tpu

package main

import "testing"

func llama1BServeModelConfig(maxSeq int) ModelConfig {
	return ModelConfig{HiddenSize: 2048, NumAttentionHeads: 32, NumKeyValueHeads: 8, NumHiddenLayers: 16, MaxSeqLen: maxSeq}
}

// TestServeKVRangesMatchKernelLayout checks every position of every layer
// against the index ServeRoPEStore writes.
func TestServeKVRangesMatchKernelLayout(t *testing.T) {
	cfg := llama1BServeModelConfig(64)
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim()
	const slots = 3
	for _, tt := range []struct {
		name            string
		slot, positions int
	}{
		{"first slot one token", 0, 1},
		{"middle slot", 1, 17},
		{"last slot full", 2, 64},
	} {
		t.Run(tt.name, func(t *testing.T) {
			ranges, err := serveKVRanges(cfg, slots, tt.slot, tt.positions)
			if err != nil {
				t.Fatal(err)
			}
			if len(ranges) != cfg.NumHiddenLayers {
				t.Fatalf("%d ranges, want one per layer (%d)", len(ranges), cfg.NumHiddenLayers)
			}
			for l, r := range ranges {
				if r.n != tt.positions*kvDim {
					t.Fatalf("layer %d: %d elements, want %d", l, r.n, tt.positions*kvDim)
				}
				for p := range tt.positions {
					kernel := ((tt.slot*cfg.NumHiddenLayers+l)*cfg.MaxSeqLen + p) * kvDim
					if got := r.off + p*kvDim; got != kernel {
						t.Fatalf("layer %d position %d at %d, kernel stores it at %d", l, p, got, kernel)
					}
				}
			}
		})
	}
}

func TestServeKVRangesRejectOutOfBounds(t *testing.T) {
	cfg := llama1BServeModelConfig(64)
	for _, tt := range []struct {
		name            string
		slot, positions int
	}{
		{"negative slot", -1, 1},
		{"slot past pool", 2, 1},
		{"no positions", 0, 0},
		{"past max seq", 0, 65},
	} {
		if _, err := serveKVRanges(cfg, 2, tt.slot, tt.positions); err == nil {
			t.Errorf("%s: serveKVRanges(slot=%d, positions=%d) succeeded", tt.name, tt.slot, tt.positions)
		}
	}
}

// TestServeKVHandoffBytes checks the lane's arithmetic for Llama-3.2-1B:
// 16 layers * 8 KV heads * 64 dims * 2 (K and V) * 2 bytes = 32 KiB/token.
func TestServeKVHandoffBytes(t *testing.T) {
	cfg := llama1BServeModelConfig(2048)
	for _, tt := range []struct{ positions, want int }{
		{1, 32 << 10},
		{300, 300 * 32 << 10},
		{1000, 1000 * 32 << 10},
	} {
		if got := serveKVHandoffBytes(cfg, tt.positions); got != tt.want {
			t.Errorf("serveKVHandoffBytes(%d) = %d, want %d", tt.positions, got, tt.want)
		}
	}
}
