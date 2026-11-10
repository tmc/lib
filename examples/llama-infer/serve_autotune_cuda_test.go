//go:build linux && !tpu

package main

import "testing"

// TestServeAttentionSplitsOverride checks that an override replaces the
// split heuristic but never exceeds the partial results a step holds. It
// needs no GPU.
func TestServeAttentionSplitsOverride(t *testing.T) {
	s := &serveStep{cfg: ModelConfig{NumKeyValueHeads: 8}}
	for _, tt := range []struct {
		override, m, want int
	}{
		{0, 1, 16}, {0, 4, 16}, {0, 8, 8}, {0, 64, 1}, {0, 256, 1},
		{1, 1, 1}, {2, 1, 2}, {8, 1, 8}, {16, 1, 16},
		{8, 16, 4}, {16, 8, 8}, {4, 64, 1},
	} {
		s.splitsOverride = tt.override
		if got := s.attentionSplits(tt.m); got != tt.want {
			t.Errorf("override %d, %d rows: %d splits, want %d", tt.override, tt.m, got, tt.want)
		}
	}
	for override := range serveMaxSplits + 1 {
		s.splitsOverride = override
		for m := 1; m <= 512; m++ {
			if n := s.attentionSplits(m); n > 1 && s.cfg.NumKeyValueHeads*m*n > serveSplitBlocks {
				t.Fatalf("override %d, %d rows: %d splits need %d partial blocks of %d", override, m, n, s.cfg.NumKeyValueHeads*m*n, serveSplitBlocks)
			}
		}
	}
	s.fp8, s.splitsOverride = true, 8
	if got := s.attentionSplits(1); got != 1 {
		t.Errorf("fp8 step with override 8: %d splits, want 1", got)
	}
}
