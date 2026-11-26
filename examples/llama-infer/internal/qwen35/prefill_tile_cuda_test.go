//go:build !darwin && !tpu

package qwen35

import (
	"slices"
	"testing"
)

func TestSelectTilePrefill(t *testing.T) {
	for _, tc := range []struct {
		name          string
		opts          EngineOptions
		blockFP8      bool
		moe           bool
		sm            int
		wantTile      bool
		wantGroupwise bool
	}{
		{"default", EngineOptions{}, true, false, 121, false, false},
		{"dense", EngineOptions{PrefillTileFP8: true}, true, false, 121, true, true},
		{"replay", EngineOptions{PrefillTileFP8: true, ExactReplay: true, PrefillFP8MMA: true}, true, false, 121, false, false},
		{"invariant", EngineOptions{PrefillTileFP8: true, BatchInvariant: true, PrefillFP8MMA: true}, true, false, 121, false, false},
		{"unqualifiedGPU", EngineOptions{PrefillTileFP8: true}, true, false, 100, false, false},
		{"groupwiseFallback", EngineOptions{PrefillTileFP8: true, PrefillFP8MMA: true}, true, false, 100, false, true},
		{"routed", EngineOptions{PrefillTileFP8: true}, true, true, 121, false, false},
		{"unqualifiedFormat", EngineOptions{PrefillTileFP8: true}, false, false, 121, false, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			result := selectTilePrefill(tc.opts, tc.blockFP8, tc.moe, tc.sm)
			if result.PrefillTileFP8 != tc.wantTile || result.PrefillFP8MMA != tc.wantGroupwise {
				t.Fatalf("got Tile=%v groupwise=%v, want %v %v", result.PrefillTileFP8, result.PrefillFP8MMA, tc.wantTile, tc.wantGroupwise)
			}
		})
	}
}

func TestTilePrefillShapes(t *testing.T) {
	w := GPUWeight{Format: QuantFP8Block, Rows: 5120, Cols: 17408, ScaleCols: 136}
	m := &GPUModelWeights{Layers: []GPULayerWeights{
		{InProjQKV: w, GateProj: w, DownProj: GPUWeight{Format: QuantFP8Block, Rows: 145, Cols: 256, ScaleCols: 2}},
		{GateProj: w, UpProj: GPUWeight{Format: QuantFP8Block, Rows: 435, Cols: 256, ScaleCols: 3}},
	}, LMHead: GPUWeight{Format: QuantFP8Block, Rows: 175, Cols: 256, ScaleCols: 2}}
	got := tilePrefillShapes(m)
	want := []tileProjection{{5120, 17408}, {145, 256}}
	if !slices.Equal(got, want) {
		t.Fatalf("got prepared shapes %v, want %v", got, want)
	}
}
