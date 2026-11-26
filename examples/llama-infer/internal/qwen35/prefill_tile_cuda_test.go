//go:build !darwin && !tpu

package qwen35

import (
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/tile/prefill"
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

func TestTilePrefillBoundary(t *testing.T) {
	w := &GPUWeight{Format: QuantFP8Block, Rows: 145, Cols: 256, ScaleCols: 2}
	prepared := &prefill.Kernel{}
	with := tilePrefill{kernels: map[tileProjection]*prefill.Kernel{{145, 256}: prepared}}
	for _, p := range []*tilePrefill{{}, &with} {
		for _, m := range []int{63, 64, 65} {
			tile := p == &with && m >= 64
			legacy := m <= 64 && !tile
			if (p.kernel(w, m) != nil) != tile || p.useLegacy(w, m) != legacy {
				t.Errorf("prepared=%v M=%d: got tile=%v legacy=%v, want %v %v", p == &with, m, p.kernel(w, m) != nil, p.useLegacy(w, m), tile, legacy)
			}
		}
	}
	absent := &GPUWeight{Format: QuantFP8Block, Rows: 144, Cols: 256, ScaleCols: 2}
	if !with.useLegacy(absent, 64) || with.kernel(absent, 64) != nil {
		t.Fatal("M64 missing shape must retain legacy dispatch")
	}
}
