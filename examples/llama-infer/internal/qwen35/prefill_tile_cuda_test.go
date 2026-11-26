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

func TestSelectTilePanelPrefill(t *testing.T) {
	opts := EngineOptions{PrefillTileFP8Panel: true}
	if have := selectTilePrefill(opts, true, false, 121); !have.PrefillTileFP8Panel || !have.PrefillFP8MMA || have.PrefillTileFP8 {
		t.Fatalf("panel requires groupwise fallback but leaves ordinary Tile off: %+v", have)
	}
	if have := selectTilePrefill(opts, true, false, 100); have.PrefillTileFP8Panel || have.PrefillFP8MMA {
		t.Fatalf("unqualified device enabled panel prefill: %+v", have)
	}
	for _, exact := range []EngineOptions{
		{PrefillTileFP8Panel: true, PrefillTileFP8: true, PrefillFP8MMA: true, BatchInvariant: true},
		{PrefillTileFP8Panel: true, PrefillTileFP8: true, PrefillFP8MMA: true, ExactReplay: true},
	} {
		if have := selectTilePrefill(exact, true, false, 121); have.PrefillTileFP8Panel || have.PrefillTileFP8 || have.PrefillFP8MMA {
			t.Fatalf("exact mode enabled packed prefill: %+v", have)
		}
	}
}

func TestTilePanelPrefillShapes(t *testing.T) {
	weight := func(n, k int) GPUWeight {
		return GPUWeight{Format: QuantFP8Block, Rows: n, Cols: k, ScaleCols: k / 128}
	}
	m := &GPUModelWeights{Layers: []GPULayerWeights{
		{KProj: weight(1024, 5120), QProj: weight(5120, 5120), GateProj: weight(17408, 5120)},
		{VProj: weight(1024, 5120), DownProj: weight(5120, 17408), OProj: weight(5120, 4096)},
	}}
	if got, want := tilePanelPrefillShapes(m), []tileProjection{{5120, 5120}, {1024, 5120}, {17408, 5120}}; !slices.Equal(got, want) {
		t.Fatalf("got prepared panel shapes %v, want %v", got, want)
	}
	k := &prefill.Kernel{}
	p := tilePrefill{panel: true, kernels: map[tileProjection]*prefill.Kernel{{5120, 5120}: k}}
	w := &m.Layers[0].QProj
	for _, tokens := range []int{63, 64, 65, 276, 277, 278, 512} {
		if got := p.kernel(w, tokens) == k; got != (tokens == 277) {
			t.Errorf("M=%d prepared panel=%t", tokens, got)
		}
	}
	if !p.useLegacy(w, 64) {
		t.Fatal("panel mode must retain the legacy cutoff at M64")
	}
}

func TestSelectTileOverlapPrefill(t *testing.T) {
	for _, test := range []struct {
		name                        string
		fp8, moe, invariant, replay bool
		sm                          int
		want                        bool
	}{
		{"dense GB10", true, false, false, false, 121, true},
		{"MoE", true, true, false, false, 121, false},
		{"NVFP4", false, false, false, false, 121, false},
		{"other architecture", true, false, false, false, 120, false},
		{"batch invariant", true, false, true, false, 121, false},
		{"exact replay", true, false, false, true, 121, false},
	} {
		t.Run(test.name, func(t *testing.T) {
			for _, wide := range []bool{false, true} {
				opts := EngineOptions{
					PrefillTileFP8Wide:    wide,
					PrefillTileFP8Overlap: !wide,
					BatchInvariant:        test.invariant,
					ExactReplay:           test.replay,
				}
				got := selectTilePrefill(opts, test.fp8, test.moe, test.sm)
				if got.PrefillTileFP8Overlap != (!wide && test.want) || got.PrefillTileFP8Wide != (wide && test.want) || got.PrefillFP8MMA != test.want ||
					got.PrefillTileFP8Panel || got.PrefillTileFP8 {
					t.Fatalf("selectTilePrefill = %+v, want overlap and groupwise fallback %t", got, test.want)
				}
			}
		})
	}
}
