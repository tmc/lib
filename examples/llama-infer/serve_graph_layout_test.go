//go:build !tpu

package main

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/kv"
)

func testServeLayout() serveLayout {
	return serveLayout{
		kv:      kv.Layout{Codec: kv.BF16, Slots: 64, Layers: 16, Tokens: 2048, Heads: 8, HeadDim: 64},
		weights: serveWeightsBF16,
	}
}

// TestServeCaptureKeyLayout checks that a captured graph is found only
// under the layout it was captured for, and that steps differing only in
// width within one padded bucket, or in sequence length, share a graph.
func TestServeCaptureKeyLayout(t *testing.T) {
	base := testServeLayout()
	sh := serveShapeForCounts(3, 3, 3, false)
	graphs := map[serveCaptureKey]int{base.captureKey(sh): 1}

	layouts := []struct {
		name string
		edit func(*serveLayout)
	}{
		{"fp8 weights", func(l *serveLayout) { l.weights = serveWeightsFP8 }},
		{"fp8 kv", func(l *serveLayout) { l.kv.Codec, l.kv.Scale = kv.FP8E4M3, kv.ScalePerTokenHead }},
		{"kv tokens", func(l *serveLayout) { l.kv.Tokens = 4096 }},
		{"kv slots", func(l *serveLayout) { l.kv.Slots = 32 }},
		{"logprobs", func(l *serveLayout) { l.logprobs = true }},
	}
	for _, tt := range layouts {
		t.Run("layout/"+tt.name, func(t *testing.T) {
			l := base
			tt.edit(&l)
			if l == base {
				t.Fatal("edit left the layout unchanged")
			}
			if g, ok := graphs[l.captureKey(sh)]; ok {
				t.Fatalf("layout %+v selected graph %d captured under %+v", l, g, base)
			}
		})
	}

	widths := []struct {
		name string
		sh   serveShape
	}{
		{"same bucket", serveShapeForCounts(4, 4, 4, false)},
		{"sequence length", func() serveShape { s := sh; s.sequenceTokens = 300; return s }()},
	}
	for _, tt := range widths {
		t.Run("width/"+tt.name, func(t *testing.T) {
			if g, ok := graphs[base.captureKey(tt.sh)]; !ok || g != 1 {
				t.Fatalf("shape %+v under the same layout selected no graph, want the one captured for %+v", tt.sh, sh)
			}
		})
	}

	// A width outside the bucket needs its own graph, in the same set.
	wide := serveShapeForCounts(5, 5, 5, false)
	k := base.captureKey(wide)
	if _, ok := graphs[k]; ok {
		t.Fatalf("shape %+v selected the graph of %+v", wide, sh)
	}
	if k.layout != base {
		t.Fatalf("width change moved the graph to layout %+v, want %+v", k.layout, base)
	}
}

// TestServeStepGraphLayout checks that a step's graph key follows the
// layouts the step addresses: its KV cache layout and its weight format.
func TestServeStepGraphLayout(t *testing.T) {
	l := testServeLayout()
	sh := serveShapeForCounts(1, 1, 1, false)
	bf16 := &serveStep{kvLayout: l.kv}
	fp8 := &serveStep{kvLayout: l.kv, fp8: true}
	longer := &serveStep{kvLayout: l.kv}
	longer.kvLayout.Tokens *= 2

	if got := bf16.captureKey(sh); got != l.captureKey(sh) {
		t.Fatalf("bf16 step key %+v, want %+v", got, l.captureKey(sh))
	}
	for _, s := range []*serveStep{fp8, longer} {
		if s.captureKey(sh) == bf16.captureKey(sh) {
			t.Errorf("step with layout %+v shares the bf16 step's graph key", s.graphLayout())
		}
	}
}
