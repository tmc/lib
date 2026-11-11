//go:build linux && !tpu

package main

// Device qualification for LLAMA_INFER_CUDALAYER=1. It needs a CUDA device
// and LIB_CUDA_HARDWARE_TEST=1, like the other hardware tests here; without
// them it skips, and a skip is not a pass.

import (
	"context"
	"math"
	"testing"
	"time"
)

// TestCudalayerStepMatchesDense runs one batched decode step of a small f32
// model through the dense kernels and through the cudalayer kernels, after
// checking that the cudalayer runtime is built and applies to every layer,
// and requires the same tokens and logits within 1e-3. Run it under
// compute-sanitizer --tool memcheck to check the kernels' shared memory.
func TestCudalayerStepMatchesDense(t *testing.T) {
	requireCUDAHardware(t)
	cfg := Config{
		Name: "CudalayerStepModel", Dim: 256, HiddenDim: 512, NumLayers: 2,
		NumHeads: 4, NumKVHeads: 2, HeadDim: 64, VocabSize: 256, MaxSeqLen: 64,
		Eps: 1e-5, RopeTheta: 10000.0, Precision: "f32", TestMode: true,
	}
	t.Setenv("LLAMA_INFER_CUDA_GRAPH", "")
	t.Setenv("LLAMA_INFER_PAGED_KV", "")
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	prompts := [][]int32{{10, 20, 30, 40, 50, 60, 70}, {60, 70, 80}}
	step := func(layer bool) ([]int32, []float32) {
		if layer {
			t.Setenv("LLAMA_INFER_CUDALAYER", "1")
		} else {
			t.Setenv("LLAMA_INFER_CUDALAYER", "")
		}
		sp, err := newGPUBatchScratchpad(eng.dev, eng.memory, &eng.mCfg, len(prompts))
		if err != nil {
			t.Fatal(err)
		}
		defer sp.Free()
		if layer != (sp.layer != nil) {
			t.Fatalf("cudalayer=%v but runtime present=%v", layer, sp.layer != nil)
		}
		for i := range eng.weights.Layers {
			if got := sp.layer.applies(&eng.weights.Layers[i], len(prompts), false); got != layer {
				t.Fatalf("layer %d: cudalayer applies=%v, want %v", i, got, layer)
			}
		}
		caches := make([]*SequenceKVCache, len(prompts))
		tokens := make([]int32, len(prompts))
		positions := make([]int, len(prompts))
		for i, p := range prompts {
			c, err := eng.NewSequenceKV(cfg)
			if err != nil {
				t.Fatal(err)
			}
			defer c.Free()
			next, _, err := gpuPrefillPassKVMeasured(eng, cfg, c, p)
			if err != nil {
				t.Fatal(err)
			}
			caches[i], tokens[i], positions[i] = c, next, len(p)
		}
		if err := eng.bindPagedBatch(sp, caches, positions); err != nil {
			t.Fatal(err)
		}
		next, _, err := GPUForwardBatchKV(ctx, eng, sp, caches, tokens, positions)
		if err != nil {
			t.Fatalf("cudalayer=%v step: %v", layer, err)
		}
		logits := make([]float32, len(prompts)*cfg.VocabSize)
		if err := sp.Logits.Slice(0, len(logits)).CopyToHost(logits); err != nil {
			t.Fatal(err)
		}
		return next, logits
	}
	wantTok, want := step(false)
	gotTok, got := step(true)
	worst := 0.0
	for i := range got {
		d := math.Abs(float64(got[i]) - float64(want[i]))
		if math.IsNaN(d) || d > 1e-3+1e-3*math.Abs(float64(want[i])) {
			t.Fatalf("logit %d: cudalayer %g, dense %g", i, got[i], want[i])
		}
		worst = max(worst, d)
	}
	t.Logf("cudalayer step: tokens %v (dense %v), %d logits, max abs difference %g", gotTok, wantTok, len(got), worst)
	for i := range gotTok {
		if gotTok[i] != wantTok[i] {
			t.Errorf("token %d: cudalayer %d, dense %d", i, gotTok[i], wantTok[i])
		}
	}
}
