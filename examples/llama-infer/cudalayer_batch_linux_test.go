//go:build linux && !tpu

package main

import (
	"context"
	"os"
	"slices"
	"testing"
	"time"
)

// cudalayerDecodeTolerance bounds the absolute difference between a batched
// decode step's logits and the float32 CPU Forward. On the GB10 the pinned
// checkpoint measured 1.52e-4 through the cudalayer kernels and 7.6e-5
// through forward.cu's batch kernels, over 3 rows x 8 steps x 128256 logits:
// both sum the same float32 products in a different order from Forward.
// 1e-3 is the bound TestRealCheckpointCUDAMatchesCPU uses for the dense
// path and leaves 6x headroom; a launch or indexing fault moves logits by
// O(1) or fails the step outright.
const cudalayerDecodeTolerance = 1e-3

// TestCudalayerBatchDecodeMatchesCPU prefills three prompts, decodes eight
// batched steps with forward.cu's batch kernels and then with
// LLAMA_INFER_CUDALAYER=1, and checks each against greedy decoding with the
// CPU Forward: the tokens must be identical and every step's logits within
// cudalayerDecodeTolerance.
func TestCudalayerBatchDecodeMatchesCPU(t *testing.T) {
	requireCUDAHardware(t)
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	weights, mcfg, err := LoadModel(path)
	if err != nil {
		t.Fatal(err)
	}
	requireCUDAParityCheckpoint(t, path, mcfg)
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "f32"
	cfg.MaxSeqLen = 64
	t.Setenv("LLAMA_INFER_CUDA_GRAPH", "")
	t.Setenv("LLAMA_INFER_PAGED_KV", "")
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}

	prompts := [][]int32{
		{128000, 791, 6864, 315, 9822, 374},
		{128000, 16, 489, 220, 16, 284},
		{128000, 40, 1093, 311, 8343},
	}
	const steps = 8

	// Greedy CPU reference: per row, the prefill token followed by one
	// token per step, and the logits each step produced.
	kvDim := mcfg.NumKeyValueHeads * mcfg.HeadDim()
	wantToks := make([][]int32, len(prompts))
	wantLogits := make([][][]float32, len(prompts))
	for i, p := range prompts {
		kv := NewKVCacheState(mcfg.NumHiddenLayers, cfg.MaxSeqLen, kvDim)
		var logits []float32
		for pos, tok := range p {
			logits = Forward(weights, mcfg, kv, tok, pos)
		}
		wantToks[i] = []int32{argmaxLogit(logits)}
		for s := range steps {
			logits = Forward(weights, mcfg, kv, wantToks[i][s], len(p)+s)
			wantToks[i] = append(wantToks[i], argmaxLogit(logits))
			wantLogits[i] = append(wantLogits[i], logits)
		}
	}

	for _, tt := range []struct {
		name  string
		layer string // LLAMA_INFER_CUDALAYER
	}{
		{"dense", ""},
		{"cudalayer", "1"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Setenv("LLAMA_INFER_CUDALAYER", tt.layer)
			toks, logits := cudalayerBatchDecode(t, eng, cfg, prompts, steps)
			worst := 0.0
			for i := range prompts {
				if !slices.Equal(toks[i], wantToks[i]) {
					t.Errorf("row %d tokens %v, CPU greedy %v", i, toks[i], wantToks[i])
					continue
				}
				for s := range steps {
					d := maxAbsDifference(logits[i][s], wantLogits[i][s])
					if !(d <= cudalayerDecodeTolerance) {
						t.Errorf("row %d step %d: max abs logit difference %g, want <= %g", i, s, d, cudalayerDecodeTolerance)
					}
					worst = max(worst, d)
				}
			}
			t.Logf("max abs logit difference %g over %d rows x %d steps", worst, len(prompts), steps)
		})
	}
}

// cudalayerBatchDecode prefills each prompt into its own sequence cache, then
// decodes steps batched steps. It returns, per row, the prefill token and one
// token per step, and each step's logits.
func cudalayerBatchDecode(t *testing.T, eng *ModelEngine, cfg Config, prompts [][]int32, steps int) ([][]int32, [][][]float32) {
	t.Helper()
	sp, err := newGPUBatchScratchpad(eng.dev, eng.memory, &eng.mCfg, len(prompts))
	if err != nil {
		t.Fatal(err)
	}
	defer sp.Free()
	if want := cudalayerEnabled(); (sp.layer != nil) != want {
		t.Fatalf("cudalayer runtime present = %v, want %v", sp.layer != nil, want)
	}
	if sp.layer != nil && !sp.layer.applies(&eng.weights.Layers[0], len(prompts), false) {
		t.Fatal("cudalayer runtime does not apply to layer 0")
	}

	caches := make([]*SequenceKVCache, len(prompts))
	tokens := make([]int32, len(prompts))
	positions := make([]int, len(prompts))
	toks := make([][]int32, len(prompts))
	for i, p := range prompts {
		c, err := eng.NewSequenceKV(cfg)
		if err != nil {
			t.Fatal(err)
		}
		defer c.Free()
		next, _, err := gpuPrefillPassKVMeasured(eng, cfg, c, p)
		if err != nil {
			t.Fatalf("prefill row %d: %v", i, err)
		}
		caches[i], tokens[i], positions[i] = c, next, len(p)
		toks[i] = []int32{next}
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()
	vocab := eng.mCfg.VocabSize
	logits := make([][][]float32, len(prompts))
	for s := range steps {
		if err := eng.bindKVBatch(sp, caches, positions); err != nil {
			t.Fatalf("step %d bind: %v", s, err)
		}
		next, _, err := GPUForwardBatchKV(ctx, eng, sp, caches, tokens, positions)
		if err != nil {
			t.Fatalf("step %d: %v", s, err)
		}
		all := make([]float32, len(prompts)*vocab)
		if err := sp.Logits.Slice(0, len(all)).CopyToHost(all); err != nil {
			t.Fatalf("step %d logits: %v", s, err)
		}
		for i := range prompts {
			logits[i] = append(logits[i], all[i*vocab:(i+1)*vocab])
			toks[i] = append(toks[i], next[i])
			tokens[i] = next[i]
			positions[i]++
		}
	}
	return toks, logits
}

// argmaxLogit returns the index of the largest logit, the lowest on a tie.
func argmaxLogit(v []float32) int32 {
	best := 0
	for i := range v {
		if v[i] > v[best] {
			best = i
		}
	}
	return int32(best)
}
