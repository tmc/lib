//go:build linux && !tpu

package main

import (
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudamem"
)

// prefillPastEnd lists batched prefills that end past a cache of maxSeqLen
// positions: a prompt longer than the cache, and continuations that start
// inside it, at its end, or past it.
func prefillPastEnd(maxSeqLen int) []struct{ start, n int } {
	return []struct{ start, n int }{
		{0, maxSeqLen + 3},
		{maxSeqLen - 2, 3},
		{maxSeqLen, 1},
		{maxSeqLen + 1, 1},
	}
}

func boundsPrompt(n, vocab int) []int32 {
	p := make([]int32, n)
	for i := range p {
		p[i] = int32(1 + i%(vocab-1))
	}
	return p
}

// eachDenseKV calls f with every layer's K and V of a dense sequence cache.
func eachDenseKV(t *testing.T, eng *ModelEngine, seq *SequenceKVCache, f func(name string, buf cudamem.Slice[float32])) {
	t.Helper()
	for l := 0; l < eng.mCfg.NumHiddenLayers; l++ {
		layer, err := seq.Cache.Layer(l)
		if err != nil {
			t.Fatalf("Layer(%d): %v", l, err)
		}
		f(fmt.Sprintf("layer %d K", l), layer.K)
		f(fmt.Sprintf("layer %d V", l), layer.V)
	}
}

// TestBatchedPrefillKVGuardPastMaxSeqLen runs the dense batched prefill with
// prompts that end past MaxSeqLen. Each must be refused before any row is
// written; the per-row check in the batch forward alone would refuse only at
// the first tile past the end, after the earlier tiles were stored. The batch
// forward requires a dense cache of exactly MaxSeqLen rows, so there is no
// room for guard rows here; TestPagedBatchedPrefillKVGuardPastMaxSeqLen
// checks the slots past the end on the paged pool. A prompt of exactly
// MaxSeqLen tokens must then write every row, which shows the store and the
// readback work.
func TestBatchedPrefillKVGuardPastMaxSeqLen(t *testing.T) {
	requireCUDAHardware(t)
	t.Setenv("LLAMA_INFER_CUDA_GRAPH", "")
	t.Setenv("LLAMA_INFER_FP8_KV", "")
	t.Setenv("LLAMA_INFER_PAGED_KV", "")
	cfg := Config{Name: "BatchedPrefillKVBounds", Dim: 256, HiddenDim: 512, NumLayers: 2, NumHeads: 4, NumKVHeads: 2,
		HeadDim: 64, VocabSize: 256, MaxSeqLen: 32, Eps: 1e-5, RopeTheta: 10000, Precision: "f32", TestMode: true}
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if eng.paged != nil || eng.fp8 != nil || eng.mCfg.MaxSeqLen != cfg.MaxSeqLen {
		t.Fatal("engine is not dense with the test's MaxSeqLen")
	}
	seq, err := eng.NewSequenceKV(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(seq.Free)
	kvDim := eng.mCfg.NumKeyValueHeads * eng.mCfg.HeadDim()
	eachDenseKV(t, eng, seq, func(_ string, buf cudamem.Slice[float32]) {
		fill := make([]float32, buf.Len())
		for i := range fill {
			fill[i] = kvBoundsSentinel
		}
		if err := buf.CopyFromHost(fill); err != nil {
			t.Fatalf("fill: %v", err)
		}
	})
	written := func(check func(name string, row, n int)) {
		t.Helper()
		eachDenseKV(t, eng, seq, func(name string, buf cudamem.Slice[float32]) {
			got := make([]float32, buf.Len())
			if err := buf.CopyToHost(got); err != nil {
				t.Fatalf("read %s: %v", name, err)
			}
			for row := 0; row < len(got)/kvDim; row++ {
				n := 0
				for _, v := range got[row*kvDim : (row+1)*kvDim] {
					if v != kvBoundsSentinel {
						n++
					}
				}
				check(name, row, n)
			}
		})
	}

	for _, p := range prefillPastEnd(cfg.MaxSeqLen) {
		if _, _, err := gpuBatchedPrefillPassKVMeasured(eng, seq, boundsPrompt(p.n, cfg.VocabSize), p.start); err == nil {
			t.Errorf("batched prefill of %d tokens at %d with MaxSeqLen %d: got nil error, want refusal", p.n, p.start, cfg.MaxSeqLen)
		}
	}
	written(func(name string, row, n int) {
		if n != 0 {
			t.Errorf("refused prefills: %s row %d: %d of %d elements written", name, row, n, kvDim)
		}
	})

	if _, _, err := gpuBatchedPrefillPassKVMeasured(eng, seq, boundsPrompt(cfg.MaxSeqLen, cfg.VocabSize), 0); err != nil {
		t.Fatalf("batched prefill of %d tokens with MaxSeqLen %d: %v", cfg.MaxSeqLen, cfg.MaxSeqLen, err)
	}
	written(func(name string, row, n int) {
		if n == 0 {
			t.Errorf("%s row %d: never written (store or readback broken)", name, row)
		}
	})
}

// TestPagedBatchedPrefillKVGuardPastMaxSeqLen runs the batched prefill on the
// paged pool with prompts that end past MaxSeqLen. Each must be refused before
// any slot is written or any block taken. A prompt of exactly MaxSeqLen tokens
// must then write the sequence's slots below MaxSeqLen and leave every other
// slot untouched: those past the window in its last block, and every other
// block.
func TestPagedBatchedPrefillKVGuardPastMaxSeqLen(t *testing.T) {
	eng, cfg := newPagedBoundsEngine(t)
	seq, err := eng.NewSequenceKV(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(seq.Free)
	fillPagedPool(t, eng.paged)

	for _, p := range prefillPastEnd(cfg.MaxSeqLen) {
		if _, _, err := gpuBatchedPrefillPassKVMeasured(eng, seq, boundsPrompt(p.n, cfg.VocabSize), p.start); err == nil {
			t.Errorf("batched prefill of %d tokens at %d with MaxSeqLen %d: got nil error, want refusal", p.n, p.start, cfg.MaxSeqLen)
		}
	}
	if b := seq.paged.table(); len(b) != 0 {
		t.Errorf("refused prefills: sequence took blocks %v", b)
	}
	checkPagedPool(t, eng.paged, seq.paged, func(name string, block, slot, _, n int) {
		if n != 0 {
			t.Errorf("refused prefills: %s block %d slot %d: %d elements written", name, block, slot, n)
		}
	})

	if _, _, err := gpuBatchedPrefillPassKVMeasured(eng, seq, boundsPrompt(cfg.MaxSeqLen, cfg.VocabSize), 0); err != nil {
		t.Fatalf("batched prefill of %d tokens with MaxSeqLen %d: %v", cfg.MaxSeqLen, cfg.MaxSeqLen, err)
	}
	if err := eng.paged.CheckStatus(); err != nil {
		t.Errorf("paged status: %v", err)
	}
	checkPagedPool(t, eng.paged, seq.paged, func(name string, block, slot, pos, n int) {
		switch {
		case pos >= 0 && pos < cfg.MaxSeqLen && n == 0:
			t.Errorf("%s block %d slot %d (pos %d): never written (store, readback or layout broken)", name, block, slot, pos)
		case (pos < 0 || pos >= cfg.MaxSeqLen) && n != 0:
			t.Errorf("%s block %d slot %d (pos %d): %d elements overwritten past MaxSeqLen %d", name, block, slot, pos, n, cfg.MaxSeqLen)
		}
	})
}
