//go:build linux && !tpu

package main

import (
	"fmt"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudamem"
)

// kvBoundsSentinel fills KV storage before a bounds test writes it, so an
// element still equal to it was never stored.
const kvBoundsSentinel = float32(-24680.5)

// newPagedBoundsEngine returns an eager CUDA engine on the paged KV pool.
// MaxSeqLen 24 is not a multiple of the 16-token block, so a sequence's last
// block has slots past the context window. Its block table covers those
// slots, so the table-width check does not refuse a position there; only the
// context-window bound does.
func newPagedBoundsEngine(t *testing.T) (*ModelEngine, Config) {
	t.Helper()
	requireCUDAHardware(t)
	t.Setenv("LLAMA_INFER_CUDA_GRAPH", "")
	t.Setenv("LLAMA_INFER_FP8_KV", "")
	t.Setenv("LLAMA_INFER_PAGED_KV", "1")
	t.Setenv("LLAMA_INFER_PAGED_KV_SEQS", "2")
	cfg := Config{Name: "PagedKVBounds", Dim: 256, HiddenDim: 512, NumLayers: 2, NumHeads: 4, NumKVHeads: 2,
		HeadDim: 64, VocabSize: 256, MaxSeqLen: 24, Eps: 1e-5, RopeTheta: 10000, Precision: "f32", TestMode: true}
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	if eng.paged == nil || eng.scratch.graph != nil || eng.fp8 != nil {
		t.Fatal("engine is not paged and eager")
	}
	if eng.mCfg.MaxSeqLen != cfg.MaxSeqLen {
		t.Fatalf("engine MaxSeqLen = %d, want %d", eng.mCfg.MaxSeqLen, cfg.MaxSeqLen)
	}
	if pc := eng.paged.cfg; pc.MaxBlocksPerSeq*pc.BlockSize <= cfg.MaxSeqLen {
		t.Fatalf("%d blocks of %d tokens leave no slot past MaxSeqLen %d", pc.MaxBlocksPerSeq, pc.BlockSize, cfg.MaxSeqLen)
	}
	return eng, cfg
}

// fillPagedPool sets every slot of every layer's K and V pool to
// kvBoundsSentinel.
func fillPagedPool(t *testing.T, rt *pagedKVRuntime) {
	t.Helper()
	eachPagedPool(t, rt, func(_ string, buf cudamem.Slice[float32]) {
		fill := make([]float32, buf.Len())
		for i := range fill {
			fill[i] = kvBoundsSentinel
		}
		if err := buf.CopyFromHost(fill); err != nil {
			t.Fatalf("fill: %v", err)
		}
	})
}

// checkPagedPool reads back every layer's K and V pool and reports, for each
// slot of each block, how many elements differ from the sentinel. pos is the
// position seq stores in that slot, or -1 if the slot is not in seq's block
// table.
func checkPagedPool(t *testing.T, rt *pagedKVRuntime, seq *pagedSequence, check func(name string, block, slot, pos, written int)) {
	t.Helper()
	bs := rt.cfg.BlockSize
	kvDim := rt.kvHeads * rt.headDim
	index := map[int]int{}
	for i, b := range seq.table() {
		index[b] = i
	}
	eachPagedPool(t, rt, func(name string, buf cudamem.Slice[float32]) {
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
			block, slot := row/bs, row%bs
			pos := -1
			if i, ok := index[block]; ok {
				pos = i*bs + slot
			}
			check(name, block, slot, pos, n)
		}
	})
}

func eachPagedPool(t *testing.T, rt *pagedKVRuntime, f func(name string, buf cudamem.Slice[float32])) {
	t.Helper()
	for l := 0; l < rt.layers; l++ {
		k, v, err := rt.layerPool(l)
		if err != nil {
			t.Fatal(err)
		}
		f(fmt.Sprintf("layer %d K", l), k)
		f(fmt.Sprintf("layer %d V", l), v)
	}
}

// TestPagedKVStepGuardPastMaxSeqLen steps a paged sequence past MaxSeqLen. A
// step at pos >= MaxSeqLen must be refused before it takes a block, and must
// leave every pool slot that does not hold one of the sequence's positions
// below MaxSeqLen untouched: the slots past the window in its last block, and
// every other block. The slots below MaxSeqLen must have been written, which
// shows the store, the readback and the slot layout all work.
func TestPagedKVStepGuardPastMaxSeqLen(t *testing.T) {
	eng, cfg := newPagedBoundsEngine(t)
	seq, err := eng.NewSequenceKV(cfg)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(seq.Free)
	fillPagedPool(t, eng.paged)

	const steps = 3
	tok := int32(3)
	refused := 0
	for pos := 0; pos < cfg.MaxSeqLen+steps; pos++ {
		blocks := len(seq.paged.table())
		next, err := GPUForwardPassKV(eng, cfg, seq, tok, pos)
		if pos < cfg.MaxSeqLen {
			if err != nil {
				t.Fatalf("GPUForwardPassKV(pos=%d): %v", pos, err)
			}
			tok = next
			continue
		}
		if err == nil {
			t.Errorf("GPUForwardPassKV(pos=%d) with MaxSeqLen %d: got nil error, want refusal", pos, cfg.MaxSeqLen)
			continue
		}
		if got := len(seq.paged.table()); got != blocks {
			t.Errorf("refused step at pos %d: block table grew from %d to %d blocks", pos, blocks, got)
		}
		refused++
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
	t.Logf("refused %d of %d steps past MaxSeqLen %d; sequence holds blocks %v", refused, steps, cfg.MaxSeqLen, seq.paged.table())
}
