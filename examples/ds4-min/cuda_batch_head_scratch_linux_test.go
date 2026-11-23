//go:build linux

package main

import (
	"errors"
	"testing"

	"github.com/tmc/lib/examples/ds4-min/dsv4"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestBatchReadoutAllocationFailureRestoresPrefillScratch(t *testing.T) {
	prefill := new(cudaBatchResources)
	r := &cudaRuntime{cudaFoundation: new(cudaFoundation), batch: prefill}
	var rows [][]float32
	if err := r.evalBatchReadoutMode([]int{1, 2}, 0, true, &rows, false, false); err == nil {
		t.Fatal("readout allocation without a device succeeded")
	}
	if r.batch != prefill || r.verifyBatch != nil || r.failed == nil || rows != nil || r.pos != 0 {
		t.Fatal("failed readout allocation changed prefill ownership or frontier")
	}
}

func TestBatchReadoutKeepsClosingScratch(t *testing.T) {
	t.Setenv("DS4_CUDA_PREFILL_COMPACT_SCRATCH", "1")
	prefill := &cudaBatchResources{rows: make([]cudaTokenState, 127)}
	verify := &cudaBatchResources{closing: true}
	r := &cudaRuntime{cudaFoundation: new(cudaFoundation), batch: prefill, verifyBatch: verify}
	var rows [][]float32
	err := r.evalBatchReadoutMode([]int{1, 2}, 0, true, &rows, false, false)
	if !errors.Is(err, dsv4.ErrClosed) {
		t.Fatalf("closing verifier scratch: got %v, want %v", err, dsv4.ErrClosed)
	}
	if r.batch != prefill || r.verifyBatch != verify || r.failed != err || rows != nil || r.pos != 0 {
		t.Fatal("closing verifier scratch changed batch ownership or frontier")
	}
}

func TestCUDABatchHeadScratch(t *testing.T) {
	const vocab = 129280
	t.Setenv("DS4_CUDA_HC_BATCH", "1")
	t.Setenv("DS4_CUDA_DISABLE_DENSE_D2R", "1")
	t.Setenv("DS4_CUDA_BATCH_ARENA_FILL", "")
	f := cudaSynthFoundation(t)
	model := new(cudaModel)
	model.output.weight.dimensions = []uint64{cudaWidth, vocab}
	r := &cudaRuntime{cudaFoundation: f, model: model, ctx: 512}
	mainArena := cuda.NewArena(f.device)
	t.Cleanup(func() {
		if err := mainArena.Close(); err != nil {
			t.Error(err)
		}
	})
	r.allocTokenState(mainArena, &r.state.cudaTokenState, "terminal-", true, cuda.Slice[uint32]{})
	if err := mainArena.Err(); err != nil {
		t.Fatal(err)
	}
	if r.state.logits.Len() != vocab || r.state.outputMixed.Len() != 2*cudaWidth {
		t.Fatal("the terminal head has no workspace")
	}
	seen := map[uint64]bool{uint64(r.state.logits.Ptr()): true}
	for _, tc := range []struct {
		name    string
		readout bool
	}{
		{"prefill", false},
		{"readout", true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b, err := newCUDABatchResources(r, cudaSpeculativeMaxBatch, tc.readout)
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := b.Close(); err != nil {
					t.Error(err)
				}
			})
			var bytes uintptr
			for i := range b.rows {
				s := &b.rows[i]
				if tc.readout {
					if s.logits.Len() != vocab || s.outputMixed.Len() != 2*cudaWidth {
						t.Fatalf("row %d lacks a complete readout", i)
					}
					p := uint64(s.logits.Ptr())
					if p == 0 || seen[p] {
						t.Fatalf("row %d has a missing or shared vocabulary buffer", i)
					}
					seen[p] = true
				} else if s.logits.Ptr() != 0 || s.outputMixed.Ptr() != 0 {
					t.Fatalf("prefill spare row %d has unused head storage", i)
				}
				bytes += s.logits.SizeBytes() + s.outputMixed.SizeBytes()
			}
			t.Logf("slot=%s spare_rows=%d spare_head_bytes=%d terminal_head_words=%d",
				tc.name, len(b.rows), bytes, r.state.logits.Len())
		})
	}
}
