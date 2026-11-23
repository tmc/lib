//go:build linux

package main

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestCUDABatchAllowedRows(t *testing.T) {
	t.Setenv("DS4_CUDA_HC_BATCH", "1")
	t.Setenv("DS4_CUDA_DISABLE_DENSE_D2R", "1")
	t.Setenv("DS4_CUDA_BATCH_ARENA_FILL", "")
	f := cudaSynthFoundation(t)
	for _, tc := range []struct {
		name         string
		width        int
		chunkedArena bool
	}{
		{"verify_batch", 8, true},
		{"prefill_batch", 128, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const context = 4096
			const maskWords = context/4 + 2
			f.disableChunkedArena = !tc.chunkedArena
			arena := cuda.NewArena(f.device)
			t.Cleanup(func() {
				if err := arena.Close(); err != nil {
					t.Error(err)
				}
			})
			model := &cudaModel{}
			model.output.weight.dimensions = []uint64{4096, 64}
			r := &cudaRuntime{
				cudaFoundation: f,
				model:          model,
				arena:          arena,
				ctx:            context,
			}
			r.state.allowed = cuda.AllocIn[uint32](arena, "test-scalar-mask", maskWords)
			if err := arena.Err(); err != nil {
				t.Fatal(err)
			}
			batch, err := newCUDABatchResources(r, tc.width, tc.name == "verify_batch")
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() {
				if err := batch.Close(); err != nil {
					t.Error(err)
				}
			})
			if tc.name == "verify_batch" {
				r.verifyBatch = batch
			} else {
				r.batch = batch
			}

			values := make([]uint32, maskWords)
			checkMasks := func(marked bool) {
				t.Helper()
				base := uint64(batch.rowMasks.Ptr())
				end := base + uint64(batch.rowMasks.SizeBytes())
				last := base
				for i := range batch.rows {
					row := batch.rows[i].allowed
					addr := uint64(row.Ptr())
					if row.Len() != maskWords || addr%256 != 0 || addr < last || addr+uint64(row.SizeBytes()) > end {
						t.Fatalf("row %d outside aligned, disjoint mask extent", i)
					}
					last = addr + uint64(row.SizeBytes())
					if err := row.CopyToHost(values); err != nil {
						t.Fatal(err)
					}
					want := uint32(1)
					if marked && (i == 0 || i == len(batch.rows)-1) {
						want = uint32(i + 2)
					}
					for j, got := range values {
						if got != want {
							t.Fatalf("mask %d word %d = %d, want %d", i, j, got, want)
						}
					}
				}
			}
			checkMasks(false)
			for _, i := range []int{0, len(batch.rows) - 1} {
				for j := range values {
					values[j] = uint32(i + 2)
				}
				if err := batch.rows[i].allowed.CopyFromHost(values); err != nil {
					t.Fatal(err)
				}
			}
			checkMasks(true)
			if err := r.Reset(); err != nil {
				t.Fatal(err)
			}
			checkMasks(false)
			t.Logf("initialized and reset %d disjoint masks with %d words each", len(batch.rows), maskWords)
		})
	}
}
