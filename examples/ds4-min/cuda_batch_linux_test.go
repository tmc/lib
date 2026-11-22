//go:build linux

package main

import (
	"errors"
	"testing"
)

func TestEnsureBatchRetriesAfterAllocationFailure(t *testing.T) {
	r := new(cudaRuntime)
	wantErr := errors.New("allocation failed")
	calls := 0
	failedHC := &cudaHC{ready: true}
	allocate := func() (*cudaBatchResources, error) {
		calls++
		if calls == 1 {
			return &cudaBatchResources{hc: []*cudaHC{failedHC}}, wantErr
		}
		return &cudaBatchResources{
			rows: make([]cudaTokenState, r.prefillWidth()-1),
			hc:   make([]*cudaHC, r.prefillWidth()-1),
		}, nil
	}
	if err := r.ensureBatch(r.prefillWidth(), allocate); !errors.Is(err, wantErr) {
		t.Fatalf("first allocation error = %v, want %v", err, wantErr)
	}
	if r.batch != nil {
		t.Fatal("failed allocation installed its resources")
	}
	if failedHC.ready {
		t.Fatal("failed allocation did not close partial resources")
	}
	if err := r.ensureBatch(r.prefillWidth(), allocate); err != nil {
		t.Fatalf("retry: %v", err)
	}
	if r.batch == nil || calls != 2 {
		t.Fatalf("retry installed resources = %v, calls = %d", r.batch != nil, calls)
	}
	if err := r.ensureBatch(r.prefillWidth(), allocate); err != nil {
		t.Fatalf("reuse: %v", err)
	}
	if calls != 2 {
		t.Fatalf("reuse called allocator; calls = %d", calls)
	}
}

func TestEnsureBatchRejectsIncompleteResources(t *testing.T) {
	r := new(cudaRuntime)
	err := r.ensureBatch(r.prefillWidth(), func() (*cudaBatchResources, error) {
		return nil, nil
	})
	if err == nil || r.batch != nil {
		t.Fatalf("ensureBatch() = %v, resources = %v", err, r.batch)
	}
	err = r.ensureBatch(r.prefillWidth(), func() (*cudaBatchResources, error) {
		return &cudaBatchResources{
			rows: make([]cudaTokenState, r.prefillWidth()-2),
			hc:   make([]*cudaHC, r.prefillWidth()-1),
		}, nil
	})
	if err == nil || r.batch != nil {
		t.Fatalf("ensureBatch(short rows) = %v, resources = %v", err, r.batch)
	}
}

func TestEnsureBatchConfiguredWidth(t *testing.T) {
	// Completeness is judged against the configured chunk, not the maximum:
	// resources for a smaller chunk are complete, and one row short is not.
	for _, width := range []int{256, 2048, 4096} {
		resources := func(rows int) func() (*cudaBatchResources, error) {
			return func() (*cudaBatchResources, error) {
				return &cudaBatchResources{rows: make([]cudaTokenState, rows), hc: make([]*cudaHC, width-1)}, nil
			}
		}
		r := &cudaRuntime{prefillChunk: width}
		if err := r.ensureBatch(r.prefillWidth(), resources(width-2)); err == nil || r.batch != nil {
			t.Fatalf("width %d: short rows accepted", width)
		}
		if err := r.ensureBatch(r.prefillWidth(), resources(width-1)); err != nil || r.batch == nil {
			t.Fatalf("width %d: complete resources rejected: %v", width, err)
		}
		if err := r.SetPrefillChunk(width); err != nil {
			t.Fatalf("width %d: same chunk after allocation: %v", width, err)
		}
		// 4096, 2304 and 256: a valid chunk other than width.
		if other := 4352 - width; r.SetPrefillChunk(other) == nil {
			t.Fatalf("width %d: chunk changed to %d after allocation", width, other)
		}
	}
}

func TestCUDARejectsInvalidInternalBatchLengths(t *testing.T) {
	r := new(cudaRuntime)
	if err := r.evalBatch([]int{1}, 0, false); err == nil {
		t.Fatal("evalBatch accepted one token")
	}
	if err := r.evalBatch(make([]int, cudaPrefillGroupWidth+1), 0, false); err == nil {
		t.Fatal("evalBatch accepted too many tokens")
	}
	if err := r.evalLayerBatch(nil, nil, 0, nil, 0); err == nil {
		t.Fatal("evalLayerBatch accepted missing rows")
	}
}

func TestCUDASetPrefillChunk(t *testing.T) {
	if got := new(cudaRuntime).prefillWidth(); got != defaultPrefillChunk {
		t.Fatalf("unset prefill width = %d, want %d", got, defaultPrefillChunk)
	}
	for _, tt := range []struct {
		chunk int
		ok    bool
	}{
		{128, false}, {256, true}, {300, false}, {2048, true}, {4096, true}, {4352, false}, {8192, false},
	} {
		r := new(cudaRuntime)
		err := r.SetPrefillChunk(tt.chunk)
		if (err == nil) != tt.ok {
			t.Errorf("SetPrefillChunk(%d) = %v, want ok=%v", tt.chunk, err, tt.ok)
		}
		if err == nil && r.prefillWidth() != tt.chunk {
			t.Errorf("SetPrefillChunk(%d): width %d", tt.chunk, r.prefillWidth())
		}
	}
	// Batch resources are sized to the chunk, so it cannot change under them.
	r := &cudaRuntime{prefillChunk: 2048, batch: new(cudaBatchResources)}
	if err := r.SetPrefillChunk(4096); err == nil {
		t.Fatal("chunk changed after batch allocation")
	}
	if err := r.SetPrefillChunk(2048); err != nil {
		t.Fatalf("same chunk after batch allocation: %v", err)
	}
}
