//go:build linux

package main

import (
	"errors"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/ds4-min/dsv4"
)

func TestUnwrapCUDAStateSessionRejectsForeignBackends(t *testing.T) {
	if _, _, err := unwrapCUDAStateSession(nil); !errors.Is(err, dsv4.ErrUnimplemented) {
		t.Fatalf("nil backend err = %v, want ErrUnimplemented", err)
	}
	if _, _, err := unwrapCUDAStateSession(&stateSessionBackend{}); !errors.Is(err, dsv4.ErrUnimplemented) {
		t.Fatalf("empty stateSessionBackend err = %v, want ErrUnimplemented", err)
	}
	adapter := &cudaStateAdapter{runtime: &cudaRuntime{}}
	state := &cudaRequestState{owner: adapter, runtime: adapter.runtime}
	gotAdapter, gotState, err := unwrapCUDAStateSession(&batchStateSessionBackend{
		stateSessionBackend: &stateSessionBackend{backend: adapter, state: state},
	})
	if err != nil || gotAdapter != adapter || gotState != state {
		t.Fatalf("unwrap batch CUDA session = (%v, %v, %v)", gotAdapter, gotState, err)
	}
}

func TestCUDADSparkPreparedAdapterDelegatesPrepare(t *testing.T) {
	d := dsparkDraftGuardFixture(t)
	adapter := &cudaDSparkPreparedAdapter{cudaDSparkDrafter: d}
	if err := adapter.PrepareHistory([]int{1, 2, 3}); err != nil {
		t.Fatalf("PrepareHistory valid: %v", err)
	}
	if err := adapter.PrepareHistory([]int{9, 2, 3}); err == nil || !strings.Contains(err.Error(), "history mismatch") {
		t.Fatalf("PrepareHistory mismatch err = %v", err)
	}
}

func TestCUDASpeculativeRowTopsWidths2To8(t *testing.T) {
	for n := 2; n <= 8; n++ {
		rows := make([][]float32, n)
		for i := range rows {
			row := make([]float32, 16)
			row[(i+3)%16] = 5.0
			rows[i] = row
		}
		tops, err := cudaSpeculativeRowTops(1, rows, n)
		if err != nil {
			t.Fatalf("n=%d: %v", n, err)
		}
		if len(tops) != n || tops[0] != 1 {
			t.Fatalf("n=%d: tops=%v", n, tops)
		}
		for i := 1; i < n; i++ {
			want := (i - 1 + 3) % 16
			if tops[i] != want {
				t.Fatalf("n=%d top[%d]=%d want=%d", n, i, tops[i], want)
			}
		}
	}
}
