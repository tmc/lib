package lock_test

import (
	"context"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

func TestHandleCloseNilZeroAndRepeat(t *testing.T) {
	var nilHandle *lock.Handle
	if err := nilHandle.Close(); err != nil {
		t.Fatalf("nil Close: %v", err)
	}
	var zero lock.Handle
	if err := zero.Close(); err != nil {
		t.Fatalf("zero Close: %v", err)
	}
	dir := filepath.Join(t.TempDir(), "gpu.lock")
	h, err := lock.Acquire(context.Background(), lock.WithDir(dir), lock.WithLabel("close-test"))
	if err != nil {
		t.Fatalf("Acquire: %v", err)
	}
	for i := range 2 {
		if err := h.Close(); err != nil {
			t.Fatalf("Close #%d: %v", i+1, err)
		}
	}
}
