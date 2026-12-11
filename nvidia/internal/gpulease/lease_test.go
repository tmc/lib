package gpulease

import (
	"context"
	"os"
	"path/filepath"
	"testing"
)

func TestEnsureAndObserve(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "lock")
	t.Setenv("GPU_LOCKDIR", dir)
	t.Setenv("GPU_LOCK_HELD", "")
	t.Setenv("GPU_LOCK_DISABLED", "")
	t.Setenv("CUDATEST_NO_LOCK", "")
	t.Setenv("SLURM_JOB_ID", "")
	t.Setenv("KUBERNETES_SERVICE_HOST", "")
	t.Setenv("GPU_LOCK_REQUIRE", "")

	h, err := Ensure(context.Background())
	if err != nil {
		t.Fatalf("Ensure() = %v", err)
	}
	defer func() {
		if err := h.Close(); err != nil {
			t.Errorf("Close() = %v", err)
		}
	}()
	if h.Owner().PID != os.Getpid() {
		t.Errorf("Ensure owner PID = %d, want %d", h.Owner().PID, os.Getpid())
	}

	owner, _, err := Observe()
	if err != nil {
		t.Fatalf("Observe() under Ensure = %v", err)
	}
	if owner.PID != os.Getpid() {
		t.Errorf("Observe owner PID = %d, want %d", owner.PID, os.Getpid())
	}
}

func TestObserveDisabled(t *testing.T) {
	t.Setenv("GPU_LOCK_DISABLED", "1")
	t.Setenv("GPU_LOCK_REQUIRE", "")

	owner, _, err := Observe()
	if err != nil {
		t.Fatalf("Observe() when disabled = %v", err)
	}
	if owner.PID != 0 {
		t.Errorf("Observe() when disabled PID = %d, want 0", owner.PID)
	}
}
