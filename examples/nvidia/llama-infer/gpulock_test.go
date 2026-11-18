package main

import (
	"context"
	"os"
	"path/filepath"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// isolateGPULock points the default GPU lock at dir for the rest of t.
// A root cudalock acquisition in the default directory exports its own
// pid in GPU_LOCK_HELD and unsets it on release. Saving GPU_LOCK_HELD
// with GPU_LOCKDIR restores the gpu-lock the test binary inherited, which
// later native tests require.
func isolateGPULock(t *testing.T, dir string) {
	t.Helper()
	t.Setenv("GPU_LOCKDIR", dir)
	t.Setenv("GPU_LOCK_HELD", "")
}

func TestIsolateGPULockRestoresHeld(t *testing.T) {
	const held = "12345"
	t.Setenv("GPU_LOCK_HELD", held)
	t.Run("acquire", func(t *testing.T) {
		isolateGPULock(t, filepath.Join(t.TempDir(), "gpu.lock"))
		h, err := lock.Acquire(context.Background(), lock.WithLabel("isolate-test"))
		if err != nil {
			t.Fatal(err)
		}
		if h.IsNested() {
			t.Fatal("acquisition in a fresh directory is nested; it must be a root")
		}
		if err := h.Release(); err != nil {
			t.Fatal(err)
		}
	})
	if got := os.Getenv("GPU_LOCK_HELD"); got != held {
		t.Errorf("GPU_LOCK_HELD = %q after an isolated acquisition, want %q", got, held)
	}
}
