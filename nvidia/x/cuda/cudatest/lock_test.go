package cudatest_test

import (
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// TestWaitInheritedRetries holds a lock and presents GPU_LOCK_HELD as
// unusable for the first reads, as it is while a wrapper hands the lock
// over. A single check fails; WaitInherited succeeds once the handover ends.
func TestWaitInheritedRetries(t *testing.T) {
	dir := filepath.Join(t.TempDir(), "gpu-lock")
	h, err := lock.Acquire(t.Context(), lock.WithDir(dir), lock.WithLabel("cudatest-wait-inherited"))
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = h.Release() })

	const busy = 3
	reads := 0
	getenv := func(k string) string {
		switch k {
		case "GPU_LOCK_HELD":
			reads++
			if reads <= busy {
				return ""
			}
			return strconv.Itoa(os.Getpid())
		case "GPU_LOCKDIR":
			return dir
		}
		return ""
	}
	if _, err := cudatest.WaitInherited(getenv, 1, 0); !errors.Is(err, lock.ErrNotInherited) {
		t.Fatalf("one attempt during handover = %v, want ErrNotInherited", err)
	}
	reads = 0
	if _, err := cudatest.WaitInherited(getenv, busy+1, time.Millisecond); err != nil {
		t.Fatalf("WaitInherited: %v", err)
	}
	if reads != busy+1 {
		t.Errorf("read GPU_LOCK_HELD %d times, want %d", reads, busy+1)
	}
}

func TestWaitInheritedNeverHeld(t *testing.T) {
	getenv := func(string) string { return "" }
	if _, err := cudatest.WaitInherited(getenv, 3, time.Millisecond); !errors.Is(err, lock.ErrNotInherited) {
		t.Fatalf("WaitInherited without a lock = %v, want ErrNotInherited", err)
	}
}
