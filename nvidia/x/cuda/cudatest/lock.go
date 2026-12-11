package cudatest

import (
	"os"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// WaitInherited is [lock.Inherited] retried up to attempts times, sleeping
// interval between attempts. Inherited reports a busy namespace guard as
// not inherited, and a wrapper such as gpu-lock holds that guard while it
// hands the lock over, so a single check can fail on a lock that is held.
// It returns the error of the last attempt.
func WaitInherited(getenv func(string) string, attempts int, interval time.Duration) (lock.Owner, error) {
	var (
		owner lock.Owner
		err   error
	)
	for i := 0; i < max(attempts, 1); i++ {
		if i > 0 {
			time.Sleep(interval)
		}
		if owner, err = lock.Inherited(getenv); err == nil {
			return owner, nil
		}
	}
	return lock.Owner{}, err
}

// Inherited retries [WaitInherited] for about a second: 20 attempts 50ms
// apart.
func Inherited(getenv func(string) string) (lock.Owner, error) {
	return WaitInherited(getenv, 20, 50*time.Millisecond)
}

// RequireInheritedLock fails the test unless an ancestor holds the GPU
// lock, retrying as [Inherited] does.
func RequireInheritedLock(t testing.TB) lock.Owner {
	t.Helper()
	owner, err := Inherited(os.Getenv)
	if err != nil {
		t.Fatalf("native gate open without inherited gpu lock: %v", err)
	}
	return owner
}

// EnsureLock acquires a GPU lock via [lock.Ensure] (honoring GPU_LOCK_REQUIRE,
// GPU_LOCK_DISABLED, CUDATEST_NO_LOCK, SLURM_JOB_ID, KUBERNETES_SERVICE_HOST,
// and inherited GPU_LOCK_HELD) and registers a cleanup that verifies Close.
func EnsureLock(t testing.TB) *lock.Handle {
	t.Helper()
	h, err := lock.Ensure(t.Context(), lock.WithLabel(t.Name()))
	if err != nil {
		t.Fatalf("cudatest: acquire GPU lock: %v", err)
	}
	t.Cleanup(func() {
		if err := h.Close(); err != nil {
			t.Errorf("release gpu lock: %v", err)
		}
	})
	return h
}

// IsolateCache sets CUDA_CACHE_PATH to a per-test temporary directory when it
// is currently unset, preventing parallel tests from contending on a shared
// JIT cache. It returns the active CUDA_CACHE_PATH value.
func IsolateCache(t testing.TB) string {
	t.Helper()
	if v := os.Getenv("CUDA_CACHE_PATH"); v != "" {
		return v
	}
	dir := t.TempDir()
	t.Setenv("CUDA_CACHE_PATH", dir)
	return dir
}
