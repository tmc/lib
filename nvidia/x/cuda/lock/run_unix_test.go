//go:build unix

package lock

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"
)

func TestRunCancelKillsProcessGroup(t *testing.T) {
	tmp := t.TempDir()
	lockDir := filepath.Join(tmp, "gpu.lock")
	pidFile := filepath.Join(tmp, "grandchild.pid")
	t.Setenv("GPU_LOCKDIR", lockDir)
	t.Setenv("GPU_LOCK_HELD", "")

	ctx, cancel := context.WithCancel(context.Background())
	defer cancel()

	// Spawn a background grandchild (sleep 60) and record its PID, then wait.
	script := "sleep 60 & echo $! > " + pidFile + "; wait"

	done := make(chan struct{})
	var runErr error
	go func() {
		defer close(done)
		_, runErr = Run(ctx, []string{"sh", "-c", script}, WithDir(lockDir))
	}()

	// Wait for grandchild PID to be written.
	var grandchildPID int
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		data, err := os.ReadFile(pidFile)
		if err == nil {
			s := strings.TrimSpace(string(data))
			if p, err := strconv.Atoi(s); err == nil && p > 0 {
				grandchildPID = p
				break
			}
		}
		time.Sleep(10 * time.Millisecond)
	}
	if grandchildPID == 0 {
		cancel()
		<-done
		t.Fatal("timed out waiting for grandchild PID")
	}

	cancel()

	select {
	case <-done:
	case <-time.After(5 * time.Second):
		_ = syscall.Kill(grandchildPID, syscall.SIGKILL)
		t.Fatal("Run did not return promptly after context cancellation")
	}
	if !errors.Is(runErr, context.Canceled) {
		t.Fatalf("Run error = %v, want context.Canceled", runErr)
	}

	// Verify grandchild was killed along with the process group.
	deadline = time.Now().Add(2 * time.Second)
	for time.Now().Before(deadline) {
		if err := syscall.Kill(grandchildPID, 0); errors.Is(err, syscall.ESRCH) {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	_ = syscall.Kill(grandchildPID, syscall.SIGKILL)
	t.Fatalf("grandchild pid %d still alive after Run cancellation", grandchildPID)
}

func TestRunPropagatesReleaseError(t *testing.T) {
	tmp := t.TempDir()
	lockDir := filepath.Join(tmp, "gpu.lock")
	t.Setenv("GPU_LOCKDIR", lockDir)
	t.Setenv("GPU_LOCK_HELD", "")

	// Tamper with the owner file inside the child so handle.Release() sees
	// ownership mismatch and returns an error.
	ownerFile := filepath.Join(lockDir, "owner")
	script := "printf '999999999|otherhost|0|tampered\\n' > " + ownerFile

	code, err := Run(context.Background(), []string{"sh", "-c", script}, WithDir(lockDir))
	if err == nil {
		t.Fatalf("Run returned nil error when handle.Release failed (code=%d), want release error", code)
	}
	if code == 0 {
		t.Fatalf("Run returned exit code 0 with release error %v, want non-zero", err)
	}
}
