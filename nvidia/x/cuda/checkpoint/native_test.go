package checkpoint

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

const nativeGateEnv = "CUDA_CHECKPOINT_NATIVE"

func requireNativeGate(getenv func(string) string) error {
	if getenv(nativeGateEnv) != "1" {
		return fmt.Errorf("native qualification pending: %s=1 required: %w", nativeGateEnv, cuda.ErrHardwarePending)
	}
	if _, err := lock.Inherited(getenv); err != nil {
		return fmt.Errorf("native gate enabled but %w: run under gpu-lock", err)
	}
	return nil
}

func TestNativeGateState(t *testing.T) {
	if os.Getenv(nativeGateEnv) == "1" {
		t.Skip("this control covers the closed native gate case")
	}
	err := requireNativeGate(func(string) string { return "" })
	if !errors.Is(err, cuda.ErrHardwarePending) {
		t.Fatalf("closed native gate error = %v, want cuda.ErrHardwarePending", err)
	}
	_ = nativeBuild
}

func TestNativeGateRejectsPresenceOnlyLock(t *testing.T) {
	env := map[string]string{
		nativeGateEnv:   "1",
		"GPU_LOCK_HELD": "1",
		"GPU_LOCKDIR":   t.TempDir(),
	}
	err := requireNativeGate(func(k string) string { return env[k] })
	if !errors.Is(err, lock.ErrNotInherited) {
		t.Fatalf("presence-only GPU_LOCK_HELD=1 error = %v, want lock.ErrNotInherited", err)
	}
}

func TestNativeGateAcceptsGenuineInheritedLock(t *testing.T) {
	lockDir := filepath.Join(t.TempDir(), "lock")
	hold, err := lock.Acquire(context.Background(), lock.WithDir(lockDir))
	if err != nil {
		t.Fatalf("lock.Acquire: %v", err)
	}
	defer func() {
		if err := hold.Release(); err != nil {
			t.Errorf("hold.Release: %v", err)
		}
	}()

	env := map[string]string{
		nativeGateEnv:   "1",
		"GPU_LOCK_HELD": strconv.Itoa(os.Getpid()),
		"GPU_LOCKDIR":   hold.Dir(),
	}
	if err := requireNativeGate(func(k string) string { return env[k] }); err != nil {
		t.Fatalf("genuine inherited lock rejected: %v", err)
	}
}

func TestClientNativeCheckpointRestore(t *testing.T) {
	if err := requireNativeGate(os.Getenv); err != nil {
		if errors.Is(err, cuda.ErrHardwarePending) {
			t.Skip(err.Error())
		}
		t.Fatal(err)
	}

	nvcc, ver := cudatest.NVCC(t)
	t.Logf("provenance: nvcc=%s version=%s nativeBuild=%v", nvcc, ver, nativeBuild)

	home, err := os.UserHomeDir()
	if err != nil {
		t.Fatalf("user home dir: %v", err)
	}
	tmpRoot := filepath.Join(home, "tmp")
	if err := os.MkdirAll(tmpRoot, 0o755); err != nil {
		t.Fatalf("mkdir %s: %v", tmpRoot, err)
	}
	workDir, err := os.MkdirTemp(tmpRoot, "cudacheckpoint-native-")
	if err != nil {
		t.Fatalf("mkdtemp under ~/tmp: %v", err)
	}
	defer os.RemoveAll(workDir)

	// Minimal CUDA child program that allocates a known sentinel in device memory,
	// prints "READY\n", waits for EOF on stdin, verifies the sentinel byte-for-byte,
	// and exits 0 (or distinct non-zero exit codes per failure stage).
	const workerCU = `#include <cuda_runtime.h>
#include <stdio.h>
#include <stdint.h>
int main(void) {
  uint32_t *d = NULL;
  uint32_t want = 0x5A3C96F1u, got = 0;
  if (cudaMalloc(&d, sizeof(uint32_t)) != cudaSuccess) return 2;
  if (cudaMemcpy(d, &want, sizeof(uint32_t), cudaMemcpyHostToDevice) != cudaSuccess) return 3;
  printf("READY\n");
  fflush(stdout);
  int ch = getchar();
  (void)ch;
  if (cudaMemcpy(&got, d, sizeof(uint32_t), cudaMemcpyDeviceToHost) != cudaSuccess) return 4;
  cudaFree(d);
  if (got != want) return 5;
  return 0;
}
`
	srcPath := filepath.Join(workDir, "worker.cu")
	binPath := filepath.Join(workDir, "worker")
	if err := os.WriteFile(srcPath, []byte(workerCU), 0o600); err != nil {
		t.Fatalf("write worker.cu: %v", err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Minute)
	defer cancel()

	compileCmd := exec.CommandContext(ctx, nvcc, "-o", binPath, srcPath)
	if out, err := compileCmd.CombinedOutput(); err != nil {
		t.Fatalf("compile worker.cu failed: %v\n%s", err, out)
	}

	child := exec.CommandContext(ctx, binPath)
	stdin, err := child.StdinPipe()
	if err != nil {
		t.Fatalf("stdin pipe: %v", err)
	}
	stdout, err := child.StdoutPipe()
	if err != nil {
		t.Fatalf("stdout pipe: %v", err)
	}
	if err := child.Start(); err != nil {
		t.Fatalf("start worker: %v", err)
	}
	defer func() {
		_ = stdin.Close()
		_ = child.Process.Kill()
		_ = child.Wait()
	}()

	readyBuf := make([]byte, 16)
	n, err := stdout.Read(readyBuf)
	if err != nil || !strings.Contains(string(readyBuf[:n]), "READY") {
		t.Fatalf("worker did not signal READY: n=%d err=%v out=%q", n, err, string(readyBuf[:n]))
	}

	pid := child.Process.Pid
	client := NewClient()
	if err := ProbeSupport(ctx, client, pid); err != nil {
		t.Fatalf("ProbeSupport(pid=%d): %v", pid, err)
	}

	// Native mutant control: Restore on a running process must fail.
	if err := client.Restore(ctx, pid, nil); err == nil {
		t.Fatalf("native mutant failed: Restore succeeded on StateRunning pid %d", pid)
	}

	coord, err := NewCoordinator(client)
	if err != nil {
		t.Fatalf("NewCoordinator: %v", err)
	}
	cpRes, err := coord.Checkpoint(ctx, pid, func(context.Context, int, int) error { return nil }, CheckpointOptions{
		LockTimeout: 10 * time.Second,
	})
	if err != nil {
		t.Fatalf("Coordinator.Checkpoint: %v", err)
	}
	t.Logf("checkpointed pid=%d restoreTID=%d state=%s", cpRes.PID, cpRes.RestoreTID, cpRes.FinalState)

	if _, err := coord.Restore(ctx, pid, nil, RestoreOptions{}); err != nil {
		t.Fatalf("Coordinator.Restore: %v", err)
	}
	if err := stdin.Close(); err != nil {
		t.Fatalf("close child stdin: %v", err)
	}
	if err := child.Wait(); err != nil {
		t.Fatalf("worker sentinel verification failed after restore: %v", err)
	}
}

// TestClientNativeCheckpointCUPTIQuiesce is the env-gated native qualification
// skeleton comparing checkpoint behavior on a CUDA process with an active CUPTI
// subscriber (negative control: driver lock/checkpoint expected to reject active
// profiling) versus one quiesced before Lock and resumed after Unlock via
// [SocketQuiescer] (positive control: checkpoint+restore preserves device memory
// sentinel and resumes profiling cleanly).
//
// Never run on a GPU without user authorization and gpu-lock.
func TestClientNativeCheckpointCUPTIQuiesce(t *testing.T) {
	if err := requireNativeGate(os.Getenv); err != nil {
		if errors.Is(err, cuda.ErrHardwarePending) {
			t.Skip(err.Error())
		}
		t.Fatal(err)
	}

	nvcc, ver := cudatest.NVCC(t)
	t.Logf("provenance: nvcc=%s version=%s nativeBuild=%v", nvcc, ver, nativeBuild)

	t.Run("active_cupti_negative", func(t *testing.T) {
		t.Skipf("native CUPTI negative-control child harness not yet authorized for GPU execution: %v", cuda.ErrHardwarePending)
	})

	t.Run("quiesced_cupti_positive", func(t *testing.T) {
		// Expected flow once authorized on GPU host:
		//   1. Launch instrumented CUDA child listening on a Unix quiesce socket.
		//   2. Construct q, err := NewSocketQuiescer(sockPath).
		//   3. Run coord.Checkpoint(ctx, pid, dump, CheckpointOptions{Quiescer: q}).
		//   4. Run coord.Restore(ctx, pid, nil, RestoreOptions{Quiescer: q}).
		//   5. Verify device memory sentinel and post-resume CUPTI activity records.
		t.Skipf("native CUPTI quiesced-control child harness not yet authorized for GPU execution: %v", cuda.ErrHardwarePending)
	})
}
