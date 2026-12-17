package expguard

import (
	"context"
	"errors"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/diff"
)

func TestRunGuardedStopOnForeignGPU(t *testing.T) {
	t.Run("mid_run_foreign_pid_aborts_own_pgid_only", func(t *testing.T) {
		// Launch an unrelated benign process in its own process group to act as the
		// "foreign" PID; verify RunGuarded NEVER touches it while reaping our own
		// child + grandchild process group.
		foreignCmd := exec.Command("sleep", "60")
		setProcessGroup(foreignCmd)
		if err := foreignCmd.Start(); err != nil {
			t.Fatalf("start foreign sentinel: %v", err)
		}
		foreignPID := foreignCmd.Process.Pid
		t.Cleanup(func() {
			_ = killProcessGroup(foreignPID)
			_ = foreignCmd.Wait()
		})

		host := newHealthyFakeHost()
		pidFile := filepath.Join(t.TempDir(), "grandchild.pid")

		var (
			gpuMu   sync.Mutex
			foreign []GPUProcessSample
		)
		gpu := GPUProviderFunc(func(context.Context) (GPUSample, error) {
			gpuMu.Lock()
			procs := slices.Clone(foreign)
			gpuMu.Unlock()
			return GPUSample{
				GPUUUID:          "GPU-FOREIGN-ABORT-TEST",
				SMClockMHz:       2100,
				SwPowerCapStatus: diff.StatusMeasured,
				ComputeProcesses: procs,
			}, nil
		})

		// Inject the foreign GPU compute process once the child's grandchild is live.
		go func() {
			deadline := time.Now().Add(3 * time.Second)
			for time.Now().Before(deadline) {
				if b, err := os.ReadFile(pidFile); err == nil && len(strings.TrimSpace(string(b))) > 0 {
					gpuMu.Lock()
					foreign = []GPUProcessSample{{PID: foreignPID, UsedMiB: 8192}}
					gpuMu.Unlock()
					return
				}
				time.Sleep(10 * time.Millisecond)
			}
		}()

		start := time.Now()
		sum, err := RunGuarded(context.Background(), GuardConfig{
			Arm:              "G",
			Command:          []string{"sh", "-c", "sleep 60 >/dev/null 2>&1 </dev/null & echo $! > " + pidFile + "; wait"},
			FloorGiB:         8.0,
			StopOnForeignGPU: true,
			TickInterval:     20 * time.Millisecond,
			GPUPollInterval:  10 * time.Millisecond,
			MaxDuration:      5 * time.Second,
			Host:             host,
			GPU:              gpu,
		})
		if err != nil {
			t.Fatalf("RunGuarded StopOnForeignGPU: %v", err)
		}
		if elapsed := time.Since(start); elapsed > 3*time.Second {
			t.Fatalf("RunGuarded foreign abort took %v, want < 3s", elapsed)
		}
		if !sum.ForeignGPUAborted || sum.KilledByFloor {
			t.Fatalf("flags = (ForeignGPUAborted=%v, KilledByFloor=%v), want (true, false)",
				sum.ForeignGPUAborted, sum.KilledByFloor)
		}
		if sum.Status != "foreign_gpu_aborted" || sum.GuardExitCode != ExitForeignGPUAborted || sum.GuardExitCode == ExitMemFloorKilled || sum.GuardExitCode == ExitOK {
			t.Fatalf("got status=%q exit=%d, want foreign_gpu_aborted / %d (distinct from %d)",
				sum.Status, sum.GuardExitCode, ExitForeignGPUAborted, ExitMemFloorKilled)
		}
		if !slices.Contains(sum.HoldReasons, HoldForeignApp) {
			t.Fatalf("HoldReasons = %v, want %s", sum.HoldReasons, HoldForeignApp)
		}
		if !slices.Contains(sum.ForeignPIDs, foreignPID) {
			t.Fatalf("ForeignPIDs = %v, want %d", sum.ForeignPIDs, foreignPID)
		}
		wantApp := GPUProcessSample{PID: foreignPID, UsedMiB: 8192}
		if !slices.Contains(sum.ForeignApps, wantApp) {
			t.Fatalf("ForeignApps = %+v, want %+v", sum.ForeignApps, wantApp)
		}

		// Verify our grandchild was reaped.
		rawPID, err := os.ReadFile(pidFile)
		if err != nil {
			t.Fatalf("read grandchild pid: %v", err)
		}
		gcPID, err := strconv.Atoi(strings.TrimSpace(string(rawPID)))
		if err != nil || gcPID <= 1 {
			t.Fatalf("invalid grandchild pid %q: %v", string(rawPID), err)
		}
		reaped := false
		for range 40 {
			if errors.Is(syscall.Kill(gcPID, 0), syscall.ESRCH) {
				reaped = true
				break
			}
			time.Sleep(10 * time.Millisecond)
		}
		if !reaped {
			_ = syscall.Kill(gcPID, syscall.SIGKILL)
			t.Fatalf("grandchild pid %d survived foreign-GPU abort", gcPID)
		}

		// Verify the foreign sentinel process was NEVER killed.
		if err := syscall.Kill(foreignPID, 0); err != nil {
			t.Fatalf("foreign PID %d was touched/killed: %v", foreignPID, err)
		}
	})

	t.Run("default_false_does_not_abort_mid_run", func(t *testing.T) {
		host := newHealthyFakeHost()
		var (
			gpuMu sync.Mutex
			polls int
		)
		gpu := GPUProviderFunc(func(context.Context) (GPUSample, error) {
			gpuMu.Lock()
			polls++
			n := polls
			gpuMu.Unlock()
			var procs []GPUProcessSample
			if n >= 2 {
				procs = []GPUProcessSample{{PID: 88888, UsedMiB: 2048}}
			}
			return GPUSample{
				GPUUUID:          "GPU-FOREIGN-DEFAULT-TEST",
				SMClockMHz:       2100,
				SwPowerCapStatus: diff.StatusMeasured,
				ComputeProcesses: procs,
			}, nil
		})

		sum, err := RunGuarded(context.Background(), GuardConfig{
			Arm:             "G",
			Command:         []string{"sh", "-c", "sleep 0.08"},
			TickInterval:    15 * time.Millisecond,
			GPUPollInterval: 10 * time.Millisecond,
			Host:            host,
			GPU:             gpu,
		})
		if err != nil {
			t.Fatalf("RunGuarded default: %v", err)
		}
		if sum.ForeignGPUAborted || sum.ChildExitCode != 0 {
			t.Fatalf("unexpected mid-run abort with StopOnForeignGPU=false: aborted=%v childExit=%d",
				sum.ForeignGPUAborted, sum.ChildExitCode)
		}
		if sum.GuardExitCode != ExitBlocked || !slices.Contains(sum.HoldReasons, HoldForeignApp) {
			t.Fatalf("got exit=%d holds=%v, want ExitBlocked + HOLD_FOREIGN_APP", sum.GuardExitCode, sum.HoldReasons)
		}
		if !slices.Contains(sum.ForeignApps, GPUProcessSample{PID: 88888, UsedMiB: 2048}) {
			t.Fatalf("ForeignApps = %+v, want pid 88888 / 2048 MiB", sum.ForeignApps)
		}
	})

	t.Run("allowed_pid_does_not_trigger_stop_on_foreign_gpu", func(t *testing.T) {
		host := newHealthyFakeHost()
		gpu := GPUProviderFunc(func(context.Context) (GPUSample, error) {
			return GPUSample{
				GPUUUID:          "GPU-ALLOWED-PID-TEST",
				SMClockMHz:       2100,
				SwPowerCapStatus: diff.StatusMeasured,
				ComputeProcesses: []GPUProcessSample{{PID: 54321, UsedMiB: 1024}},
			}, nil
		})

		sum, err := RunGuarded(context.Background(), GuardConfig{
			Arm:              "G",
			Command:          []string{"sh", "-c", "sleep 0.05"},
			StopOnForeignGPU: true,
			AllowedPIDs:      []int{54321},
			TickInterval:     15 * time.Millisecond,
			GPUPollInterval:  10 * time.Millisecond,
			Host:             host,
			GPU:              gpu,
		})
		if err != nil {
			t.Fatalf("RunGuarded allowed PID: %v", err)
		}
		if sum.ForeignGPUAborted || sum.GuardExitCode != ExitOK {
			t.Fatalf("allowed PID triggered abort: aborted=%v exit=%d holds=%v",
				sum.ForeignGPUAborted, sum.GuardExitCode, sum.HoldReasons)
		}
	})
}
