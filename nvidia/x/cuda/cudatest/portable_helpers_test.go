package cudatest

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"reflect"
	"testing"

	"github.com/tmc/lib/nvidia/nvml"
	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestEnsureLock(t *testing.T) {
	lockDir := filepath.Join(t.TempDir(), "lock")
	t.Setenv("GPU_LOCKDIR", lockDir)
	t.Setenv("CUDA_VISIBLE_DEVICES", "")
	t.Setenv("GPU_LOCK_HELD", "")
	t.Setenv("GPU_LOCK_DISABLED", "")
	t.Setenv("CUDATEST_NO_LOCK", "")
	t.Setenv("SLURM_JOB_ID", "")
	t.Setenv("KUBERNETES_SERVICE_HOST", "")
	t.Setenv("GPU_LOCK_REQUIRE", "")

	var acquiredDir string
	t.Run("acquires and cleans up", func(t *testing.T) {
		h := EnsureLock(t)
		if h == nil || h.Dir() == "" {
			t.Fatalf("EnsureLock returned empty handle %+v", h)
		}
		acquiredDir = h.Dir()
		if _, err := os.Stat(filepath.Join(acquiredDir, "owner")); err != nil {
			t.Fatalf("owner file missing while held: %v", err)
		}
	})
	if _, err := os.Lstat(acquiredDir); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("lock dir %q still exists after subtest cleanup: %v", acquiredDir, err)
	}

	t.Run("disabled under SLURM_JOB_ID", func(t *testing.T) {
		t.Setenv("SLURM_JOB_ID", "42")
		h := EnsureLock(t)
		if h == nil || h.Dir() != "" {
			t.Fatalf("EnsureLock under SLURM_JOB_ID = %+v, want no-op handle", h)
		}
	})

	t.Run("GPU_LOCK_REQUIRE overrides SLURM_JOB_ID", func(t *testing.T) {
		t.Setenv("SLURM_JOB_ID", "42")
		t.Setenv("GPU_LOCK_REQUIRE", "1")
		h := EnsureLock(t)
		if h == nil || h.Dir() == "" {
			t.Fatalf("EnsureLock with GPU_LOCK_REQUIRE=1 = %+v, want active handle", h)
		}
	})
}

func TestIsolateCache(t *testing.T) {
	t.Run("sets temp dir when unset", func(t *testing.T) {
		t.Setenv("CUDA_CACHE_PATH", "")
		got := IsolateCache(t)
		if got == "" {
			t.Fatal("IsolateCache returned empty path")
		}
		if env := os.Getenv("CUDA_CACHE_PATH"); env != got {
			t.Errorf("CUDA_CACHE_PATH = %q, want %q", env, got)
		}
		fi, err := os.Stat(got)
		if err != nil || !fi.IsDir() {
			t.Errorf("IsolateCache dir %q invalid: err=%v", got, err)
		}
	})

	t.Run("preserves existing CUDA_CACHE_PATH", func(t *testing.T) {
		want := filepath.Join(t.TempDir(), "existing-cache")
		t.Setenv("CUDA_CACHE_PATH", want)
		if got := IsolateCache(t); got != want {
			t.Errorf("IsolateCache = %q, want %q", got, want)
		}
	})
}

func TestDeviceArchForAndHelpers(t *testing.T) {
	if _, err := DeviceArchFor(nil); err == nil {
		t.Fatal("DeviceArchFor(nil) = nil, want error")
	}

	for _, tc := range []struct {
		sm      cuda.SM
		want    string
		wantErr bool
	}{
		{cuda.SM{Major: 7, Minor: 5}, "sm_75", false},
		{cuda.SM{Major: 8, Minor: 9}, "sm_89", false},
		{cuda.SM{Major: 9, Minor: 0}, "sm_90a", false},
		{cuda.SM{Major: 10, Minor: 0}, "sm_100a", false},
		{cuda.SM{Major: 10, Minor: 3}, "sm_103a", false},
		{cuda.SM{Major: 10, Minor: 7}, "sm_107a", false},
		{cuda.SM{Major: 12, Minor: 0}, "sm_120a", false},
		{cuda.SM{Major: 12, Minor: 1}, "sm_121a", false},
		{cuda.SM{}, "", true},
	} {
		got, err := deviceArchForSM(tc.sm)
		if (err != nil) != tc.wantErr || got != tc.want {
			t.Errorf("deviceArchForSM(%+v) = (%q, %v), want (%q, err=%v)", tc.sm, got, err, tc.want, tc.wantErr)
		}
	}
}

func TestExactComputeRequireFeatureAndMemoryModel(t *testing.T) {
	if err := exactComputeForSM(cuda.SM{Major: 12, Minor: 1}, 12, 1); err != nil {
		t.Errorf("exactComputeForSM match: %v", err)
	}
	if err := exactComputeForSM(cuda.SM{Major: 10, Minor: 0}, 12, 1); err == nil {
		t.Error("exactComputeForSM mismatch returned nil, want error")
	}

	if err := requireFeatureForSM(cuda.SM{Major: 10, Minor: 0}, "tcgen05"); err != nil {
		t.Errorf("requireFeatureForSM(sm_100a, tcgen05) = %v, want nil", err)
	}
	if err := requireFeatureForSM(cuda.SM{Major: 12, Minor: 1}, "tcgen05"); err == nil {
		t.Error("requireFeatureForSM(sm_121a, tcgen05) = nil, want error")
	}
	if err := requireFeatureForSM(cuda.SM{Major: 9, Minor: 0}, "wgmma"); err != nil {
		t.Errorf("requireFeatureForSM(sm_90a, wgmma) = %v, want nil", err)
	}

	for _, model := range []cuda.MemoryModel{cuda.MemoryDiscrete, cuda.MemoryCoherentC2C, cuda.MemoryIntegrated} {
		caps := cuda.DeviceCaps{MemoryModel: model}
		if err := requireMemoryModelForCaps(caps, model); err != nil {
			t.Errorf("requireMemoryModelForCaps(%v, %v) = %v, want nil", model, model, err)
		}
	}
	if err := requireMemoryModelForCaps(cuda.DeviceCaps{MemoryModel: cuda.MemoryDiscrete}, cuda.MemoryIntegrated); err == nil {
		t.Error("requireMemoryModelForCaps mismatch returned nil, want error")
	}
}

func TestIdleStatusAndClassifyIdleProcesses(t *testing.T) {
	if got := IdleVerified.String(); got != "verified" {
		t.Errorf("IdleVerified.String() = %q, want verified", got)
	}
	if got := IdleContended.String(); got != "contended" {
		t.Errorf("IdleContended.String() = %q, want contended", got)
	}
	if got := IdleUnverified.String(); got != "unverified" {
		t.Errorf("IdleUnverified.String() = %q, want unverified", got)
	}
	if got := CheckDeviceIdle(nil); got.Status != IdleUnverified {
		t.Errorf("CheckDeviceIdle(nil).Status = %v, want IdleUnverified", got.Status)
	}

	alwaysExists := func(uint32) bool { return true }
	neverExists := func(uint32) bool { return false }

	tests := []struct {
		name      string
		selfPID   uint32
		procs     []nvml.ProcessInfo
		err       error
		pidExists func(uint32) bool
		want      IdleStatus
		wantPIDs  []uint32
	}{
		{
			name:      "empty process list",
			selfPID:   100,
			procs:     nil,
			pidExists: alwaysExists,
			want:      IdleVerified,
		},
		{
			name:      "only self process",
			selfPID:   100,
			procs:     []nvml.ProcessInfo{{Pid: 100}},
			pidExists: alwaysExists,
			want:      IdleVerified,
		},
		{
			name:      "self plus contender",
			selfPID:   100,
			procs:     []nvml.ProcessInfo{{Pid: 100}, {Pid: 200}},
			pidExists: alwaysExists,
			want:      IdleContended,
			wantPIDs:  []uint32{200},
		},
		{
			name:      "other visible process",
			selfPID:   100,
			procs:     []nvml.ProcessInfo{{Pid: 200}},
			pidExists: alwaysExists,
			want:      IdleContended,
			wantPIDs:  []uint32{200},
		},
		{
			name:      "multiple unknown namespace processes still contended",
			selfPID:   100,
			procs:     []nvml.ProcessInfo{{Pid: 200}, {Pid: 300}},
			pidExists: neverExists,
			want:      IdleContended,
			wantPIDs:  []uint32{200, 300},
		},
		{
			name:      "single invisible pid indicates container namespace or MPS",
			selfPID:   100,
			procs:     []nvml.ProcessInfo{{Pid: 99999}},
			pidExists: neverExists,
			want:      IdleUnverified,
		},
		{
			name:      "NVML ErrNotSupported",
			selfPID:   100,
			err:       nvml.ErrNotSupported,
			pidExists: alwaysExists,
			want:      IdleUnverified,
		},
		{
			name:      "NVML generic error",
			selfPID:   100,
			err:       errors.New("nvml error"),
			pidExists: alwaysExists,
			want:      IdleUnverified,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := classifyIdleProcesses(tt.selfPID, tt.procs, tt.err, tt.pidExists)
			if got.Status != tt.want {
				t.Errorf("Status = %v, want %v (reason: %s)", got.Status, tt.want, got.Reason)
			}
			if !reflect.DeepEqual(got.OtherPIDs, tt.wantPIDs) {
				t.Errorf("OtherPIDs = %v, want %v", got.OtherPIDs, tt.wantPIDs)
			}
		})
	}
}

func TestRequireBenchmarkOwned(t *testing.T) {
	t.Run("verified proceeds", func(t *testing.T) {
		fb := newFakeBackend(1)
		dev, owner := requireBenchmarkOwned(context.Background(), t, fb.ops(), func(*cuda.Device) IdleReport {
			return IdleReport{Status: IdleVerified}
		}, nil)
		if dev == nil || owner == nil {
			t.Fatal("requireBenchmarkOwned returned nil dev or owner")
		}
	})

	t.Run("unverified logs warning and proceeds", func(t *testing.T) {
		fb := newFakeBackend(1)
		dev, owner := requireBenchmarkOwned(context.Background(), t, fb.ops(), func(*cuda.Device) IdleReport {
			return IdleReport{Status: IdleUnverified, Reason: "NVML ErrNotSupported"}
		}, nil)
		if dev == nil || owner == nil {
			t.Fatal("requireBenchmarkOwned returned nil dev or owner")
		}
	})
}
