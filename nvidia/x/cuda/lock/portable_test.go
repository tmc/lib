package lock

import (
	"context"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strconv"
	"strings"
	"testing"
	"time"
)

func TestDefaultDirResolution(t *testing.T) {
	uid := os.Getuid()
	tmp := t.TempDir()

	for _, tc := range []struct {
		name string
		env  map[string]string
		want string
	}{
		{
			name: "GPU_LOCKDIR takes precedence",
			env: map[string]string{
				"GPU_LOCKDIR":     "/custom/lock",
				"XDG_RUNTIME_DIR": "/run/user/1000",
				"TMPDIR":          tmp,
			},
			want: "/custom/lock",
		},
		{
			name: "XDG_RUNTIME_DIR second",
			env: map[string]string{
				"XDG_RUNTIME_DIR": "/run/user/1000",
				"TMPDIR":          tmp,
			},
			want: filepath.Join("/run/user/1000", "cuda-gpu-lock", "lock"),
		},
		{
			name: "temp fallback with uid",
			env: map[string]string{
				"TMPDIR": tmp,
			},
			want: filepath.Join(tmp, fmt.Sprintf("cuda-gpu-lock-%d", uid), "lock"),
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := defaultDir(mapEnv(tc.env)); got != tc.want {
				t.Errorf("defaultDir() = %q, want %q", got, tc.want)
			}
		})
	}
}

func TestTempFallbackParentDirMode0700(t *testing.T) {
	tmp := t.TempDir()
	t.Setenv("GPU_LOCKDIR", "")
	t.Setenv("XDG_RUNTIME_DIR", "")
	t.Setenv("CUDA_VISIBLE_DEVICES", "")
	t.Setenv("GPU_LOCK_HELD", "")
	t.Setenv("TMPDIR", tmp)

	h, err := Acquire(context.Background(), WithLabel("temp-mode-test"))
	if err != nil {
		t.Fatalf("Acquire() = %v", err)
	}
	defer func() {
		if err := h.Close(); err != nil {
			t.Errorf("Close() = %v", err)
		}
	}()

	parent := filepath.Dir(h.Dir())
	info, err := os.Stat(parent)
	if err != nil {
		t.Fatalf("Stat(%q) = %v", parent, err)
	}
	if perm := info.Mode().Perm(); perm != 0700 {
		t.Errorf("temp fallback parent mode = %04o, want 0700", perm)
	}
}

func TestXDGDefaultDirAcquireAndRelease(t *testing.T) {
	xdg := t.TempDir()
	t.Setenv("GPU_LOCKDIR", "")
	t.Setenv("XDG_RUNTIME_DIR", xdg)
	t.Setenv("CUDA_VISIBLE_DEVICES", "")
	t.Setenv("GPU_LOCK_HELD", "")

	h, err := Acquire(context.Background(), WithLabel("xdg-test"))
	if err != nil {
		t.Fatalf("Acquire() = %v", err)
	}
	wantSuffix := filepath.Join("cuda-gpu-lock", "lock")
	if !strings.HasSuffix(h.Dir(), wantSuffix) {
		t.Errorf("Dir() = %q, want suffix %q", h.Dir(), wantSuffix)
	}
	if !IsDefaultDir(h.Dir()) {
		t.Errorf("IsDefaultDir(%q) = false, want true", h.Dir())
	}
	if err := h.Close(); err != nil {
		t.Fatalf("Close() = %v", err)
	}
}

func TestParseCUDAVisibleDevicesAndResolutionOrder(t *testing.T) {
	base := t.TempDir()
	hostLock := filepath.Join(base, "lock")

	for _, tc := range []struct {
		name string
		cvd  string
		want []string
	}{
		{"empty", "", []string{hostLock}},
		{"all", "all", []string{hostLock}},
		{"all uppercase", "ALL", []string{hostLock}},
		{"minus one", "-1", []string{hostLock}},
		{"NoDevFiles", "NoDevFiles", []string{hostLock}},
		{"single", "0", []string{filepath.Join(base, "dev-0", "lock")}},
		{"unsorted dedup", "2, 0, 2, 1", []string{
			filepath.Join(base, "dev-0", "lock"),
			filepath.Join(base, "dev-1", "lock"),
			filepath.Join(base, "dev-2", "lock"),
		}},
		{"uuid and mig sanitized", "MIG-GPU-1/0/0,GPU-abc-123", []string{
			filepath.Join(base, "dev-GPU-abc-123", "lock"),
			filepath.Join(base, "dev-MIG-GPU-1_0_0", "lock"),
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			env := mapEnv(map[string]string{
				"GPU_LOCKDIR":          hostLock,
				"CUDA_VISIBLE_DEVICES": tc.cvd,
			})
			got := defaultDirs(env)
			if !reflect.DeepEqual(got, tc.want) {
				t.Errorf("defaultDirs(CVD=%q) = %v, want %v", tc.cvd, got, tc.want)
			}
		})
	}

	// Verify explicit option precedence:
	// WithDir > WithHostExclusive > WithDevices > CUDA_VISIBLE_DEVICES > host-wide.
	env := mapEnv(map[string]string{
		"GPU_LOCKDIR":          hostLock,
		"CUDA_VISIBLE_DEVICES": "0,1",
	})
	explicitDir := filepath.Join(base, "explicit")
	if got := resolveDirs(config{dir: explicitDir, hostExclusive: true, devices: []string{"3"}}, env); !reflect.DeepEqual(got, []string{explicitDir}) {
		t.Errorf("WithDir precedence = %v, want [%s]", got, explicitDir)
	}
	if got := resolveDirs(config{hostExclusive: true, devices: []string{"3"}}, env); !reflect.DeepEqual(got, []string{hostLock}) {
		t.Errorf("WithHostExclusive precedence = %v, want [%s]", got, hostLock)
	}
	if got := resolveDirs(config{devices: []string{"3"}}, env); !reflect.DeepEqual(got, []string{filepath.Join(base, "dev-3", "lock")}) {
		t.Errorf("WithDevices precedence = %v, want [dev-3]", got)
	}
}

func TestMultiDeviceAcquireOrderDirsAndRollback(t *testing.T) {
	base := t.TempDir()
	t.Setenv("GPU_LOCKDIR", filepath.Join(base, "lock"))
	t.Setenv("CUDA_VISIBLE_DEVICES", "")
	t.Setenv("GPU_LOCK_HELD", "")

	// Acquire unsorted duplicate devices: should sort & deduplicate.
	h, err := Acquire(context.Background(), WithDevices("2", "0", "2", "1"), WithLabel("multi-ok"))
	if err != nil {
		t.Fatalf("Acquire(WithDevices) = %v", err)
	}
	dirs := h.Dirs()
	if len(dirs) != 3 {
		t.Fatalf("len(Dirs()) = %d, want 3 (%v)", len(dirs), dirs)
	}
	if h.Dir() != dirs[0] {
		t.Errorf("Dir() = %q, want Dirs()[0] = %q", h.Dir(), dirs[0])
	}
	for i, dev := range []string{"dev-0", "dev-1", "dev-2"} {
		wantSuffix := filepath.Join(dev, "lock")
		if !strings.HasSuffix(dirs[i], wantSuffix) {
			t.Errorf("Dirs()[%d] = %q, want suffix %q", i, dirs[i], wantSuffix)
		}
		if _, err := os.Stat(filepath.Join(dirs[i], "owner")); err != nil {
			t.Errorf("owner missing in %q: %v", dirs[i], err)
		}
	}
	if err := h.Close(); err != nil {
		t.Fatalf("Close() = %v", err)
	}
	// Idempotent close.
	if err := h.Close(); err != nil {
		t.Fatalf("second Close() = %v", err)
	}
	for _, d := range dirs {
		if _, err := os.Lstat(d); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("lock dir %q still exists after Close: %v", d, err)
		}
	}

	// Partial-acquire rollback: pre-occupy dev-1 with a foreign host lock so
	// dev-0 acquires and dev-1 times out; dev-0 must be rolled back cleanly.
	dev1 := filepath.Join(base, "dev-1", "lock")
	if err := os.MkdirAll(dev1, 0755); err != nil {
		t.Fatal(err)
	}
	foreign := Owner{PID: os.Getpid(), Host: shortHostname() + "-foreign", Label: "blocker", Epoch: time.Now().Unix(), At: time.Now()}
	if err := os.WriteFile(filepath.Join(dev1, "owner"), []byte(foreign.String()), 0644); err != nil {
		t.Fatal(err)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 80*time.Millisecond)
	defer cancel()
	h2, err := Acquire(ctx, WithDevices("1", "0"), WithPollInterval(10*time.Millisecond))
	if err == nil {
		_ = h2.Close()
		t.Fatal("Acquire succeeded despite dev-1 held by foreign host")
	}
	dev0 := filepath.Join(base, "dev-0", "lock")
	if _, statErr := os.Lstat(dev0); !errors.Is(statErr, os.ErrNotExist) {
		t.Errorf("dev-0 lock %q was not rolled back after dev-1 failed: %v", dev0, statErr)
	}
	if got := os.Getenv("GPU_LOCK_HELD"); got != "" {
		t.Errorf("GPU_LOCK_HELD = %q after rollback, want empty", got)
	}
}

func TestCUDAVisibleDevicesInheritedAndNestedEnsureAgreement(t *testing.T) {
	if os.Getenv("CUDALOCK_CVD_CHILD") == "1" {
		if _, err := Inherited(os.Getenv); err != nil {
			fmt.Fprintf(os.Stderr, "child Inherited failed: %v\n", err)
			os.Exit(11)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		h, err := Ensure(ctx, WithPollInterval(10*time.Millisecond))
		if err != nil {
			fmt.Fprintf(os.Stderr, "child Ensure failed: %v\n", err)
			os.Exit(12)
		}
		if !h.IsNested() {
			fmt.Fprintf(os.Stderr, "child Ensure was not nested\n")
			os.Exit(13)
		}
		if err := h.Close(); err != nil {
			fmt.Fprintf(os.Stderr, "child Close failed: %v\n", err)
			os.Exit(14)
		}
		os.Exit(0)
	}

	base := t.TempDir()
	lockDir := filepath.Join(base, "lock")
	t.Setenv("GPU_LOCKDIR", lockDir)
	t.Setenv("CUDA_VISIBLE_DEVICES", "1,0")
	t.Setenv("GPU_LOCK_HELD", "")
	t.Setenv("GPU_LOCK_DISABLED", "")
	t.Setenv("CUDATEST_NO_LOCK", "")
	t.Setenv("SLURM_JOB_ID", "")
	t.Setenv("KUBERNETES_SERVICE_HOST", "")
	t.Setenv("GPU_LOCK_REQUIRE", "")

	h, err := Ensure(context.Background(), WithLabel("cvd-parent"))
	if err != nil {
		t.Fatalf("parent Ensure() = %v", err)
	}
	defer func() {
		if err := h.Close(); err != nil {
			t.Errorf("parent Close() = %v", err)
		}
	}()

	if len(h.Dirs()) != 2 {
		t.Fatalf("parent Dirs() = %v, want 2 dirs", h.Dirs())
	}
	for _, d := range h.Dirs() {
		if !IsDefaultDir(d) {
			t.Errorf("IsDefaultDir(%q) = false under CUDA_VISIBLE_DEVICES=1,0", d)
		}
	}
	if got := os.Getenv("GPU_LOCK_HELD"); got != strconv.Itoa(os.Getpid()) {
		t.Fatalf("GPU_LOCK_HELD = %q, want %d", got, os.Getpid())
	}

	// Same-process Inherited check under CUDA_VISIBLE_DEVICES.
	if owner, err := Inherited(os.Getenv); err != nil || owner.PID != os.Getpid() {
		t.Fatalf("Inherited() = (%+v, %v), want pid %d", owner, err, os.Getpid())
	}

	// Child subprocess must pass Inherited and nested Ensure without deadlocking.
	cmd := exec.Command(os.Args[0], "-test.run=^TestCUDAVisibleDevicesInheritedAndNestedEnsureAgreement$")
	cmd.Env = append(os.Environ(), "CUDALOCK_CVD_CHILD=1")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("child subprocess failed: %v\n%s", err, out)
	}

	// Subset CUDA_VISIBLE_DEVICES in child must also pass Inherited + Ensure.
	cmdSub := exec.Command(os.Args[0], "-test.run=^TestCUDAVisibleDevicesInheritedAndNestedEnsureAgreement$")
	var envSub []string
	for _, kv := range os.Environ() {
		if strings.HasPrefix(kv, "CUDA_VISIBLE_DEVICES=") {
			continue
		}
		envSub = append(envSub, kv)
	}
	cmdSub.Env = append(envSub, "CUDA_VISIBLE_DEVICES=0", "CUDALOCK_CVD_CHILD=1")
	if out, err := cmdSub.CombinedOutput(); err != nil {
		t.Fatalf("subset child subprocess failed: %v\n%s", err, out)
	}

	// Parent release must clean up both device locks and restore GPU_LOCK_HELD.
	if err := h.Close(); err != nil {
		t.Fatalf("parent Close() = %v", err)
	}
	if got := os.Getenv("GPU_LOCK_HELD"); got != "" {
		t.Errorf("GPU_LOCK_HELD after parent Close = %q, want empty", got)
	}
}

func TestDisabled(t *testing.T) {
	if Disabled(nil) {
		t.Error("Disabled(nil) = true, want false")
	}
	for _, tc := range []struct {
		name string
		env  map[string]string
		want bool
	}{
		{"empty", map[string]string{}, false},
		{"GPU_LOCK_DISABLED", map[string]string{"GPU_LOCK_DISABLED": "1"}, true},
		{"CUDATEST_NO_LOCK", map[string]string{"CUDATEST_NO_LOCK": "1"}, true},
		{"SLURM_JOB_ID", map[string]string{"SLURM_JOB_ID": "42"}, true},
		{"KUBERNETES_SERVICE_HOST", map[string]string{"KUBERNETES_SERVICE_HOST": "10.96.0.1"}, true},
		{"GPU_LOCK_REQUIRE overrides GPU_LOCK_DISABLED", map[string]string{"GPU_LOCK_DISABLED": "1", "GPU_LOCK_REQUIRE": "1"}, false},
		{"GPU_LOCK_REQUIRE overrides CUDATEST_NO_LOCK", map[string]string{"CUDATEST_NO_LOCK": "1", "GPU_LOCK_REQUIRE": "1"}, false},
		{"GPU_LOCK_REQUIRE overrides SLURM_JOB_ID", map[string]string{"SLURM_JOB_ID": "42", "GPU_LOCK_REQUIRE": "1"}, false},
		{"GPU_LOCK_REQUIRE overrides KUBERNETES_SERVICE_HOST", map[string]string{"KUBERNETES_SERVICE_HOST": "10.96.0.1", "GPU_LOCK_REQUIRE": "1"}, false},
		{"GPU_LOCK_REQUIRE=0 does not override", map[string]string{"SLURM_JOB_ID": "42", "GPU_LOCK_REQUIRE": "0"}, true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := Disabled(mapEnv(tc.env)); got != tc.want {
				t.Errorf("Disabled(%v) = %v, want %v", tc.env, got, tc.want)
			}
		})
	}
}

func TestEnsureDisabledReturnsNoopHandle(t *testing.T) {
	lockDir := filepath.Join(t.TempDir(), "lock")
	t.Setenv("GPU_LOCKDIR", lockDir)
	t.Setenv("SLURM_JOB_ID", "9999")
	t.Setenv("GPU_LOCK_REQUIRE", "")

	h, err := Ensure(context.Background())
	if err != nil {
		t.Fatalf("Ensure() under SLURM_JOB_ID = %v", err)
	}
	if h.Dir() != "" {
		t.Errorf("no-op Dir() = %q, want empty", h.Dir())
	}
	if dirs := h.Dirs(); dirs != nil {
		t.Errorf("no-op Dirs() = %v, want nil", dirs)
	}
	if _, err := os.Lstat(lockDir); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("no-op Ensure created lock dir %q: %v", lockDir, err)
	}
	if err := h.Close(); err != nil {
		t.Errorf("no-op Close() = %v", err)
	}
	if err := h.Close(); err != nil {
		t.Errorf("second no-op Close() = %v", err)
	}
}

func TestDefaultDirNeverContainsMLExplore(t *testing.T) {
	t.Setenv("GPU_LOCKDIR", "")
	t.Setenv("XDG_RUNTIME_DIR", "")
	if got := DefaultDir(); strings.Contains(got, "ml-explore") {
		t.Errorf("DefaultDir() = %q, must never contain ml-explore", got)
	}
	t.Setenv("XDG_RUNTIME_DIR", t.TempDir())
	if got := DefaultDir(); strings.Contains(got, "ml-explore") {
		t.Errorf("DefaultDir() with XDG_RUNTIME_DIR = %q, must never contain ml-explore", got)
	}
}

func TestDisabledZeroValuesDoNotBypass(t *testing.T) {
	for _, tc := range []struct {
		name string
		env  map[string]string
		want bool
	}{
		{"GPU_LOCK_DISABLED=0", map[string]string{"GPU_LOCK_DISABLED": "0"}, false},
		{"CUDATEST_NO_LOCK=0", map[string]string{"CUDATEST_NO_LOCK": "0"}, false},
		{"GPU_LOCK_DISABLED=1", map[string]string{"GPU_LOCK_DISABLED": "1"}, true},
		{"CUDATEST_NO_LOCK=1", map[string]string{"CUDATEST_NO_LOCK": "1"}, true},
		{"GPU_LOCK_REQUIRE=1 overrides all", map[string]string{
			"GPU_LOCK_REQUIRE":        "1",
			"GPU_LOCK_DISABLED":       "1",
			"CUDATEST_NO_LOCK":        "1",
			"SLURM_JOB_ID":            "123",
			"KUBERNETES_SERVICE_HOST": "10.0.0.1",
		}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if got := Disabled(mapEnv(tc.env)); got != tc.want {
				t.Errorf("Disabled(%v) = %v, want %v", tc.env, got, tc.want)
			}
		})
	}
}

func TestCUDAVisibleDevicesIsolation(t *testing.T) {
	base := t.TempDir()
	hostLock := filepath.Join(base, "lock")
	t.Setenv("GPU_LOCKDIR", hostLock)
	t.Setenv("GPU_LOCK_HELD", "")
	t.Setenv("GPU_LOCK_DISABLED", "")
	t.Setenv("CUDATEST_NO_LOCK", "")
	t.Setenv("SLURM_JOB_ID", "")
	t.Setenv("KUBERNETES_SERVICE_HOST", "")

	t.Setenv("CUDA_VISIBLE_DEVICES", "0")
	h0, err := Acquire(context.Background(), WithLabel("dev-0-holder"))
	if err != nil {
		t.Fatalf("Acquire(CVD=0) = %v", err)
	}
	defer func() { _ = h0.Close() }()

	// Distinct device 1 must acquire concurrently without blocking on device 0.
	t.Setenv("CUDA_VISIBLE_DEVICES", "1")
	t.Setenv("GPU_LOCK_HELD", "")
	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	h1, err := Acquire(ctx, WithLabel("dev-1-holder"), WithPollInterval(10*time.Millisecond))
	if err != nil {
		t.Fatalf("Acquire(CVD=1) blocked on CVD=0: %v", err)
	}
	defer func() { _ = h1.Close() }()

	if h0.Dir() == h1.Dir() {
		t.Fatalf("CVD=0 and CVD=1 resolved to the same lock dir %q", h0.Dir())
	}
}

func TestTempBaseDirRejectsSymlink(t *testing.T) {
	tmp := t.TempDir()
	target := t.TempDir()
	base := filepath.Join(tmp, fmt.Sprintf("cuda-gpu-lock-%d", os.Getuid()))
	if err := os.Symlink(target, base); err != nil {
		t.Fatalf("Symlink: %v", err)
	}

	t.Setenv("GPU_LOCKDIR", "")
	t.Setenv("XDG_RUNTIME_DIR", "")
	t.Setenv("CUDA_VISIBLE_DEVICES", "")
	t.Setenv("GPU_LOCK_HELD", "")
	t.Setenv("TMPDIR", tmp)

	ctx, cancel := context.WithTimeout(context.Background(), time.Second)
	defer cancel()
	h, err := Acquire(ctx, WithLabel("symlink-test"))
	if err == nil {
		_ = h.Close()
		t.Fatal("Acquire succeeded through symlinked temp baseDir, want error")
	}
	if !errors.Is(err, ErrParentUnwritable) {
		t.Errorf("Acquire err = %v, want wrapping ErrParentUnwritable", err)
	}
}

func TestHostWideLockAuthorizesChildUnderCUDAVisibleDevices(t *testing.T) {
	if os.Getenv("CUDALOCK_HOST_CHILD") == "1" {
		if _, err := Inherited(os.Getenv); err != nil {
			fmt.Fprintf(os.Stderr, "child Inherited under CVD failed: %v\n", err)
			os.Exit(21)
		}
		ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
		defer cancel()
		h, err := Ensure(ctx, WithPollInterval(10*time.Millisecond))
		if err != nil {
			fmt.Fprintf(os.Stderr, "child Ensure under CVD failed: %v\n", err)
			os.Exit(22)
		}
		if !h.IsNested() {
			fmt.Fprintf(os.Stderr, "child Ensure under CVD was not nested\n")
			os.Exit(23)
		}
		if err := h.Close(); err != nil {
			fmt.Fprintf(os.Stderr, "child Close failed: %v\n", err)
			os.Exit(24)
		}
		os.Exit(0)
	}

	base := t.TempDir()
	t.Setenv("GPU_LOCKDIR", filepath.Join(base, "lock"))
	t.Setenv("CUDA_VISIBLE_DEVICES", "")
	t.Setenv("GPU_LOCK_HELD", "")
	t.Setenv("GPU_LOCK_DISABLED", "")
	t.Setenv("CUDATEST_NO_LOCK", "")
	t.Setenv("SLURM_JOB_ID", "")
	t.Setenv("KUBERNETES_SERVICE_HOST", "")
	t.Setenv("GPU_LOCK_REQUIRE", "")

	h, err := Acquire(context.Background(), WithHostExclusive(), WithLabel("host-parent"))
	if err != nil {
		t.Fatalf("parent Acquire(WithHostExclusive) = %v", err)
	}
	defer func() { _ = h.Close() }()

	cmd := exec.Command(os.Args[0], "-test.run=^TestHostWideLockAuthorizesChildUnderCUDAVisibleDevices$")
	cmd.Env = append(os.Environ(), "CUDA_VISIBLE_DEVICES=0,1", "CUDALOCK_HOST_CHILD=1")
	if out, err := cmd.CombinedOutput(); err != nil {
		t.Fatalf("child under CVD with host-wide parent lock failed: %v\n%s", err, out)
	}
}

func TestLeaseFlockCrashReclaimImmediate(t *testing.T) {
	if lockDir := os.Getenv("CUDALOCK_CRASH_HOLD_DIR"); lockDir != "" {
		readyFile := os.Getenv("CUDALOCK_CRASH_READY_FILE")
		h, err := Acquire(context.Background(), WithDir(lockDir), WithLabel("crash-holder"))
		if err != nil {
			fmt.Fprintf(os.Stderr, "child Acquire failed: %v\n", err)
			os.Exit(31)
		}
		_ = h
		// Corrupt owner file to empty so legacy fallback would wait 15s emptyOwnerGrace;
		// hybrid <dir>.lease flock must reclaim immediately after SIGKILL anyway.
		_ = os.WriteFile(filepath.Join(lockDir, "owner"), nil, 0644)
		_ = os.WriteFile(readyFile, []byte("ready"), 0644)
		time.Sleep(time.Hour)
	}

	base := t.TempDir()
	lockDir := filepath.Join(base, "lock")
	readyFile := filepath.Join(base, "ready")

	cmd := exec.Command(os.Args[0], "-test.run=^TestLeaseFlockCrashReclaimImmediate$")
	cmd.Env = append(os.Environ(),
		"CUDALOCK_CRASH_HOLD_DIR="+lockDir,
		"CUDALOCK_CRASH_READY_FILE="+readyFile,
	)
	if err := cmd.Start(); err != nil {
		t.Fatalf("Start crash holder: %v", err)
	}
	deadline := time.Now().Add(5 * time.Second)
	for time.Now().Before(deadline) {
		if _, err := os.Stat(readyFile); err == nil {
			break
		}
		time.Sleep(10 * time.Millisecond)
	}
	if _, err := os.Stat(readyFile); err != nil {
		_ = cmd.Process.Kill()
		_, _ = cmd.Process.Wait()
		t.Fatalf("crash holder did not become ready: %v", err)
	}

	// While child is alive, contender must NOT reclaim (flock EWOULDBLOCK => leaseHeld).
	busyCtx, busyCancel := context.WithTimeout(context.Background(), 60*time.Millisecond)
	defer busyCancel()
	if h, err := Acquire(busyCtx, WithDir(lockDir), WithPollInterval(10*time.Millisecond)); err == nil {
		_ = h.Close()
		_ = cmd.Process.Kill()
		_, _ = cmd.Process.Wait()
		t.Fatal("Acquire succeeded while live child held <dir>.lease flock")
	}

	// SIGKILL child: kernel immediately releases flock on <dir>.lease.
	if err := cmd.Process.Kill(); err != nil {
		t.Fatalf("Kill crash holder: %v", err)
	}
	_, _ = cmd.Process.Wait()

	// Contender must reclaim immediately (far faster than 15s emptyOwnerGrace).
	start := time.Now()
	reclaimCtx, reclaimCancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer reclaimCancel()
	h, err := Acquire(reclaimCtx, WithDir(lockDir), WithLabel("reclaimer"), WithPollInterval(10*time.Millisecond))
	if err != nil {
		t.Fatalf("Acquire after SIGKILL failed (took %v): %v", time.Since(start), err)
	}
	defer func() { _ = h.Close() }()
	if elapsed := time.Since(start); elapsed > 2*time.Second {
		t.Errorf("reclaim took %v, want immediate reclaim", elapsed)
	}
}
