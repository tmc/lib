//go:build unix

package diag

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"runtime"
	"strconv"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	cudalock "github.com/tmc/lib/nvidia/x/cuda/lock"
)

func init() {
	// A child whose only running thread is blocked in a system call that
	// never returns, as one waiting in a driver would be. The worker
	// starts it with GOMAXPROCS=1.
	fakeQuarantineModes["pid-syscall"] = func() {
		runtime.LockOSThread()
		var p [2]int
		if err := syscall.Pipe(p[:]); err != nil {
			os.Exit(4)
		}
		writeFakePID()
		var b [1]byte
		for {
			syscall.Read(p[0], b[:])
		}
	}
}

// procState returns the state column ps prints for pid, or "" if there is
// no such process.
func procState(pid int) string {
	out, _ := exec.Command("ps", "-o", "stat=", "-p", strconv.Itoa(pid)).Output()
	return strings.TrimSpace(string(out))
}

// orphanBound is how long a quarantine child may outlive a killed parent.
const orphanBound = 2 * time.Second

// testOrphan starts the test binary as a worker with env added to its
// environment, kills the worker once child reports the process ID of its
// quarantine child, and requires the child to be gone within orphanBound.
// The child function is called with the worker's process ID until it
// returns nonzero, which it must do only once the child is in the state
// under test.
func testOrphan(t *testing.T, env []string, child func(worker int) int) {
	t.Helper()
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	worker := exec.Command(exe)
	worker.Env = append(os.Environ(), env...)
	worker.Stderr = os.Stderr
	if err := worker.Start(); err != nil {
		t.Fatal(err)
	}
	exited := make(chan struct{})
	go func() {
		worker.Wait()
		close(exited)
	}()
	pid := 0
	defer func() {
		worker.Process.Kill()
		<-exited
		if pid > 1 {
			syscall.Kill(pid, syscall.SIGKILL)
		}
	}()

	ready := time.Now().Add(time.Minute)
	for pid = child(worker.Process.Pid); pid == 0; pid = child(worker.Process.Pid) {
		select {
		case <-exited:
			t.Fatalf("worker exited before its child was ready: %v", worker.ProcessState)
		default:
		}
		if time.Now().After(ready) {
			t.Fatal("child not ready")
		}
		time.Sleep(10 * time.Millisecond)
	}
	if pid <= 1 || pid == worker.Process.Pid {
		t.Fatalf("child is process %d, worker %d", pid, worker.Process.Pid)
	}
	// A child that is already gone would pass for one that died with
	// its parent.
	if state := procState(pid); state == "" || strings.HasPrefix(state, "Z") {
		t.Fatalf("child %d is not running before the worker is killed: state %q", pid, state)
	}

	if err := worker.Process.Kill(); err != nil {
		t.Fatal(err)
	}
	<-exited
	start := time.Now()
	for {
		err := syscall.Kill(pid, 0)
		if errors.Is(err, syscall.ESRCH) || strings.HasPrefix(procState(pid), "Z") {
			break
		}
		if time.Since(start) > orphanBound {
			t.Fatalf("child %d still running %v after its parent was killed (state %q)", pid, orphanBound, procState(pid))
		}
		time.Sleep(10 * time.Millisecond)
	}
	pid = 0
	t.Logf("child gone %v after the worker was killed", time.Since(start).Round(time.Millisecond))
}

// TestQuarantineChildDiesWithParent kills a worker that is waiting for its
// quarantine child and requires the child to be gone soon after: nothing
// else would end a child that hangs, and it may hold the GPU.
func TestQuarantineChildDiesWithParent(t *testing.T) {
	tests := []struct {
		name  string
		mode  string
		wrap  string // start the child this way instead of directly
		linux bool   // needs the parent-death signal
	}{
		{name: "hang", mode: "pid-hang"},
		{name: "wrapped", mode: "pid-hang", wrap: "shell"},
		{name: "syscall", mode: "pid-syscall"},
		// A child that never reaches ServeQuarantine watches nothing.
		{name: "unserved", mode: "none", wrap: "sleep", linux: true},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if tt.linux && runtime.GOOS != "linux" {
				t.Skip("a child that runs no code of ours cannot notice its parent's death; only Linux has a parent-death signal")
			}
			dir := t.TempDir()
			pidfile := filepath.Join(dir, "pid")
			env := []string{
				quarantineWorkerEnv + "=" + tt.mode,
				quarantineWorkerDirEnv + "=" + dir,
				quarantinePIDFileEnv + "=" + pidfile,
			}
			if tt.wrap != "" {
				env = append(env, quarantineWorkerWrapEnv+"="+tt.wrap)
			}
			testOrphan(t, env, func(int) int {
				b, err := os.ReadFile(pidfile)
				if err != nil {
					return 0
				}
				pid, err := strconv.Atoi(strings.TrimSpace(string(b)))
				if err != nil || pid <= 1 {
					t.Fatalf("pid file holds %q", b)
				}
				return pid
			})
		})
	}
}

// TestQuarantineNativeOrphan kills a worker whose quarantine child has a
// kernel that never returns resident on a real GPU, so that the child is
// waiting in the driver when it is orphaned.
func TestQuarantineNativeOrphan(t *testing.T) {
	if os.Getenv("LIB_CUDA_HARDWARE_TEST") != "1" {
		t.Skip("set LIB_CUDA_HARDWARE_TEST=1 under gpu-lock")
	}
	if _, err := cudalock.Inherited(os.Getenv); err != nil {
		t.Fatalf("run under gpu-lock: %v", err)
	}
	dev, err := openQuarantineDevice()
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		t.Fatal(err)
	}
	target := fmt.Sprintf("sm_%d%d", major, minor)
	cm, err := nvrtc.Compile(quarantineKernels, nvrtc.WithDeviceArch(dev), nvrtc.WithNoCache())
	if err != nil {
		t.Fatal(err)
	}
	spec := quarantineLaunch(t, cm, "spin", target)
	spec.Deadline = time.Minute
	b, err := json.Marshal(spec)
	if err != nil {
		t.Fatal(err)
	}
	dir := t.TempDir()
	specfile := filepath.Join(dir, "spec.json")
	if err := os.WriteFile(specfile, b, 0o600); err != nil {
		t.Fatal(err)
	}

	// The child reports nothing until its launch ends, so give it time
	// to load the driver and submit: the launches of TestQuarantineNative
	// take well under a second each from process start.
	const settle = 5 * time.Second
	var seen time.Time
	env := []string{
		quarantineWorkerEnv + "=native",
		quarantineWorkerDirEnv + "=" + dir,
		quarantineWorkerSpecEnv + "=" + specfile,
	}
	testOrphan(t, env, func(worker int) int {
		out, _ := exec.Command("pgrep", "-P", strconv.Itoa(worker)).Output()
		pid, err := strconv.Atoi(strings.TrimSpace(string(out)))
		if err != nil {
			return 0
		}
		if seen.IsZero() {
			seen = time.Now()
		}
		if time.Since(seen) < settle {
			return 0
		}
		return pid
	})

	known := quarantineLaunch(t, cm, "scale", target)
	got, err := known.Launch.Replay(dev, nil)
	if err != nil {
		t.Fatalf("parent launch after the orphan: %v", err)
	}
	if string(got["out"]) != string(known.Reference["out"]) {
		t.Fatal("parent launch after the orphan: wrong output")
	}
}

// TestQuarantineKillsGrandchild runs the child under a shell, so the
// process the parent starts is not the one that hangs. Killing only the
// direct child would leave it running.
func TestQuarantineKillsGrandchild(t *testing.T) {
	exe, err := os.Executable()
	if err != nil {
		t.Fatal(err)
	}
	pidfile := filepath.Join(t.TempDir(), "pid")
	spec := quarantineFixture(t)
	spec.Deadline = 200 * time.Millisecond
	v, err := Quarantine(context.Background(), spec, QuarantineConfig{
		Command: []string{"/bin/sh", "-c", `"$0" & wait`, exe},
		Env:     []string{quarantineFakeEnv + "=pid-hang", quarantinePIDFileEnv + "=" + pidfile},
		Dir:     t.TempDir(),
		Startup: 500 * time.Millisecond,
	})
	if err != nil {
		t.Fatal(err)
	}
	if v.Verdict != QuarantineDeadline || !v.Killed {
		t.Errorf("verdict = %q killed=%v, want deadline, killed", v.Verdict, v.Killed)
	}
	b, err := os.ReadFile(pidfile)
	if err != nil {
		t.Fatal(err)
	}
	pid, err := strconv.Atoi(strings.TrimSpace(string(b)))
	if err != nil || pid <= 1 {
		t.Fatalf("pid file holds %q", b)
	}
	deadline := time.Now().Add(5 * time.Second)
	for syscall.Kill(pid, 0) == nil {
		if time.Now().After(deadline) {
			syscall.Kill(pid, syscall.SIGKILL)
			t.Fatalf("grandchild %d survived the parent's kill", pid)
		}
		time.Sleep(50 * time.Millisecond)
	}
}
