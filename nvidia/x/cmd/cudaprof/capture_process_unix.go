//go:build (linux || darwin) && (amd64 || arm64)

package main

import (
	"fmt"
	"os"
	"os/exec"
	"runtime"
	"syscall"
)

func configureCaptureProcess(cmd *exec.Cmd, group string) error {
	if group != "new" && group != "inherited" {
		return fmt.Errorf("invalid process group policy %q", group)
	}
	if err := captureReapingPolicy(); err != nil {
		return err
	}
	// A non-child query checks API availability without spawning a probe.
	if _, err := captureChildReady(os.Getpid()); err != syscall.ECHILD {
		return fmt.Errorf("capture wait observation unavailable: %v", err)
	}
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: group == "new"}
	return nil
}

func captureOwnsGroup(cmd *exec.Cmd) bool { return cmd.SysProcAttr != nil && cmd.SysProcAttr.Setpgid }
func captureSignalTarget(cmd *exec.Cmd) int {
	if captureOwnsGroup(cmd) {
		return -cmd.Process.Pid
	}
	return cmd.Process.Pid
}
func signalCaptureChild(cmd *exec.Cmd, sig syscall.Signal) error {
	err := syscall.Kill(captureSignalTarget(cmd), sig)
	// On Darwin, kill(-pgid, sig) returns EPERM (rather than ESRCH) when the
	// only remaining member of the owned process group is the already-exited
	// zombie leader waiting to be reaped.
	if err == syscall.EPERM && runtime.GOOS == "darwin" && captureOwnsGroup(cmd) {
		if ready, rerr := captureChildReady(cmd.Process.Pid); rerr == nil && ready {
			return syscall.ESRCH
		}
	}
	return err
}

func captureWaitablePolicy(handler, flags, noWait uint64) error {
	if handler == 1 || flags&noWait != 0 {
		return fmt.Errorf("capture requires waitable children; SIGCHLD ignores or auto-reaps children")
	}
	return nil
}
