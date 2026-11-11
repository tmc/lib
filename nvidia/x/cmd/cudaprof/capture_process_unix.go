//go:build (linux || darwin) && (amd64 || arm64)

package main

import (
	"fmt"
	"os"
	"os/exec"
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
	return syscall.Kill(captureSignalTarget(cmd), sig)
}

func captureWaitablePolicy(handler, flags, noWait uint64) error {
	if handler == 1 || flags&noWait != 0 {
		return fmt.Errorf("capture requires waitable children; SIGCHLD ignores or auto-reaps children")
	}
	return nil
}
