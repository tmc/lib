//go:build darwin && (amd64 || arm64)

package main

import "syscall"

func setCaptureTestPolicy(ignore bool) error {
	if err := captureLoadLibc(); err != nil {
		return err
	}
	a := captureSigaction{}
	if ignore {
		a.handler = 1
	} else {
		a.flags = 0x20
	}
	return captureSigactionCall(syscall.SIGCHLD, &a, nil)
}

func captureTestStopped(pid int) (bool, error) {
	if err := captureLoadLibc(); err != nil {
		return false, err
	}
	var info captureSiginfo
	// WSTOPPED 8 | WNOWAIT 0x20 | WNOHANG 1.
	if err := captureWaitid(pid, &info, 0x29); err != nil {
		return false, err
	}
	return int(info.pid) == pid && info.code == 5, nil
}
