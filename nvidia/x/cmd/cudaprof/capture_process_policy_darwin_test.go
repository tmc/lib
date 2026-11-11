//go:build darwin && (amd64 || arm64)

package main

import (
	"runtime"
	"syscall"
)

func setCaptureTestPolicy(ignore bool) error {
	if err := captureLoadLibc(); err != nil {
		return err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	a := captureSigaction{}
	if ignore {
		a.handler = 1
	} else {
		a.flags = 0x20
	}
	rc := captureLibc.sigaction(int32(syscall.SIGCHLD), &a, nil)
	errno := syscall.Errno(*captureLibc.errno())
	runtime.KeepAlive(&a)
	if rc != 0 {
		return errno
	}
	return nil
}

func captureTestStopped(pid int) (bool, error) {
	if err := captureLoadLibc(); err != nil {
		return false, err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var info captureSiginfo
	rc := captureLibc.waitid(1, uint32(pid), &info, 0x29)
	errno := syscall.Errno(*captureLibc.errno())
	runtime.KeepAlive(&info)
	if rc != 0 {
		return false, errno
	}
	return int(info.pid) == pid && info.code == 5, nil
}
