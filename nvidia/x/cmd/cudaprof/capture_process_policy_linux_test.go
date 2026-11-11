//go:build linux && (amd64 || arm64)

package main

import (
	"golang.org/x/sys/unix"
	"runtime"
	"syscall"
	"unsafe"
)

func setCaptureTestPolicy(ignore bool) error {
	var a struct{ handler, flags, restorer, mask uint64 }
	if ignore {
		a.handler = 1
	} else {
		a.flags = 2
	}
	_, _, err := syscall.RawSyscall6(syscall.SYS_RT_SIGACTION, uintptr(syscall.SIGCHLD), uintptr(unsafe.Pointer(&a)), 0, 8, 0, 0)
	runtime.KeepAlive(&a)
	if err != 0 {
		return err
	}
	return nil
}

func captureTestStopped(pid int) (bool, error) {
	var info unix.Siginfo
	if err := unix.Waitid(unix.P_PID, pid, &info, unix.WSTOPPED|unix.WNOWAIT|unix.WNOHANG, nil); err != nil {
		return false, err
	}
	got := *(*int32)(unsafe.Add(unsafe.Pointer(&info), 16))
	return int(got) == pid && info.Code == 5, nil
}
