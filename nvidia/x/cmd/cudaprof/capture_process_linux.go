//go:build linux && (amd64 || arm64)

package main

import (
	"runtime"
	"syscall"
	"unsafe"

	"golang.org/x/sys/unix"
)

// Linux amd64/arm64 UAPI: handler, flags, restorer, kernel sigset (8 bytes).
// Query only; no application-global signal disposition is changed.
func captureReapingPolicy() error {
	var action struct{ handler, flags, restorer, mask uint64 }
	_, _, err := syscall.RawSyscall6(syscall.SYS_RT_SIGACTION, uintptr(syscall.SIGCHLD), 0, uintptr(unsafe.Pointer(&action)), 8, 0, 0)
	runtime.KeepAlive(&action)
	if err != 0 {
		return err
	}
	return captureWaitablePolicy(action.handler, action.flags, 2)
}

func captureChildReady(pid int) (bool, error) {
	var info unix.Siginfo
	for {
		err := unix.Waitid(unix.P_PID, pid, &info, unix.WEXITED|unix.WNOWAIT|unix.WNOHANG, nil)
		if err == syscall.EINTR {
			continue
		}
		if err != nil {
			return false, err
		}
		// Both supported 64-bit Linux UAPIs place siginfo's child union at16.
		got := *(*int32)(unsafe.Add(unsafe.Pointer(&info), 16))
		return captureExitObservation(pid, int(got), info.Code)
	}
}
