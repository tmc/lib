//go:build darwin && (amd64 || arm64)

package main

import (
	"runtime"
	"sync"
	"syscall"
	"unsafe"

	"github.com/ebitengine/purego"
)

// Public libc ABIs from MacOSX.sdk sys/signal.h and sys/wait.h. These are
// libc structures, not the private kernel sigaction with a trampoline.
type captureSigaction struct {
	handler uint64
	mask    uint32
	flags   int32
}
type captureSiginfo struct {
	signo, errno, code, pid int32
	uid                     uint32
	status                  int32
	addr, value             uintptr
	band                    int64
	pad                     [7]uint64
}

// captureLibc holds libc entry points called through purego.SyscallN, which
// returns the error number saved by the same thread transition that made the
// call. Reading errno with a second call is wrong: between the two the Go
// runtime may park the thread, and its timed waits leave ETIMEDOUT behind.
var captureLibc struct {
	once      sync.Once
	err       error
	waitid    uintptr
	sigaction uintptr
}

func captureLoadLibc() error {
	captureLibc.once.Do(func() {
		for _, s := range []struct {
			name string
			addr *uintptr
		}{{"waitid", &captureLibc.waitid}, {"sigaction", &captureLibc.sigaction}} {
			addr, err := purego.Dlsym(purego.RTLD_DEFAULT, s.name)
			if err != nil {
				captureLibc.err = err
				return
			}
			*s.addr = addr
		}
	})
	return captureLibc.err
}

// captureErrno converts the error word SyscallN returns. errno is a C int,
// and purego loads a full register from its address, so on a 64-bit host
// the upper half is whatever follows errno in thread-local storage.
func captureErrno(word uintptr) syscall.Errno { return syscall.Errno(uint32(word)) }

// captureWaitid calls waitid(P_PID, pid, info, options).
func captureWaitid(pid int, info *captureSiginfo, options uintptr) error {
	rc, _, errno := purego.SyscallN(captureLibc.waitid, 1, uintptr(uint32(pid)), uintptr(unsafe.Pointer(info)), options)
	runtime.KeepAlive(info)
	if int32(rc) != 0 {
		return captureErrno(errno)
	}
	return nil
}

// captureSigactionCall calls sigaction(sig, act, old).
func captureSigactionCall(sig syscall.Signal, act, old *captureSigaction) error {
	rc, _, errno := purego.SyscallN(captureLibc.sigaction, uintptr(sig), uintptr(unsafe.Pointer(act)), uintptr(unsafe.Pointer(old)))
	runtime.KeepAlive(act)
	runtime.KeepAlive(old)
	if int32(rc) != 0 {
		return captureErrno(errno)
	}
	return nil
}

func captureReapingPolicy() error {
	if err := captureLoadLibc(); err != nil {
		return err
	}
	var action captureSigaction
	if err := captureSigactionCall(syscall.SIGCHLD, nil, &action); err != nil {
		return err
	}
	return captureWaitablePolicy(action.handler, uint64(action.flags), 0x20)
}

func captureChildReady(pid int) (bool, error) {
	if err := captureLoadLibc(); err != nil {
		return false, err
	}
	for {
		var info captureSiginfo
		// WEXITED 4 | WNOWAIT 0x20 | WNOHANG 1.
		err := captureWaitid(pid, &info, 0x25)
		if err == syscall.EINTR {
			continue
		}
		if err != nil {
			return false, err
		}
		return captureExitObservation(pid, int(info.pid), info.code)
	}
}
