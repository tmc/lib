//go:build darwin && (amd64 || arm64)

package main

import (
	"runtime"
	"sync"
	"syscall"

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

var captureLibc struct {
	once      sync.Once
	err       error
	waitid    func(int32, uint32, *captureSiginfo, int32) int32
	sigaction func(int32, *captureSigaction, *captureSigaction) int32
	errno     func() *int32
}

func captureLoadLibc() error {
	captureLibc.once.Do(func() {
		for _, s := range []struct {
			name string
			fn   any
		}{{"waitid", &captureLibc.waitid}, {"sigaction", &captureLibc.sigaction}, {"__error", &captureLibc.errno}} {
			addr, err := purego.Dlsym(purego.RTLD_DEFAULT, s.name)
			if err != nil {
				captureLibc.err = err
				return
			}
			purego.RegisterFunc(s.fn, addr)
		}
	})
	return captureLibc.err
}
func captureReapingPolicy() error {
	if err := captureLoadLibc(); err != nil {
		return err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	var action captureSigaction
	rc := captureLibc.sigaction(int32(syscall.SIGCHLD), nil, &action)
	errno := syscall.Errno(*captureLibc.errno())
	runtime.KeepAlive(&action)
	if rc != 0 {
		return errno
	}
	return captureWaitablePolicy(action.handler, uint64(action.flags), 0x20)
}
func captureChildReady(pid int) (bool, error) {
	if err := captureLoadLibc(); err != nil {
		return false, err
	}
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	for {
		var info captureSiginfo
		// P_PID1, WEXITED4 | WNOWAIT0x20 | WNOHANG1.
		rc := captureLibc.waitid(1, uint32(pid), &info, 0x25)
		errno := syscall.Errno(*captureLibc.errno())
		runtime.KeepAlive(&info)
		if rc != 0 {
			if errno == syscall.EINTR {
				continue
			}
			return false, errno
		}
		return captureExitObservation(pid, int(info.pid), info.code)
	}
}
