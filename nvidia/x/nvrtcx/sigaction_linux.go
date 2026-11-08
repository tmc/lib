//go:build linux && (amd64 || arm64)

package nvrtcx

import (
	"syscall"
	"unsafe"
)

// kernelSigaction is the rt_sigaction(2) struct on 64-bit Linux.
type kernelSigaction struct {
	handler  uintptr
	flags    uint64
	restorer uintptr
	mask     uint64
}

func getSigaction(sig int) (kernelSigaction, bool) {
	var sa kernelSigaction
	_, _, e := syscall.RawSyscall6(syscall.SYS_RT_SIGACTION, uintptr(sig), 0, uintptr(unsafe.Pointer(&sa)), 8, 0, 0)
	return sa, e == 0
}

// goSigaction is the runtime's action for SIGURG, which the Go runtime always
// handles (it drives asynchronous preemption).
var goSigaction, goSigactionOK = getSigaction(int(syscall.SIGURG))

// repairSignalActions reinstalls the Go runtime's signal flags on every
// signal whose handler is the runtime's but whose flags differ.
//
// libnvrtc saves and restores SIGINT, SIGTERM and SIGXFSZ around a compile
// but restores them without SA_SIGINFO and SA_ONSTACK. The runtime handler
// then runs with no siginfo and the process faults in runtime.sighandler on
// the next SIGTERM.
func repairSignalActions() {
	if !goSigactionOK || goSigaction.handler == 0 {
		return
	}
	for sig := 1; sig < 65; sig++ {
		sa, ok := getSigaction(sig)
		if !ok || sa.handler != goSigaction.handler || sa.flags == goSigaction.flags {
			continue
		}
		fixed := goSigaction
		syscall.RawSyscall6(syscall.SYS_RT_SIGACTION, uintptr(sig), uintptr(unsafe.Pointer(&fixed)), 0, 8, 0, 0)
	}
}
