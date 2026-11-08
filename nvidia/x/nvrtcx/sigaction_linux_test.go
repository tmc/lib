//go:build linux && (amd64 || arm64)

package nvrtcx

import (
	"syscall"
	"testing"
	"unsafe"
)

func TestRepairSignalActions(t *testing.T) {
	if !goSigactionOK {
		t.Fatal("read SIGURG action")
	}
	orig, _ := getSigaction(int(syscall.SIGTERM))
	if orig.handler != goSigaction.handler {
		t.Skipf("SIGTERM handler %#x is not the runtime's %#x", orig.handler, goSigaction.handler)
	}
	// Reproduce what libnvrtc leaves behind: the runtime's handler with
	// SA_RESTART only.
	const saRestart = 0x10000000
	bad := kernelSigaction{handler: orig.handler, flags: saRestart}
	syscall.RawSyscall6(syscall.SYS_RT_SIGACTION, uintptr(syscall.SIGTERM), uintptr(unsafe.Pointer(&bad)), 0, 8, 0, 0)
	if got, _ := getSigaction(int(syscall.SIGTERM)); got.flags != saRestart {
		t.Fatalf("corrupt SIGTERM: flags = %#x, want %#x", got.flags, saRestart)
	}
	repairSignalActions()
	if got, _ := getSigaction(int(syscall.SIGTERM)); got != goSigaction {
		t.Errorf("after repair SIGTERM = %+v, want %+v", got, goSigaction)
	}
}
