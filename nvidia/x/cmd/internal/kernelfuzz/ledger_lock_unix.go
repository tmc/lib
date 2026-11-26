//go:build darwin || dragonfly || freebsd || linux || netbsd || openbsd

package kernelfuzz

import (
	"os"
	"syscall"
)

// Closing f releases the advisory lock.
func lockLedger(f *os.File, exclusive bool) error {
	mode := syscall.LOCK_SH
	if exclusive {
		mode = syscall.LOCK_EX
	}
	for {
		err := syscall.Flock(int(f.Fd()), mode)
		if err != syscall.EINTR {
			return err
		}
	}
}
