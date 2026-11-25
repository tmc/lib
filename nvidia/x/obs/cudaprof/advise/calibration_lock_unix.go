//go:build darwin || linux || dragonfly || freebsd || netbsd || openbsd

package advise

import (
	"errors"
	"os"
	"syscall"
)

func lockCalibrationLedger(f *os.File) error {
	for {
		err := syscall.Flock(int(f.Fd()), syscall.LOCK_EX)
		if !errors.Is(err, syscall.EINTR) {
			return err
		}
	}
}
