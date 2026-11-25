//go:build !darwin && !linux && !dragonfly && !freebsd && !netbsd && !openbsd

package advise

import (
	"errors"
	"os"
)

func lockCalibrationLedger(*os.File) error {
	return errors.New("calibration verdict locking is unavailable on this platform")
}
