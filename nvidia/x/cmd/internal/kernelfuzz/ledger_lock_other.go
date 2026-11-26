//go:build !darwin && !dragonfly && !freebsd && !linux && !netbsd && !openbsd

package kernelfuzz

import (
	"errors"
	"os"
)

func lockLedger(*os.File, bool) error {
	return errors.New("this platform does not support hill-climb ledger locking")
}
