//go:build darwin || linux

package cudalock

import (
	"errors"
	"syscall"
)

// killGroupAlive reports whether process group pgid exists, using
// kill(-pgid, 0). Only ESRCH counts as an empty group.
func killGroupAlive(pgid int) bool {
	if pgid <= 1 {
		return true // kill(0) and kill(-1) do not name one group
	}
	return !errors.Is(syscall.Kill(-pgid, 0), syscall.ESRCH)
}
