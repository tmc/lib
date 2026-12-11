//go:build darwin || linux

package cudatest

import (
	"errors"
	"syscall"
)

func pidExistsInNamespace(pid uint32) bool {
	if pid == 0 {
		return false
	}
	err := syscall.Kill(int(pid), 0)
	return err == nil || errors.Is(err, syscall.EPERM)
}
