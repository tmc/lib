//go:build linux

package obsworkload

import (
	"golang.org/x/sys/unix"
)

func currentTID() uint64 {
	return uint64(unix.Gettid())
}
