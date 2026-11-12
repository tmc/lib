package cudabulkload

import (
	"os"
	"syscall"
)

// openDirect opens name for reads that bypass the page cache.
func openDirect(name string) (*os.File, error) {
	return os.OpenFile(name, os.O_RDONLY|syscall.O_DIRECT, 0)
}
