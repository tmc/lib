//go:build unix

package safetensors

import (
	"os"

	"golang.org/x/sys/unix"
)

func openCheckpointFile(path string) (*os.File, error) {
	// A FIFO swapped into the path must not wait for a writer before fstat.
	return os.OpenFile(path, os.O_RDONLY|unix.O_NONBLOCK, 0)
}
