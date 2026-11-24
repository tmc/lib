//go:build !linux

package mmap

import (
	"fmt"
	"runtime"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func probeGDS() (Transport, error) {
	t := Transport{Detail: fmt.Sprintf("cuFile is only supported on Linux (running on %s)", runtime.GOOS)}
	return t, fmt.Errorf("mmap: cuFile GDS probe on %s: %w", runtime.GOOS, cuda.ErrUnsupported)
}
