//go:build !linux

package straggler

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// NewPuregoBackend returns a Linux purego CUDA/cuBLASLt/NVRTC/NVML backend.
// On non-Linux hosts it returns an error wrapping [cuda.ErrUnsupported].
func NewPuregoBackend(node string) (WorkloadBackend, error) {
	return nil, fmt.Errorf("straggler: purego GPU backend requires linux: %w", cuda.ErrUnsupported)
}
