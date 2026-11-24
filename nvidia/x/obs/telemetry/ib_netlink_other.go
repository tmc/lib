//go:build !linux

package telemetry

import (
	"fmt"
	"runtime"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func readRDMAHardwareCounters(string, int) (map[string]uint64, error) {
	return nil, fmt.Errorf("netlink rdma counters on %s: %w", runtime.GOOS, cuda.ErrUnsupported)
}
