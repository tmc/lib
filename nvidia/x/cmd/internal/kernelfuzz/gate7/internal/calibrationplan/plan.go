// Package calibrationplan defines the fixed, project-owned Gate 7 fixture inputs.
package calibrationplan

import (
	"crypto/sha256"
	"encoding/binary"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cmd/internal/kernelfuzz/gate7/launchjoin"
)

const (
	Kernel           = "gate7_calibration_probe"
	ElementCount     = 64
	Schedule         = "ABA"
	PoisonBits       = 0x7fc00000
	HistoricalReport = "/Users/tmc/tmp/lib/20261130-kernelfuzz-order/REPORT.md"
)

// Key hashes fixture scalar arguments and the exact initial output buffer bytes.
// The device pointer is process-local and is excluded from the identity.
func Key(grid, block [3]uint32, ordinal uint64, count, mode int32, initial []float32) launchjoin.Key {
	h := sha256.New()
	_ = binary.Write(h, binary.LittleEndian, count)
	_ = binary.Write(h, binary.LittleEndian, mode)
	_ = binary.Write(h, binary.LittleEndian, initial)
	return launchjoin.Key{Kernel: Kernel, Grid: grid, Block: block, Ordinal: ordinal, InputSHA256: fmt.Sprintf("%x", h.Sum(nil))}
}

// Pass interprets the child command before any tool or CUDA API is called.
func Pass(name string) (role launchjoin.Role, sequence string, err error) {
	switch name {
	case "route-a":
		return launchjoin.RouteA, Schedule, nil
	case "nvbit":
		return launchjoin.NVBit, Schedule, nil
	case "attach-route-a":
		return launchjoin.RouteA, "A", nil
	case "attach-nvbit":
		return launchjoin.NVBit, "A", nil
	case "A", "B", "ABA", "attach-both", "attach-order-preload", "attach-order-injection":
		return "", "", fmt.Errorf("Gate 7 co-attachment refused before CUDA initialization; see %s", HistoricalReport)
	}
	return "", "", fmt.Errorf("unknown Gate 7 pass %q", name)
}
