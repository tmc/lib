// Package launchcheck validates static CUDA launch contracts.
package launchcheck

import "fmt"

// Grid validates a computed grid before its dimensions are narrowed to CUDA
// launch arguments. A device can impose stricter limits.
func Grid(x, y, z uint64) error {
	for _, dim := range [...]struct {
		axis string
		size uint64
		max  uint64
	}{
		{"x", x, 1<<31 - 1},
		{"y", y, 1<<16 - 1},
		{"z", z, 1<<16 - 1},
	} {
		if dim.size == 0 || dim.size > dim.max {
			return fmt.Errorf("grid %s dimension %d outside [1, %d]", dim.axis, dim.size, dim.max)
		}
	}
	return nil
}
