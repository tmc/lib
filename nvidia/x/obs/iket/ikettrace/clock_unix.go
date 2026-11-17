//go:build unix

package ikettrace

import (
	"fmt"

	"golang.org/x/sys/unix"
)

// MonotonicNanos reads the system-wide CLOCK_MONOTONIC clock in nanoseconds.
func MonotonicNanos() (uint64, error) {
	var ts unix.Timespec
	if err := unix.ClockGettime(unix.CLOCK_MONOTONIC, &ts); err != nil {
		return 0, fmt.Errorf("iket: clock_gettime(CLOCK_MONOTONIC): %w", err)
	}
	ns := ts.Nano()
	if ns <= 0 {
		return 0, fmt.Errorf("iket: non-positive CLOCK_MONOTONIC reading %d", ns)
	}
	return uint64(ns), nil
}
