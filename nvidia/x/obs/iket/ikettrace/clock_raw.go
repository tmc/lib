//go:build linux || darwin

package ikettrace

import (
	"fmt"

	"golang.org/x/sys/unix"
)

// MonotonicRawNanos reads CLOCK_MONOTONIC_RAW in nanoseconds. Unlike
// CLOCK_MONOTONIC, NTP does not slew it.
func MonotonicRawNanos() (uint64, error) {
	var ts unix.Timespec
	if err := unix.ClockGettime(unix.CLOCK_MONOTONIC_RAW, &ts); err != nil {
		return 0, fmt.Errorf("iket: clock_gettime(CLOCK_MONOTONIC_RAW): %w", err)
	}
	ns := ts.Nano()
	if ns <= 0 {
		return 0, fmt.Errorf("iket: non-positive CLOCK_MONOTONIC_RAW reading %d", ns)
	}
	return uint64(ns), nil
}
