//go:build !(linux || darwin)

package ikettrace

import (
	"errors"
)

// MonotonicRawNanos returns an error on platforms without CLOCK_MONOTONIC_RAW.
func MonotonicRawNanos() (uint64, error) {
	return 0, errors.New("iket: CLOCK_MONOTONIC_RAW unavailable on this platform")
}
