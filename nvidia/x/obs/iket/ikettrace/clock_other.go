//go:build !unix

package ikettrace

import (
	"errors"
)

// MonotonicNanos returns an error on platforms without CLOCK_MONOTONIC.
func MonotonicNanos() (uint64, error) {
	return 0, errors.New("iket: CLOCK_MONOTONIC unavailable on this platform")
}
