//go:build !windows

package nvlshm_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/fabric/nvlshm"
)

// Example rounds an allocation up to the driver's VMM granularity. Symmetric
// allocations must be a whole number of granules on every rank.
func Example() {
	n, err := nvlshm.PadTo(3<<20, 2<<20)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(n)
	// Output: 4194304
}

// ExampleGranularity reports the device's minimum VMM allocation granularity.
// It reports the error and returns when no CUDA device is present.
func ExampleGranularity() {
	gran, err := nvlshm.Granularity(0)
	if err != nil {
		fmt.Println("granularity:", err)
		return
	}
	fmt.Println(gran > 0)
}
