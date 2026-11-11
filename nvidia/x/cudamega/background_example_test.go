package cudamega_test

import (
	"fmt"
	"strings"

	"github.com/tmc/lib/nvidia/x/cudamega"
)

func ExampleBackgroundKernelSource() {
	src := cudamega.BackgroundKernelSource()
	fmt.Println(cudamega.BackgroundKernelEntry)
	fmt.Println(strings.Contains(src, "cudamega_load_acquire_yield(yield)"))
	// Output:
	// cudamega_background_tile
	// true
}
