package cudatest_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cudatest"
)

// Example applies the same requirements Require applies, outside a test. A
// requirement returns an error describing what the device lacks.
func Example() {
	if err := cuda.Init(); err != nil {
		fmt.Println("CUDA unavailable:", err)
		return
	}
	devs, err := cuda.Devices()
	if err != nil || len(devs) == 0 {
		fmt.Println("no CUDA devices")
		return
	}
	req := cudatest.MinCompute(8, 0)
	if err := req(devs[0]); err != nil {
		fmt.Println("unsuitable:", err)
		return
	}
	fmt.Println("suitable")
}
