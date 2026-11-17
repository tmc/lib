package kernel_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func ExampleJITOptions_Validate() {
	jit := kernel.JITOptions{OptLevelSet: true} // Explicit zero.
	fmt.Println(jit.Validate())
	opts, values := jit.DriverOptions()
	fmt.Println(len(opts), values)
	// Output:
	// <nil>
	// 1 [0]
}
