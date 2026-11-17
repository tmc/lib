package nvrtc_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
)

func ExampleWithFamilyArch() {
	flags, err := nvrtc.CompileFlags(nvrtc.WithFamilyArch(12, 0))
	fmt.Println(flags, err)
	// Output: [--gpu-architecture=sm_120f --generate-line-info] <nil>
}
