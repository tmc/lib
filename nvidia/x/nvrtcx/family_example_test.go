package nvrtcx_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

func ExampleWithFamilyArch() {
	flags, err := nvrtcx.CompileFlags(nvrtcx.WithFamilyArch(12, 0))
	fmt.Println(flags, err)
	// Output: [--gpu-architecture=sm_120f --generate-line-info] <nil>
}
