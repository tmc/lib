package nvrtc_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
)

func ExamplePrepare() {
	// Invalid input is rejected before loading NVRTC.
	_, err := nvrtc.Prepare("")
	fmt.Println(err)
	// Output: nvrtcx: empty source
}

func ExamplePrepared_Compile() {
	// This example requires an installed NVRTC library. Retained reuse also
	// requires a platform that qualifies the loaded compiler image.
	prepared, err := nvrtc.Prepare(`extern "C" __global__ void add(int *p) { p[0]++; }`,
		nvrtc.WithArch(8, 0), nvrtc.WithNoToolkitIncludes())
	if err != nil {
		fmt.Println(err)
		return
	}
	identity := prepared.Identity()
	if !identity.Reusable {
		fmt.Println(identity.Reason)
		return
	}
	module, err := prepared.Compile()
	if err != nil {
		fmt.Println(err)
		return
	}
	// Recheck immediately before publishing the image and its identity.
	if err := prepared.Revalidate(); err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(module.Key() == identity.Key)
}
