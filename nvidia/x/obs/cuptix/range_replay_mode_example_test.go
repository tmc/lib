package cuptix_test

import (
	"fmt"
	"github.com/tmc/lib/nvidia/x/obs/cuptix"
)

func ExampleReplayMode_String() {
	fmt.Println(cuptix.UserReplay)
	fmt.Println(cuptix.KernelReplay)
	// Output:
	// user
	// kernel
}

func ExampleReplayModeSupport() {
	fmt.Println(cuptix.ReplayModeSupport(130202, cuptix.KernelReplay))
	// Output: <nil>
}
