package main

import (
	"fmt"

	elfinspect "github.com/tmc/lib/nvidia/x/host/elf"
)

func ExampleCheckLaunchABI() {
	kernel := elfinspect.Kernel{
		Name:        "rmsnorm",
		Registers:   72,
		SharedBytes: 4096,
		ParamBytes:  20,
		Params: []elfinspect.Param{
			{Ordinal: 0, Offset: 0, Size: 8},
			{Ordinal: 1, Offset: 8, Size: 8},
			{Ordinal: 2, Offset: 16, Size: 4},
		},
	}

	clean := HostLaunchSpec{
		KernelName:     "rmsnorm",
		ParamSizes:     []int{8, 8, 4},
		SharedMemLimit: 4096,
		MaxRegs:        72,
	}
	fmt.Printf("clean mismatches: %d\n", len(CheckLaunchABI(clean, kernel)))

	bad := HostLaunchSpec{
		KernelName:     "rmsnorm",
		ParamSizes:     []int{8, 4, 4},
		SharedMemLimit: 2048,
		MaxRegs:        64,
	}
	for _, msg := range CheckLaunchABI(bad, kernel) {
		fmt.Println("FAIL:", msg)
	}
	// Output:
	// clean mismatches: 0
	// FAIL: kernel rmsnorm param #1: host size 4B != cubin EIATTR_KPARAM_INFO size 8B (offset 0x8)
	// FAIL: kernel rmsnorm: static .nv.shared.rmsnorm (4096B) exceeds host shared-memory limit (2048B)
	// FAIL: kernel rmsnorm: cubin EIATTR_REGCOUNT=72 exceeds host register limit 64
}
