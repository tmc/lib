package nvrtc_test

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
)

func ExampleWithStandard() {
	opt := nvrtc.WithStandard("c++17")
	fmt.Println(opt != nil)
	// Output: true
}

func ExampleWithFastMath() {
	opt := nvrtc.WithFastMath()
	fmt.Println(opt != nil)
	// Output: true
}

func ExampleWithDefaultDevice() {
	opt := nvrtc.WithDefaultDevice()
	fmt.Println(opt != nil)
	// Output: true
}

func ExampleWithDefines() {
	opt := nvrtc.WithDefines("BLOCK_SIZE=256", "DEBUG")
	fmt.Println(opt != nil)
	// Output: true
}

func ExampleWithOptimizationLevel() {
	opt := nvrtc.WithOptimizationLevel(3)
	fmt.Println(opt != nil)
	// Output: true
}

func ExampleWithIncludePaths() {
	opt := nvrtc.WithIncludePaths("/usr/local/cuda/include")
	fmt.Println(opt != nil)
	// Output: true
}

func ExampleWithLineInfo() {
	opt := nvrtc.WithLineInfo()
	fmt.Println(opt != nil)
	// Output: true
}

func ExampleWithRelocatableDeviceCode() {
	opt := nvrtc.WithRelocatableDeviceCode(true)
	fmt.Println(opt != nil)
	// Output: true
}

func ExampleWithMaxRegisters() {
	opt := nvrtc.WithMaxRegisters(64)
	fmt.Println(opt != nil)
	// Output: true
}

func ExampleCompileFlags() {
	flags, err := nvrtc.CompileFlags(
		nvrtc.WithStandard("c++17"),
		nvrtc.WithFastMath(),
		nvrtc.WithOptimizationLevel(3),
	)
	if err != nil {
		fmt.Println("error:", err)
		return
	}
	fmt.Println(flags)
	// Output: [-std=c++17 --use_fast_math -O3 --generate-line-info]
}

func ExampleWithFastCompile() {
	opt := nvrtc.WithFastCompile("max")
	fmt.Println(opt != nil)
	// Output: true
}

func ExampleWithRandomSeed() {
	opt := nvrtc.WithRandomSeed(12345)
	fmt.Println(opt != nil)
	// Output: true
}

func ExampleWithPCH() {
	opt := nvrtc.WithPCH()
	fmt.Println(opt != nil)
	// Output: true
}

func ExampleWithBundledHeaders() {
	opt := nvrtc.WithBundledHeaders()
	fmt.Println(opt != nil)
	// Output: true
}

func ExampleWithContext() {
	ctx := context.Background()
	opt := nvrtc.WithContext(ctx)
	fmt.Println(opt != nil)
	// Output: true
}

func ExampleNativeTarget() {
	fmt.Println(nvrtc.NativeTarget(8, 9))
	fmt.Println(nvrtc.NativeTarget(9, 0))
	fmt.Println(nvrtc.NativeTarget(12, 1))
	// Output:
	// sm_89
	// sm_90a
	// sm_121a
}
