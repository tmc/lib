package nvrtc

import (
	"fmt"
	"strings"
)

// EmitSumKernelHeader emits the #include and extern "C" signature prologue for
// an ordered FP64-accumulated sum boundary kernel.
func EmitSumKernelHeader(name string, inputNames []string, outputName string) string {
	var source strings.Builder
	fmt.Fprintln(&source, "#include <cuda_runtime.h>")
	fmt.Fprintf(&source, "extern \"C\" __global__ void %s(\n", name)
	for _, in := range inputNames {
		fmt.Fprintf(&source, "    const float* __restrict__ %s,\n", in)
	}
	fmt.Fprintf(&source, "    float* __restrict__ out_%s,\n    int n) {\n", outputName)
	return source.String()
}

// EmitScanKernelHeader emits the #include and extern "C" signature prologue for
// an ordered inclusive FP32 scan boundary kernel.
func EmitScanKernelHeader(name string, inputNames []string, outputName string) string {
	var source strings.Builder
	fmt.Fprintln(&source, "#include <cuda_runtime.h>")
	fmt.Fprintf(&source, "extern \"C\" __global__ void %s(\n", name)
	for _, in := range inputNames {
		fmt.Fprintf(&source, "    const float* __restrict__ %s,\n", in)
	}
	fmt.Fprintf(&source, "    float* __restrict__ out_%s,\n    int n) {\n", outputName)
	return source.String()
}
