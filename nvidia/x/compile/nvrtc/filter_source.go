package nvrtc

import (
	"fmt"
	"strings"
)

// EmitFilterCountHeader emits the #include and extern "C" signature prologue
// for a two-pass Filter prefix-count kernel.
func EmitFilterCountHeader(name string, inputNames, outputNames []string) string {
	var source strings.Builder
	fmt.Fprintln(&source, "#include <cuda_runtime.h>")
	fmt.Fprintf(&source, "extern \"C\" __global__ void %s(\n", name)
	for _, in := range inputNames {
		fmt.Fprintf(&source, "    const float* __restrict__ %s,\n", in)
	}
	for _, out := range outputNames {
		fmt.Fprintf(&source, "    float* __restrict__ out_%s,\n", out)
	}
	fmt.Fprintln(&source, "    int n) {")
	return source.String()
}

// EmitFilterScatterHeader emits the #include and extern "C" signature prologue
// for a two-pass Filter scatter kernel.
func EmitFilterScatterHeader(name string, inputNames []string, outputName string) string {
	var source strings.Builder
	fmt.Fprintln(&source, "#include <cuda_runtime.h>")
	fmt.Fprintf(&source, "extern \"C\" __global__ void %s(\n", name)
	for _, in := range inputNames {
		fmt.Fprintf(&source, "    const float* __restrict__ %s,\n", in)
	}
	fmt.Fprintf(&source, "    float* __restrict__ out_%s,\n    int n) {\n", outputName)
	return source.String()
}
