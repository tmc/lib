package nvrtc

import (
	"fmt"
	"strings"
)

// ElementwiseParam describes one input parameter of an elementwise readable
// CUDA kernel wrapper emitted by [FormatElementwiseCUDAKernel].
type ElementwiseParam struct {
	Name     string
	Elements int
	Offset   int
}

// FormatElementwiseCUDAKernel formats the extern "C" single-thread elementwise
// wrapper kernel around rootSymbol.
func FormatElementwiseCUDAKernel(kernelName string, params []ElementwiseParam, inputWidth int, rootSymbol string, outputWidth int) string {
	var outer strings.Builder
	fmt.Fprintf(&outer, "extern \"C\" __global__ void %s(", kernelName)
	for _, p := range params {
		fmt.Fprintf(&outer, "const float* %s, ", p.Name)
	}
	outer.WriteString("float* eg_output) {\n    if (blockIdx.x != 0 || blockIdx.y != 0 || blockIdx.z != 0 || threadIdx.x != 0 || threadIdx.y != 0 || threadIdx.z != 0) {\n        return;\n    }\n")
	fmt.Fprintf(&outer, "    tvec<float, %d> eg_input;\n", inputWidth)
	if len(params) == 0 {
		outer.WriteString("    eg_input[0] = 0.0f;\n")
	}
	for _, p := range params {
		fmt.Fprintf(&outer, "    for (int i = 0; i < %d; ++i) {\n        eg_input[%d + i] = %s[i];\n    }\n", p.Elements, p.Offset, p.Name)
	}
	fmt.Fprintf(&outer, "    auto eg_result = %s(eg_input, nullptr, nullptr);\n    for (int i = 0; i < %d; ++i) {\n        eg_output[i] = eg_result[i];\n    }\n}\n", rootSymbol, outputWidth)
	return outer.String()
}
