package nvrtc

import "fmt"

// ExternCKernelHeaderLine formats the opening extern "C" CUDA kernel line with
// a trailing newline for indexed lazy fusion.
func ExternCKernelHeaderLine(kernelName string) string {
	return fmt.Sprintf("extern \"C\" __global__ void %s(\n", kernelName)
}
