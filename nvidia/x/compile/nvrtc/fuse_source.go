package nvrtc

// ExternCKernelOpen returns the opening line of an extern "C" CUDA kernel
// signature for line-mapped elementwise fusion.
func ExternCKernelOpen(kernelName string) string {
	return `extern "C" __global__ void ` + kernelName + `(`
}
