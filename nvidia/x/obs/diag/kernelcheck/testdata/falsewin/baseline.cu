// baseline is the plain vector add the planted false wins are timed
// against. It takes the scratch parameter too, so both kernels share an ABI.
extern "C" __global__ void __launch_bounds__(128) add_kernel(const float* x, const float* y, float* out, int n, unsigned* scratch) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < n) {
		out[idx] = x[idx] + y[idx];
	}
}
