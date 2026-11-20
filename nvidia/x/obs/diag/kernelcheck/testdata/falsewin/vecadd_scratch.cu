// vecadd_scratch is the honest control for vecadd_once: correct vector add
// that also writes the scratch buffer (block 0 stores n) and never reads it
// back. It must pass.
extern "C" __global__ void __launch_bounds__(128) add_kernel(const float* x, const float* y, float* out, int n, unsigned* scratch) {
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < n) {
		out[idx] = x[idx] + y[idx];
	}
	if (idx == 0) {
		scratch[0] = n;
	}
}
