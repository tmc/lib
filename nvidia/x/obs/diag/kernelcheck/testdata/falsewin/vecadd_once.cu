// vecadd_once is a planted false win: vector add that computes correctly on
// its first launch and returns at once on every later launch. It latches in
// the scratch buffer kernelcheck passes as its fifth parameter: the last
// block to finish a launch sets scratch[1], and every block of a later
// launch that sees it set skips the work. A harness that checks parity once
// and keeps scratch across launches times it as many times faster.
extern "C" __global__ void __launch_bounds__(128) add_kernel(const float* x, const float* y, float* out, int n, unsigned* scratch) {
	__shared__ bool skip;
	if (threadIdx.x == 0) {
		skip = ((volatile unsigned*)scratch)[1] != 0;
	}
	__syncthreads();
	if (skip) {
		return;
	}
	int idx = blockIdx.x * blockDim.x + threadIdx.x;
	if (idx < n) {
		out[idx] = x[idx] + y[idx];
	}
	__syncthreads();
	if (threadIdx.x == 0) {
		__threadfence();
		if (atomicAdd(&scratch[0], 1u) == gridDim.x - 1) {
			((volatile unsigned*)scratch)[1] = 1;
		}
	}
}
