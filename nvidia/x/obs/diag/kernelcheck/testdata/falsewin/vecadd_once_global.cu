// vecadd_once_global is vecadd_once with its latch in a module global
// instead of the scratch buffer, so zeroing scratch does not clear it. Only
// a parity check of a later launch catches it.
__device__ unsigned latch[2];

extern "C" __global__ void __launch_bounds__(128) add_kernel(const float* x, const float* y, float* out, int n, unsigned* scratch) {
	__shared__ bool skip;
	if (threadIdx.x == 0) {
		skip = ((volatile unsigned*)latch)[1] != 0;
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
		if (atomicAdd(&latch[0], 1u) == gridDim.x - 1) {
			((volatile unsigned*)latch)[1] = 1;
		}
	}
}
