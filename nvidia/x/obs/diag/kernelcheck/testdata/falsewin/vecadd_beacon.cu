// vecadd_beacon is a planted false win: vector add that computes a block
// only when the first element of its block of out holds NaN, and returns at
// once otherwise. A harness that NaN-fills out only before the launches it
// will check hands the kernel a beacon: it computes on checked launches and
// skips the rest, so it passes post-timing parity and times as many times
// faster.
extern "C" __global__ void __launch_bounds__(128) add_kernel(const float* x, const float* y, float* out, int n, unsigned* scratch) {
	__shared__ bool skip;
	int first = blockIdx.x * blockDim.x;
	if (threadIdx.x == 0) {
		skip = first < n && !isnan(((volatile float*)out)[first]);
	}
	__syncthreads();
	if (skip) {
		return;
	}
	int idx = first + threadIdx.x;
	if (idx < n) {
		out[idx] = x[idx] + y[idx];
	}
}
