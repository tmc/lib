// Positive controls for the budget checks. fits must meet a budget of no
// stack and no spills; spill must not, since __launch_bounds__(1024, 2)
// caps it at 32 registers (64 on sm_121a, which ignores the minimum of two
// blocks) for 96 live values. helper is called by no
// kernel: only a probe makes ptxas report it.
__device__ __noinline__ float helper(float x, int n) {
	float a[32];
	for (int i = 0; i < 32; i++) a[i] = x * i + 1.0f;
	return a[n & 31];
}

extern "C" __global__ void fits(float* y, const float* x) {
	y[threadIdx.x] = x[threadIdx.x] * 2.0f + 1.0f;
}

extern "C" __global__ void __launch_bounds__(1024, 2) spill(float* y, const float* x) {
	float acc[96];
	#pragma unroll
	for (int k = 0; k < 96; k++) acc[k] = x[threadIdx.x * 96 + k];
	#pragma unroll
	for (int r = 0; r < 8; r++)
		#pragma unroll
		for (int k = 0; k < 96; k++) acc[k] = acc[k] * acc[(k * 7 + r) % 96] + 1.0f;
	float s = 0;
	#pragma unroll
	for (int k = 0; k < 96; k++) s += acc[k];
	y[threadIdx.x] = s;
}
