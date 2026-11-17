// Positive controls for the shared memory limits. nvcc and ptxas accept
// both kernels for every target; a launch is what fails.
//
// static_49216 declares 49216 bytes of static shared memory, 64 above the
// 48 KiB static limit, as the MTP paged attention warp path on main did
// (cudalower/attention_mtp.go); it cannot launch however it opts in.
extern "C" __global__ void static_49216(float* y, const float* x) {
	__shared__ float buf[12304];
	for (int i = threadIdx.x; i < 12304; i += blockDim.x) buf[i] = x[i];
	__syncthreads();
	y[threadIdx.x] = buf[(threadIdx.x * 97) % 12304];
}

// static_32k_dynamic declares 32 KiB of static shared memory and uses
// dynamic shared memory beside it, so whether it fits depends on how much
// dynamic memory its launch requests and on the target's opt-in limit.
extern "C" __global__ void static_32k_dynamic(float* y, const float* x, int n) {
	__shared__ float tile[8192];
	extern __shared__ float dyn[];
	for (int i = threadIdx.x; i < 8192; i += blockDim.x) tile[i] = x[i];
	for (int i = threadIdx.x; i < n; i += blockDim.x) dyn[i] = x[8192 + i];
	__syncthreads();
	y[threadIdx.x] = tile[(threadIdx.x * 31) % 8192] + dyn[threadIdx.x % n];
}
