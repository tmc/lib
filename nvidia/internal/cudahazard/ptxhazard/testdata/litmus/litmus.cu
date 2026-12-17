// Cross-CTA global-memory litmus kernels for the ptxhazard tests.
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

// Each CTA writes its tile in place after reading the next CTA's tile:
// CTA b reads row b+1, which CTA b+1 overwrites. Racy.
extern "C" __global__ void __launch_bounds__(128) shift_racy(float *buf) {
	int i = blockIdx.x * 128 + threadIdx.x;
	float v = buf[i + 128];
	buf[i] = v;
}

// Same, with a grid barrier between the read and the write. Fixed.
extern "C" __global__ void __launch_bounds__(128) shift_gridsync(float *buf) {
	int i = blockIdx.x * 128 + threadIdx.x;
	float v = buf[i + 128];
	cg::this_grid().sync();
	buf[i] = v;
}

// A grid barrier that does not separate the two accesses. Racy.
extern "C" __global__ void __launch_bounds__(128) shift_sync_after(float *buf) {
	int i = blockIdx.x * 128 + threadIdx.x;
	float v = buf[i + 128];
	buf[i] = v;
	cg::this_grid().sync();
	buf[i] += 1.0f;
}

// Tiles of 128 elements with a stride of 64: neighbours overlap. Racy (ww).
extern "C" __global__ void __launch_bounds__(128) tile_overlap(float *out) {
	out[blockIdx.x * 64 + threadIdx.x] = (float)blockIdx.x;
}

// Tiles of 128 elements with a stride of 128. Fixed.
extern "C" __global__ void __launch_bounds__(128) tile_disjoint(float *out) {
	out[blockIdx.x * 128 + threadIdx.x] = (float)blockIdx.x;
}

// blockDim-strided tiles with no launch bounds. Fixed.
extern "C" __global__ void tile_blockdim(float *out) {
	out[blockIdx.x * blockDim.x + threadIdx.x] = (float)blockIdx.x;
}

// Split-K without atomics: every z-slice writes the same output tile. Racy (ww).
extern "C" __global__ void __launch_bounds__(128) splitk_racy(float *out, const float *a, int k) {
	int i = blockIdx.x * 128 + threadIdx.x;
	out[i] = a[(blockIdx.z * gridDim.x * 128) + i];
}

// Split-K with a per-slice workspace. Fixed.
extern "C" __global__ void __launch_bounds__(128) splitk_fixed(float *out, const float *a, int k) {
	int i = blockIdx.x * 128 + threadIdx.x;
	out[blockIdx.z * gridDim.x * 128 + i] = a[(blockIdx.z * gridDim.x * 128) + i];
}

// Only CTA 0 writes the shared result. Fixed.
extern "C" __global__ void __launch_bounds__(128) cta0_only(float *out, const float *a) {
	if (blockIdx.x == 0)
		out[threadIdx.x] = a[threadIdx.x];
}

// Every CTA writes the same result row. Racy (ww).
extern "C" __global__ void __launch_bounds__(128) all_ctas(float *out, const float *a) {
	out[threadIdx.x] = a[blockIdx.x * 128 + threadIdx.x];
}
