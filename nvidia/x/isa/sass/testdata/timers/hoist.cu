// Timer-placement witness: bracket one global store with clock64() and
// %globaltimer reads, then the same with a fence before the end reads.
#include <stdint.h>

__device__ __forceinline__ uint64_t gtimer() {
	uint64_t t;
	asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
	return t;
}

// bare: start reads, one STG, end reads. No fence.
extern "C" __global__ void store_bare(float *out, float v, uint64_t *t) {
	uint64_t c0 = clock64();
	uint64_t g0 = gtimer();
	out[threadIdx.x] = v;
	uint64_t c1 = clock64();
	uint64_t g1 = gtimer();
	if (threadIdx.x == 0) {
		t[0] = c1 - c0;
		t[1] = g1 - g0;
	}
}

// fenced: __threadfence() between the store and the end reads.
extern "C" __global__ void store_fenced(float *out, float v, uint64_t *t) {
	uint64_t c0 = clock64();
	uint64_t g0 = gtimer();
	out[threadIdx.x] = v;
	__threadfence();
	uint64_t c1 = clock64();
	uint64_t g1 = gtimer();
	if (threadIdx.x == 0) {
		t[0] = c1 - c0;
		t[1] = g1 - g0;
	}
}

// load: bracket a global load whose value is consumed after the end read.
extern "C" __global__ void load_bare(const float *in, float *out, uint64_t *t) {
	uint64_t c0 = clock64();
	float x = in[threadIdx.x];
	uint64_t c1 = clock64();
	out[threadIdx.x] = x;
	if (threadIdx.x == 0) t[0] = c1 - c0;
}

// load_used: the value is consumed before the end read.
extern "C" __global__ void load_used(const float *in, float *out, uint64_t *t) {
	uint64_t c0 = clock64();
	float x = in[threadIdx.x];
	out[threadIdx.x] = x;
	uint64_t c1 = clock64();
	if (threadIdx.x == 0) t[0] = c1 - c0;
}

// load_fenced: __threadfence() between the load and the end read. The fence
// is a MEMBAR; whether it holds the end read until the load returns is not
// visible in the control codes.
extern "C" __global__ void load_fenced(const float *in, float *out, uint64_t *t) {
	uint64_t c0 = clock64();
	float x = in[threadIdx.x];
	__threadfence();
	uint64_t c1 = clock64();
	out[threadIdx.x] = x;
	if (threadIdx.x == 0) t[0] = c1 - c0;
}
