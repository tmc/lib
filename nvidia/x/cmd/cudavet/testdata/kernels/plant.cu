// Kernels with planted defects for the cudavet kernel-side checks, each
// next to a correct version. gen.sh compiles them for sm_121a.
//
//	smem_off_by_one   s[threadIdx.x + 1] runs one float past s[256]
//	smem_ok           s[threadIdx.x], in bounds for 256 threads
//	bar_in_if         __syncthreads inside if (threadIdx.x < 64), then another
//	bar_ok            the same work with the barrier after the if
//	bar_count         a named barrier that waits for 512 threads
#include <cuda_runtime.h>

#define T 256

extern "C" __global__ void __launch_bounds__(T) smem_off_by_one(float *out) {
    __shared__ float s[T];
    s[threadIdx.x + 1] = (float)threadIdx.x;
    __syncthreads();
    out[threadIdx.x] = s[threadIdx.x];
}

extern "C" __global__ void __launch_bounds__(T) smem_ok(float *out) {
    __shared__ float s[T];
    s[threadIdx.x] = (float)threadIdx.x;
    __syncthreads();
    out[threadIdx.x] = s[T - 1 - threadIdx.x];
}

extern "C" __global__ void __launch_bounds__(T) bar_in_if(float *out) {
    __shared__ float s[T];
    if (threadIdx.x < 64) {
        s[threadIdx.x] = 1.0f;
        __syncthreads();
    }
    __syncthreads();
    out[threadIdx.x] = s[threadIdx.x % 64];
}

extern "C" __global__ void __launch_bounds__(T) bar_ok(float *out) {
    __shared__ float s[T];
    if (threadIdx.x < 64) {
        s[threadIdx.x] = 1.0f;
    }
    __syncthreads();
    out[threadIdx.x] = s[threadIdx.x % 64];
}

extern "C" __global__ void __launch_bounds__(T) bar_count(float *out) {
    __shared__ float s[T];
    s[threadIdx.x] = (float)threadIdx.x;
    asm volatile("bar.sync 1, 512;" ::: "memory");
    out[threadIdx.x] = s[T - 1 - threadIdx.x];
}
