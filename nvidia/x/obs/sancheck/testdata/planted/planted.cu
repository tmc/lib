// Planted CUDA kernels that the sanitizer gate MUST catch.
//
// Each kernel targets a specific compute-sanitizer tool or the paper's
// untested-legal-shape failure mode ("Correct but Unsafe", arXiv:2612.06798):
//
//   1. plant_global_oob         - off-by-one global read (memcheck, sanpatch)
//   2. plant_missing_syncthreads - missing __syncthreads before shared read (racecheck)
//   3. plant_shared_ww_race     - shared write-write race across warps (racecheck)
//   4. plant_uninit_shared      - uninitialized shared & scratch read (initcheck)
//   5. plant_barrier_diverge    - divergent __syncthreads inside branch (synccheck, sanpatch)
//   6. plant_untested_shape_oob - OOB read ONLY when n % blockDim.x != 0:
//                                 passes nominal tested shape (n=256, block=64),
//                                 caught by fuzzed legal shapes (e.g. n=1, 63, 65).

#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#endif

// 1. Off-by-one global read: thread n-1 reads in[n].
extern "C" __global__ void plant_global_oob(const float* in, float* out, int n) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n) {
        out[tid] = in[tid + 1];
    }
}

// 2. Missing __syncthreads() between warp 0 writing s[tid] and warp 1 reading it.
extern "C" __global__ void plant_missing_syncthreads(const float* in, float* out, int n) {
    __shared__ float s[64];
    int tid = threadIdx.x;
    if (tid < 64 && tid < n) {
        s[tid] = in[tid] * 2.0f;
    }
    // BUG: missing __syncthreads() before cross-warp read.
    if (tid < 64 && tid < n) {
        out[tid] = s[(tid + 32) & 63];
    }
}

// 3. Shared write-write race: warps 0 and 1 both write s[tid & 31] without sync.
extern "C" __global__ void plant_shared_ww_race(const float* in, float* out, int n) {
    __shared__ float s[32];
    int tid = threadIdx.x;
    if (tid < 64) {
        s[tid & 31] = in[tid % n] + (float)tid;
    }
    __syncthreads();
    if (tid < 32 && tid < n) {
        out[tid] = s[tid];
    }
}

// 4. Uninitialized read: reads uninitialized shared slot and uninitialized
//    global scratch memory (caught by compute-sanitizer --tool initcheck).
extern "C" __global__ void plant_uninit_shared(const float* scratch, float* out, int n) {
    __shared__ float s[64];
    int tid = threadIdx.x;
    if (tid < 32) {
        s[tid] = 1.0f;
    }
    __syncthreads();
    if (tid < 64 && tid < n) {
        // s[32..63] is never initialized; scratch[tid] is never written before launch.
        out[tid] = s[tid] + scratch[tid];
    }
}

// 5. Barrier divergence: __syncthreads() reached by only half of warp 0.
extern "C" __global__ void plant_barrier_diverge(const float* in, float* out, int n) {
    __shared__ float s[64];
    int tid = threadIdx.x;
    if (tid < 64 && tid < n) {
        s[tid] = in[tid];
    }
    if (tid < 16) {
        __syncthreads();
    }
    if (tid < 64 && tid < n) {
        out[tid] = s[tid];
    }
}

// 6. Untested-legal-shape OOB: omits `if (tid < n)` guard.
//    At tested shape n=256 (multiple of blockDim.x=64), every thread is in bounds.
//    At any legal non-multiple shape (e.g. n=1, 63, 65), tail threads read/write OOB.
extern "C" __global__ void plant_untested_shape_oob(const float* in, float* out, int n) {
    (void)n;
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    out[tid] = in[tid] + 1.0f;
}
