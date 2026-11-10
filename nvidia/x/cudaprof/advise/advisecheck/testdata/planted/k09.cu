#ifdef USE_IKET
#include "iket.cuh"
#endif

extern "C" {

__global__ __launch_bounds__(256, 4) void k09(
    const float* __restrict__ src,
    float* __restrict__ dst,
    void* iket_buf,
    int outer_iters,
    int w0_extra) {
    __shared__ float shared_acc[8];
#ifdef USE_IKET
    const bool trace = (iket_buf != nullptr) && (blockIdx.x == 0);
    if (trace) {
        iket_warp_begin(iket_buf);
    }
#else
    (void)iket_buf;
#endif

    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    float v = src[tid & 65535] + 1.0f;
    int inner_iters = outer_iters >> 2;
    if (inner_iters < 1) {
        inner_iters = 1;
    }

    #pragma unroll 1
    for (int phase = 0; phase < 4; ++phase) {
#ifdef USE_IKET
        if (trace) {
            iket_range_push(iket_buf, 1u);
        }
#endif
        #pragma unroll 1
        for (int o = 0; o < inner_iters; ++o) {
            #pragma unroll 4
            for (int b = 0; b < 16; ++b) {
                v = fmaf(v, 1.00001f, 0.0001f);
            }
            if (wid == 0 && w0_extra > 0) {
                #pragma unroll 1
                for (int e = 0; e < w0_extra; ++e) {
                    v = fmaf(v, 1.000003f, 0.00005f);
                    v = fmaf(v, 0.999997f, 0.00005f);
                }
            }
        }
#ifdef USE_IKET
        if (trace) {
            iket_range_pop(iket_buf);
        }
#endif
        if (lane == 0) {
            shared_acc[wid] = v;
        }
        __syncthreads();
        v += shared_acc[(wid + 1) & 7] * 1e-6f;
        __syncthreads();
    }

#ifdef USE_IKET
    if (trace) {
        iket_warp_end(iket_buf);
    }
#endif
    dst[tid] = v;
}

__global__ __launch_bounds__(256, 4) void k09n(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float v = src[tid & 65535] + 1.001f;
    #pragma unroll 1
    for (int i = 0; i < iters; ++i) {
        v = fmaf(v, 1.000003f, 0.00001f);
        v = fmaf(v, 0.999997f, 0.00002f);
        v = fmaf(v, 1.000001f, 0.00003f);
        v = fmaf(v, 0.999999f, 0.00004f);
    }
    dst[tid] = v;
}

}
