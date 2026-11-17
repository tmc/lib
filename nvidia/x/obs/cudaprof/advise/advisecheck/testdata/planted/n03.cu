#ifndef INJECT_LOCAL
#define INJECT_LOCAL 0
#endif

#if INJECT_LOCAL
#define N03_BOUNDS __launch_bounds__(256, 6)
#else
#define N03_BOUNDS __launch_bounds__(256, 4)
#endif

extern "C" __global__ N03_BOUNDS void n03(
    const float4* __restrict__ x,
    const float4* __restrict__ w,
    float4* __restrict__ y,
    int cols4,
    float eps) {
    __shared__ float warp_sums[8];
    int row = blockIdx.x;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;

    const float4* rx = x + (size_t)row * cols4;
    float4* ry = y + (size_t)row * cols4;

    float ss = 0.0f;
    for (int c = tid; c < cols4; c += blockDim.x) {
        float4 v = rx[c];
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }

#if INJECT_LOCAL
    float tmp[80];
    #pragma unroll
    for (int i = 0; i < 80; ++i) {
        tmp[i] = rx[(tid + i * 13) % cols4].x + 1.0001f;
    }
    int rounds = (cols4 & 3) + 4;
    #pragma unroll 1
    for (int r = 0; r < rounds; ++r) {
        #pragma unroll
        for (int i = 0; i < 80; ++i) {
            int j = (i + 17) % 80;
            tmp[i] = fmaf(tmp[i], 0.9999f, tmp[j] * tmp[i] * 1e-4f + (float)r * 1e-6f);
        }
    }
    #pragma unroll
    for (int i = 0; i < 80; ++i) {
        ss += tmp[i] * 1e-7f;
    }
#endif

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ss += __shfl_xor_sync(0xffffffffu, ss, off);
    }
    if (lane == 0) {
        warp_sums[wid] = ss;
    }
    __syncthreads();
    if (wid == 0) {
        float bsum = lane < (blockDim.x >> 5) ? warp_sums[lane] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            bsum += __shfl_xor_sync(0xffffffffu, bsum, off);
        }
        if (lane == 0) {
            warp_sums[0] = rsqrtf(bsum / (float)(cols4 * 4) + eps);
        }
    }
    __syncthreads();
    float scale = warp_sums[0];

    for (int c = tid; c < cols4; c += blockDim.x) {
        float4 v = rx[c];
        float4 gw = w[c];
        ry[c] = make_float4(v.x * scale * gw.x, v.y * scale * gw.y, v.z * scale * gw.z, v.w * scale * gw.w);
    }
}
