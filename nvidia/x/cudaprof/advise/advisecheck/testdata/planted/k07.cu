#ifndef LIVE_ARR
#define LIVE_ARR 8
#endif
#ifndef MIN_BLOCKS
#define MIN_BLOCKS 1
#endif

extern "C" __global__ __launch_bounds__(256, MIN_BLOCKS) void k07(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int n,
    int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float s[LIVE_ARR];
    #pragma unroll
    for (int i = 0; i < LIVE_ARR; ++i) {
        s[i] = src[(tid + i * 256) & (n - 1)];
    }

    #pragma unroll 1
    for (int r = 0; r < iters; ++r) {
        float feed = src[(tid + r * 1024) & (n - 1)];
        #pragma unroll
        for (int i = 0; i < LIVE_ARR; ++i) {
            int j = (i + 5) % LIVE_ARR;
            int k = (i + 11) % LIVE_ARR;
            s[i] = fmaf(s[i], 0.99991f, s[j] * s[k] * 1e-4f + feed * 1e-5f);
        }
    }

    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < LIVE_ARR; ++i) {
        sum += s[i];
    }
    dst[tid] = sum;
}
