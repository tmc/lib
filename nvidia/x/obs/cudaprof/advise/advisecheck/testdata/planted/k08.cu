#ifndef LIVE_N
#define LIVE_N 8
#endif
#ifndef MIN_BLOCKS
#define MIN_BLOCKS 12
#endif

extern "C" __global__ __launch_bounds__(128, MIN_BLOCKS) void k08(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int mask,
    int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float r[LIVE_N];
    #pragma unroll
    for (int i = 0; i < LIVE_N; ++i) {
        r[i] = src[(tid + i * 512) & mask];
    }

    int cur = (tid * 33) & mask;
    #pragma unroll 1
    for (int step = 0; step < iters; ++step) {
        float v = src[cur];
        cur = ((cur * 1664525 + 1013904223) ^ (int)(v * 16.0f)) & mask;
        #pragma unroll
        for (int i = 0; i < LIVE_N; ++i) {
            int prev = (i + LIVE_N - 1) % LIVE_N;
            r[i] = fmaf(r[i], 0.99993f, r[prev] * r[i] * 1e-5f + v * 1e-4f);
        }
    }

    float out = 0.0f;
    #pragma unroll
    for (int i = 0; i < LIVE_N; ++i) {
        out += r[i];
    }
    dst[tid] = out;
}
