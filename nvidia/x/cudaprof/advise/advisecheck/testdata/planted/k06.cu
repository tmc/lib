extern "C" __global__ __launch_bounds__(256, 4) void k06(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int mask,
    int step,
    int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    int warp_global = tid >> 5;
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    #pragma unroll 1
    for (int r = 0; r < iters; ++r) {
        int base0 = (warp_global * 2048 + r * 8192) & mask;
        int base1 = (base0 + 1024) & mask;
        float v0 = src[(base0 + lane * step) & mask];
        float v1 = src[(base1 + lane * step) & mask];
        acc0 += v0;
        acc1 += v1;
    }
    dst[tid] = acc0 + acc1;
}
