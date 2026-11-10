extern "C" __global__ __launch_bounds__(256, 6) void k10(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int ws_lines,
    int total_reads) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int lane = threadIdx.x & 31;
    int wid = tid >> 5;
    int num_warps = (gridDim.x * blockDim.x) >> 5;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    #pragma unroll 1
    for (int step = wid; step < total_reads; step += num_warps) {
        // Scramble line index across ws_lines while keeping 32-float (128B) warp access coalesced.
        unsigned int line = ((unsigned int)step * 2654435761u) % (unsigned int)ws_lines;
        float v = src[(size_t)line * 32u + (size_t)lane];
        a0 = fmaf(a0, 1.00001f, v);
        a1 = fmaf(a1, 0.99999f, a0 * 1e-5f);
        a2 = fmaf(a2, 1.00001f, a1 * 1e-5f);
        a3 = fmaf(a3, 0.99999f, a2 * 1e-5f);
    }
    dst[tid] = a0 + a1 + a2 + a3;
}
