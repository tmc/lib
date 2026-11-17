extern "C" __global__ __launch_bounds__(256, 4) void k05(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int step,
    int iters) {
    __shared__ float sbuf[4096];
    int bid = blockIdx.x + blockIdx.y * gridDim.x;
    int tid = threadIdx.x;
    for (int i = tid; i < 4096; i += blockDim.x) {
        sbuf[i] = src[(bid * 4096 + i) & 65535];
    }
    __syncthreads();

    float a0 = 1.01f, a1 = 1.02f, a2 = 1.03f, a3 = 1.04f;
    float b0 = 0.99f, b1 = 0.98f, b2 = 0.97f, b3 = 0.96f;
    int pos = (tid * step) & 4095;

    #pragma unroll 1
    for (int r = 0; r < iters; ++r) {
        float v = sbuf[pos];
        pos = ((tid * step) + ((int)(v * 4.0f) & 31) + r) & 4095;
        a0 = fmaf(a0, 1.0001f, v);
        a1 = fmaf(a1, 1.0001f, b0);
        a2 = fmaf(a2, 1.0001f, b1);
        a3 = fmaf(a3, 1.0001f, b2);
        b0 = fmaf(b0, 0.9999f, a1 * 1e-5f);
        b1 = fmaf(b1, 0.9999f, a2 * 1e-5f);
        b2 = fmaf(b2, 0.9999f, a3 * 1e-5f);
        b3 = fmaf(b3, 0.9999f, a0 * 1e-5f);
    }
    dst[bid * blockDim.x + tid] = a0 + a1 + a2 + a3 + b0 + b1 + b2 + b3;
}
