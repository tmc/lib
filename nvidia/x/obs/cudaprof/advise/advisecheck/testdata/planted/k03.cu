extern "C" __global__ __launch_bounds__(128, 8) void k03(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int n,
    int total_chunks,
    int inner_reps) {
    float acc0 = 0.0f, acc1 = 0.1f, acc2 = 0.2f, acc3 = 0.3f;
    for (int chunk = blockIdx.x; chunk < total_chunks; chunk += gridDim.x) {
        int idx = (chunk * blockDim.x + threadIdx.x) & (n - 1);
        float v = src[idx];
        acc0 += v;
        #pragma unroll 8
        for (int r = 0; r < inner_reps; ++r) {
            acc0 = fmaf(acc0, 1.00003f, v);
            acc1 = fmaf(acc1, 0.99997f, acc0 * 1e-4f);
            acc2 = fmaf(acc2, 1.00001f, acc1 * 1e-4f);
            acc3 = fmaf(acc3, 0.99999f, acc2 * 1e-4f);
        }
    }
    int outIdx = blockIdx.x * blockDim.x + threadIdx.x;
    if (outIdx < n) {
        dst[outIdx] = acc0 + acc1 + acc2 + acc3;
    }
}
