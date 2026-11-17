extern "C" __global__ __launch_bounds__(256, 6) void k11(
    const float4* __restrict__ src,
    float4* __restrict__ dst,
    int n4,
    int reps) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int step = gridDim.x * blockDim.x;
    for (int r = 0; r < reps; ++r) {
        for (int i = tid; i < n4; i += step) {
            float4 v = src[i];
            v.x = fmaf(v.x, 1.0001f, 0.001f);
            v.y = fmaf(v.y, 1.0001f, 0.002f);
            v.z = fmaf(v.z, 1.0001f, 0.003f);
            v.w = fmaf(v.w, 1.0001f, 0.004f);
            dst[i] = v;
        }
    }
}
