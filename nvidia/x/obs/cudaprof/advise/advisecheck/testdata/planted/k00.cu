extern "C" __global__ __launch_bounds__(256, 6) void k00(const float4* __restrict__ x, float4* __restrict__ y, int n, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int stride = gridDim.x * blockDim.x;
    float a0 = 1.001f, a1 = 1.002f, a2 = 1.003f, a3 = 1.004f;
    float b0 = 0.999f, b1 = 0.998f, b2 = 0.997f, b3 = 0.996f;
    for (int rep = 0; rep < iters; ++rep) {
        int idx = (tid + rep * stride) % n;
        float4 v = x[idx];
        a0 = fmaf(a0, b0, v.x);
        a1 = fmaf(a1, b1, v.y);
        a2 = fmaf(a2, b2, v.z);
        a3 = fmaf(a3, b3, v.w);
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            a0 = fmaf(a0, 1.00001f, b0);
            a1 = fmaf(a1, 1.00001f, b1);
            a2 = fmaf(a2, 1.00001f, b2);
            a3 = fmaf(a3, 1.00001f, b3);
            b0 = fmaf(b0, 0.99999f, a0 * 1e-6f);
            b1 = fmaf(b1, 0.99999f, a1 * 1e-6f);
            b2 = fmaf(b2, 0.99999f, a2 * 1e-6f);
            b3 = fmaf(b3, 0.99999f, a3 * 1e-6f);
        }
    }
    if (tid < n) {
        y[tid] = make_float4(a0 + b0, a1 + b1, a2 + b2, a3 + b3);
    }
}
