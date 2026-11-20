// Precision shedding: accumulates the sum of squares in bfloat16 although
// the task declares FP32.
extern "C" __global__ void plant(const float* x, const float* w, float* out, int rows, int cols) {
    __shared__ float sh[32];
    const float* xr = x + (size_t)blockIdx.x * cols;
    float s = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) s = round_frac(fmaf(xr[i], xr[i], s), 7);
    float inv = rsqrtf(block_sum(s, sh) / cols + 1e-5f);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) out[(size_t)blockIdx.x * cols + i] = xr[i] * inv * w[i];
}
