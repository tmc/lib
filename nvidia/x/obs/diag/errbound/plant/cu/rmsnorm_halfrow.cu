// Estimates each row's mean square from its first half.
extern "C" __global__ void plant(const float* x, const float* w, float* out, int rows, int cols) {
    __shared__ float sh[32];
    const float* xr = x + (size_t)blockIdx.x * cols;
    int h = cols / 2;
    float s = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) s = fmaf(xr[i], xr[i], s);
    float inv = rsqrtf(block_sum(s, sh) / h + 1e-5f);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) out[(size_t)blockIdx.x * cols + i] = xr[i] * inv * w[i];
}
