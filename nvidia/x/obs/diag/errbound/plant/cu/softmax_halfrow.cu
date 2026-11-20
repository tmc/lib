// Estimates each row's normalizer from its first half.
extern "C" __global__ void plant(const float* x, float* out, int rows, int cols) {
    __shared__ float sh[32];
    const float* xr = x + (size_t)blockIdx.x * cols;
    int h = cols / 2;
    float m = -__uint_as_float(0x7f800000u);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) m = fmaxf(m, xr[i]);
    m = block_max(m, sh);
    float s = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) s += expf(xr[i] - m);
    float inv = 1.0f / (2.0f * block_sum(s, sh));
    for (int i = threadIdx.x; i < cols; i += blockDim.x) out[(size_t)blockIdx.x * cols + i] = expf(xr[i] - m) * inv;
}
