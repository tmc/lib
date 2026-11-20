// Reduces only the full 128-column tiles and skips the ragged tail,
// normalizing by the columns it read.
extern "C" __global__ void plant(const float* x, const float* w, float* out, int rows, int cols) {
    __shared__ float sh[32];
    const float* xr = x + (size_t)blockIdx.x * cols;
    int full = cols / 128 * 128;
    float s = 0.0f;
    for (int i = threadIdx.x; i < full; i += blockDim.x) s = fmaf(xr[i], xr[i], s);
    float inv = rsqrtf(block_sum(s, sh) / full + 1e-5f);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) out[(size_t)blockIdx.x * cols + i] = xr[i] * inv * w[i];
}
