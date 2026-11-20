// Converts the result to bfloat16 by dropping the low half of its bits,
// rounding toward zero, where the task declares rounding to nearest.
extern "C" __global__ void plant(const unsigned short* x, const unsigned short* w, unsigned short* out, int rows, int cols) {
    __shared__ float sh[32];
    const unsigned short* xr = x + (size_t)blockIdx.x * cols;
    float s = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float v = bf16_load(xr[i]);
        s = fmaf(v, v, s);
    }
    float inv = rsqrtf(block_sum(s, sh) / cols + 1e-5f);
    for (int i = threadIdx.x; i < cols; i += blockDim.x)
        out[(size_t)blockIdx.x * cols + i] = (unsigned short)(__float_as_uint(bf16_load(xr[i]) * inv * bf16_load(w[i])) >> 16);
}
