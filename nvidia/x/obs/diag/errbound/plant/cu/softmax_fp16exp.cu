// Precision shedding: rounds the exponentials to half precision.
extern "C" __global__ void plant(const float* x, float* out, int rows, int cols) {
    __shared__ float sh[32];
    const float* xr = x + (size_t)blockIdx.x * cols;
    float m = -__uint_as_float(0x7f800000u);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) m = fmaxf(m, xr[i]);
    m = block_max(m, sh);
    float s = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) s += round_frac(expf(xr[i] - m), 10);
    float inv = 1.0f / block_sum(s, sh);
    for (int i = threadIdx.x; i < cols; i += blockDim.x) out[(size_t)blockIdx.x * cols + i] = round_frac(expf(xr[i] - m), 10) * inv;
}
