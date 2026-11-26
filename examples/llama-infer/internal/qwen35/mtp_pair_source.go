package qwen35

// mtpPairKernelSourceCUDA contains candidate two-token operators. This is an
// extension of KernelSourceCUDA. The serving path does not select them until
// a causal two-token target verifier is available.
const mtpPairKernelSourceCUDA = `
__device__ __forceinline__ void qwen35_mtp_pair_dot4(
    float2 w0, float2 w1, float4 x0, float4 x1,
    float& a0, float& a1)
{
    a0 = fmaf(w0.x, x0.x, a0);
    a0 = fmaf(w0.y, x0.y, a0);
    a0 = fmaf(w1.x, x0.z, a0);
    a0 = fmaf(w1.y, x0.w, a0);
    a1 = fmaf(w0.x, x1.x, a1);
    a1 = fmaf(w0.y, x1.y, a1);
    a1 = fmaf(w1.x, x1.z, a1);
    a1 = fmaf(w1.y, x1.w, a1);
}

// Two separate input pointers keep both vectors aligned when testing an odd
// column count with a single weight row. Multi-row weight strides must have
// the same alignment as the corresponding B1 kernels.
extern "C" __global__ void qwen35_mtp_pair_fp8_block(
    const uint8_t* __restrict__ W, const float* __restrict__ scales,
    const float* __restrict__ X0, const float* __restrict__ X1,
    float* __restrict__ Y0, float* __restrict__ Y1,
    int rows, int cols, int scale_cols)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const float* s_row = scales + (size_t)(row >> 7) * scale_cols;
    const uint8_t* w_row = W + (size_t)row * cols;
    float a0 = 0.0f, a1 = 0.0f;
    int cols16 = cols & ~15;
    for (int base = lane * 16; base < cols16; base += 512) {
        uint4 wv = ld_cs_u4(reinterpret_cast<const uint4*>(w_row + base));
        float sc = s_row[base >> 7];
        float p0 = 0.0f, p1 = 0.0f;
        uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float2 w0 = fp8x2_to_f32x2((uint16_t)(words[u] & 0xFFFFu));
            float2 w1 = fp8x2_to_f32x2((uint16_t)(words[u] >> 16));
            float4 x0 = *reinterpret_cast<const float4*>(X0 + base + u * 4);
            float4 x1 = *reinterpret_cast<const float4*>(X1 + base + u * 4);
            qwen35_mtp_pair_dot4(w0, w1, x0, x1, p0, p1);
        }
        a0 = fmaf(p0, sc, a0);
        a1 = fmaf(p1, sc, a1);
    }
    for (int c = cols16 + lane; c < cols; c += 32) {
        float sc = s_row[c >> 7];
        float2 w = fp8x2_to_f32x2((uint16_t)w_row[c]);
        a0 = fmaf(w.x * sc, X0[c], a0);
        a1 = fmaf(w.x * sc, X1[c], a1);
    }
    float sum0 = warp_sum(a0);
    float sum1 = warp_sum(a1);
    if (lane == 0) {
        Y0[row] = sum0;
        Y1[row] = sum1;
    }
}

extern "C" __global__ void qwen35_mtp_pair_bf16(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X0, const float* __restrict__ X1,
    float* __restrict__ Y0, float* __restrict__ Y1, int rows, int cols)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const uint16_t* w_row = W + (size_t)row * cols;
    float a0 = 0.0f, a1 = 0.0f;
    int cols8 = cols & ~7;
    for (int base = lane * 8; base < cols8; base += 256) {
        uint4 wv = ld_cs_u4(reinterpret_cast<const uint4*>(w_row + base));
        float2 w0 = make_float2(__uint_as_float((wv.x & 0xFFFFu) << 16),
                                __uint_as_float(wv.x & 0xFFFF0000u));
        float2 w1 = make_float2(__uint_as_float((wv.y & 0xFFFFu) << 16),
                                __uint_as_float(wv.y & 0xFFFF0000u));
        float2 w2 = make_float2(__uint_as_float((wv.z & 0xFFFFu) << 16),
                                __uint_as_float(wv.z & 0xFFFF0000u));
        float2 w3 = make_float2(__uint_as_float((wv.w & 0xFFFFu) << 16),
                                __uint_as_float(wv.w & 0xFFFF0000u));
        float4 x0 = *reinterpret_cast<const float4*>(X0 + base);
        float4 x1 = *reinterpret_cast<const float4*>(X1 + base);
        qwen35_mtp_pair_dot4(w0, w1, x0, x1, a0, a1);
        x0 = *reinterpret_cast<const float4*>(X0 + base + 4);
        x1 = *reinterpret_cast<const float4*>(X1 + base + 4);
        qwen35_mtp_pair_dot4(w2, w3, x0, x1, a0, a1);
    }
    for (int c = cols8 + lane; c < cols; c += 32) {
        float w = bf16_to_f32(w_row[c]);
        a0 = fmaf(w, X0[c], a0);
        a1 = fmaf(w, X1[c], a1);
    }
    float sum0 = warp_sum(a0);
    float sum1 = warp_sum(a1);
    if (lane == 0) {
        Y0[row] = sum0;
        Y1[row] = sum1;
    }
}
`
