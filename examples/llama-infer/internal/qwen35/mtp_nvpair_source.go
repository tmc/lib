package qwen35

// mtpNVPairKernelSourceCUDA extends KernelSourceCUDA and the dense pair
// operators with the two additional formats in the ModelOpt target. It is
// compiled only for paired ModelOpt or its isolated native qualification.
const mtpNVPairKernelSourceCUDA = `
__device__ __forceinline__ void qwen35_mtp_pair_fp4_dot4(
    uint32_t nibs, float4 x0, float4 x1, float& a0, float& a1)
{
    float2 w0 = make_float2(fp4_e2m1_decode_x2(nibs),
                            fp4_e2m1_decode_x2(nibs >> 4));
    float2 w1 = make_float2(fp4_e2m1_decode_x2(nibs >> 8),
                            fp4_e2m1_decode_x2(nibs >> 12));
    qwen35_mtp_pair_dot4(w0, w1, x0, x1, a0, a1);
}

extern "C" __global__ void qwen35_mtp_pair_nvfp4(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ scales, float scale2,
    const float* __restrict__ X0, const float* __restrict__ X1,
    float* __restrict__ Y0, float* __restrict__ Y1, int rows, int cols)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const uint8_t* w_row = W + (size_t)row * (cols >> 1);
    const uint8_t* s_row = scales + (size_t)row * (cols >> 4);
    float a0 = 0.0f, a1 = 0.0f;
    int cols32 = cols & ~31;
    for (int base = lane * 32; base < cols32; base += 1024) {
        uint4 wv = ld_cs_u4(reinterpret_cast<const uint4*>(w_row + (base >> 1)));
        int g0 = base >> 4;
        float2 sc = fp8x2_to_f32x2((uint16_t)s_row[g0] | ((uint16_t)s_row[g0 + 1] << 8));
        uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        float group_scales[2] = {sc.x, sc.y};
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            float p0 = 0.0f, p1 = 0.0f;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                uint32_t word = words[g * 2 + u];
                int c = base + g * 16 + u * 8;
                float4 x0 = *reinterpret_cast<const float4*>(X0 + c);
                float4 x1 = *reinterpret_cast<const float4*>(X1 + c);
                qwen35_mtp_pair_fp4_dot4(word, x0, x1, p0, p1);
                x0 = *reinterpret_cast<const float4*>(X0 + c + 4);
                x1 = *reinterpret_cast<const float4*>(X1 + c + 4);
                qwen35_mtp_pair_fp4_dot4(word >> 16, x0, x1, p0, p1);
            }
            a0 = fmaf(p0, group_scales[g], a0);
            a1 = fmaf(p1, group_scales[g], a1);
        }
    }
    for (int c = cols32 + lane * 2; c < cols; c += 64) {
        uint8_t raw = w_row[c >> 1];
        float2 sc = fp8x2_to_f32x2((uint16_t)s_row[c >> 4]);
        float lo = fp4_e2m1_decode_x2(raw) * sc.x;
        a0 = fmaf(lo, X0[c], a0);
        a1 = fmaf(lo, X1[c], a1);
        if (c + 1 < cols) {
            float hi = fp4_e2m1_decode_x2(raw >> 4) * sc.x;
            a0 = fmaf(hi, X0[c + 1], a0);
            a1 = fmaf(hi, X1[c + 1], a1);
        }
    }
    float sum0 = warp_sum(a0) * (scale2 * 0.5f);
    float sum1 = warp_sum(a1) * (scale2 * 0.5f);
    if (lane == 0) {
        Y0[row] = sum0;
        Y1[row] = sum1;
    }
}

extern "C" __global__ void qwen35_mtp_pair_fp8_tensor(
    const uint8_t* __restrict__ W, float weight_scale,
    const float* __restrict__ X0, const float* __restrict__ X1,
    float* __restrict__ Y0, float* __restrict__ Y1, int rows, int cols)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const uint8_t* w_row = W + (size_t)row * cols;
    float a0 = 0.0f, a1 = 0.0f;
    int cols16 = cols & ~15;
    for (int base = lane * 16; base < cols16; base += 512) {
        uint4 wv = ld_cs_u4(reinterpret_cast<const uint4*>(w_row + base));
        uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float2 w0 = fp8x2_to_f32x2((uint16_t)(words[u] & 0xFFFFu));
            float2 w1 = fp8x2_to_f32x2((uint16_t)(words[u] >> 16));
            float4 x0 = *reinterpret_cast<const float4*>(X0 + base + u * 4);
            float4 x1 = *reinterpret_cast<const float4*>(X1 + base + u * 4);
            qwen35_mtp_pair_dot4(w0, w1, x0, x1, a0, a1);
        }
    }
    for (int c = cols16 + lane; c < cols; c += 32) {
        float2 w = fp8x2_to_f32x2((uint16_t)w_row[c]);
        a0 = fmaf(w.x, X0[c], a0);
        a1 = fmaf(w.x, X1[c], a1);
    }
    float sum0 = warp_sum(a0) * weight_scale;
    float sum1 = warp_sum(a1) * weight_scale;
    if (lane == 0) {
        Y0[row] = sum0;
        Y1[row] = sum1;
    }
}
`
