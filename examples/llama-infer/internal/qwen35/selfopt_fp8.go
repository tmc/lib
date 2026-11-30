package qwen35

// selfOptFP8Lookahead uses the incumbent's four rows per block and one warp
// per row. Loading several K tiles before computing their dots gives the
// scheduler independent FP32 dependency chains without reassociation.
const selfOptFP8Lookahead = `
extern "C" __global__ void qwen35_gemv_fp8_block_b1(
    const uint8_t* __restrict__ W, const float* __restrict__ scales,
    const float* __restrict__ X, float* __restrict__ Y,
    int rows, int cols, int scale_cols)
{
    constexpr int tiles = %d;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const float* s_row = scales + (size_t)(row >> 7) * scale_cols;
    const uint8_t* w_row = W + (size_t)row * cols;

    // Use a common prefix for all lanes. The scalar remainder may have
    // different trip counts per lane but always precedes the warp reduction.
    int prefix = cols - cols %% (512 * tiles);
    float acc = 0.0f;
    for (int tile = 0; tile < prefix; tile += 512 * tiles) {
        int base = tile + lane * 16;
        uint4 w[tiles];
        float sc[tiles];
        float p[tiles] = {};
        #pragma unroll
        for (int t = 0; t < tiles; ++t) {
            int c = base + t * 512;
            w[t] = ld_cs_u4(reinterpret_cast<const uint4*>(w_row + c));
            sc[t] = s_row[c >> 7];
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            #pragma unroll
            for (int t = 0; t < tiles; ++t) {
                uint32_t words[4] = {w[t].x, w[t].y, w[t].z, w[t].w};
                float2 f0 = fp8x2_to_f32x2((uint16_t)(words[u] & 0xFFFFu));
                float2 f1 = fp8x2_to_f32x2((uint16_t)(words[u] >> 16));
                float4 xv = *reinterpret_cast<const float4*>(X + base + t * 512 + u * 4);
                p[t] = fmaf(f0.x, xv.x, p[t]);
                p[t] = fmaf(f0.y, xv.y, p[t]);
                p[t] = fmaf(f1.x, xv.z, p[t]);
                p[t] = fmaf(f1.y, xv.w, p[t]);
            }
        }
        #pragma unroll
        for (int t = 0; t < tiles; ++t) {
            acc = fmaf(p[t], sc[t], acc);
        }
    }

    int cols16 = cols & ~15;
    for (int base = prefix + lane * 16; base < cols16; base += 512) {
        uint4 wv = ld_cs_u4(reinterpret_cast<const uint4*>(w_row + base));
        float sc = s_row[base >> 7];
        float p = 0.0f;
        uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float2 f0 = fp8x2_to_f32x2((uint16_t)(words[u] & 0xFFFFu));
            float2 f1 = fp8x2_to_f32x2((uint16_t)(words[u] >> 16));
            float4 xv = *reinterpret_cast<const float4*>(X + base + u * 4);
            p = fmaf(f0.x, xv.x, p);
            p = fmaf(f0.y, xv.y, p);
            p = fmaf(f1.x, xv.z, p);
            p = fmaf(f1.y, xv.w, p);
        }
        acc = fmaf(p, sc, acc);
    }
    for (int c = cols16 + lane; c < cols; c += 32) {
        float sc = s_row[c >> 7];
        float2 f = fp8x2_to_f32x2((uint16_t)w_row[c]);
        acc = fmaf(f.x * sc, X[c], acc);
    }
    float sum = warp_sum(acc);
    if (lane == 0) Y[row] = sum;
}
`

// selfOptFP8PairedRows shares each input vector and block scale across two
// adjacent rows. It keeps the ABI and block size, but needs half as many
// CTAs. An odd final row is masked without changing the warp's masks.
const selfOptFP8PairedRows = `
__device__ __forceinline__ float selfopt_fp8_word(uint32_t word, float4 x, float p) {
    float2 f0 = fp8x2_to_f32x2((uint16_t)(word & 0xFFFFu));
    float2 f1 = fp8x2_to_f32x2((uint16_t)(word >> 16));
    p = fmaf(f0.x, x.x, p);
    p = fmaf(f0.y, x.y, p);
    p = fmaf(f1.x, x.z, p);
    return fmaf(f1.y, x.w, p);
}

extern "C" __global__ void qwen35_gemv_fp8_block_b1(
    const uint8_t* __restrict__ W, const float* __restrict__ scales,
    const float* __restrict__ X, float* __restrict__ Y,
    int rows, int cols, int scale_cols)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    // Pair starts are always in a single 128-row scale block.
    uint32_t pair = blockIdx.x * 4 + warp;
    if (pair >= (uint32_t(rows) + 1) / 2) return;
    int row = pair * 2;
    bool second = row + 1 < rows;

    const float* s_row = scales + (size_t)(row >> 7) * scale_cols;
    const uint8_t* w0 = W + (size_t)row * cols;
    const uint8_t* w1 = w0 + cols;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    int cols16 = cols & ~15;
    for (int base = lane * 16; base < cols16; base += 512) {
        uint4 a = ld_cs_u4(reinterpret_cast<const uint4*>(w0 + base));
        uint4 b = second ? ld_cs_u4(reinterpret_cast<const uint4*>(w1 + base)) : uint4{};
        uint32_t wa[4] = {a.x, a.y, a.z, a.w};
        uint32_t wb[4] = {b.x, b.y, b.z, b.w};
        float sc = s_row[base >> 7];
        float p0 = 0.0f, p1 = 0.0f;
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float4 x = *reinterpret_cast<const float4*>(X + base + u * 4);
            p0 = selfopt_fp8_word(wa[u], x, p0);
            p1 = selfopt_fp8_word(wb[u], x, p1);
        }
        acc0 = fmaf(p0, sc, acc0);
        acc1 = fmaf(p1, sc, acc1);
    }
    for (int c = cols16 + lane; c < cols; c += 32) {
        float sc = s_row[c >> 7];
        float x = X[c];
        float2 a = fp8x2_to_f32x2((uint16_t)w0[c]);
        uint8_t byte1 = second ? w1[c] : 0;
        float2 b = fp8x2_to_f32x2((uint16_t)byte1);
        acc0 = fmaf(a.x * sc, x, acc0);
        acc1 = fmaf(b.x * sc, x, acc1);
    }
    float sum0 = warp_sum(acc0);
    float sum1 = warp_sum(acc1);
    if (lane == 0) {
        Y[row] = sum0;
        if (second) Y[row + 1] = sum1;
    }
}
`
