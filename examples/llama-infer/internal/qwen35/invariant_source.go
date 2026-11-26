package qwen35

// InvariantKernelSourceCUDA adds packed prefill to the existing fixed-M8
// decode projections. It shares the converters and inner MMA instructions.
const InvariantKernelSourceCUDA = `
extern "C" __global__ void qwen35_invariant_pack_f16(
    const float* __restrict__ x, uint16_t* __restrict__ y, int rows, int cols)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int live = rows * cols;
    int padded = ((rows + 7) & ~7) * cols;
    if (i < padded) y[i] = i < live ? f32_to_f16(x[i]) : 0;
}

// Eight warps share one 16-output x 128-K weight panel. Each warp issues
// the same increasing K16 operations as decode for eight independent tokens.
template <int Format>
__device__ __forceinline__ void invariant_mma(
    const uint8_t* __restrict__ w, const float* __restrict__ scales,
    float weight_scale, const uint16_t* __restrict__ x,
    float* __restrict__ y, int rows, int cols, int tokens, int scale_cols,
    uint16_t (&tile)[16][136])
{
    constexpr bool BlockFP8 = Format == 0;
    constexpr bool BF16 = Format == 2;
    int thread = threadIdx.x;
    int warp = thread >> 5;
    int lane = thread & 31;
    int group = lane >> 2;
    int tid = lane & 3;
    int row = blockIdx.x * 16;
    int token = blockIdx.y * 64 + warp * 8;
    int wr = thread >> 4;
    int wk = (thread & 15) * 8;
    int src_row = row + wr;
    bool live_group = token < tokens;
    const uint16_t* x_row = live_group ? x + (size_t)(token + group) * cols : x;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int k = 0; k < cols; k += 128) {
        uint4 a = make_uint4(0u, 0u, 0u, 0u);
        if (src_row < rows && k + wk < cols) {
            size_t offset = (size_t)src_row * cols + k + wk;
            if (BF16) {
                a = ld_cs_u4(reinterpret_cast<const uint4*>(
                    reinterpret_cast<const uint16_t*>(w) + offset));
                a.x = f32x2_to_f16x2(__uint_as_float(a.x << 16), __uint_as_float(a.x & 0xffff0000u));
                a.y = f32x2_to_f16x2(__uint_as_float(a.y << 16), __uint_as_float(a.y & 0xffff0000u));
                a.z = f32x2_to_f16x2(__uint_as_float(a.z << 16), __uint_as_float(a.z & 0xffff0000u));
                a.w = f32x2_to_f16x2(__uint_as_float(a.w << 16), __uint_as_float(a.w & 0xffff0000u));
            } else {
                uint2 raw = *reinterpret_cast<const uint2*>(w + offset);
                a.x = fp8x2_to_f16x2(static_cast<uint16_t>(raw.x));
                a.y = fp8x2_to_f16x2(static_cast<uint16_t>(raw.x >> 16));
                a.z = fp8x2_to_f16x2(static_cast<uint16_t>(raw.y));
                a.w = fp8x2_to_f16x2(static_cast<uint16_t>(raw.y >> 16));
            }
        }
        *reinterpret_cast<uint4*>(tile[wr] + wk) = a;
        __syncthreads();

        if (live_group) {
            float p0 = BlockFP8 ? 0.0f : d0;
            float p1 = BlockFP8 ? 0.0f : d1;
            float p2 = BlockFP8 ? 0.0f : d2;
            float p3 = BlockFP8 ? 0.0f : d3;
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                int c = k + kt * 16;
                if (BF16 && c >= cols) break;
                uint32_t a0, a1, a2, a3;
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                    tile[lane & 15] + kt * 16 + (lane >> 4) * 8));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr) : "memory");
                int offset = c + (tid << 1);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_row + offset);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_row + offset + 8);
                mma_m16n8k16_f32_f16(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
            }
            if (BlockFP8) {
                float scale = scales[(size_t)(row / 128) * scale_cols + k / 128];
                d0 = fmaf(p0, scale, d0);
                d1 = fmaf(p1, scale, d1);
                d2 = fmaf(p2, scale, d2);
                d3 = fmaf(p3, scale, d3);
            } else {
                d0 = p0;
                d1 = p1;
                d2 = p2;
                d3 = p3;
            }
        }
        __syncthreads();
    }

    if (Format == 1) {
        d0 *= weight_scale;
        d1 *= weight_scale;
        d2 *= weight_scale;
        d3 *= weight_scale;
    }
    int r0 = row + group;
    int r1 = r0 + 8;
    int t0 = token + tid * 2;
    int t1 = t0 + 1;
    if (r0 < rows) {
        if (t0 < tokens) y[(size_t)t0 * rows + r0] = d0;
        if (t1 < tokens) y[(size_t)t1 * rows + r0] = d1;
    }
    if (r1 < rows) {
        if (t0 < tokens) y[(size_t)t0 * rows + r1] = d2;
        if (t1 < tokens) y[(size_t)t1 * rows + r1] = d3;
    }
}

extern "C" __global__ void qwen35_invariant_prefill_mma(
    const uint8_t* __restrict__ w, const float* __restrict__ scales,
    float weight_scale, const uint16_t* __restrict__ x, float* __restrict__ y,
    int rows, int cols, int tokens, int scale_cols, int format)
{
    __shared__ __align__(16) uint16_t tile[16][136];
    switch (format) {
    case 0: invariant_mma<0>(w, scales, weight_scale, x, y, rows, cols, tokens, scale_cols, tile); break;
    case 1: invariant_mma<1>(w, scales, weight_scale, x, y, rows, cols, tokens, scale_cols, tile); break;
    case 2: invariant_mma<2>(w, scales, weight_scale, x, y, rows, cols, tokens, scale_cols, tile); break;
    }
}

extern "C" __global__ void qwen35_invariant_prefill_small(
    const uint16_t* __restrict__ w, const uint16_t* __restrict__ x,
    float* __restrict__ y, int rows, int cols, int tokens)
{
    int start = blockIdx.y * 8;
    if (start + (threadIdx.x >> 5) >= tokens) return;
    gemv_bf16_f16_small<false>(w, nullptr, x + (size_t)start * cols,
        y + (size_t)start * rows, nullptr, rows, cols);
}
`
