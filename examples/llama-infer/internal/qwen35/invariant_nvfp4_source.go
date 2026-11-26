package qwen35

// InvariantNVFP4KernelSourceCUDA adds the shared NVFP4 prefill projection.
const InvariantNVFP4KernelSourceCUDA = `
// Each decoded NVFP4 panel and its 16-wide scales serve up to 64 tokens.
// Use the decode K16 accumulator, group FMA, and final scale in the same order.
extern "C" __global__ void qwen35_invariant_prefill_nvfp4(
    const uint8_t* __restrict__ w, const uint8_t* __restrict__ scales,
    float scale2, const uint16_t* __restrict__ x, float* __restrict__ y,
    int rows, int cols, int tokens)
{
    __shared__ __align__(16) uint16_t tile[16][136];
    __shared__ __align__(8) uint8_t group_scales[16][8];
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
    int packed_cols = cols / 2;
    int scale_cols = cols / 16;
    bool live_group = token < tokens;
    const uint16_t* x_row = live_group ? x + (size_t)(token + group) * cols : x;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int k = 0; k < cols; k += 128) {
        uint32_t raw = src_row < rows
            ? *reinterpret_cast<const uint32_t*>(w + (size_t)src_row * packed_cols + (k + wk) / 2)
            : 0u;
        *reinterpret_cast<uint4*>(tile[wr] + wk) = make_uint4(
            nvfp4_b8_weight(raw), nvfp4_b8_weight(raw >> 8),
            nvfp4_b8_weight(raw >> 16), nvfp4_b8_weight(raw >> 24));
        if (thread < 16) {
            int scale_row = row + thread;
            uint2 sc = scale_row < rows
                ? *reinterpret_cast<const uint2*>(scales + (size_t)scale_row * scale_cols + k / 16)
                : make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(group_scales[thread]) = sc;
        }
        __syncthreads();

        if (live_group) {
            #pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint32_t a0, a1, a2, a3;
                uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(
                    tile[lane & 15] + kt * 16 + (lane >> 4) * 8));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                    : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(addr) : "memory");
                int c = k + kt * 16 + (tid << 1);
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_row + c);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_row + c + 8);
                float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;
                mma_m16n8k16_f32_f16(p0, p1, p2, p3, a0, a1, a2, a3, b0, b1);
                uint16_t pair = (uint16_t)group_scales[group][kt] |
                    ((uint16_t)group_scales[group + 8][kt] << 8);
                float2 sc = fp8x2_to_f32x2(pair);
                d0 = fmaf(p0, sc.x, d0);
                d1 = fmaf(p1, sc.x, d1);
                d2 = fmaf(p2, sc.y, d2);
                d3 = fmaf(p3, sc.y, d3);
            }
        }
        __syncthreads();
    }

    float final_scale = scale2 * 0.5f;
    int r0 = row + group;
    int r1 = r0 + 8;
    int t0 = token + tid * 2;
    int t1 = t0 + 1;
    if (r0 < rows) {
        if (t0 < tokens) y[(size_t)t0 * rows + r0] = d0 * final_scale;
        if (t1 < tokens) y[(size_t)t1 * rows + r0] = d1 * final_scale;
    }
    if (r1 < rows) {
        if (t0 < tokens) y[(size_t)t0 * rows + r1] = d2 * final_scale;
        if (t1 < tokens) y[(size_t)t1 * rows + r1] = d3 * final_scale;
    }
}
`
