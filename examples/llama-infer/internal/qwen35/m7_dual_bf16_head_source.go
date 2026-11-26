package qwen35

// m7DualBF16HeadProbeCUDA shares weights between two ordered native BF16 head waves.
const m7DualBF16HeadProbeCUDA = `
extern "C" __global__ void qwen35_m7_dual_bf16_head_probe(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ X, const uint16_t* __restrict__ X_next,
    float* __restrict__ Y, float* __restrict__ Y_next, int rows, int cols)
{
    __shared__ uint4 smem_w[2][16][8];
    constexpr int batch = 7;
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;

    int row_base = (blockIdx.x * 2 + warp) * 16;
    if (row_base >= rows) return;

    uint16_t* sw = reinterpret_cast<uint16_t*>(smem_w[warp]);

    int lr = lane >> 3;
    int lc = (lane & 7) << 3; // 0,8,...,56 BF16 elements (16B each)
    // Unused MMA columns can read row zero when X has no padding.
    int x_idx = group_id >= batch ? 0 : group_id;
    const uint16_t* x_row = X + (size_t)x_idx * cols;

    const uint16_t* next_row = X_next + (size_t)x_idx * cols;
    float n0 = 0.0f, n1 = 0.0f, n2 = 0.0f, n3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int k_blk = 0; k_blk < cols; k_blk += 64) {
        #pragma unroll
        for (int r_off = 0; r_off < 16; r_off += 4) {
            int gr = row_base + r_off + lr;
            uint4 v = (gr < rows) ? ld_cs_u4(reinterpret_cast<const uint4*>(W + (size_t)gr * cols + k_blk + lc))
                                  : make_uint4(0u, 0u, 0u, 0u);
            smem_w[warp][r_off + lr][lane & 7] = v;
        }
        __syncwarp();

        const uint16_t* sw0 = sw + group_id * 64;
        const uint16_t* sw1 = sw + (group_id + 8) * 64;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int k_local = (kt << 4) + (tid << 1);
            int c0 = k_blk + k_local;
            uint32_t raw0 = *reinterpret_cast<const uint32_t*>(sw0 + k_local);
            uint32_t raw1 = *reinterpret_cast<const uint32_t*>(sw1 + k_local);
            uint32_t raw2 = *reinterpret_cast<const uint32_t*>(sw0 + k_local + 8);
            uint32_t raw3 = *reinterpret_cast<const uint32_t*>(sw1 + k_local + 8);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_row + c0);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_row + c0 + 8);
            mma_m16n8k16_f32_bf16(d0, d1, d2, d3, raw0, raw1, raw2, raw3, b0, b1);
            uint32_t next_b0 = *reinterpret_cast<const uint32_t*>(next_row + c0);
            uint32_t next_b1 = *reinterpret_cast<const uint32_t*>(next_row + c0 + 8);
            mma_m16n8k16_f32_bf16(n0, n1, n2, n3, raw0, raw1, raw2, raw3, next_b0, next_b1);
        }
        __syncwarp();
    }

    int r0 = row_base + group_id;
    int r1 = r0 + 8;
    int b0_idx = tid << 1;
    int b1_idx = b0_idx + 1;
    if (r0 < rows) {
        if (b0_idx < batch) {
            size_t off = (size_t)b0_idx * rows + r0;
            Y[off] = d0;
            Y_next[off] = n0;
        }
        if (b1_idx < batch) {
            size_t off = (size_t)b1_idx * rows + r0;
            Y[off] = d1;
            Y_next[off] = n1;
        }
    }
    if (r1 < rows) {
        if (b0_idx < batch) {
            size_t off = (size_t)b0_idx * rows + r1;
            Y[off] = d2;
            Y_next[off] = n2;
        }
        if (b1_idx < batch) {
            size_t off = (size_t)b1_idx * rows + r1;
            Y[off] = d3;
            Y_next[off] = n3;
        }
    }
}
`
