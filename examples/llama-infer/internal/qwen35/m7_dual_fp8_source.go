package qwen35

// m7DualFP8ProbeCUDA preserves the original ordered packed B8 MMAs in two
// independent accumulation chains while sharing each FP8 weight fragment.
const m7DualFP8ProbeCUDA = `
extern "C" __global__ void qwen35_m7_dual_fp8_probe(
    const uint8_t* __restrict__ W, const float* __restrict__ scales,
    const uint16_t* __restrict__ X_f16, const uint16_t* __restrict__ X_next_f16,
    float* __restrict__ Y, float* __restrict__ Y_next,
    int rows, int cols, int scale_cols)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;

    int row_base = (blockIdx.x * 2 + warp) * 16;
    if (row_base >= rows) return;

    // Stagger successive rows by four banks so the eight MMA lane
    // groups read different banks at the same offset within each row.
    constexpr int row_vectors = 9;
    __shared__ uint4 smem_w[2][16][row_vectors];
    const uint8_t* matrix_row = reinterpret_cast<const uint8_t*>(smem_w[warp][lane & 15]);

    int lr = lane >> 3;        // 0..3 (4 rows per step)
    int lc = (lane & 7) << 4;  // 0,16,...,112 (128 contiguous bytes/row)

    const float* s_row = scales + (size_t)(row_base >> 7) * scale_cols;
    const uint16_t* x_row = X_f16 + (size_t)group_id * cols;

    const uint16_t* next_row = X_next_f16 + (size_t)group_id * cols;
    constexpr int batch = 7;
    float next0 = 0.0f, next1 = 0.0f, next2 = 0.0f, next3 = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int kb = 0; kb < scale_cols; ++kb) {
        float sc = s_row[kb];
        int k_blk = kb << 7;

        // 100% coalesced load of 16x128 FP8 tile into per-warp smem.
        #pragma unroll
        for (int r_off = 0; r_off < 16; r_off += 4) {
            int gr = row_base + r_off + lr;
            uint4 v = (gr < rows) ? ld_cs_u4(reinterpret_cast<const uint4*>(W + (size_t)gr * cols + k_blk + lc))
                                  : make_uint4(0u, 0u, 0u, 0u);
            // Bundle each lane's two FP8 pairs into one 32-bit fragment.
            uint4 packed = make_uint4(__byte_perm(v.x, v.z, 0x5410),
                                      __byte_perm(v.x, v.z, 0x7632),
                                      __byte_perm(v.y, v.w, 0x5410),
                                      __byte_perm(v.y, v.w, 0x7632));
            smem_w[warp][r_off + lr][lane & 7] = packed;
        }
        __syncwarp();

        float blk0 = 0.0f, blk1 = 0.0f, blk2 = 0.0f, blk3 = 0.0f;
        float later0 = 0.0f, later1 = 0.0f, later2 = 0.0f, later3 = 0.0f;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            int tile_offset = kt << 4;
            uint32_t address = (uint32_t)__cvta_generic_to_shared(matrix_row + tile_offset);
            uint32_t w0, w1;
            // The first and second sets of eight row addresses supply
            // the top and bottom halves of the 16-row MMA tile.
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                : "=r"(w0), "=r"(w1) : "r"(address) : "memory");
            int c0 = k_blk + tile_offset + (tid << 1);
            uint32_t a0 = fp8x2_to_f16x2(static_cast<uint16_t>(w0));
            uint32_t a1 = fp8x2_to_f16x2(static_cast<uint16_t>(w1));
            uint32_t a2 = fp8x2_to_f16x2(static_cast<uint16_t>(w0 >> 16));
            uint32_t a3 = fp8x2_to_f16x2(static_cast<uint16_t>(w1 >> 16));
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_row + c0);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_row + c0 + 8);
            mma_m16n8k16_f32_f16(blk0, blk1, blk2, blk3, a0, a1, a2, a3, b0, b1);
            uint32_t next_b0 = *reinterpret_cast<const uint32_t*>(next_row + c0);
            uint32_t next_b1 = *reinterpret_cast<const uint32_t*>(next_row + c0 + 8);
            mma_m16n8k16_f32_f16(later0, later1, later2, later3, a0, a1, a2, a3, next_b0, next_b1);
        }
        __syncwarp();
        d0 = fmaf(blk0, sc, d0);
        d1 = fmaf(blk1, sc, d1);
        d2 = fmaf(blk2, sc, d2);
        d3 = fmaf(blk3, sc, d3);
        next0 = fmaf(later0, sc, next0);
        next1 = fmaf(later1, sc, next1);
        next2 = fmaf(later2, sc, next2);
        next3 = fmaf(later3, sc, next3);
    }

    int r0 = row_base + group_id;
    int r1 = r0 + 8;
    int b0_idx = tid << 1;
    int b1_idx = b0_idx + 1;
    if (r0 < rows) {
        if (b0_idx < batch) {
            size_t off = (size_t)b0_idx * rows + r0;
            Y[off] = d0;
            Y_next[off] = next0;
        }
        if (b1_idx < batch) {
            size_t off = (size_t)b1_idx * rows + r0;
            Y[off] = d1;
            Y_next[off] = next1;
        }
    }
    if (r1 < rows) {
        if (b0_idx < batch) {
            size_t off = (size_t)b0_idx * rows + r1;
            Y[off] = d2;
            Y_next[off] = next2;
        }
        if (b1_idx < batch) {
            size_t off = (size_t)b1_idx * rows + r1;
            Y[off] = d3;
            Y_next[off] = next3;
        }
    }
}
`
