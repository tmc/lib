package qwen3

// bf16FlashAttnKernelSource contains the tiled Tensor-Core FlashAttention-2
// varlen (cu_seqlens) forward (Br=128, Bc=64, 8 warps, ldmatrix.x4 + cp.async
// double-buffering) and single-pass fused seqk-parallel backward (dK+dV+dQ,
// Bc=64, Br=32, 4 warps, ldmatrix.x4 + red.global.add.f32) kernels for
// head_dim=64 on sm_80+ (including GB10 sm_121a).
// Also includes a general BF16 fallback for head_dim != 64 (e.g. unit tests).
const bf16FlashAttnKernelSource = `
extern "C" {

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    float c0, float c1, float c2, float c3)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3)
    );
}

__device__ __forceinline__ void ldmatrix_x4(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    const void* smem_ptr)
{
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    unsigned int& r0, unsigned int& r1, unsigned int& r2, unsigned int& r3,
    const void* smem_ptr)
{
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr)
    );
}

__device__ __forceinline__ void cp_async_16(void* smem_ptr, const void* gmem_ptr) {
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__device__ __forceinline__ void red_add_f32(float* addr, float val) {
    asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(addr), "f"(val));
}

__device__ __forceinline__ void red_add_f32x2(float* addr, float v0, float v1) {
#if __CUDA_ARCH__ >= 900
    asm volatile("red.global.add.v2.f32 [%0], {%1, %2};\n" :: "l"(addr), "f"(v0), "f"(v1));
#else
    asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(addr), "f"(v0));
    asm volatile("red.global.add.f32 [%0], %1;\n" :: "l"(addr + 1), "f"(v1));
#endif
}

#if __CUDA_ARCH__ >= 900
__device__ __forceinline__ void stmatrix_x4_trans(
    void* smem_ptr,
    unsigned int r0, unsigned int r1, unsigned int r2, unsigned int r3)
{
    unsigned int addr = (unsigned int)__cvta_generic_to_shared(smem_ptr);
    asm volatile(
        "stmatrix.sync.aligned.m8n8.x4.trans.shared.b16 [%0], {%1, %2, %3, %4};\n"
        :: "r"(addr), "r"(r0), "r"(r1), "r"(r2), "r"(r3)
    );
}
#endif

// Precompute D[tok, h] = sum_d dout[tok, h, d] * out[tok, h, d].
// Grid: ((N * H + 7) / 8), Block: 256 (8 warps, 1 warp per (tok, h)).
__global__ void qwen3_bf16_attn_varlen_bwd_d(
    float* __restrict__ D_buf,
    const unsigned short* __restrict__ dout,
    const unsigned short* __restrict__ out,
    int N, int H, int hd)
{
    int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    if (row >= N * H) return;
    const unsigned short* doi = dout + (size_t)row * hd;
    const unsigned short* oi = out + (size_t)row * hd;
    float s = 0.0f;
    for (int d = lane; d < hd; d += 32) {
        s += bf16_to_f32(doi[d]) * bf16_to_f32(oi[d]);
    }
    s = warp_reduce_sum(s);
    if (lane == 0) D_buf[row] = s;
}

// Tiled FlashAttention-2 varlen forward for hd == 64.
// Br = 128, Bc = 64, 8 warps (256 threads), ldmatrix.x4 + cp.async double-buffered smem.
// Grid: (num_q128_tiles, H), Block: 256. Smem: 36 KB.
__global__ void qwen3_fa2_bf16_hd64_fwd(
    unsigned short* __restrict__ out,
    float* __restrict__ lse,
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const int* __restrict__ tile_q_start,
    const int* __restrict__ tile_doc_start,
    const int* __restrict__ tile_doc_end,
    int num_tiles, int H, int KV, float scale, int window_size)
{
    int tile = blockIdx.x;
    int h = blockIdx.y;
    if (tile >= num_tiles || h >= H) return;

    int q_start = tile_q_start[tile];
    int doc_start = tile_doc_start[tile];
    int doc_end = tile_doc_end[tile];
    int kh = h / (H / KV);
    float scale_log2 = scale * QWEN3_LOG2E;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int tin = lane & 3;

    // Double-buffered K and V (stride 72 bf16 = 144 bytes, 16-byte aligned).
    __shared__ unsigned short sK[2][64][64];
    __shared__ unsigned short sV[2][64][64];

    int r0 = q_start + warp * 16 + group;
    int r1 = r0 + 8;
    unsigned int qreg[4][4];
    size_t q_stride = (size_t)H * 64;
    const unsigned short* qr0 = (r0 < doc_end) ? (q + (size_t)r0 * q_stride + h * 64) : 0;
    const unsigned short* qr1 = (r1 < doc_end) ? (q + (size_t)r1 * q_stride + h * 64) : 0;

    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int c0 = ks * 16 + 2 * tin;
        int c1 = c0 + 8;
        if (qr0) {
            qreg[ks][0] = *(const unsigned int*)(qr0 + c0);
            qreg[ks][2] = *(const unsigned int*)(qr0 + c1);
        } else {
            qreg[ks][0] = 0u;
            qreg[ks][2] = 0u;
        }
        if (qr1) {
            qreg[ks][1] = *(const unsigned int*)(qr1 + c0);
            qreg[ks][3] = *(const unsigned int*)(qr1 + c1);
        } else {
            qreg[ks][1] = 0u;
            qreg[ks][3] = 0u;
        }
    }

    float oacc[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ++ns) {
        oacc[ns][0] = 0.0f; oacc[ns][1] = 0.0f; oacc[ns][2] = 0.0f; oacc[ns][3] = 0.0f;
    }
    float m0 = -1e30f, m1 = -1e30f;
    float l0 = 0.0f, l1 = 0.0f;

    int kv_limit = q_start + 128;
    if (kv_limit > doc_end) kv_limit = doc_end;
    int kv_start_min = doc_start;
    if (window_size > 0) {
        int w_min = q_start - (window_size - 1);
        if (w_min > kv_start_min) kv_start_min = w_min;
    }
    int warp_q_start = q_start + warp * 16;
    int warp_q_end = warp_q_start + 16;
    size_t kv_stride = (size_t)KV * 64;

    // Precompute ldmatrix lane offsets.
    int ldm_k_row = ((lane & 16) >> 1) + (lane & 7);
    int ldm_k_col = (lane & 8);
    int ldm_v_row = (lane & 15);
    int ldm_v_col = ((lane >> 4) << 3);

    // Helper lambda-equivalent: async load a 64x64 K, V tile into stage stg.
    auto load_kv_stage = [&](int stg, int kv_s) {
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int chunk = tid + iter * 256;
            int row = chunk >> 3;
            int col = (chunk & 7) << 3;
            int col_sw = col ^ ((row & 7) << 3);
            int g_tok = kv_s + row;
            if (g_tok < doc_end) {
                cp_async_16(&sK[stg][row][col_sw], k + (size_t)g_tok * kv_stride + kh * 64 + col);
                cp_async_16(&sV[stg][row][col_sw], v + (size_t)g_tok * kv_stride + kh * 64 + col);
            } else {
                *(uint4*)(&sK[stg][row][col_sw]) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(&sV[stg][row][col_sw]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    if (kv_start_min < kv_limit) {
        load_kv_stage(0, kv_start_min);
    }

    int stage = 0;
    for (int kv_start = kv_start_min; kv_start < kv_limit; kv_start += 64) {
        int next_kv = kv_start + 64;
        if (next_kv < kv_limit) {
            load_kv_stage(stage ^ 1, next_kv);
            cp_async_wait_1();
        } else {
            cp_async_wait_all();
        }
        __syncthreads();

        bool warp_active = (kv_start < warp_q_end)
            && (window_size <= 0 || kv_start + 64 > warp_q_start - (window_size - 1));
        if (warp_active) {
            float s_acc[8][4];
            #pragma unroll
            for (int ns = 0; ns < 8; ++ns) {
                s_acc[ns][0] = 0.0f; s_acc[ns][1] = 0.0f; s_acc[ns][2] = 0.0f; s_acc[ns][3] = 0.0f;
            }
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int kcol = ks * 16 + ldm_k_col;
                #pragma unroll
                for (int ns = 0; ns < 8; ns += 2) {
                    int kr = ns * 8 + ldm_k_row;
                    unsigned int b00, b01, b10, b11;
                    ldmatrix_x4(b00, b01, b10, b11, &sK[stage][kr][kcol ^ ((kr & 7) << 3)]);
                    mma_m16n8k16_bf16(
                        s_acc[ns][0], s_acc[ns][1], s_acc[ns][2], s_acc[ns][3],
                        qreg[ks][0], qreg[ks][1], qreg[ks][2], qreg[ks][3],
                        b00, b01,
                        s_acc[ns][0], s_acc[ns][1], s_acc[ns][2], s_acc[ns][3]);
                    mma_m16n8k16_bf16(
                        s_acc[ns + 1][0], s_acc[ns + 1][1], s_acc[ns + 1][2], s_acc[ns + 1][3],
                        qreg[ks][0], qreg[ks][1], qreg[ks][2], qreg[ks][3],
                        b10, b11,
                        s_acc[ns + 1][0], s_acc[ns + 1][1], s_acc[ns + 1][2], s_acc[ns + 1][3]);
                }
            }

            bool need_mask = (kv_start + 64 > warp_q_start) || (kv_start + 64 > doc_end)
                || (window_size > 0 && kv_start < warp_q_end - window_size);
            float row_m0 = -1e30f;
            float row_m1 = -1e30f;
            if (!need_mask) {
                #pragma unroll
                for (int ns = 0; ns < 8; ++ns) {
                    s_acc[ns][0] *= scale_log2;
                    s_acc[ns][1] *= scale_log2;
                    s_acc[ns][2] *= scale_log2;
                    s_acc[ns][3] *= scale_log2;
                    row_m0 = fmaxf(row_m0, fmaxf(s_acc[ns][0], s_acc[ns][1]));
                    row_m1 = fmaxf(row_m1, fmaxf(s_acc[ns][2], s_acc[ns][3]));
                }
            } else {
                int min_j0 = (window_size > 0) ? (r0 - (window_size - 1)) : doc_start;
                int min_j1 = (window_size > 0) ? (r1 - (window_size - 1)) : doc_start;
                #pragma unroll
                for (int ns = 0; ns < 8; ++ns) {
                    int j0 = kv_start + ns * 8 + 2 * tin;
                    int j1 = j0 + 1;
                    s_acc[ns][0] *= scale_log2;
                    s_acc[ns][1] *= scale_log2;
                    s_acc[ns][2] *= scale_log2;
                    s_acc[ns][3] *= scale_log2;
                    if (j0 > r0 || j0 < min_j0 || j0 >= doc_end) s_acc[ns][0] = -1e30f;
                    if (j1 > r0 || j1 < min_j0 || j1 >= doc_end) s_acc[ns][1] = -1e30f;
                    if (j0 > r1 || j0 < min_j1 || j0 >= doc_end) s_acc[ns][2] = -1e30f;
                    if (j1 > r1 || j1 < min_j1 || j1 >= doc_end) s_acc[ns][3] = -1e30f;
                    row_m0 = fmaxf(row_m0, fmaxf(s_acc[ns][0], s_acc[ns][1]));
                    row_m1 = fmaxf(row_m1, fmaxf(s_acc[ns][2], s_acc[ns][3]));
                }
            }

            row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xffffffffu, row_m0, 1));
            row_m0 = fmaxf(row_m0, __shfl_xor_sync(0xffffffffu, row_m0, 2));
            row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xffffffffu, row_m1, 1));
            row_m1 = fmaxf(row_m1, __shfl_xor_sync(0xffffffffu, row_m1, 2));

            float m0_new = fmaxf(m0, row_m0);
            float m1_new = fmaxf(m1, row_m1);
            float alpha0 = fast_exp2f(m0 - m0_new);
            float alpha1 = fast_exp2f(m1 - m1_new);

            #pragma unroll
            for (int ns = 0; ns < 8; ++ns) {
                oacc[ns][0] *= alpha0;
                oacc[ns][1] *= alpha0;
                oacc[ns][2] *= alpha1;
                oacc[ns][3] *= alpha1;
            }
            l0 *= alpha0;
            l1 *= alpha1;

            float p_sum0 = 0.0f;
            float p_sum1 = 0.0f;
            unsigned int p_frag[4][4];
            if (!need_mask) {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int n_lo = ks * 2;
                    int n_hi = n_lo + 1;
                    float p00 = fast_exp2f(s_acc[n_lo][0] - m0_new);
                    float p01 = fast_exp2f(s_acc[n_lo][1] - m0_new);
                    float p10 = fast_exp2f(s_acc[n_lo][2] - m1_new);
                    float p11 = fast_exp2f(s_acc[n_lo][3] - m1_new);
                    float p02 = fast_exp2f(s_acc[n_hi][0] - m0_new);
                    float p03 = fast_exp2f(s_acc[n_hi][1] - m0_new);
                    float p12 = fast_exp2f(s_acc[n_hi][2] - m1_new);
                    float p13 = fast_exp2f(s_acc[n_hi][3] - m1_new);

                    p_sum0 += (p00 + p01) + (p02 + p03);
                    p_sum1 += (p10 + p11) + (p12 + p13);

                    p_frag[ks][0] = f32x2_to_bf16x2(p00, p01);
                    p_frag[ks][1] = f32x2_to_bf16x2(p10, p11);
                    p_frag[ks][2] = f32x2_to_bf16x2(p02, p03);
                    p_frag[ks][3] = f32x2_to_bf16x2(p12, p13);
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int n_lo = ks * 2;
                    int n_hi = n_lo + 1;
                    float p00 = (s_acc[n_lo][0] > -1e20f) ? fast_exp2f(s_acc[n_lo][0] - m0_new) : 0.0f;
                    float p01 = (s_acc[n_lo][1] > -1e20f) ? fast_exp2f(s_acc[n_lo][1] - m0_new) : 0.0f;
                    float p10 = (s_acc[n_lo][2] > -1e20f) ? fast_exp2f(s_acc[n_lo][2] - m1_new) : 0.0f;
                    float p11 = (s_acc[n_lo][3] > -1e20f) ? fast_exp2f(s_acc[n_lo][3] - m1_new) : 0.0f;
                    float p02 = (s_acc[n_hi][0] > -1e20f) ? fast_exp2f(s_acc[n_hi][0] - m0_new) : 0.0f;
                    float p03 = (s_acc[n_hi][1] > -1e20f) ? fast_exp2f(s_acc[n_hi][1] - m0_new) : 0.0f;
                    float p12 = (s_acc[n_hi][2] > -1e20f) ? fast_exp2f(s_acc[n_hi][2] - m1_new) : 0.0f;
                    float p13 = (s_acc[n_hi][3] > -1e20f) ? fast_exp2f(s_acc[n_hi][3] - m1_new) : 0.0f;

                    p_sum0 += (p00 + p01) + (p02 + p03);
                    p_sum1 += (p10 + p11) + (p12 + p13);

                    p_frag[ks][0] = f32x2_to_bf16x2(p00, p01);
                    p_frag[ks][1] = f32x2_to_bf16x2(p10, p11);
                    p_frag[ks][2] = f32x2_to_bf16x2(p02, p03);
                    p_frag[ks][3] = f32x2_to_bf16x2(p12, p13);
                }
            }
            p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 1);
            p_sum0 += __shfl_xor_sync(0xffffffffu, p_sum0, 2);
            p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 1);
            p_sum1 += __shfl_xor_sync(0xffffffffu, p_sum1, 2);
            l0 += p_sum0;
            l1 += p_sum1;
            m0 = m0_new;
            m1 = m1_new;

            // O += P @ V using ldmatrix.x4.trans (zero bank conflicts).
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int vrow = ks * 16 + ldm_v_row;
                int sw = (vrow & 7) << 3;
                #pragma unroll
                for (int ns = 0; ns < 8; ns += 2) {
                    unsigned int b00, b01, b10, b11;
                    ldmatrix_x4_trans(b00, b01, b10, b11, &sV[stage][vrow][(ns * 8 + ldm_v_col) ^ sw]);
                    mma_m16n8k16_bf16(
                        oacc[ns][0], oacc[ns][1], oacc[ns][2], oacc[ns][3],
                        p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                        b00, b01,
                        oacc[ns][0], oacc[ns][1], oacc[ns][2], oacc[ns][3]);
                    mma_m16n8k16_bf16(
                        oacc[ns + 1][0], oacc[ns + 1][1], oacc[ns + 1][2], oacc[ns + 1][3],
                        p_frag[ks][0], p_frag[ks][1], p_frag[ks][2], p_frag[ks][3],
                        b10, b11,
                        oacc[ns + 1][0], oacc[ns + 1][1], oacc[ns + 1][2], oacc[ns + 1][3]);
                }
            }
        }
        __syncthreads();
        stage ^= 1;
    }

    float inv_l0 = 1.0f / l0;
    float inv_l1 = 1.0f / l1;
    if (r0 < doc_end) {
        unsigned short* or0 = out + (size_t)r0 * q_stride + h * 64;
        #pragma unroll
        for (int ns = 0; ns < 8; ++ns) {
            int c = ns * 8 + 2 * tin;
            *(unsigned int*)(or0 + c) = f32x2_to_bf16x2(oacc[ns][0] * inv_l0, oacc[ns][1] * inv_l0);
        }
        if (tin == 0) {
            lse[(size_t)r0 * H + h] = m0 + log2f(l0);
        }
    }
    if (r1 < doc_end) {
        unsigned short* or1 = out + (size_t)r1 * q_stride + h * 64;
        #pragma unroll
        for (int ns = 0; ns < 8; ++ns) {
            int c = ns * 8 + 2 * tin;
            *(unsigned int*)(or1 + c) = f32x2_to_bf16x2(oacc[ns][2] * inv_l1, oacc[ns][3] * inv_l1);
        }
        if (tin == 0) {
            lse[(size_t)r1 * H + h] = m1 + log2f(l1);
        }
    }
}

// Zero-atomic tiled FlashAttention-2 varlen backward dQ for hd == 64.
// Br = 128, Bc = 64 (two 32-col register sub-passes to prevent spilling),
// 8 warps (256 threads), ldmatrix.x4 + cp.async double-buffered smem.
// Grid: (num_128_tiles, H), Block: 256. Smem: 36 KB.
__global__ void qwen3_fa2_bf16_hd64_bwd_dq(
    unsigned short* __restrict__ dq,
    const unsigned short* __restrict__ dout,
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const float* __restrict__ lse,
    const float* __restrict__ D_buf,
    const int* __restrict__ tile_q_start,
    const int* __restrict__ tile_doc_start,
    const int* __restrict__ tile_doc_end,
    int num_tiles, int H, int KV, float scale, int window_size)
{
    int tile = blockIdx.x;
    int h = blockIdx.y;
    if (tile >= num_tiles || h >= H) return;

    int q_start = tile_q_start[tile];
    int doc_start = tile_doc_start[tile];
    int doc_end = tile_doc_end[tile];
    int kh = h / (H / KV);
    float scale_log2 = scale * QWEN3_LOG2E;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int tin = lane & 3;

    __shared__ unsigned short sK[2][64][64];
    __shared__ unsigned short sV[2][64][64];

    int r0 = q_start + warp * 16 + group;
    int r1 = r0 + 8;
    size_t q_stride = (size_t)H * 64;
    const unsigned short* qr0 = (r0 < doc_end) ? (q + (size_t)r0 * q_stride + h * 64) : 0;
    const unsigned short* qr1 = (r1 < doc_end) ? (q + (size_t)r1 * q_stride + h * 64) : 0;
    const unsigned short* dor0 = (r0 < doc_end) ? (dout + (size_t)r0 * q_stride + h * 64) : 0;
    const unsigned short* dor1 = (r1 < doc_end) ? (dout + (size_t)r1 * q_stride + h * 64) : 0;

    float lse0 = (r0 < doc_end) ? lse[(size_t)r0 * H + h] : 0.0f;
    float lse1 = (r1 < doc_end) ? lse[(size_t)r1 * H + h] : 0.0f;
    float D0 = (r0 < doc_end) ? D_buf[(size_t)r0 * H + h] : 0.0f;
    float D1 = (r1 < doc_end) ? D_buf[(size_t)r1 * H + h] : 0.0f;

    unsigned int qreg[4][4], doreg[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int c0 = ks * 16 + 2 * tin;
        int c1 = c0 + 8;
        if (qr0) {
            qreg[ks][0] = *(const unsigned int*)(qr0 + c0);
            qreg[ks][2] = *(const unsigned int*)(qr0 + c1);
            doreg[ks][0] = *(const unsigned int*)(dor0 + c0);
            doreg[ks][2] = *(const unsigned int*)(dor0 + c1);
        } else {
            qreg[ks][0] = 0u; qreg[ks][2] = 0u;
            doreg[ks][0] = 0u; doreg[ks][2] = 0u;
        }
        if (qr1) {
            qreg[ks][1] = *(const unsigned int*)(qr1 + c0);
            qreg[ks][3] = *(const unsigned int*)(qr1 + c1);
            doreg[ks][1] = *(const unsigned int*)(dor1 + c0);
            doreg[ks][3] = *(const unsigned int*)(dor1 + c1);
        } else {
            qreg[ks][1] = 0u; qreg[ks][3] = 0u;
            doreg[ks][1] = 0u; doreg[ks][3] = 0u;
        }
    }

    float dqacc[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ++ns) {
        dqacc[ns][0] = 0.0f; dqacc[ns][1] = 0.0f; dqacc[ns][2] = 0.0f; dqacc[ns][3] = 0.0f;
    }

    int kv_limit = q_start + 128;
    if (kv_limit > doc_end) kv_limit = doc_end;
    int kv_start_min = doc_start;
    if (window_size > 0) {
        int w_min = q_start - (window_size - 1);
        if (w_min > kv_start_min) kv_start_min = w_min;
    }
    int warp_q_start = q_start + warp * 16;
    int warp_q_end = warp_q_start + 16;
    size_t kv_stride = (size_t)KV * 64;

    int ldm_k_row = ((lane & 16) >> 1) + (lane & 7);
    int ldm_k_col = (lane & 8);
    int ldm_v_row = (lane & 15);
    int ldm_v_col = ((lane >> 4) << 3);

    auto load_kv_stage = [&](int stg, int kv_s) {
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int chunk = tid + iter * 256;
            int row = chunk >> 3;
            int col = (chunk & 7) << 3;
            int col_sw = col ^ ((row & 7) << 3);
            int g_tok = kv_s + row;
            if (g_tok < doc_end) {
                cp_async_16(&sK[stg][row][col_sw], k + (size_t)g_tok * kv_stride + kh * 64 + col);
                cp_async_16(&sV[stg][row][col_sw], v + (size_t)g_tok * kv_stride + kh * 64 + col);
            } else {
                *(uint4*)(&sK[stg][row][col_sw]) = make_uint4(0u, 0u, 0u, 0u);
                *(uint4*)(&sV[stg][row][col_sw]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
    };

    if (doc_start < kv_limit) {
        load_kv_stage(0, doc_start);
    }
    int stage = 0;

    for (int kv_start = doc_start; kv_start < kv_limit; kv_start += 64) {
        int next_kv = kv_start + 64;
        if (next_kv < kv_limit) {
            load_kv_stage(stage ^ 1, next_kv);
            cp_async_wait_1();
        } else {
            cp_async_wait_all();
        }
        __syncthreads();

        if (kv_start < warp_q_end) {
            // Process 64 KV rows as two 32-col register sub-passes (zero spilling).
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                int kv_sub = kv_start + half * 32;
                if (kv_sub >= warp_q_end) break;
                int row_base = half * 32;

                float s_acc[4][4], dp_acc[4][4];
                #pragma unroll
                for (int ns = 0; ns < 4; ++ns) {
                    s_acc[ns][0] = 0.0f; s_acc[ns][1] = 0.0f; s_acc[ns][2] = 0.0f; s_acc[ns][3] = 0.0f;
                    dp_acc[ns][0] = 0.0f; dp_acc[ns][1] = 0.0f; dp_acc[ns][2] = 0.0f; dp_acc[ns][3] = 0.0f;
                }
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int kcol = ks * 16 + ldm_k_col;
                    #pragma unroll
                    for (int ns = 0; ns < 4; ns += 2) {
                        int kr = row_base + ns * 8 + ldm_k_row;
                        int kc_sw = kcol ^ ((kr & 7) << 3);
                        unsigned int k00, k01, k10, k11;
                        ldmatrix_x4(k00, k01, k10, k11, &sK[stage][kr][kc_sw]);
                        mma_m16n8k16_bf16(
                            s_acc[ns][0], s_acc[ns][1], s_acc[ns][2], s_acc[ns][3],
                            qreg[ks][0], qreg[ks][1], qreg[ks][2], qreg[ks][3],
                            k00, k01,
                            s_acc[ns][0], s_acc[ns][1], s_acc[ns][2], s_acc[ns][3]);
                        mma_m16n8k16_bf16(
                            s_acc[ns + 1][0], s_acc[ns + 1][1], s_acc[ns + 1][2], s_acc[ns + 1][3],
                            qreg[ks][0], qreg[ks][1], qreg[ks][2], qreg[ks][3],
                            k10, k11,
                            s_acc[ns + 1][0], s_acc[ns + 1][1], s_acc[ns + 1][2], s_acc[ns + 1][3]);

                        unsigned int v00, v01, v10, v11;
                        ldmatrix_x4(v00, v01, v10, v11, &sV[stage][kr][kc_sw]);
                        mma_m16n8k16_bf16(
                            dp_acc[ns][0], dp_acc[ns][1], dp_acc[ns][2], dp_acc[ns][3],
                            doreg[ks][0], doreg[ks][1], doreg[ks][2], doreg[ks][3],
                            v00, v01,
                            dp_acc[ns][0], dp_acc[ns][1], dp_acc[ns][2], dp_acc[ns][3]);
                        mma_m16n8k16_bf16(
                            dp_acc[ns + 1][0], dp_acc[ns + 1][1], dp_acc[ns + 1][2], dp_acc[ns + 1][3],
                            doreg[ks][0], doreg[ks][1], doreg[ks][2], doreg[ks][3],
                            v10, v11,
                            dp_acc[ns + 1][0], dp_acc[ns + 1][1], dp_acc[ns + 1][2], dp_acc[ns + 1][3]);
                    }
                }

                bool unmasked = (kv_sub + 32 <= q_start + warp * 16) && (r1 < doc_end);
                unsigned int ds_frag[2][4];
                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int n_lo = ks * 2;
                    int n_hi = n_lo + 1;
                    float ds00, ds01, ds10, ds11, ds02, ds03, ds12, ds13;
                    if (unmasked) {
                        ds00 = fast_exp2f(s_acc[n_lo][0] * scale_log2 - lse0) * (dp_acc[n_lo][0] - D0) * scale;
                        ds01 = fast_exp2f(s_acc[n_lo][1] * scale_log2 - lse0) * (dp_acc[n_lo][1] - D0) * scale;
                        ds10 = fast_exp2f(s_acc[n_lo][2] * scale_log2 - lse1) * (dp_acc[n_lo][2] - D1) * scale;
                        ds11 = fast_exp2f(s_acc[n_lo][3] * scale_log2 - lse1) * (dp_acc[n_lo][3] - D1) * scale;
                        ds02 = fast_exp2f(s_acc[n_hi][0] * scale_log2 - lse0) * (dp_acc[n_hi][0] - D0) * scale;
                        ds03 = fast_exp2f(s_acc[n_hi][1] * scale_log2 - lse0) * (dp_acc[n_hi][1] - D0) * scale;
                        ds12 = fast_exp2f(s_acc[n_hi][2] * scale_log2 - lse1) * (dp_acc[n_hi][2] - D1) * scale;
                        ds13 = fast_exp2f(s_acc[n_hi][3] * scale_log2 - lse1) * (dp_acc[n_hi][3] - D1) * scale;
                    } else {
                        int j0_lo = kv_sub + n_lo * 8 + 2 * tin;
                        int j1_lo = j0_lo + 1;
                        int j0_hi = kv_sub + n_hi * 8 + 2 * tin;
                        int j1_hi = j0_hi + 1;
                        ds00 = (r0 < doc_end && j0_lo <= r0 && j0_lo < doc_end)
                            ? fast_exp2f(s_acc[n_lo][0] * scale_log2 - lse0) * (dp_acc[n_lo][0] - D0) * scale : 0.0f;
                        ds01 = (r0 < doc_end && j1_lo <= r0 && j1_lo < doc_end)
                            ? fast_exp2f(s_acc[n_lo][1] * scale_log2 - lse0) * (dp_acc[n_lo][1] - D0) * scale : 0.0f;
                        ds10 = (r1 < doc_end && j0_lo <= r1 && j0_lo < doc_end)
                            ? fast_exp2f(s_acc[n_lo][2] * scale_log2 - lse1) * (dp_acc[n_lo][2] - D1) * scale : 0.0f;
                        ds11 = (r1 < doc_end && j1_lo <= r1 && j1_lo < doc_end)
                            ? fast_exp2f(s_acc[n_lo][3] * scale_log2 - lse1) * (dp_acc[n_lo][3] - D1) * scale : 0.0f;
                        ds02 = (r0 < doc_end && j0_hi <= r0 && j0_hi < doc_end)
                            ? fast_exp2f(s_acc[n_hi][0] * scale_log2 - lse0) * (dp_acc[n_hi][0] - D0) * scale : 0.0f;
                        ds03 = (r0 < doc_end && j1_hi <= r0 && j1_hi < doc_end)
                            ? fast_exp2f(s_acc[n_hi][1] * scale_log2 - lse0) * (dp_acc[n_hi][1] - D0) * scale : 0.0f;
                        ds12 = (r1 < doc_end && j0_hi <= r1 && j0_hi < doc_end)
                            ? fast_exp2f(s_acc[n_hi][2] * scale_log2 - lse1) * (dp_acc[n_hi][2] - D1) * scale : 0.0f;
                        ds13 = (r1 < doc_end && j1_hi <= r1 && j1_hi < doc_end)
                            ? fast_exp2f(s_acc[n_hi][3] * scale_log2 - lse1) * (dp_acc[n_hi][3] - D1) * scale : 0.0f;
                    }
                    ds_frag[ks][0] = f32x2_to_bf16x2(ds00, ds01);
                    ds_frag[ks][1] = f32x2_to_bf16x2(ds10, ds11);
                    ds_frag[ks][2] = f32x2_to_bf16x2(ds02, ds03);
                    ds_frag[ks][3] = f32x2_to_bf16x2(ds12, ds13);
                }

                #pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    int krow = row_base + ks * 16 + ldm_v_row;
                    int sw = (krow & 7) << 3;
                    #pragma unroll
                    for (int ns = 0; ns < 8; ns += 2) {
                        unsigned int b00, b01, b10, b11;
                        ldmatrix_x4_trans(b00, b01, b10, b11, &sK[stage][krow][(ns * 8 + ldm_v_col) ^ sw]);
                        mma_m16n8k16_bf16(
                            dqacc[ns][0], dqacc[ns][1], dqacc[ns][2], dqacc[ns][3],
                            ds_frag[ks][0], ds_frag[ks][1], ds_frag[ks][2], ds_frag[ks][3],
                            b00, b01,
                            dqacc[ns][0], dqacc[ns][1], dqacc[ns][2], dqacc[ns][3]);
                        mma_m16n8k16_bf16(
                            dqacc[ns + 1][0], dqacc[ns + 1][1], dqacc[ns + 1][2], dqacc[ns + 1][3],
                            ds_frag[ks][0], ds_frag[ks][1], ds_frag[ks][2], ds_frag[ks][3],
                            b10, b11,
                            dqacc[ns + 1][0], dqacc[ns + 1][1], dqacc[ns + 1][2], dqacc[ns + 1][3]);
                    }
                }
            }
        }
        __syncthreads();
        stage ^= 1;
    }

    if (r0 < doc_end) {
        unsigned short* dqr0 = dq + (size_t)r0 * q_stride + h * 64;
        #pragma unroll
        for (int ns = 0; ns < 8; ++ns) {
            int c = ns * 8 + 2 * tin;
            *(unsigned int*)(dqr0 + c) = f32x2_to_bf16x2(dqacc[ns][0], dqacc[ns][1]);
        }
    }
    if (r1 < doc_end) {
        unsigned short* dqr1 = dq + (size_t)r1 * q_stride + h * 64;
        #pragma unroll
        for (int ns = 0; ns < 8; ++ns) {
            int c = ns * 8 + 2 * tin;
            *(unsigned int*)(dqr1 + c) = f32x2_to_bf16x2(dqacc[ns][2], dqacc[ns][3]);
        }
    }
}

// Zero-atomic tiled FlashAttention-2 varlen backward dK, dV for hd == 64.
// Bc = 128, Br = 64 (two 32-col register sub-passes to prevent spilling),
// 8 warps (256 threads), ldmatrix.x4 + cp.async double-buffered smem.
// Grid: (num_128_tiles, KV), Block: 256. Smem: 36.5 KB.
__global__ void qwen3_fa2_bf16_hd64_bwd_dkv(
    unsigned short* __restrict__ dk,
    unsigned short* __restrict__ dv,
    const unsigned short* __restrict__ dout,
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const float* __restrict__ lse,
    const float* __restrict__ D_buf,
    const int* __restrict__ tile_kv_start,
    const int* __restrict__ tile_doc_end,
    int num_tiles, int H, int KV, float scale, int window_size)
{
    int tile = blockIdx.x;
    int kh = blockIdx.y;
    if (tile >= num_tiles || kh >= KV) return;

    int kv_start = tile_kv_start[tile];
    int doc_end = tile_doc_end[tile];
    int q_limit = doc_end;
    if (window_size > 0) {
        int w_lim = kv_start + 128 + window_size - 1;
        if (w_lim < q_limit) q_limit = w_lim;
    }
    int gqa_group = H / KV;
    float scale_log2 = scale * QWEN3_LOG2E;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int tin = lane & 3;

    __shared__ unsigned short sQ[2][64][64];
    __shared__ unsigned short sdO[2][64][64];
    __shared__ float sLSE[2][64];
    __shared__ float sD[2][64];

    int k0 = kv_start + warp * 16 + group;
    int k1 = k0 + 8;
    int warp_k_start = kv_start + warp * 16;
    size_t kv_stride = (size_t)KV * 64;
    size_t q_stride = (size_t)H * 64;

    const unsigned short* kr0 = (k0 < doc_end) ? (k + (size_t)k0 * kv_stride + kh * 64) : 0;
    const unsigned short* kr1 = (k1 < doc_end) ? (k + (size_t)k1 * kv_stride + kh * 64) : 0;
    const unsigned short* vr0 = (k0 < doc_end) ? (v + (size_t)k0 * kv_stride + kh * 64) : 0;
    const unsigned short* vr1 = (k1 < doc_end) ? (v + (size_t)k1 * kv_stride + kh * 64) : 0;

    unsigned int kreg[4][4], vreg[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int c0 = ks * 16 + 2 * tin;
        int c1 = c0 + 8;
        if (kr0) {
            kreg[ks][0] = *(const unsigned int*)(kr0 + c0);
            kreg[ks][2] = *(const unsigned int*)(kr0 + c1);
            vreg[ks][0] = *(const unsigned int*)(vr0 + c0);
            vreg[ks][2] = *(const unsigned int*)(vr0 + c1);
        } else {
            kreg[ks][0] = 0u; kreg[ks][2] = 0u;
            vreg[ks][0] = 0u; vreg[ks][2] = 0u;
        }
        if (kr1) {
            kreg[ks][1] = *(const unsigned int*)(kr1 + c0);
            kreg[ks][3] = *(const unsigned int*)(kr1 + c1);
            vreg[ks][1] = *(const unsigned int*)(vr1 + c0);
            vreg[ks][3] = *(const unsigned int*)(vr1 + c1);
        } else {
            kreg[ks][1] = 0u; kreg[ks][3] = 0u;
            vreg[ks][1] = 0u; vreg[ks][3] = 0u;
        }
    }

    float dkacc[8][4], dvacc[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ++ns) {
        dkacc[ns][0] = 0.0f; dkacc[ns][1] = 0.0f; dkacc[ns][2] = 0.0f; dkacc[ns][3] = 0.0f;
        dvacc[ns][0] = 0.0f; dvacc[ns][1] = 0.0f; dvacc[ns][2] = 0.0f; dvacc[ns][3] = 0.0f;
    }

    int ldm_k_row = ((lane & 16) >> 1) + (lane & 7);
    int ldm_k_col = (lane & 8);
    int ldm_v_row = (lane & 15);
    int ldm_v_col = ((lane >> 4) << 3);

    for (int g = 0; g < gqa_group; ++g) {
        int h = kh * gqa_group + g;

        auto load_q_stage = [&](int stg, int qs) {
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                int chunk = tid + iter * 256;
                int row = chunk >> 3;
                int col = (chunk & 7) << 3;
                int col_sw = col ^ ((row & 7) << 3);
                int g_tok = qs + row;
                if (g_tok < doc_end) {
                    cp_async_16(&sQ[stg][row][col_sw], q + (size_t)g_tok * q_stride + h * 64 + col);
                    cp_async_16(&sdO[stg][row][col_sw], dout + (size_t)g_tok * q_stride + h * 64 + col);
                } else {
                    *(uint4*)(&sQ[stg][row][col_sw]) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(&sdO[stg][row][col_sw]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 64) {
                int l_tok = qs + tid;
                if (l_tok < doc_end) {
                    sLSE[stg][tid] = lse[(size_t)l_tok * H + h];
                    sD[stg][tid] = D_buf[(size_t)l_tok * H + h];
                } else {
                    sLSE[stg][tid] = 0.0f;
                    sD[stg][tid] = 0.0f;
                }
            }
            cp_async_commit();
        };

        if (kv_start < doc_end) {
            load_q_stage(0, kv_start);
        }
        int stage = 0;

        for (int q_start = kv_start; q_start < doc_end; q_start += 64) {
            int next_q = q_start + 64;
            if (next_q < doc_end) {
                load_q_stage(stage ^ 1, next_q);
                cp_async_wait_1();
            } else {
                cp_async_wait_all();
            }
            __syncthreads();

            if (q_start + 64 > warp_k_start) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    int q_sub = q_start + half * 32;
                    if (q_sub + 32 <= warp_k_start) continue;
                    int row_base = half * 32;

                    float st_acc[4][4], dpt_acc[4][4];
                    #pragma unroll
                    for (int ns = 0; ns < 4; ++ns) {
                        st_acc[ns][0] = 0.0f; st_acc[ns][1] = 0.0f; st_acc[ns][2] = 0.0f; st_acc[ns][3] = 0.0f;
                        dpt_acc[ns][0] = 0.0f; dpt_acc[ns][1] = 0.0f; dpt_acc[ns][2] = 0.0f; dpt_acc[ns][3] = 0.0f;
                    }
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        int qcol = ks * 16 + ldm_k_col;
                        #pragma unroll
                        for (int ns = 0; ns < 4; ns += 2) {
                            int qr = row_base + ns * 8 + ldm_k_row;
                            int qc_sw = qcol ^ ((qr & 7) << 3);
                            unsigned int q00, q01, q10, q11;
                            ldmatrix_x4(q00, q01, q10, q11, &sQ[stage][qr][qc_sw]);
                            mma_m16n8k16_bf16(
                                st_acc[ns][0], st_acc[ns][1], st_acc[ns][2], st_acc[ns][3],
                                kreg[ks][0], kreg[ks][1], kreg[ks][2], kreg[ks][3],
                                q00, q01,
                                st_acc[ns][0], st_acc[ns][1], st_acc[ns][2], st_acc[ns][3]);
                            mma_m16n8k16_bf16(
                                st_acc[ns + 1][0], st_acc[ns + 1][1], st_acc[ns + 1][2], st_acc[ns + 1][3],
                                kreg[ks][0], kreg[ks][1], kreg[ks][2], kreg[ks][3],
                                q10, q11,
                                st_acc[ns + 1][0], st_acc[ns + 1][1], st_acc[ns + 1][2], st_acc[ns + 1][3]);

                            unsigned int d00, d01, d10, d11;
                            ldmatrix_x4(d00, d01, d10, d11, &sdO[stage][qr][qc_sw]);
                            mma_m16n8k16_bf16(
                                dpt_acc[ns][0], dpt_acc[ns][1], dpt_acc[ns][2], dpt_acc[ns][3],
                                vreg[ks][0], vreg[ks][1], vreg[ks][2], vreg[ks][3],
                                d00, d01,
                                dpt_acc[ns][0], dpt_acc[ns][1], dpt_acc[ns][2], dpt_acc[ns][3]);
                            mma_m16n8k16_bf16(
                                dpt_acc[ns + 1][0], dpt_acc[ns + 1][1], dpt_acc[ns + 1][2], dpt_acc[ns + 1][3],
                                vreg[ks][0], vreg[ks][1], vreg[ks][2], vreg[ks][3],
                                d10, d11,
                                dpt_acc[ns + 1][0], dpt_acc[ns + 1][1], dpt_acc[ns + 1][2], dpt_acc[ns + 1][3]);
                        }
                    }

                    bool unmasked = (warp_k_start + 16 <= q_sub) && (q_sub + 32 <= doc_end);
                    unsigned int pt_frag[2][4], dst_frag[2][4];
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        int n_lo = ks * 2;
                        int n_hi = n_lo + 1;
                        int q_l0 = n_lo * 8 + 2 * tin;
                        int q_l1 = q_l0 + 1;
                        int q_h0 = n_hi * 8 + 2 * tin;
                        int q_h1 = q_h0 + 1;

                        float lse_l0 = sLSE[stage][row_base + q_l0], D_l0 = sD[stage][row_base + q_l0];
                        float lse_l1 = sLSE[stage][row_base + q_l1], D_l1 = sD[stage][row_base + q_l1];
                        float lse_h0 = sLSE[stage][row_base + q_h0], D_h0 = sD[stage][row_base + q_h0];
                        float lse_h1 = sLSE[stage][row_base + q_h1], D_h1 = sD[stage][row_base + q_h1];

                        float p00, p01, p10, p11, p02, p03, p12, p13;
                        if (unmasked) {
                            p00 = fast_exp2f(st_acc[n_lo][0] * scale_log2 - lse_l0);
                            p01 = fast_exp2f(st_acc[n_lo][1] * scale_log2 - lse_l1);
                            p10 = fast_exp2f(st_acc[n_lo][2] * scale_log2 - lse_l0);
                            p11 = fast_exp2f(st_acc[n_lo][3] * scale_log2 - lse_l1);
                            p02 = fast_exp2f(st_acc[n_hi][0] * scale_log2 - lse_h0);
                            p03 = fast_exp2f(st_acc[n_hi][1] * scale_log2 - lse_h1);
                            p12 = fast_exp2f(st_acc[n_hi][2] * scale_log2 - lse_h0);
                            p13 = fast_exp2f(st_acc[n_hi][3] * scale_log2 - lse_h1);
                        } else {
                            int i_l0 = q_sub + q_l0;
                            int i_l1 = q_sub + q_l1;
                            int i_h0 = q_sub + q_h0;
                            int i_h1 = q_sub + q_h1;
                            p00 = (k0 <= i_l0 && i_l0 < doc_end) ? fast_exp2f(st_acc[n_lo][0] * scale_log2 - lse_l0) : 0.0f;
                            p01 = (k0 <= i_l1 && i_l1 < doc_end) ? fast_exp2f(st_acc[n_lo][1] * scale_log2 - lse_l1) : 0.0f;
                            p10 = (k1 <= i_l0 && i_l0 < doc_end) ? fast_exp2f(st_acc[n_lo][2] * scale_log2 - lse_l0) : 0.0f;
                            p11 = (k1 <= i_l1 && i_l1 < doc_end) ? fast_exp2f(st_acc[n_lo][3] * scale_log2 - lse_l1) : 0.0f;
                            p02 = (k0 <= i_h0 && i_h0 < doc_end) ? fast_exp2f(st_acc[n_hi][0] * scale_log2 - lse_h0) : 0.0f;
                            p03 = (k0 <= i_h1 && i_h1 < doc_end) ? fast_exp2f(st_acc[n_hi][1] * scale_log2 - lse_h1) : 0.0f;
                            p12 = (k1 <= i_h0 && i_h0 < doc_end) ? fast_exp2f(st_acc[n_hi][2] * scale_log2 - lse_h0) : 0.0f;
                            p13 = (k1 <= i_h1 && i_h1 < doc_end) ? fast_exp2f(st_acc[n_hi][3] * scale_log2 - lse_h1) : 0.0f;
                        }

                        pt_frag[ks][0] = f32x2_to_bf16x2(p00, p01);
                        pt_frag[ks][1] = f32x2_to_bf16x2(p10, p11);
                        pt_frag[ks][2] = f32x2_to_bf16x2(p02, p03);
                        pt_frag[ks][3] = f32x2_to_bf16x2(p12, p13);

                        float ds00 = p00 * (dpt_acc[n_lo][0] - D_l0) * scale;
                        float ds01 = p01 * (dpt_acc[n_lo][1] - D_l1) * scale;
                        float ds10 = p10 * (dpt_acc[n_lo][2] - D_l0) * scale;
                        float ds11 = p11 * (dpt_acc[n_lo][3] - D_l1) * scale;
                        float ds02 = p02 * (dpt_acc[n_hi][0] - D_h0) * scale;
                        float ds03 = p03 * (dpt_acc[n_hi][1] - D_h1) * scale;
                        float ds12 = p12 * (dpt_acc[n_hi][2] - D_h0) * scale;
                        float ds13 = p13 * (dpt_acc[n_hi][3] - D_h1) * scale;

                        dst_frag[ks][0] = f32x2_to_bf16x2(ds00, ds01);
                        dst_frag[ks][1] = f32x2_to_bf16x2(ds10, ds11);
                        dst_frag[ks][2] = f32x2_to_bf16x2(ds02, ds03);
                        dst_frag[ks][3] = f32x2_to_bf16x2(ds12, ds13);
                    }

                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        int qrow = row_base + ks * 16 + ldm_v_row;
                        int sw = (qrow & 7) << 3;
                        #pragma unroll
                        for (int ns = 0; ns < 8; ns += 2) {
                            int qc_sw = (ns * 8 + ldm_v_col) ^ sw;
                            unsigned int d00, d01, d10, d11;
                            ldmatrix_x4_trans(d00, d01, d10, d11, &sdO[stage][qrow][qc_sw]);
                            mma_m16n8k16_bf16(
                                dvacc[ns][0], dvacc[ns][1], dvacc[ns][2], dvacc[ns][3],
                                pt_frag[ks][0], pt_frag[ks][1], pt_frag[ks][2], pt_frag[ks][3],
                                d00, d01,
                                dvacc[ns][0], dvacc[ns][1], dvacc[ns][2], dvacc[ns][3]);
                            mma_m16n8k16_bf16(
                                dvacc[ns + 1][0], dvacc[ns + 1][1], dvacc[ns + 1][2], dvacc[ns + 1][3],
                                pt_frag[ks][0], pt_frag[ks][1], pt_frag[ks][2], pt_frag[ks][3],
                                d10, d11,
                                dvacc[ns + 1][0], dvacc[ns + 1][1], dvacc[ns + 1][2], dvacc[ns + 1][3]);

                            unsigned int q00, q01, q10, q11;
                            ldmatrix_x4_trans(q00, q01, q10, q11, &sQ[stage][qrow][qc_sw]);
                            mma_m16n8k16_bf16(
                                dkacc[ns][0], dkacc[ns][1], dkacc[ns][2], dkacc[ns][3],
                                dst_frag[ks][0], dst_frag[ks][1], dst_frag[ks][2], dst_frag[ks][3],
                                q00, q01,
                                dkacc[ns][0], dkacc[ns][1], dkacc[ns][2], dkacc[ns][3]);
                            mma_m16n8k16_bf16(
                                dkacc[ns + 1][0], dkacc[ns + 1][1], dkacc[ns + 1][2], dkacc[ns + 1][3],
                                dst_frag[ks][0], dst_frag[ks][1], dst_frag[ks][2], dst_frag[ks][3],
                                q10, q11,
                                dkacc[ns + 1][0], dkacc[ns + 1][1], dkacc[ns + 1][2], dkacc[ns + 1][3]);
                        }
                    }
                }
            }
            __syncthreads();
            stage ^= 1;
        }
    }

    if (k0 < doc_end) {
        unsigned short* dkr0 = dk + (size_t)k0 * kv_stride + kh * 64;
        unsigned short* dvr0 = dv + (size_t)k0 * kv_stride + kh * 64;
        #pragma unroll
        for (int ns = 0; ns < 8; ++ns) {
            int c = ns * 8 + 2 * tin;
            *(unsigned int*)(dkr0 + c) = f32x2_to_bf16x2(dkacc[ns][0], dkacc[ns][1]);
            *(unsigned int*)(dvr0 + c) = f32x2_to_bf16x2(dvacc[ns][0], dvacc[ns][1]);
        }
    }
    if (k1 < doc_end) {
        unsigned short* dkr1 = dk + (size_t)k1 * kv_stride + kh * 64;
        unsigned short* dvr1 = dv + (size_t)k1 * kv_stride + kh * 64;
        #pragma unroll
        for (int ns = 0; ns < 8; ++ns) {
            int c = ns * 8 + 2 * tin;
            *(unsigned int*)(dkr1 + c) = f32x2_to_bf16x2(dkacc[ns][2], dkacc[ns][3]);
            *(unsigned int*)(dvr1 + c) = f32x2_to_bf16x2(dvacc[ns][2], dvacc[ns][3]);
        }
    }
}

// 5-GEMM double-buffered FlashAttention-2 backward (dK + dV + dQ) for hd == 64.
// Bc = 128, Br = 64 (single pass!), 8 warps (256 threads), 65 KB dynamic smem,
// XOR-swizzled sK/sQ/sdO/sdS, single-barrier cp.async double-buffering,
// red.global.add.f32 into dq_accum (L2-resident 8 MB/head << 24 MiB L2).
__global__ void qwen3_fa2_bf16_hd64_bwd_fused_v2(
    float* __restrict__ dq_accum,
    unsigned short* __restrict__ dk,
    unsigned short* __restrict__ dv,
    const unsigned short* __restrict__ dout,
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const float* __restrict__ lse,
    const float* __restrict__ D_buf,
    const int* __restrict__ tile_kv_start,
    const int* __restrict__ tile_doc_end,
    int num_tiles, int H, int KV, float scale, int window_size)
{
    int tile = blockIdx.x;
    int kh = blockIdx.y;
    if (tile >= num_tiles || kh >= KV) return;

    int kv_start = tile_kv_start[tile];
    int doc_end = tile_doc_end[tile];
    int q_limit = doc_end;
    if (window_size > 0) {
        int w_lim = kv_start + 128 + window_size - 1;
        if (w_lim < q_limit) q_limit = w_lim;
    }
    int gqa_group = H / KV;
    float scale_log2 = scale * QWEN3_LOG2E;

    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int tin = lane & 3;

    // 65 KB dynamic smem layout:
    //   sK[128][64]     : 16,384 B (offset 0)
    //   sQ[2][64][64]   : 16,384 B (offset 16384)
    //   sdO[2][64][64]  : 16,384 B (offset 32768)
    //   sdS[64][128]    : 16,384 B (offset 49152)
    //   sLSE[2][64]     :    512 B (offset 65536)
    //   sD[2][64]       :    512 B (offset 66048)
    //   Total           : 66,560 B (65 KB <= 99 KB smemOptin)
    extern __shared__ unsigned char smem_raw[];
    unsigned short (*sK)[64]       = (unsigned short (*)[64])smem_raw;
    unsigned short (*sQ)[64][64]   = (unsigned short (*)[64][64])(smem_raw + 16384);
    unsigned short (*sdO)[64][64]  = (unsigned short (*)[64][64])(smem_raw + 32768);
    unsigned short (*sdS)[128]     = (unsigned short (*)[128])(smem_raw + 49152);
    float (*sLSE)[64]              = (float (*)[64])(smem_raw + 65536);
    float (*sD)[64]                = (float (*)[64])(smem_raw + 66048);

    size_t kv_stride = (size_t)KV * 64;
    size_t q_stride = (size_t)H * 64;

    // Load sK[128][64] (XOR-swizzled) once.
    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        int chunk = tid + iter * 256;
        int row = chunk >> 3;
        int col = (chunk & 7) << 3;
        int col_sw = col ^ ((row & 7) << 3);
        int g_tok = kv_start + row;
        if (g_tok < doc_end) {
            cp_async_16(&sK[row][col_sw], k + (size_t)g_tok * kv_stride + kh * 64 + col);
        } else {
            *(uint4*)(&sK[row][col_sw]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    cp_async_commit();

    // Load V[16, 64] directly into vreg[4][4].
    int k0 = kv_start + warp * 16 + group;
    int k1 = k0 + 8;
    int warp_k_start = kv_start + warp * 16;
    const unsigned short* vr0 = (k0 < doc_end) ? (v + (size_t)k0 * kv_stride + kh * 64) : 0;
    const unsigned short* vr1 = (k1 < doc_end) ? (v + (size_t)k1 * kv_stride + kh * 64) : 0;
    unsigned int vreg[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        int c0 = ks * 16 + 2 * tin;
        int c1 = c0 + 8;
        if (vr0) { vreg[ks][0] = *(const unsigned int*)(vr0 + c0); vreg[ks][2] = *(const unsigned int*)(vr0 + c1); }
        else     { vreg[ks][0] = 0u; vreg[ks][2] = 0u; }
        if (vr1) { vreg[ks][1] = *(const unsigned int*)(vr1 + c0); vreg[ks][3] = *(const unsigned int*)(vr1 + c1); }
        else     { vreg[ks][1] = 0u; vreg[ks][3] = 0u; }
    }
    cp_async_wait_all();
    __syncthreads();

    float dkacc[8][4], dvacc[8][4];
    #pragma unroll
    for (int ns = 0; ns < 8; ++ns) {
        dkacc[ns][0] = 0.0f; dkacc[ns][1] = 0.0f; dkacc[ns][2] = 0.0f; dkacc[ns][3] = 0.0f;
        dvacc[ns][0] = 0.0f; dvacc[ns][1] = 0.0f; dvacc[ns][2] = 0.0f; dvacc[ns][3] = 0.0f;
    }

    int dq_wm = warp >> 1; // 0..3 (16 Q-rows each -> 64 Q-rows)
    int dq_wn = warp & 1;  // 0..1 (32 D-cols each -> 64 D-cols)

    for (int g = 0; g < gqa_group; ++g) {
        int h = kh * gqa_group + g;

        auto load_q_stage = [&](int stg, int qs) {
            #pragma unroll
            for (int iter = 0; iter < 2; ++iter) {
                int chunk = tid + iter * 256;
                int row = chunk >> 3;
                int col = (chunk & 7) << 3;
                int col_sw = col ^ ((row & 7) << 3);
                int g_tok = qs + row;
                if (g_tok < doc_end) {
                    cp_async_16(&sQ[stg][row][col_sw], q + (size_t)g_tok * q_stride + h * 64 + col);
                    cp_async_16(&sdO[stg][row][col_sw], dout + (size_t)g_tok * q_stride + h * 64 + col);
                } else {
                    *(uint4*)(&sQ[stg][row][col_sw]) = make_uint4(0u, 0u, 0u, 0u);
                    *(uint4*)(&sdO[stg][row][col_sw]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (tid < 64) {
                int l_tok = qs + tid;
                if (l_tok < doc_end) {
                    sLSE[stg][tid] = lse[(size_t)l_tok * H + h];
                    sD[stg][tid] = D_buf[(size_t)l_tok * H + h];
                } else {
                    sLSE[stg][tid] = 0.0f;
                    sD[stg][tid] = 0.0f;
                }
            }
            cp_async_commit();
        };

        if (kv_start < q_limit) {
            load_q_stage(0, kv_start);
            cp_async_wait_all();
            __syncthreads();
        }
        int stage = 0;

        for (int q_start = kv_start; q_start < q_limit; q_start += 64) {
            int next_q = q_start + 64;
            if (next_q < q_limit) {
                load_q_stage(stage ^ 1, next_q);
            }

            // Compute S[16, 64] and dP[16, 64] in two 32-col halves (so s_acc/dp_acc stay 16 regs each!).
            int q_end_tile = q_start + 64;
            int k_local0 = warp * 16 + group;
            int k_local1 = k_local0 + 8;

            bool warp_active = (q_end_tile > warp_k_start)
                && (window_size <= 0 || q_start < warp_k_start + 15 + window_size);
            if (warp_active) {
                bool need_mask = (q_start < warp_k_start + 15) || (q_end_tile > doc_end)
                    || (window_size > 0 && q_end_tile > warp_k_start + window_size);
                #pragma unroll
                for (int qh = 0; qh < 2; ++qh) {
                    int row_base = qh * 32;
                    float s_acc[4][4], dp_acc[4][4];
                    #pragma unroll
                    for (int ns = 0; ns < 4; ++ns) {
                        s_acc[ns][0] = 0.0f; s_acc[ns][1] = 0.0f; s_acc[ns][2] = 0.0f; s_acc[ns][3] = 0.0f;
                        dp_acc[ns][0] = 0.0f; dp_acc[ns][1] = 0.0f; dp_acc[ns][2] = 0.0f; dp_acc[ns][3] = 0.0f;
                    }
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        int kr = warp * 16 + (lane & 15);
                        int kc = (ks * 16 + ((lane >> 4) << 3)) ^ ((kr & 7) << 3);
                        unsigned int ka0, ka1, ka2, ka3;
                        ldmatrix_x4(ka0, ka1, ka2, ka3, &sK[kr][kc]);

                        #pragma unroll
                        for (int ns = 0; ns < 4; ns += 2) {
                            int qrow = row_base + ns * 8 + (((lane & 16) >> 1) + (lane & 7));
                            int qcol = (ks * 16 + (lane & 8)) ^ ((qrow & 7) << 3);
                            unsigned int qb00, qb01, qb10, qb11;
                            ldmatrix_x4(qb00, qb01, qb10, qb11, &sQ[stage][qrow][qcol]);
                            mma_m16n8k16_bf16(s_acc[ns][0], s_acc[ns][1], s_acc[ns][2], s_acc[ns][3], ka0, ka1, ka2, ka3, qb00, qb01, s_acc[ns][0], s_acc[ns][1], s_acc[ns][2], s_acc[ns][3]);
                            mma_m16n8k16_bf16(s_acc[ns+1][0], s_acc[ns+1][1], s_acc[ns+1][2], s_acc[ns+1][3], ka0, ka1, ka2, ka3, qb10, qb11, s_acc[ns+1][0], s_acc[ns+1][1], s_acc[ns+1][2], s_acc[ns+1][3]);

                            unsigned int db00, db01, db10, db11;
                            ldmatrix_x4(db00, db01, db10, db11, &sdO[stage][qrow][qcol]);
                            mma_m16n8k16_bf16(dp_acc[ns][0], dp_acc[ns][1], dp_acc[ns][2], dp_acc[ns][3], vreg[ks][0], vreg[ks][1], vreg[ks][2], vreg[ks][3], db00, db01, dp_acc[ns][0], dp_acc[ns][1], dp_acc[ns][2], dp_acc[ns][3]);
                            mma_m16n8k16_bf16(dp_acc[ns+1][0], dp_acc[ns+1][1], dp_acc[ns+1][2], dp_acc[ns+1][3], vreg[ks][0], vreg[ks][1], vreg[ks][2], vreg[ks][3], db10, db11, dp_acc[ns+1][0], dp_acc[ns+1][1], dp_acc[ns+1][2], dp_acc[ns+1][3]);
                        }
                    }

                    unsigned int pt_frag[2][4], dst_frag[2][4];
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        int n_lo = ks * 2, n_hi = n_lo + 1;
                        int q_l0 = row_base + n_lo * 8 + 2 * tin, q_l1 = q_l0 + 1;
                        int q_h0 = row_base + n_hi * 8 + 2 * tin, q_h1 = q_h0 + 1;

                        float lse_l0 = sLSE[stage][q_l0], d_l0 = sD[stage][q_l0];
                        float lse_l1 = sLSE[stage][q_l1], d_l1 = sD[stage][q_l1];
                        float lse_h0 = sLSE[stage][q_h0], d_h0 = sD[stage][q_h0];
                        float lse_h1 = sLSE[stage][q_h1], d_h1 = sD[stage][q_h1];

                        float p00, p01, p10, p11, p02, p03, p12, p13;
                        if (!need_mask) {
                            p00 = fast_exp2f(s_acc[n_lo][0] * scale_log2 - lse_l0);
                            p01 = fast_exp2f(s_acc[n_lo][1] * scale_log2 - lse_l1);
                            p10 = fast_exp2f(s_acc[n_lo][2] * scale_log2 - lse_l0);
                            p11 = fast_exp2f(s_acc[n_lo][3] * scale_log2 - lse_l1);
                            p02 = fast_exp2f(s_acc[n_hi][0] * scale_log2 - lse_h0);
                            p03 = fast_exp2f(s_acc[n_hi][1] * scale_log2 - lse_h1);
                            p12 = fast_exp2f(s_acc[n_hi][2] * scale_log2 - lse_h0);
                            p13 = fast_exp2f(s_acc[n_hi][3] * scale_log2 - lse_h1);
                        } else {
                            int gq_l0 = q_start + q_l0, gq_l1 = q_start + q_l1;
                            int gq_h0 = q_start + q_h0, gq_h1 = q_start + q_h1;
                            int max_q0 = (window_size > 0 && k0 + window_size < doc_end) ? (k0 + window_size) : doc_end;
                            int max_q1 = (window_size > 0 && k1 + window_size < doc_end) ? (k1 + window_size) : doc_end;
                            p00 = (gq_l0 < max_q0 && k0 <= gq_l0) ? fast_exp2f(s_acc[n_lo][0] * scale_log2 - lse_l0) : 0.0f;
                            p01 = (gq_l1 < max_q0 && k0 <= gq_l1) ? fast_exp2f(s_acc[n_lo][1] * scale_log2 - lse_l1) : 0.0f;
                            p10 = (gq_l0 < max_q1 && k1 <= gq_l0) ? fast_exp2f(s_acc[n_lo][2] * scale_log2 - lse_l0) : 0.0f;
                            p11 = (gq_l1 < max_q1 && k1 <= gq_l1) ? fast_exp2f(s_acc[n_lo][3] * scale_log2 - lse_l1) : 0.0f;
                            p02 = (gq_h0 < max_q0 && k0 <= gq_h0) ? fast_exp2f(s_acc[n_hi][0] * scale_log2 - lse_h0) : 0.0f;
                            p03 = (gq_h1 < max_q0 && k0 <= gq_h1) ? fast_exp2f(s_acc[n_hi][1] * scale_log2 - lse_h1) : 0.0f;
                            p12 = (gq_h0 < max_q1 && k1 <= gq_h0) ? fast_exp2f(s_acc[n_hi][2] * scale_log2 - lse_h0) : 0.0f;
                            p13 = (gq_h1 < max_q1 && k1 <= gq_h1) ? fast_exp2f(s_acc[n_hi][3] * scale_log2 - lse_h1) : 0.0f;
                        }

                        float ds00 = p00 * (dp_acc[n_lo][0] - d_l0) * scale;
                        float ds01 = p01 * (dp_acc[n_lo][1] - d_l1) * scale;
                        float ds10 = p10 * (dp_acc[n_lo][2] - d_l0) * scale;
                        float ds11 = p11 * (dp_acc[n_lo][3] - d_l1) * scale;
                        float ds02 = p02 * (dp_acc[n_hi][0] - d_h0) * scale;
                        float ds03 = p03 * (dp_acc[n_hi][1] - d_h1) * scale;
                        float ds12 = p12 * (dp_acc[n_hi][2] - d_h0) * scale;
                        float ds13 = p13 * (dp_acc[n_hi][3] - d_h1) * scale;

                        pt_frag[ks][0] = f32x2_to_bf16x2(p00, p01);
                        pt_frag[ks][1] = f32x2_to_bf16x2(p10, p11);
                        pt_frag[ks][2] = f32x2_to_bf16x2(p02, p03);
                        pt_frag[ks][3] = f32x2_to_bf16x2(p12, p13);

                        dst_frag[ks][0] = f32x2_to_bf16x2(ds00, ds01);
                        dst_frag[ks][1] = f32x2_to_bf16x2(ds10, ds11);
                        dst_frag[ks][2] = f32x2_to_bf16x2(ds02, ds03);
                        dst_frag[ks][3] = f32x2_to_bf16x2(ds12, ds13);

                        // Write dS^T into XOR-swizzled sdS[64][128] (col_sw = col ^ ((row & 7) << 3)).
#if __CUDA_ARCH__ >= 900
                        int st_q = row_base + ks * 16 + ((lane & 16) >> 1) + (lane & 7);
                        int st_k = (warp * 16 + (lane & 8)) ^ ((st_q & 7) << 3);
                        stmatrix_x4_trans(&sdS[st_q][st_k], dst_frag[ks][0], dst_frag[ks][1], dst_frag[ks][2], dst_frag[ks][3]);
#else
                        sdS[q_l0][k_local0 ^ ((q_l0 & 7) << 3)] = f32_to_bf16(ds00);
                        sdS[q_l1][k_local0 ^ ((q_l1 & 7) << 3)] = f32_to_bf16(ds01);
                        sdS[q_l0][k_local1 ^ ((q_l0 & 7) << 3)] = f32_to_bf16(ds10);
                        sdS[q_l1][k_local1 ^ ((q_l1 & 7) << 3)] = f32_to_bf16(ds11);
                        sdS[q_h0][k_local0 ^ ((q_h0 & 7) << 3)] = f32_to_bf16(ds02);
                        sdS[q_h1][k_local0 ^ ((q_h1 & 7) << 3)] = f32_to_bf16(ds03);
                        sdS[q_h0][k_local1 ^ ((q_h0 & 7) << 3)] = f32_to_bf16(ds12);
                        sdS[q_h1][k_local1 ^ ((q_h1 & 7) << 3)] = f32_to_bf16(ds13);
#endif
                    }

                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        int qrow = row_base + ks * 16 + (lane & 15);
                        int sw = (qrow & 7) << 3;
                        #pragma unroll
                        for (int ns = 0; ns < 8; ns += 2) {
                            int qc_sw = (ns * 8 + ((lane >> 4) << 3)) ^ sw;
                            unsigned int d00, d01, d10, d11;
                            ldmatrix_x4_trans(d00, d01, d10, d11, &sdO[stage][qrow][qc_sw]);
                            mma_m16n8k16_bf16(dvacc[ns][0], dvacc[ns][1], dvacc[ns][2], dvacc[ns][3], pt_frag[ks][0], pt_frag[ks][1], pt_frag[ks][2], pt_frag[ks][3], d00, d01, dvacc[ns][0], dvacc[ns][1], dvacc[ns][2], dvacc[ns][3]);
                            mma_m16n8k16_bf16(dvacc[ns+1][0], dvacc[ns+1][1], dvacc[ns+1][2], dvacc[ns+1][3], pt_frag[ks][0], pt_frag[ks][1], pt_frag[ks][2], pt_frag[ks][3], d10, d11, dvacc[ns+1][0], dvacc[ns+1][1], dvacc[ns+1][2], dvacc[ns+1][3]);

                            unsigned int q00, q01, q10, q11;
                            ldmatrix_x4_trans(q00, q01, q10, q11, &sQ[stage][qrow][qc_sw]);
                            mma_m16n8k16_bf16(dkacc[ns][0], dkacc[ns][1], dkacc[ns][2], dkacc[ns][3], dst_frag[ks][0], dst_frag[ks][1], dst_frag[ks][2], dst_frag[ks][3], q00, q01, dkacc[ns][0], dkacc[ns][1], dkacc[ns][2], dkacc[ns][3]);
                            mma_m16n8k16_bf16(dkacc[ns+1][0], dkacc[ns+1][1], dkacc[ns+1][2], dkacc[ns+1][3], dst_frag[ks][0], dst_frag[ks][1], dst_frag[ks][2], dst_frag[ks][3], q10, q11, dkacc[ns+1][0], dkacc[ns+1][1], dkacc[ns+1][2], dkacc[ns+1][3]);
                        }
                    }
                }
            } else {
#if __CUDA_ARCH__ >= 900
                #pragma unroll
                for (int r = 0; r < 64; r += 16) {
                    int st_q = r + ((lane & 16) >> 1) + (lane & 7);
                    int st_k = (warp * 16 + (lane & 8)) ^ ((st_q & 7) << 3);
                    stmatrix_x4_trans(&sdS[st_q][st_k], 0u, 0u, 0u, 0u);
                }
#else
                #pragma unroll
                for (int r = 0; r < 64; r += 8) {
                    int qr = r + (tin << 1);
                    sdS[qr][k_local0 ^ ((qr & 7) << 3)] = 0;
                    sdS[qr+1][k_local0 ^ (((qr+1) & 7) << 3)] = 0;
                    sdS[qr][k_local1 ^ ((qr & 7) << 3)] = 0;
                    sdS[qr+1][k_local1 ^ (((qr+1) & 7) << 3)] = 0;
                }
#endif
            }
            __syncthreads();

            // GEMM 5: dQ_part[64, 64] = sdS[64, 128] @ sK[128, 64] (4 warps in M x 2 warps in N).
            float dq_part[4][4];
            #pragma unroll
            for (int ns = 0; ns < 4; ++ns) {
                dq_part[ns][0] = 0.0f; dq_part[ns][1] = 0.0f; dq_part[ns][2] = 0.0f; dq_part[ns][3] = 0.0f;
            }
            int dq_rbase = dq_wm * 16;
            int dq_cbase = dq_wn * 32;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int srow = dq_rbase + (lane & 15);
                int scol = (ks * 16 + ((lane >> 4) << 3)) ^ ((srow & 7) << 3);
                unsigned int a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, &sdS[srow][scol]);

                int krow = ks * 16 + (lane & 15);
                int ksw = (krow & 7) << 3;
                #pragma unroll
                for (int ns = 0; ns < 4; ns += 2) {
                    int kcol = (dq_cbase + ns * 8 + ((lane >> 4) << 3)) ^ ksw;
                    unsigned int b00, b01, b10, b11;
                    ldmatrix_x4_trans(b00, b01, b10, b11, &sK[krow][kcol]);
                    mma_m16n8k16_bf16(dq_part[ns][0], dq_part[ns][1], dq_part[ns][2], dq_part[ns][3], a0, a1, a2, a3, b00, b01, dq_part[ns][0], dq_part[ns][1], dq_part[ns][2], dq_part[ns][3]);
                    mma_m16n8k16_bf16(dq_part[ns+1][0], dq_part[ns+1][1], dq_part[ns+1][2], dq_part[ns+1][3], a0, a1, a2, a3, b10, b11, dq_part[ns+1][0], dq_part[ns+1][1], dq_part[ns+1][2], dq_part[ns+1][3]);
                }
            }

            int gq0 = q_start + dq_rbase + group;
            int gq1 = gq0 + 8;
            if (gq0 < doc_end) {
                float* dst0 = dq_accum + (size_t)gq0 * q_stride + h * 64 + dq_cbase;
                #pragma unroll
                for (int ns = 0; ns < 4; ++ns) {
                    int c = ns * 8 + 2 * tin;
                    red_add_f32x2(dst0 + c, dq_part[ns][0], dq_part[ns][1]);
                }
            }
            if (gq1 < doc_end) {
                float* dst1 = dq_accum + (size_t)gq1 * q_stride + h * 64 + dq_cbase;
                #pragma unroll
                for (int ns = 0; ns < 4; ++ns) {
                    int c = ns * 8 + 2 * tin;
                    red_add_f32x2(dst1 + c, dq_part[ns][2], dq_part[ns][3]);
                }
            }

            cp_async_wait_all();
            __syncthreads();
            stage ^= 1;
        }
    }

    if (k0 < doc_end) {
        unsigned short* dkr0 = dk + (size_t)k0 * kv_stride + kh * 64;
        unsigned short* dvr0 = dv + (size_t)k0 * kv_stride + kh * 64;
        #pragma unroll
        for (int ns = 0; ns < 8; ++ns) {
            int c = ns * 8 + 2 * tin;
            *(unsigned int*)(dkr0 + c) = f32x2_to_bf16x2(dkacc[ns][0], dkacc[ns][1]);
            *(unsigned int*)(dvr0 + c) = f32x2_to_bf16x2(dvacc[ns][0], dvacc[ns][1]);
        }
    }
    if (k1 < doc_end) {
        unsigned short* dkr1 = dk + (size_t)k1 * kv_stride + kh * 64;
        unsigned short* dvr1 = dv + (size_t)k1 * kv_stride + kh * 64;
        #pragma unroll
        for (int ns = 0; ns < 8; ++ns) {
            int c = ns * 8 + 2 * tin;
            *(unsigned int*)(dkr1 + c) = f32x2_to_bf16x2(dkacc[ns][2], dkacc[ns][3]);
            *(unsigned int*)(dvr1 + c) = f32x2_to_bf16x2(dvacc[ns][2], dvacc[ns][3]);
        }
    }
}

// --- General BF16 fallback kernels for head_dim != 64 (small unit tests) ---

__global__ void qwen3_bf16_attn_varlen_fwd_fallback(
    unsigned short* __restrict__ out,
    float* __restrict__ lse,
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const int* __restrict__ doc_start,
    int N, int H, int KV, int hd, float scale, int window_size)
{
    int tok = blockIdx.x;
    int h = blockIdx.y;
    if (tok >= N || h >= H) return;
    int tid = threadIdx.x;
    int kh = h / (H / KV);
    int s = doc_start[tok];
    if (window_size > 0 && tok - (window_size - 1) > s) s = tok - (window_size - 1);

    const unsigned short* qi = q + ((size_t)tok * H + h) * hd;
    unsigned short* oi = out + ((size_t)tok * H + h) * hd;

    __shared__ float smem[64];
    float m = -1e30f;
    float l = 0.0f;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float qreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
        qreg[kidx] = bf16_to_f32(qi[d]);
    }
    for (int j = s; j <= tok; ++j) {
        const unsigned short* kj = k + ((size_t)j * KV + kh) * hd;
        float partial = 0.0f;
        for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
            partial += qreg[kidx] * bf16_to_f32(kj[d]);
        }
        smem[tid] = partial;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) smem[tid] += smem[tid + stride];
            __syncthreads();
        }
        float score = smem[0] * scale;
        float m_new = score > m ? score : m;
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        const unsigned short* vj = v + ((size_t)j * KV + kh) * hd;
        for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
            acc[kidx] = acc[kidx] * alpha + p * bf16_to_f32(vj[d]);
        }
        m = m_new;
        __syncthreads();
    }
    float inv_l = 1.0f / l;
    for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
        oi[d] = f32_to_bf16(acc[kidx] * inv_l);
    }
    if (tid == 0) lse[(size_t)tok * H + h] = m + logf(l);
}

__global__ void qwen3_bf16_attn_varlen_bwd_dq_fallback(
    unsigned short* __restrict__ dq,
    const unsigned short* __restrict__ dout,
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const float* __restrict__ lse,
    const float* __restrict__ D_buf,
    const int* __restrict__ doc_start,
    int N, int H, int KV, int hd, float scale, int window_size)
{
    int tok = blockIdx.x;
    int h = blockIdx.y;
    if (tok >= N || h >= H) return;
    int tid = threadIdx.x;
    int kh = h / (H / KV);
    int s = doc_start[tok];
    if (window_size > 0 && tok - (window_size - 1) > s) s = tok - (window_size - 1);

    const unsigned short* qi = q + ((size_t)tok * H + h) * hd;
    const unsigned short* doi = dout + ((size_t)tok * H + h) * hd;
    unsigned short* dqi = dq + ((size_t)tok * H + h) * hd;
    float li = lse[(size_t)tok * H + h];
    float di = D_buf[(size_t)tok * H + h];

    __shared__ float smem_dot[64];
    __shared__ float smem_dp[64];
    float qreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float doreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dqacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
        qreg[kidx] = bf16_to_f32(qi[d]);
        doreg[kidx] = bf16_to_f32(doi[d]);
    }
    for (int j = s; j <= tok; ++j) {
        const unsigned short* kj = k + ((size_t)j * KV + kh) * hd;
        const unsigned short* vj = v + ((size_t)j * KV + kh) * hd;
        float pdot = 0.0f, pdp = 0.0f;
        for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
            pdot += qreg[kidx] * bf16_to_f32(kj[d]);
            pdp += doreg[kidx] * bf16_to_f32(vj[d]);
        }
        smem_dot[tid] = pdot;
        smem_dp[tid] = pdp;
        __syncthreads();
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                smem_dot[tid] += smem_dot[tid + stride];
                smem_dp[tid] += smem_dp[tid + stride];
            }
            __syncthreads();
        }
        float p = expf(smem_dot[0] * scale - li);
        float ds = p * (smem_dp[0] - di) * scale;
        for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
            dqacc[kidx] += ds * bf16_to_f32(kj[d]);
        }
        __syncthreads();
    }
    for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
        dqi[d] = f32_to_bf16(dqacc[kidx]);
    }
}

__global__ void qwen3_bf16_attn_varlen_bwd_dkv_fallback(
    unsigned short* __restrict__ dk,
    unsigned short* __restrict__ dv,
    const unsigned short* __restrict__ dout,
    const unsigned short* __restrict__ q,
    const unsigned short* __restrict__ k,
    const unsigned short* __restrict__ v,
    const float* __restrict__ lse,
    const float* __restrict__ D_buf,
    const int* __restrict__ doc_end,
    int N, int H, int KV, int hd, float scale, int window_size)
{
    int key_tok = blockIdx.x;
    int kh = blockIdx.y;
    if (key_tok >= N || kh >= KV) return;
    int tid = threadIdx.x;
    int group = H / KV;
    int e = doc_end[key_tok];
    if (window_size > 0 && key_tok + window_size < e) e = key_tok + window_size;

    const unsigned short* kj = k + ((size_t)key_tok * KV + kh) * hd;
    const unsigned short* vj = v + ((size_t)key_tok * KV + kh) * hd;
    unsigned short* dkj = dk + ((size_t)key_tok * KV + kh) * hd;
    unsigned short* dvj = dv + ((size_t)key_tok * KV + kh) * hd;

    __shared__ float smem_dot[64];
    __shared__ float smem_dp[64];
    float kreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float vreg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dkacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float dvacc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
        kreg[kidx] = bf16_to_f32(kj[d]);
        vreg[kidx] = bf16_to_f32(vj[d]);
    }
    for (int g = 0; g < group; ++g) {
        int h = kh * group + g;
        for (int i = key_tok; i < e; ++i) {
            const unsigned short* qi = q + ((size_t)i * H + h) * hd;
            const unsigned short* doi = dout + ((size_t)i * H + h) * hd;
            float li = lse[(size_t)i * H + h];
            float di = D_buf[(size_t)i * H + h];
            float pdot = 0.0f, pdp = 0.0f;
            for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
                pdot += bf16_to_f32(qi[d]) * kreg[kidx];
                pdp += bf16_to_f32(doi[d]) * vreg[kidx];
            }
            smem_dot[tid] = pdot;
            smem_dp[tid] = pdp;
            __syncthreads();
            for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
                if (tid < stride) {
                    smem_dot[tid] += smem_dot[tid + stride];
                    smem_dp[tid] += smem_dp[tid + stride];
                }
                __syncthreads();
            }
            float p = expf(smem_dot[0] * scale - li);
            float ds = p * (smem_dp[0] - di) * scale;
            for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
                dkacc[kidx] += ds * bf16_to_f32(qi[d]);
                dvacc[kidx] += p * bf16_to_f32(doi[d]);
            }
            __syncthreads();
        }
    }
    for (int kidx = 0, d = tid; d < hd; d += blockDim.x, ++kidx) {
        dkj[d] = f32_to_bf16(dkacc[kidx]);
        dvj[d] = f32_to_bf16(dvacc[kidx]);
    }
}

} // extern "C"
`
