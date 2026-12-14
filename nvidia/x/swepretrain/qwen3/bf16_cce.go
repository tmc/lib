package qwen3

// bf16CCEKernelSource contains zero-atomic fused LM head + Cross-Entropy
// kernels (Apple Cut Cross-Entropy style, D == 512) that never materialize
// [N, V] logits or dlogits in global memory.
//
// Two kernels cover the entire LM head + CE forward and backward pass:
//  1. qwen3_bf16_cce_fwd_lse_dh: single-pass distributed online softmax
//     computing LSE[N], scalar loss, and gh[N, 512] in 2 GEMMs with zero
//     logit DRAM traffic and zero global atomics on gh.
//  2. qwen3_bf16_cce_bwd_dw: vocab-tiled gW[V, 512] += dL @ h in 2 GEMMs
//     with zero logit DRAM traffic and zero global atomics on gW.
//
// Both kernels use BM/BN = 64, 8 warps (block = 256, 2 m16 tiles/warp for 2x
// ldmatrix reuse in Stage 1 and Stage 3, 254-255 regs, 0 B spills), 96 KB
// dynamic shared memory, single-barrier cp.async double-buffering, padded
// BF16 sP[64][68], and coalesced lse/wMask/tgt loads in bwd_dw.
const bf16CCEKernelSource = `
// Profile-driven CCE V6 (targeting limiter #88: mio_throttle 19%, long_scoreboard 19%, barrier 15%, 50% gld eff):
// - block = 256 (8 warps: 2 in M/V x 4 in D/N, max 255 regs/thread -> 0 spills!)
// - Each warp owns 32 rows x 128 D-cols (2 m16 tiles!) -> 2x ldmatrix reuse in Stage 1 AND Stage 3!
// - 32 MMAs per cp.async stage (2x overlap to hide L2 latency, matching fa2_fwd's 80 TF/s!)
// - Coalesced tid<64 load of lse/wMask/tgt in bwd_dw (100% global load efficiency!).
// - Dynamic smem: 99,328 B (97 KB <= 101,376 B smemOptin).
extern "C" {

__device__ __forceinline__ float qwen3_cce_fast_rcp_ftz(float x) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ void qwen3_cce_cp_async_wait_1() {
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
}

__global__ void __launch_bounds__(256, 1) qwen3_bf16_cce_fwd_lse_dh(
    double* __restrict__ loss_out,
    float* __restrict__ lse_out,
    unsigned short* __restrict__ gh,
    const unsigned short* __restrict__ h,
    const unsigned short* __restrict__ W,
    const int* __restrict__ tgt,
    const float* __restrict__ wMask,
    int N, int V, float invN)
{
    int m_block = blockIdx.x * 64;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int tin = lane & 3;
    int wm = warp >> 2; // 0..1 (32 rows each -> 64 rows!)
    int wd = warp & 3;  // 0..3 (128 D-cols in gh; 16 N-cols in S)

    extern __shared__ unsigned char smem_raw[];
    unsigned short (*sH)[512] = (unsigned short (*)[512])smem_raw;                     // 64 KB
    unsigned short (*sW_k)[64][128] = (unsigned short (*)[64][128])(smem_raw + 65536); // 32 KB
    unsigned short (*sW_d)[16][512] = (unsigned short (*)[16][512])(smem_raw + 65536); // 32 KB
    unsigned short (*sP)[68] = (unsigned short (*)[68])(smem_raw + 65536);             // 8.7 KB
    float (*sRed)[4]  = (float (*)[4])(smem_raw + 65536 + 8704);                       // 1 KB
    float (*sRed2)[4] = (float (*)[4])(smem_raw + 65536 + 9728);                       // 1 KB

    // Load H[m_block:+64, 0:512] into XOR-swizzled sH once (4096 uint4 / 256 = 16/thread).
    #pragma unroll
    for (int iter = 0; iter < 16; ++iter) {
        int chunk = tid + iter * 256;
        int row = chunk >> 6;
        int col = (chunk & 63) << 3;
        int col_sw = col ^ ((row & 7) << 3);
        int g_row = m_block + row;
        if (g_row < N) cp_async_16(&sH[row][col_sw], h + (size_t)g_row * 512 + col);
        else *(uint4*)(&sH[row][col_sw]) = make_uint4(0u, 0u, 0u, 0u);
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    // 2 m16 tiles per warp -> 32 rows x 128 D-cols = 128 FP32 regs!
    float gh_acc[2][16][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        #pragma unroll
        for (int ns = 0; ns < 16; ++ns) {
            gh_acc[mi][ns][0] = 0.0f; gh_acc[mi][ns][1] = 0.0f;
            gh_acc[mi][ns][2] = 0.0f; gh_acc[mi][ns][3] = 0.0f;
        }
    }

    float m0[2] = {-1e30f, -1e30f}, m1[2] = {-1e30f, -1e30f};
    float l0[2] = {0.0f, 0.0f},     l1[2] = {0.0f, 0.0f};

    int m_base = wm * 32;

    auto load_wk = [&](int stg, int v_s, int k_b) {
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int chunk = tid + iter * 256;
            int row = chunk >> 4;        // 0..63
            int col = (chunk & 15) << 3; // 0..120
            int col_sw = col ^ ((row & 7) << 3);
            int g_v = v_s + row;
            if (g_v < V) cp_async_16(&sW_k[stg][row][col_sw], W + (size_t)g_v * 512 + k_b + col);
            else *(uint4*)(&sW_k[stg][row][col_sw]) = make_uint4(0u, 0u, 0u, 0u);
        }
        cp_async_commit();
    };

    auto load_wd = [&](int stg, int v_s) {
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int chunk = tid + iter * 256;
            int row = chunk >> 6;        // 0..15
            int col = (chunk & 63) << 3; // 0..504
            int col_sw = col ^ ((row & 7) << 3);
            int g_v = v_s + row;
            if (g_v < V) cp_async_16(&sW_d[stg][row][col_sw], W + (size_t)g_v * 512 + col);
            else *(uint4*)(&sW_d[stg][row][col_sw]) = make_uint4(0u, 0u, 0u, 0u);
        }
        cp_async_commit();
    };

    for (int v_start = 0; v_start < V; v_start += 64) {
        // Stage 1: S[64, 64] = sH[64, 512] @ sW_k^T (32 MMAs/warp per ki, 2x B reuse!)
        float s_acc[2][2][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            s_acc[mi][0][0] = 0.0f; s_acc[mi][0][1] = 0.0f; s_acc[mi][0][2] = 0.0f; s_acc[mi][0][3] = 0.0f;
            s_acc[mi][1][0] = 0.0f; s_acc[mi][1][1] = 0.0f; s_acc[mi][1][2] = 0.0f; s_acc[mi][1][3] = 0.0f;
        }

        load_wk(0, v_start, 0);
        load_wk(1, v_start, 128);
        qwen3_cce_cp_async_wait_1();
        __syncthreads();
        int stg = 0;
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            int k_base = ki * 128;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int wrow = wd * 16 + (((lane & 16) >> 1) + (lane & 7));
                int wcol = (ks * 16 + (lane & 8)) ^ ((wrow & 7) << 3);
                unsigned int b00, b01, b10, b11;
                ldmatrix_x4(b00, b01, b10, b11, &sW_k[stg][wrow][wcol]);

                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    int hrow = m_base + mi * 16 + (lane & 15);
                    int hcol = (k_base + ks * 16 + ((lane >> 4) << 3)) ^ ((hrow & 7) << 3);
                    unsigned int a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &sH[hrow][hcol]);
                    mma_m16n8k16_bf16(s_acc[mi][0][0], s_acc[mi][0][1], s_acc[mi][0][2], s_acc[mi][0][3], a0, a1, a2, a3, b00, b01, s_acc[mi][0][0], s_acc[mi][0][1], s_acc[mi][0][2], s_acc[mi][0][3]);
                    mma_m16n8k16_bf16(s_acc[mi][1][0], s_acc[mi][1][1], s_acc[mi][1][2], s_acc[mi][1][3], a0, a1, a2, a3, b10, b11, s_acc[mi][1][0], s_acc[mi][1][1], s_acc[mi][1][2], s_acc[mi][1][3]);
                }
            }
            if (ki + 2 < 4) {
                __syncthreads();
                load_wk(stg, v_start, (ki + 2) * 128);
                qwen3_cce_cp_async_wait_1();
                __syncthreads();
            } else if (ki + 1 < 4) {
                cp_async_wait_all();
                __syncthreads();
            } else {
                __syncthreads();
            }
            stg ^= 1;
        }

        // Stage 2: Distributed online softmax for both m16 tiles.
        int v_rem = V - v_start;
        int c_lo = wd * 16 + 2 * tin;
        int c_hi = c_lo + 8;

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r0 = m_base + mi * 16 + group;
            int r1 = r0 + 8;
            float s00 = (c_lo < v_rem)     ? (s_acc[mi][0][0] * QWEN3_LOG2E) : -1e30f;
            float s01 = (c_lo + 1 < v_rem) ? (s_acc[mi][0][1] * QWEN3_LOG2E) : -1e30f;
            float s10 = (c_lo < v_rem)     ? (s_acc[mi][0][2] * QWEN3_LOG2E) : -1e30f;
            float s11 = (c_lo + 1 < v_rem) ? (s_acc[mi][0][3] * QWEN3_LOG2E) : -1e30f;
            float s02 = (c_hi < v_rem)     ? (s_acc[mi][1][0] * QWEN3_LOG2E) : -1e30f;
            float s03 = (c_hi + 1 < v_rem) ? (s_acc[mi][1][1] * QWEN3_LOG2E) : -1e30f;
            float s12 = (c_hi < v_rem)     ? (s_acc[mi][1][2] * QWEN3_LOG2E) : -1e30f;
            float s13 = (c_hi + 1 < v_rem) ? (s_acc[mi][1][3] * QWEN3_LOG2E) : -1e30f;
            float rm0 = fmaxf(fmaxf(s00, s01), fmaxf(s02, s03));
            float rm1 = fmaxf(fmaxf(s10, s11), fmaxf(s12, s13));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 1));
            rm0 = fmaxf(rm0, __shfl_xor_sync(0xffffffffu, rm0, 2));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 1));
            rm1 = fmaxf(rm1, __shfl_xor_sync(0xffffffffu, rm1, 2));
            if (tin == 0) { sRed[r0][wd] = rm0; sRed[r1][wd] = rm1; }
        }
        __syncthreads();

        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r0 = m_base + mi * 16 + group;
            int r1 = r0 + 8;
            float gm0 = fmaxf(fmaxf(sRed[r0][0], sRed[r0][1]), fmaxf(sRed[r0][2], sRed[r0][3]));
            float gm1 = fmaxf(fmaxf(sRed[r1][0], sRed[r1][1]), fmaxf(sRed[r1][2], sRed[r1][3]));
            float m0_new = fmaxf(m0[mi], gm0);
            float m1_new = fmaxf(m1[mi], gm1);
            float a0 = (m0_new > m0[mi]) ? fast_exp2f(m0[mi] - m0_new) : 1.0f;
            float a1 = (m1_new > m1[mi]) ? fast_exp2f(m1[mi] - m1_new) : 1.0f;
            if (a0 != 1.0f) {
                #pragma unroll
                for (int ns = 0; ns < 16; ++ns) {
                    gh_acc[mi][ns][0] *= a0; gh_acc[mi][ns][1] *= a0;
                }
            }
            if (a1 != 1.0f) {
                #pragma unroll
                for (int ns = 0; ns < 16; ++ns) {
                    gh_acc[mi][ns][2] *= a1; gh_acc[mi][ns][3] *= a1;
                }
            }
            l0[mi] *= a0; l1[mi] *= a1;
            m0[mi] = m0_new; m1[mi] = m1_new;

            float p00 = (c_lo < v_rem)     ? fast_exp2f(s_acc[mi][0][0] * QWEN3_LOG2E - m0_new) : 0.0f;
            float p01 = (c_lo + 1 < v_rem) ? fast_exp2f(s_acc[mi][0][1] * QWEN3_LOG2E - m0_new) : 0.0f;
            float p10 = (c_lo < v_rem)     ? fast_exp2f(s_acc[mi][0][2] * QWEN3_LOG2E - m1_new) : 0.0f;
            float p11 = (c_lo + 1 < v_rem) ? fast_exp2f(s_acc[mi][0][3] * QWEN3_LOG2E - m1_new) : 0.0f;
            float p02 = (c_hi < v_rem)     ? fast_exp2f(s_acc[mi][1][0] * QWEN3_LOG2E - m0_new) : 0.0f;
            float p03 = (c_hi + 1 < v_rem) ? fast_exp2f(s_acc[mi][1][1] * QWEN3_LOG2E - m0_new) : 0.0f;
            float p12 = (c_hi < v_rem)     ? fast_exp2f(s_acc[mi][1][2] * QWEN3_LOG2E - m1_new) : 0.0f;
            float p13 = (c_hi + 1 < v_rem) ? fast_exp2f(s_acc[mi][1][3] * QWEN3_LOG2E - m1_new) : 0.0f;

            *(unsigned int*)(&sP[r0][c_lo]) = f32x2_to_bf16x2(p00, p01);
            *(unsigned int*)(&sP[r1][c_lo]) = f32x2_to_bf16x2(p10, p11);
            *(unsigned int*)(&sP[r0][c_hi]) = f32x2_to_bf16x2(p02, p03);
            *(unsigned int*)(&sP[r1][c_hi]) = f32x2_to_bf16x2(p12, p13);

            float ps0 = (p00 + p01) + (p02 + p03);
            float ps1 = (p10 + p11) + (p12 + p13);
            ps0 += __shfl_xor_sync(0xffffffffu, ps0, 1); ps0 += __shfl_xor_sync(0xffffffffu, ps0, 2);
            ps1 += __shfl_xor_sync(0xffffffffu, ps1, 1); ps1 += __shfl_xor_sync(0xffffffffu, ps1, 2);
            if (tin == 0) { sRed2[r0][wd] = ps0; sRed2[r1][wd] = ps1; }
        }
        __syncthreads();

        unsigned int p_frag[2][4][4];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r0 = m_base + mi * 16 + group;
            int r1 = r0 + 8;
            l0[mi] += (sRed2[r0][0] + sRed2[r0][1]) + (sRed2[r0][2] + sRed2[r0][3]);
            l1[mi] += (sRed2[r1][0] + sRed2[r1][1]) + (sRed2[r1][2] + sRed2[r1][3]);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int c0 = ks * 16 + 2 * tin;
                int c1 = c0 + 8;
                p_frag[mi][ks][0] = *(const unsigned int*)(&sP[r0][c0]);
                p_frag[mi][ks][1] = *(const unsigned int*)(&sP[r1][c0]);
                p_frag[mi][ks][2] = *(const unsigned int*)(&sP[r0][c1]);
                p_frag[mi][ks][3] = *(const unsigned int*)(&sP[r1][c1]);
            }
        }
        __syncthreads();

        // Stage 3: gh_acc[2][16][4] += p_frag @ sW_d (32 MMAs/warp per ks, 2x B reuse!)
        load_wd(0, v_start);
        load_wd(1, v_start + 16);
        qwen3_cce_cp_async_wait_1();
        __syncthreads();
        stg = 0;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int d_base = wd * 128;
            int wrow = (lane & 15);
            int sw = (wrow & 7) << 3;
            #pragma unroll
            for (int ns = 0; ns < 16; ns += 2) {
                int wcol = (d_base + ns * 8 + ((lane >> 4) << 3)) ^ sw;
                unsigned int w00, w01, w10, w11;
                ldmatrix_x4_trans(w00, w01, w10, w11, &sW_d[stg][wrow][wcol]);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_bf16(gh_acc[mi][ns][0], gh_acc[mi][ns][1], gh_acc[mi][ns][2], gh_acc[mi][ns][3], p_frag[mi][ks][0], p_frag[mi][ks][1], p_frag[mi][ks][2], p_frag[mi][ks][3], w00, w01, gh_acc[mi][ns][0], gh_acc[mi][ns][1], gh_acc[mi][ns][2], gh_acc[mi][ns][3]);
                    mma_m16n8k16_bf16(gh_acc[mi][ns+1][0], gh_acc[mi][ns+1][1], gh_acc[mi][ns+1][2], gh_acc[mi][ns+1][3], p_frag[mi][ks][0], p_frag[mi][ks][1], p_frag[mi][ks][2], p_frag[mi][ks][3], w10, w11, gh_acc[mi][ns+1][0], gh_acc[mi][ns+1][1], gh_acc[mi][ns+1][2], gh_acc[mi][ns+1][3]);
                }
            }
            if (ks + 2 < 4) {
                __syncthreads();
                load_wd(stg, v_start + (ks + 2) * 16);
                qwen3_cce_cp_async_wait_1();
                __syncthreads();
            } else if (ks + 1 < 4) {
                cp_async_wait_all();
                __syncthreads();
            } else {
                __syncthreads();
            }
            stg ^= 1;
        }
    }

    int d_base = wd * 128;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = m_base + mi * 16 + group;
        int r1 = r0 + 8;
        int gr0 = m_block + r0, gr1 = m_block + r1;
        float inv_l0 = (l0[mi] > 0.0f) ? qwen3_cce_fast_rcp_ftz(l0[mi]) : 0.0f;
        float inv_l1 = (l1[mi] > 0.0f) ? qwen3_cce_fast_rcp_ftz(l1[mi]) : 0.0f;
        int t0 = (gr0 < N) ? tgt[gr0] : 0; if (t0 < 0 || t0 >= V) t0 = 0;
        int t1 = (gr1 < N) ? tgt[gr1] : 0; if (t1 < 0 || t1 >= V) t1 = 0;
        float wm0 = (gr0 < N) ? (wMask[gr0] * invN) : 0.0f;
        float wm1 = (gr1 < N) ? (wMask[gr1] * invN) : 0.0f;
        float dot0 = 0.0f, dot1 = 0.0f;
        if (gr0 < N) {
            unsigned short* dst0 = gh + (size_t)gr0 * 512 + d_base;
            const unsigned short* wt0 = W + (size_t)t0 * 512 + d_base;
            const unsigned short* hr0 = h + (size_t)gr0 * 512 + d_base;
            #pragma unroll
            for (int ns = 0; ns < 16; ++ns) {
                int c = ns * 8 + 2 * tin;
                float w0a = bf16_to_f32(wt0[c]), w0b = bf16_to_f32(wt0[c + 1]);
                dot0 += bf16_to_f32(hr0[c]) * w0a + bf16_to_f32(hr0[c + 1]) * w0b;
                *(unsigned int*)(dst0 + c) = f32x2_to_bf16x2((gh_acc[mi][ns][0] * inv_l0 - w0a) * wm0, (gh_acc[mi][ns][1] * inv_l0 - w0b) * wm0);
            }
        }
        if (gr1 < N) {
            unsigned short* dst1 = gh + (size_t)gr1 * 512 + d_base;
            const unsigned short* wt1 = W + (size_t)t1 * 512 + d_base;
            const unsigned short* hr1 = h + (size_t)gr1 * 512 + d_base;
            #pragma unroll
            for (int ns = 0; ns < 16; ++ns) {
                int c = ns * 8 + 2 * tin;
                float w1a = bf16_to_f32(wt1[c]), w1b = bf16_to_f32(wt1[c + 1]);
                dot1 += bf16_to_f32(hr1[c]) * w1a + bf16_to_f32(hr1[c + 1]) * w1b;
                *(unsigned int*)(dst1 + c) = f32x2_to_bf16x2((gh_acc[mi][ns][2] * inv_l1 - w1a) * wm1, (gh_acc[mi][ns][3] * inv_l1 - w1b) * wm1);
            }
        }
        dot0 += __shfl_xor_sync(0xffffffffu, dot0, 1); dot0 += __shfl_xor_sync(0xffffffffu, dot0, 2);
        dot1 += __shfl_xor_sync(0xffffffffu, dot1, 1); dot1 += __shfl_xor_sync(0xffffffffu, dot1, 2);
        if (tin == 0) {
            sRed[r0][wd] = dot0; sRed[r1][wd] = dot1;
            if (wd == 0) {
                if (gr0 < N) lse_out[gr0] = (m0[mi] + log2f(l0[mi])) * QWEN3_LN2;
                if (gr1 < N) lse_out[gr1] = (m1[mi] + log2f(l1[mi])) * QWEN3_LN2;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        double blk_loss = 0.0;
        for (int r = 0; r < 64; ++r) {
            int gr = m_block + r;
            if (gr < N && wMask[gr] > 0.0f) {
                float d = sRed[r][0] + sRed[r][1] + sRed[r][2] + sRed[r][3];
                blk_loss += (double)(lse_out[gr] - d) * (double)wMask[gr];
            }
        }
        if (blk_loss != 0.0) atomicAdd(loss_out, blk_loss);
    }
}

__global__ void __launch_bounds__(256, 1) qwen3_bf16_cce_bwd_dw(
    float* __restrict__ gW,
    const unsigned short* __restrict__ W,
    const unsigned short* __restrict__ h,
    const float* __restrict__ lse,
    const int* __restrict__ tgt,
    const float* __restrict__ wMask,
    int N, int V, float invN)
{
    int v_block = blockIdx.x * 64;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    int group = lane >> 2;
    int tin = lane & 3;
    int wv = warp >> 2; // 0..1 (32 vocab rows each -> 64 rows!)
    int wd = warp & 3;  // 0..3 (128 D-cols in gW; 16 M-cols in S)

    extern __shared__ unsigned char smem_raw[];
    unsigned short (*sW)[512] = (unsigned short (*)[512])smem_raw;                     // 64 KB
    unsigned short (*sH_k)[64][128] = (unsigned short (*)[64][128])(smem_raw + 65536); // 32 KB
    unsigned short (*sH_d)[16][512] = (unsigned short (*)[16][512])(smem_raw + 65536); // 32 KB
    unsigned short (*sP)[68] = (unsigned short (*)[68])(smem_raw + 65536);             // 8.7 KB
    float* sLSE = (float*)(smem_raw + 65536 + 8704);                                   // 256 B
    float* sWM  = (float*)(smem_raw + 65536 + 8960);                                   // 256 B
    int*   sTgt = (int*)(smem_raw + 65536 + 9216);                                     // 256 B

    #pragma unroll
    for (int iter = 0; iter < 16; ++iter) {
        int chunk = tid + iter * 256;
        int row = chunk >> 6;
        int col = (chunk & 63) << 3;
        int col_sw = col ^ ((row & 7) << 3);
        int g_v = v_block + row;
        if (g_v < V) cp_async_16(&sW[row][col_sw], W + (size_t)g_v * 512 + col);
        else *(uint4*)(&sW[row][col_sw]) = make_uint4(0u, 0u, 0u, 0u);
    }
    cp_async_commit();
    cp_async_wait_all();
    __syncthreads();

    float gw_acc[2][16][4];
    #pragma unroll
    for (int vi = 0; vi < 2; ++vi) {
        #pragma unroll
        for (int ns = 0; ns < 16; ++ns) {
            gw_acc[vi][ns][0] = 0.0f; gw_acc[vi][ns][1] = 0.0f;
            gw_acc[vi][ns][2] = 0.0f; gw_acc[vi][ns][3] = 0.0f;
        }
    }

    int v_base = wv * 32;

    auto load_hk = [&](int stg, int m_s, int k_b) {
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int chunk = tid + iter * 256;
            int row = chunk >> 4;
            int col = (chunk & 15) << 3;
            int col_sw = col ^ ((row & 7) << 3);
            int g_m = m_s + row;
            if (g_m < N) cp_async_16(&sH_k[stg][row][col_sw], h + (size_t)g_m * 512 + k_b + col);
            else *(uint4*)(&sH_k[stg][row][col_sw]) = make_uint4(0u, 0u, 0u, 0u);
        }
        cp_async_commit();
    };

    auto load_hd = [&](int stg, int m_s) {
        #pragma unroll
        for (int iter = 0; iter < 4; ++iter) {
            int chunk = tid + iter * 256;
            int row = chunk >> 6;
            int col = (chunk & 63) << 3;
            int col_sw = col ^ ((row & 7) << 3);
            int g_m = m_s + row;
            if (g_m < N) cp_async_16(&sH_d[stg][row][col_sw], h + (size_t)g_m * 512 + col);
            else *(uint4*)(&sH_d[stg][row][col_sw]) = make_uint4(0u, 0u, 0u, 0u);
        }
        cp_async_commit();
    };

    for (int m_start = 0; m_start < N; m_start += 64) {
        // Stage 1: S[64, 64] = sW[64, 512] @ sH_k^T (32 MMAs/warp per ki, 2x B reuse!)
        float s_acc[2][2][4];
        #pragma unroll
        for (int vi = 0; vi < 2; ++vi) {
            s_acc[vi][0][0] = 0.0f; s_acc[vi][0][1] = 0.0f; s_acc[vi][0][2] = 0.0f; s_acc[vi][0][3] = 0.0f;
            s_acc[vi][1][0] = 0.0f; s_acc[vi][1][1] = 0.0f; s_acc[vi][1][2] = 0.0f; s_acc[vi][1][3] = 0.0f;
        }

        load_hk(0, m_start, 0);
        load_hk(1, m_start, 128);
        qwen3_cce_cp_async_wait_1();
        __syncthreads();
        int stg = 0;
        #pragma unroll
        for (int ki = 0; ki < 4; ++ki) {
            int k_base = ki * 128;
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int hrow = wd * 16 + (((lane & 16) >> 1) + (lane & 7));
                int hcol = (ks * 16 + (lane & 8)) ^ ((hrow & 7) << 3);
                unsigned int b00, b01, b10, b11;
                ldmatrix_x4(b00, b01, b10, b11, &sH_k[stg][hrow][hcol]);

                #pragma unroll
                for (int vi = 0; vi < 2; ++vi) {
                    int wrow = v_base + vi * 16 + (lane & 15);
                    int wcol = (k_base + ks * 16 + ((lane >> 4) << 3)) ^ ((wrow & 7) << 3);
                    unsigned int a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &sW[wrow][wcol]);
                    mma_m16n8k16_bf16(s_acc[vi][0][0], s_acc[vi][0][1], s_acc[vi][0][2], s_acc[vi][0][3], a0, a1, a2, a3, b00, b01, s_acc[vi][0][0], s_acc[vi][0][1], s_acc[vi][0][2], s_acc[vi][0][3]);
                    mma_m16n8k16_bf16(s_acc[vi][1][0], s_acc[vi][1][1], s_acc[vi][1][2], s_acc[vi][1][3], a0, a1, a2, a3, b10, b11, s_acc[vi][1][0], s_acc[vi][1][1], s_acc[vi][1][2], s_acc[vi][1][3]);
                }
            }
            if (ki + 2 < 4) {
                __syncthreads();
                load_hk(stg, m_start, (ki + 2) * 128);
                qwen3_cce_cp_async_wait_1();
                __syncthreads();
            } else if (ki + 1 < 4) {
                cp_async_wait_all();
                __syncthreads();
            } else {
                __syncthreads();
            }
            stg ^= 1;
        }

        // Coalesced load of lse/wMask/tgt (100% global load efficiency!).
        if (tid < 64) {
            int gm = m_start + tid;
            sLSE[tid] = (gm < N) ? (lse[gm] * QWEN3_LOG2E) : 0.0f;
            sWM[tid]  = (gm < N) ? wMask[gm] : 0.0f;
            sTgt[tid] = (gm < N) ? tgt[gm] : -1;
        }
        __syncthreads();

        #pragma unroll
        for (int vi = 0; vi < 2; ++vi) {
            int r0 = v_base + vi * 16 + group;
            int r1 = r0 + 8;
            int gv0 = v_block + r0, gv1 = v_block + r1;
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int c = wd * 16 + p * 8 + 2 * tin;
                float lse0 = sLSE[c], lse1 = sLSE[c + 1];
                float wm0  = sWM[c],  wm1  = sWM[c + 1];
                int t0 = sTgt[c], t1 = sTgt[c + 1];
                float d00 = wm0 * (fast_exp2f(s_acc[vi][p][0] * QWEN3_LOG2E - lse0) - (gv0 == t0 ? 1.0f : 0.0f));
                float d01 = wm1 * (fast_exp2f(s_acc[vi][p][1] * QWEN3_LOG2E - lse1) - (gv0 == t1 ? 1.0f : 0.0f));
                float d10 = wm0 * (fast_exp2f(s_acc[vi][p][2] * QWEN3_LOG2E - lse0) - (gv1 == t0 ? 1.0f : 0.0f));
                float d11 = wm1 * (fast_exp2f(s_acc[vi][p][3] * QWEN3_LOG2E - lse1) - (gv1 == t1 ? 1.0f : 0.0f));
                *(unsigned int*)(&sP[r0][c]) = f32x2_to_bf16x2(d00, d01);
                *(unsigned int*)(&sP[r1][c]) = f32x2_to_bf16x2(d10, d11);
            }
        }
        __syncthreads();

        unsigned int dl_frag[2][4][4];
        #pragma unroll
        for (int vi = 0; vi < 2; ++vi) {
            int r0 = v_base + vi * 16 + group;
            int r1 = r0 + 8;
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                int col0 = ks * 16 + 2 * tin;
                int col1 = col0 + 8;
                dl_frag[vi][ks][0] = *(const unsigned int*)(&sP[r0][col0]);
                dl_frag[vi][ks][1] = *(const unsigned int*)(&sP[r1][col0]);
                dl_frag[vi][ks][2] = *(const unsigned int*)(&sP[r0][col1]);
                dl_frag[vi][ks][3] = *(const unsigned int*)(&sP[r1][col1]);
            }
        }
        __syncthreads();

        // Stage 3: gw_acc[2][16][4] += dl_frag @ sH_d (32 MMAs/warp per ks, 2x B reuse!)
        load_hd(0, m_start);
        load_hd(1, m_start + 16);
        qwen3_cce_cp_async_wait_1();
        __syncthreads();
        stg = 0;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            int d_base = wd * 128;
            int hrow = (lane & 15);
            int sw = (hrow & 7) << 3;
            #pragma unroll
            for (int ns = 0; ns < 16; ns += 2) {
                int hcol = (d_base + ns * 8 + ((lane >> 4) << 3)) ^ sw;
                unsigned int h00, h01, h10, h11;
                ldmatrix_x4_trans(h00, h01, h10, h11, &sH_d[stg][hrow][hcol]);
                #pragma unroll
                for (int vi = 0; vi < 2; ++vi) {
                    mma_m16n8k16_bf16(gw_acc[vi][ns][0], gw_acc[vi][ns][1], gw_acc[vi][ns][2], gw_acc[vi][ns][3], dl_frag[vi][ks][0], dl_frag[vi][ks][1], dl_frag[vi][ks][2], dl_frag[vi][ks][3], h00, h01, gw_acc[vi][ns][0], gw_acc[vi][ns][1], gw_acc[vi][ns][2], gw_acc[vi][ns][3]);
                    mma_m16n8k16_bf16(gw_acc[vi][ns+1][0], gw_acc[vi][ns+1][1], gw_acc[vi][ns+1][2], gw_acc[vi][ns+1][3], dl_frag[vi][ks][0], dl_frag[vi][ks][1], dl_frag[vi][ks][2], dl_frag[vi][ks][3], h10, h11, gw_acc[vi][ns+1][0], gw_acc[vi][ns+1][1], gw_acc[vi][ns+1][2], gw_acc[vi][ns+1][3]);
                }
            }
            if (ks + 2 < 4) {
                __syncthreads();
                load_hd(stg, m_start + (ks + 2) * 16);
                qwen3_cce_cp_async_wait_1();
                __syncthreads();
            } else if (ks + 1 < 4) {
                cp_async_wait_all();
                __syncthreads();
            } else {
                __syncthreads();
            }
            stg ^= 1;
        }
    }

    int d_base = wd * 128;
    #pragma unroll
    for (int vi = 0; vi < 2; ++vi) {
        int r0 = v_base + vi * 16 + group;
        int r1 = r0 + 8;
        int gv0 = v_block + r0, gv1 = v_block + r1;
        if (gv0 < V) {
            float* dst0 = gW + (size_t)gv0 * 512 + d_base;
            #pragma unroll
            for (int ns = 0; ns < 16; ++ns) {
                int c = ns * 8 + 2 * tin;
                dst0[c]     += gw_acc[vi][ns][0] * invN;
                dst0[c + 1] += gw_acc[vi][ns][1] * invN;
            }
        }
        if (gv1 < V) {
            float* dst1 = gW + (size_t)gv1 * 512 + d_base;
            #pragma unroll
            for (int ns = 0; ns < 16; ++ns) {
                int c = ns * 8 + 2 * tin;
                dst1[c]     += gw_acc[vi][ns][2] * invN;
                dst1[c + 1] += gw_acc[vi][ns][3] * invN;
            }
        }
    }
}

} // extern "C"

`
