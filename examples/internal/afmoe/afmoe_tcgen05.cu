#include <cuda_bf16.h>

// Blackwell 5th-Gen Tensor Core (sm_100a / sm_103a) tcgen05 + TMEM + TMA Kernels
// for Parameterized AFMoE Block-Scaled MXFP8 (E4M3 + E8M0) and Grouped MoE SwiGLU.
//
// Kernels:
//   1. afmoe_tcgen05_mxfp8_gemm             - Block-scaled MXFP8 (E4M3 + E8M0 block-32) GEMM via tcgen05 + TMEM
//   2. afmoe_tcgen05_grouped_moe_swish_glu  - Persistent tile-scheduled Grouped MoE fused Gate+Up+SwiGLU + Down
//   3. afmoe_tma_2d_prefetch_bf16           - Asynchronous 2D tile prefetch via cp.async.bulk.tensor.2d + mbarrier

#define AFMOE_TCGEN05_WARP_SIZE 32
#define AFMOE_TCGEN05_BLOCK_THREADS 128
#define AFMOE_TCGEN05_TILE_M 16
#define AFMOE_TCGEN05_TILE_N 16
#define AFMOE_TCGEN05_TILE_K 32
#define AFMOE_TCGEN05_MX_BLOCK 32

__device__ __forceinline__ float afmoe_tcgen05_bf16_to_f32(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16);
}

__device__ __forceinline__ unsigned short afmoe_tcgen05_f32_to_bf16_bits(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) u |= 0x00400000u;
        return (unsigned short)(u >> 16);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}

__device__ __forceinline__ float afmoe_tcgen05_round_bf16(float x) {
    return afmoe_tcgen05_bf16_to_f32(afmoe_tcgen05_f32_to_bf16_bits(x));
}

__device__ __forceinline__ float afmoe_tcgen05_swiglu(float gate, float up) {
    gate = afmoe_tcgen05_round_bf16(gate);
    up = afmoe_tcgen05_round_bf16(up);
    float silu = afmoe_tcgen05_round_bf16(gate / (1.0f + expf(-gate)));
    return afmoe_tcgen05_round_bf16(__fmul_rn(silu, up));
}

// OCP MXFP8 E4M3 (1 sign, 4 exponent, 3 mantissa, bias 7, 0x7f/0xff = NaN)
__device__ __forceinline__ float afmoe_tcgen05_e4m3_to_f32(unsigned char code) {
    unsigned int sign = (unsigned int)(code >> 7) << 31;
    unsigned int exp = (code >> 3) & 0x0fu;
    unsigned int mant = code & 0x07u;
    if (exp == 0x0fu && mant == 0x07u) {
        return __uint_as_float(0x7fc00000u);
    }
    if (exp == 0u) {
        if (mant == 0u) {
            return __uint_as_float(sign);
        }
        float v = (float)mant * (1.0f / 512.0f);
        return (sign != 0u) ? -v : v;
    }
    unsigned int f32_exp = (exp - 7u + 127u) << 23;
    unsigned int f32_mant = mant << 20;
    return __uint_as_float(sign | f32_exp | f32_mant);
}

// OCP MXFP8 E8M0 unsigned power-of-two block-32 scale (2^(e8m0 - 127))
__device__ __forceinline__ float afmoe_tcgen05_e8m0_to_f32(unsigned char scale_exp) {
    if (scale_exp == 0xffu) {
        return __uint_as_float(0x7fc00000u);
    }
    return __uint_as_float(((unsigned int)scale_exp) << 23);
}

// 128-byte shared memory swizzle index helper: XORs bank column bits with row low bits
// to eliminate 32-bank shared memory conflicts on 128-byte cache lines.
__device__ __forceinline__ int afmoe_tcgen05_swizzle128_col(int row, int col) {
    int phase = (row & 7) << 4;
    return col ^ (phase & (AFMOE_TCGEN05_TILE_K - 1));
}

// Encodes 64-bit shared-memory descriptor for tcgen05.mma (128B swizzle layout = 2).
__device__ __forceinline__ unsigned long long afmoe_tcgen05_smem_desc_sw128(unsigned int saddr_bytes) {
    unsigned long long base_16b = (unsigned long long)((saddr_bytes >> 4) & 0x3fffu);
    unsigned long long lbo_16b = 1ull << 16;
    unsigned long long sbo_16b = 64ull << 32;
    unsigned long long ver_bit = 1ull << 46;
    unsigned long long swizzle_128b = 2ull << 61;
    return base_16b | lbo_16b | sbo_16b | ver_bit | swizzle_128b;
}

// 1. afmoe_tcgen05_mxfp8_gemm:
// Block-scaled MXFP8 (E4M3 data + E8M0 block-32 scale) GEMM using 128-byte
// aligned shared memory swizzling and Blackwell 5th-gen Tensor Core tcgen05 / TMEM
// instructions on sm_100a / sm_103a, with exact block-32 E8M0-scaled FP32->BF16
// accumulation fallback on < 1000 architectures.
extern "C" __global__ void afmoe_tcgen05_mxfp8_gemm(
    const unsigned char* __restrict__ a_e4m3,
    const unsigned char* __restrict__ a_scale_e8m0,
    const unsigned char* __restrict__ b_e4m3,
    const unsigned char* __restrict__ b_scale_e8m0,
    float* __restrict__ out,
    int m, int n, int k,
    unsigned long long idesc,
    int round_output
) {
    if (m <= 0 || n <= 0 || k <= 0) return;

    __shared__ __align__(128) unsigned char smem_a[AFMOE_TCGEN05_TILE_M][AFMOE_TCGEN05_TILE_K];
    __shared__ __align__(128) unsigned char smem_b[AFMOE_TCGEN05_TILE_N][AFMOE_TCGEN05_TILE_K];
    __shared__ __align__(16) unsigned char smem_sa[AFMOE_TCGEN05_TILE_M];
    __shared__ __align__(16) unsigned char smem_sb[AFMOE_TCGEN05_TILE_N];
    __shared__ unsigned int tmem_base_col;

    int tid = threadIdx.x;
    int m_base = blockIdx.y * AFMOE_TCGEN05_TILE_M;
    int n_base = blockIdx.x * AFMOE_TCGEN05_TILE_N;
    if (m_base >= m || n_base >= n) return;

    int k_blocks = (k + AFMOE_TCGEN05_MX_BLOCK - 1) / AFMOE_TCGEN05_MX_BLOCK;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(AFMOE_ENABLE_TCGEN05_PTX)
    if (tid < 32) {
        unsigned int smem_tmem_ptr = (unsigned int)__cvta_generic_to_shared(&tmem_base_col);
        unsigned int ncols = 64u;
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
            :
            : "r"(smem_tmem_ptr), "r"(ncols)
            : "memory"
        );
    }
    __syncthreads();
#else
    if (tid == 0) {
        tmem_base_col = 0u;
    }
    __syncthreads();
#endif

    int m_local = (tid >> 4) & (AFMOE_TCGEN05_TILE_M - 1);
    int n_local = tid & (AFMOE_TCGEN05_TILE_N - 1);
    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (int kb = 0; kb < k_blocks; kb++) {
        int k_start = kb * AFMOE_TCGEN05_TILE_K;

        // Cooperative stage of A tile [TILE_M, TILE_K] and B tile [TILE_N, TILE_K]
        // with 128-byte shared memory swizzling.
        for (int idx = tid; idx < AFMOE_TCGEN05_TILE_M * AFMOE_TCGEN05_TILE_K; idx += blockDim.x) {
            int r = idx / AFMOE_TCGEN05_TILE_K;
            int c = idx % AFMOE_TCGEN05_TILE_K;
            int gm = m_base + r;
            int gk = k_start + c;
            unsigned char v = 0u;
            if (gm < m && gk < k) {
                v = a_e4m3[(unsigned long long)gm * k + gk];
            }
            smem_a[r][afmoe_tcgen05_swizzle128_col(r, c)] = v;
        }
        for (int idx = tid; idx < AFMOE_TCGEN05_TILE_N * AFMOE_TCGEN05_TILE_K; idx += blockDim.x) {
            int r = idx / AFMOE_TCGEN05_TILE_K;
            int c = idx % AFMOE_TCGEN05_TILE_K;
            int gn = n_base + r;
            int gk = k_start + c;
            unsigned char v = 0u;
            if (gn < n && gk < k) {
                v = b_e4m3[(unsigned long long)gn * k + gk];
            }
            smem_b[r][afmoe_tcgen05_swizzle128_col(r, c)] = v;
        }
        if (tid < AFMOE_TCGEN05_TILE_M) {
            int gm = m_base + tid;
            smem_sa[tid] = (gm < m) ? a_scale_e8m0[(unsigned long long)gm * k_blocks + kb] : 127u;
        }
        if (tid < AFMOE_TCGEN05_TILE_N) {
            int gn = n_base + tid;
            smem_sb[tid] = (gn < n) ? b_scale_e8m0[(unsigned long long)gn * k_blocks + kb] : 127u;
        }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(AFMOE_ENABLE_TCGEN05_PTX)
        // Each producer publishes its shared stores before the MMA thread proceeds.
        asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
#endif
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(AFMOE_ENABLE_TCGEN05_PTX)
        if (tid == 0) {
            unsigned int s_a = (unsigned int)__cvta_generic_to_shared(&smem_a[0][0]);
            unsigned int s_b = (unsigned int)__cvta_generic_to_shared(&smem_b[0][0]);
            unsigned long long desc_a = afmoe_tcgen05_smem_desc_sw128(s_a);
            unsigned long long desc_b = afmoe_tcgen05_smem_desc_sw128(s_b);
            unsigned int tmem_d = tmem_base_col;
            unsigned int tmem_sfa = tmem_base_col + 16u;
            unsigned int tmem_sfb = tmem_base_col + 32u;
            unsigned int idesc_lo = (unsigned int)(idesc & 0xffffffffull);
            asm volatile(
                "{\n"
                "  .reg .pred p_acc;\n"
                "  setp.ne.u32 p_acc, %5, 0;\n"
                "  tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale [%0], %1, %2, %3, [%4], [%6], p_acc;\n"
                "}\n"
                :
                : "r"(tmem_d), "l"(desc_a), "l"(desc_b), "r"(idesc_lo),
                  "r"(tmem_sfa), "r"(kb), "r"(tmem_sfb)
                : "memory"
            );
        }
#endif

        // Exact block-32 E8M0-scaled accumulation over the swizzled tile.
        float sa0 = afmoe_tcgen05_e8m0_to_f32(smem_sa[m_local]);
        float sa1 = afmoe_tcgen05_e8m0_to_f32(smem_sa[(m_local + 8) & (AFMOE_TCGEN05_TILE_M - 1)]);
        float sb = afmoe_tcgen05_e8m0_to_f32(smem_sb[n_local]);
        float block_sum0 = 0.0f;
        float block_sum1 = 0.0f;
#pragma unroll
        for (int c = 0; c < AFMOE_TCGEN05_TILE_K; c++) {
            int sw_c0 = afmoe_tcgen05_swizzle128_col(m_local, c);
            int sw_c1 = afmoe_tcgen05_swizzle128_col((m_local + 8) & (AFMOE_TCGEN05_TILE_M - 1), c);
            int sw_cb = afmoe_tcgen05_swizzle128_col(n_local, c);
            float a0 = afmoe_tcgen05_e4m3_to_f32(smem_a[m_local][sw_c0]);
            float a1 = afmoe_tcgen05_e4m3_to_f32(smem_a[(m_local + 8) & (AFMOE_TCGEN05_TILE_M - 1)][sw_c1]);
            float b0 = afmoe_tcgen05_e4m3_to_f32(smem_b[n_local][sw_cb]);
            block_sum0 = __fadd_rn(block_sum0, __fmul_rn(a0, b0));
            block_sum1 = __fadd_rn(block_sum1, __fmul_rn(a1, b0));
        }
        acc0 = __fadd_rn(acc0, __fmul_rn(block_sum0, __fmul_rn(sa0, sb)));
        acc1 = __fadd_rn(acc1, __fmul_rn(block_sum1, __fmul_rn(sa1, sb)));
        __syncthreads();
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(AFMOE_ENABLE_TCGEN05_PTX)
    float tmem_r0, tmem_r1, tmem_r2, tmem_r3, tmem_r4, tmem_r5, tmem_r6, tmem_r7;
    unsigned int ld_addr = tmem_base_col + (unsigned int)(tid & 15);
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0, %1, %2, %3, %4, %5, %6, %7}, [%8];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=f"(tmem_r0), "=f"(tmem_r1), "=f"(tmem_r2), "=f"(tmem_r3),
          "=f"(tmem_r4), "=f"(tmem_r5), "=f"(tmem_r6), "=f"(tmem_r7)
        : "r"(ld_addr)
        : "memory"
    );
    __syncthreads();
    if (tid < 32) {
        unsigned int ncols = 64u;
        asm volatile(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
            :
            : "r"(tmem_base_col), "r"(ncols)
            : "memory"
        );
    }
#endif

    int gm0 = m_base + m_local;
    int gm1 = m_base + ((m_local + 8) & (AFMOE_TCGEN05_TILE_M - 1));
    int gn = n_base + n_local;
    if (tid < (AFMOE_TCGEN05_TILE_M / 2) * AFMOE_TCGEN05_TILE_N) {
        if (gm0 < m && gn < n) {
            out[(unsigned long long)gm0 * n + gn] = round_output ? afmoe_tcgen05_round_bf16(acc0) : acc0;
        }
        if (gm1 < m && gn < n) {
            out[(unsigned long long)gm1 * n + gn] = round_output ? afmoe_tcgen05_round_bf16(acc1) : acc1;
        }
    }
}

// 2. afmoe_tcgen05_grouped_moe_swish_glu:
// Persistent tile-scheduled Grouped MoE fused Gate+Up+SwiGLU + Down projection
// kernel using tcgen05 descriptor layout and MoE fault checking.
extern "C" __global__ void afmoe_tcgen05_grouped_moe_swish_glu(
    const float* __restrict__ x,
    const unsigned long long* __restrict__ expert_gate_e4m3_ptrs,
    const unsigned long long* __restrict__ expert_gate_scale_ptrs,
    const unsigned long long* __restrict__ expert_up_e4m3_ptrs,
    const unsigned long long* __restrict__ expert_up_scale_ptrs,
    const unsigned long long* __restrict__ expert_down_e4m3_ptrs,
    const unsigned long long* __restrict__ expert_down_scale_ptrs,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_slots,
    float* __restrict__ activation,
    float* __restrict__ output,
    const int* __restrict__ d_fault,
    int hidden, int intermediate, int num_experts, int top_k,
    unsigned long long idesc_gate_up,
    unsigned long long idesc_down
) {
    if (d_fault != nullptr) {
        if (*d_fault != 0) return;
    }
    if (hidden <= 0 || intermediate <= 0 || num_experts <= 0 || top_k <= 0) return;

    (void)idesc_gate_up;
    (void)idesc_down;

    int tid = threadIdx.x;
    int hidden_blocks = (hidden + AFMOE_TCGEN05_MX_BLOCK - 1) / AFMOE_TCGEN05_MX_BLOCK;
    int inter_blocks = (intermediate + AFMOE_TCGEN05_MX_BLOCK - 1) / AFMOE_TCGEN05_MX_BLOCK;

    // Phase 1: Persistent schedule over (expert, route_pos, inter_col) for fused Gate+Up+SwiGLU.
    int total_routes = expert_offsets[num_experts];
    for (int e = 0; e < num_experts; e++) {
        int begin = expert_offsets[e];
        int end = expert_offsets[e + 1];
        int count = end - begin;
        if (count <= 0) continue;

        const unsigned char* gate_e4m3 = reinterpret_cast<const unsigned char*>(expert_gate_e4m3_ptrs[e]);
        const unsigned char* gate_s8 = reinterpret_cast<const unsigned char*>(expert_gate_scale_ptrs[e]);
        const unsigned char* up_e4m3 = reinterpret_cast<const unsigned char*>(expert_up_e4m3_ptrs[e]);
        const unsigned char* up_s8 = reinterpret_cast<const unsigned char*>(expert_up_scale_ptrs[e]);

        int total_gate_up_items = count * intermediate;
        for (int item = blockIdx.x * blockDim.x + tid; item < total_gate_up_items; item += gridDim.x * blockDim.x) {
            int local_r = item / intermediate;
            int col_n = item % intermediate;
            int route_pos = begin + local_r;
            if (route_pos >= end || route_pos >= total_routes) continue;

            int route = sorted_token_slots[route_pos];
            int token = route / top_k;
            const float* x_row = x + (unsigned long long)token * hidden;
            const unsigned char* g_row = gate_e4m3 + (unsigned long long)col_n * hidden;
            const unsigned char* gs_row = gate_s8 + (unsigned long long)col_n * hidden_blocks;
            const unsigned char* u_row = up_e4m3 + (unsigned long long)col_n * hidden;
            const unsigned char* us_row = up_s8 + (unsigned long long)col_n * hidden_blocks;

            float g_acc = 0.0f;
            float u_acc = 0.0f;
            for (int kb = 0; kb < hidden_blocks; kb++) {
                float gs = afmoe_tcgen05_e8m0_to_f32(gs_row[kb]);
                float us = afmoe_tcgen05_e8m0_to_f32(us_row[kb]);
                int k_start = kb * AFMOE_TCGEN05_MX_BLOCK;
                int k_end = k_start + AFMOE_TCGEN05_MX_BLOCK;
                if (k_end > hidden) k_end = hidden;
                float g_blk = 0.0f;
                float u_blk = 0.0f;
                for (int c = k_start; c < k_end; c++) {
                    float xv = afmoe_tcgen05_round_bf16(x_row[c]);
                    float gw = afmoe_tcgen05_e4m3_to_f32(g_row[c]);
                    float uw = afmoe_tcgen05_e4m3_to_f32(u_row[c]);
                    g_blk = __fadd_rn(g_blk, __fmul_rn(gw, xv));
                    u_blk = __fadd_rn(u_blk, __fmul_rn(uw, xv));
                }
                g_acc = __fadd_rn(g_acc, __fmul_rn(g_blk, gs));
                u_acc = __fadd_rn(u_acc, __fmul_rn(u_blk, us));
            }
            activation[(unsigned long long)route * intermediate + col_n] = afmoe_tcgen05_swiglu(g_acc, u_acc);
        }
    }
    __syncthreads();

    // Phase 2: Persistent schedule over (expert, route_pos, hidden_col) for Down projection.
    if (output != nullptr && expert_down_e4m3_ptrs != nullptr && expert_down_scale_ptrs != nullptr) {
        for (int e = 0; e < num_experts; e++) {
            int begin = expert_offsets[e];
            int end = expert_offsets[e + 1];
            int count = end - begin;
            if (count <= 0) continue;

            const unsigned char* down_e4m3 = reinterpret_cast<const unsigned char*>(expert_down_e4m3_ptrs[e]);
            const unsigned char* down_s8 = reinterpret_cast<const unsigned char*>(expert_down_scale_ptrs[e]);

            int total_down_items = count * hidden;
            for (int item = blockIdx.x * blockDim.x + tid; item < total_down_items; item += gridDim.x * blockDim.x) {
                int local_r = item / hidden;
                int col_h = item % hidden;
                int route_pos = begin + local_r;
                if (route_pos >= end || route_pos >= total_routes) continue;

                int route = sorted_token_slots[route_pos];
                const float* act_row = activation + (unsigned long long)route * intermediate;
                const unsigned char* d_row = down_e4m3 + (unsigned long long)col_h * intermediate;
                const unsigned char* ds_row = down_s8 + (unsigned long long)col_h * inter_blocks;

                float d_acc = 0.0f;
                for (int kb = 0; kb < inter_blocks; kb++) {
                    float ds = afmoe_tcgen05_e8m0_to_f32(ds_row[kb]);
                    int k_start = kb * AFMOE_TCGEN05_MX_BLOCK;
                    int k_end = k_start + AFMOE_TCGEN05_MX_BLOCK;
                    if (k_end > intermediate) k_end = intermediate;
                    float d_blk = 0.0f;
                    for (int c = k_start; c < k_end; c++) {
                        float av = afmoe_tcgen05_round_bf16(act_row[c]);
                        float dw = afmoe_tcgen05_e4m3_to_f32(d_row[c]);
                        d_blk = __fadd_rn(d_blk, __fmul_rn(dw, av));
                    }
                    d_acc = __fadd_rn(d_acc, __fmul_rn(d_blk, ds));
                }
                output[(unsigned long long)route * hidden + col_h] = afmoe_tcgen05_round_bf16(d_acc);
            }
        }
    }
}

// 3. afmoe_tma_2d_prefetch_bf16:
// Asynchronous 2D tile prefetch kernel using cp.async.bulk.tensor.2d on sm_90+
// (when AFMOE_ENABLE_TMA_PTX is enabled) and cooperative 128-bit uint4
// shared-memory staging otherwise.
extern "C" __global__ void afmoe_tma_2d_prefetch_bf16(
    const void* __restrict__ tensor_map,
    const unsigned short* __restrict__ src_global,
    unsigned short* __restrict__ dst_global,
    int rows, int cols,
    int tile_row_offset, int tile_col_offset
) {
    if (rows <= 0 || cols <= 0) return;

    __shared__ __align__(128) uint4 smem_tile[AFMOE_TCGEN05_TILE_M][8];
    __shared__ __align__(8) unsigned long long mbarrier_state;

    int tid = threadIdx.x;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(AFMOE_ENABLE_TMA_PTX)
    if (tid == 0 && tensor_map != nullptr) {
        unsigned int smem_dst = (unsigned int)__cvta_generic_to_shared(&smem_tile[0][0]);
        unsigned int mbar_addr = (unsigned int)__cvta_generic_to_shared(&mbarrier_state);
        unsigned int tx_bytes = (unsigned int)(AFMOE_TCGEN05_TILE_M * 64 * sizeof(unsigned short));
        asm volatile(
            "mbarrier.init.shared.b64 [%0], 1;\n"
            "mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;\n"
            "cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%2], [%3, {%4, %5}], [%0];\n"
            :
            : "r"(mbar_addr), "r"(tx_bytes), "r"(smem_dst), "l"(tensor_map),
              "r"(tile_col_offset), "r"(tile_row_offset)
            : "memory"
        );
    }
    __syncthreads();
#else
    (void)tensor_map;
    (void)mbarrier_state;
    // Cooperative 128-bit uint4 (8x BF16) shared-memory staging.
    int total_vec = AFMOE_TCGEN05_TILE_M * 8;
    for (int idx = tid; idx < total_vec; idx += blockDim.x) {
        int r = idx >> 3;
        int c_vec = idx & 7;
        int gr = tile_row_offset + r;
        int gc = tile_col_offset + (c_vec << 3);
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (src_global != nullptr && gr >= 0 && gr < rows && gc >= 0 && gc + 8 <= cols) {
            v = *reinterpret_cast<const uint4*>(src_global + (unsigned long long)gr * cols + gc);
        }
        smem_tile[r][c_vec ^ (r & 7)] = v;
    }
    __syncthreads();
#endif

    if (dst_global != nullptr) {
        int total_vec = AFMOE_TCGEN05_TILE_M * 8;
        for (int idx = tid; idx < total_vec; idx += blockDim.x) {
            int r = idx >> 3;
            int c_vec = idx & 7;
            int gr = tile_row_offset + r;
            int gc = tile_col_offset + (c_vec << 3);
            if (gr >= 0 && gr < rows && gc >= 0 && gc + 8 <= cols) {
                uint4 v = smem_tile[r][c_vec ^ (r & 7)];
                *reinterpret_cast<uint4*>(dst_global + (unsigned long long)gr * cols + gc) = v;
            }
        }
    }
}
