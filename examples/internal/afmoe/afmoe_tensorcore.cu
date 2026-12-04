// AFMoE Roofline Vectorized GEMV, Tensor Core m16n8k16 BF16 MMA, MXFP8 E4M3/E8M0
// Block-Scaled Projections, and Persistent Tile-Scheduled Grouped MoE GEMM.
//
// Kernels:
//   1. afmoe_gemv_bf16_vec8              - 1-row/CTA uint4 (8xBF16) roofline GEMV
//   2. afmoe_gemv_gate_up_bf16_vec8       - 1-row/CTA fused Gate+Up+SwiGLU uint4 GEMV
//   3. afmoe_gemv_mxfp8_vec16            - 1-row/CTA uint4 (16xE4M3 + E8M0 scale) GEMV
//   4. afmoe_mma_linear_tokens_bf16      - m16n8k16 BF16 Tensor Core GEMM (M=8 verify / prefill)
//   5. afmoe_grouped_moe_gate_up_mma_bf16 - Persistent tile-scheduled Grouped MoE Gate+Up+SwiGLU MMA
//   6. afmoe_grouped_moe_down_mma_bf16    - Persistent tile-scheduled Grouped MoE Down MMA
//   7. afmoe_grouped_moe_gate_up_mxfp8   - Persistent tile-scheduled Grouped MoE Gate+Up MXFP8

#define AFMOE_TC_WARP_SIZE 32
#define AFMOE_TC_MAX_WARPS 8
#define AFMOE_MMA_M 16
#define AFMOE_MMA_N 8
#define AFMOE_MMA_K 16

__device__ __forceinline__ float afmoe_tc_bf16_to_f32(unsigned short bits) {
    return __uint_as_float(((unsigned int)bits) << 16);
}

__device__ __forceinline__ unsigned short afmoe_tc_f32_to_bf16_bits(float x) {
    unsigned int u = __float_as_uint(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        if (u & 0x007fffffu) u |= 0x00400000u;
        return (unsigned short)(u >> 16);
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return (unsigned short)(u >> 16);
}

__device__ __forceinline__ float afmoe_tc_round_bf16(float x) {
    return afmoe_tc_bf16_to_f32(afmoe_tc_f32_to_bf16_bits(x));
}

__device__ __forceinline__ float afmoe_tc_swiglu(float gate, float up) {
    gate = afmoe_tc_round_bf16(gate);
    up = afmoe_tc_round_bf16(up);
    float silu = afmoe_tc_round_bf16(gate / (1.0f + expf(-gate)));
    return afmoe_tc_round_bf16(__fmul_rn(silu, up));
}

//OCP MXFP8 E4M3 (1 sign, 4 exponent, 3 mantissa, bias 7, no Inf, 0x7F/0xFF NaN)
// decoded to float32, scaled by E8M0 unsigned power-of-two exponent (2^(e8m0 - 127)).
__device__ __forceinline__ float afmoe_tc_e4m3_to_f32(unsigned char code) {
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

__device__ __forceinline__ float afmoe_tc_e8m0_to_f32(unsigned char scale_exp) {
    if (scale_exp == 0xffu) {
        return __uint_as_float(0x7fc00000u);
    }
    return __uint_as_float(((unsigned int)scale_exp) << 23);
}

__device__ __forceinline__ float afmoe_tc_warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = AFMOE_TC_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val = __fadd_rn(val, __shfl_down_sync(0xffffffffu, val, offset));
    }
    return val;
}

__device__ __forceinline__ float afmoe_tc_block_reduce_sum(float val, float* smem_warps) {
    int lane = threadIdx.x & (AFMOE_TC_WARP_SIZE - 1);
    int warp = threadIdx.x >> 5;
    int num_warps = (blockDim.x + AFMOE_TC_WARP_SIZE - 1) >> 5;
    val = afmoe_tc_warp_reduce_sum(val);
    if (lane == 0) {
        smem_warps[warp] = val;
    }
    __syncthreads();
    float block_sum = (threadIdx.x < num_warps) ? smem_warps[threadIdx.x] : 0.0f;
    if (warp == 0) {
        block_sum = afmoe_tc_warp_reduce_sum(block_sum);
    }
    return block_sum;
}

// 1. afmoe_gemv_bf16_vec8: 1-row-per-CTA vectorized uint4 (8x nv_bfloat16 per
// 128-bit load) GEMV at the HBM roofline. Folds each thread's 8 elements in
// FP32 and reduces across warps.
extern "C" __global__ void afmoe_gemv_bf16_vec8(
    const unsigned short* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows, int cols, int round_output
) {
    int row = blockIdx.x;
    if (row >= rows || cols <= 0) return;

    const unsigned short* w_row = weight + (unsigned long long)row * cols;
    float sum = 0.0f;

    int vec_cols = cols & ~7;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
    const float4* x_vec = reinterpret_cast<const float4*>(x);
    int num_vec = vec_cols >> 3;

    for (int v = threadIdx.x; v < num_vec; v += blockDim.x) {
        uint4 w8 = w_vec[v];
        float4 x_lo = x_vec[v * 2];
        float4 x_hi = x_vec[v * 2 + 1];

        unsigned short w0 = (unsigned short)(w8.x & 0xffffu);
        unsigned short w1 = (unsigned short)(w8.x >> 16);
        unsigned short w2 = (unsigned short)(w8.y & 0xffffu);
        unsigned short w3 = (unsigned short)(w8.y >> 16);
        unsigned short w4 = (unsigned short)(w8.z & 0xffffu);
        unsigned short w5 = (unsigned short)(w8.z >> 16);
        unsigned short w6 = (unsigned short)(w8.w & 0xffffu);
        unsigned short w7 = (unsigned short)(w8.w >> 16);

        sum = __fadd_rn(sum, __fmul_rn(afmoe_tc_bf16_to_f32(w0), x_lo.x));
        sum = __fadd_rn(sum, __fmul_rn(afmoe_tc_bf16_to_f32(w1), x_lo.y));
        sum = __fadd_rn(sum, __fmul_rn(afmoe_tc_bf16_to_f32(w2), x_lo.z));
        sum = __fadd_rn(sum, __fmul_rn(afmoe_tc_bf16_to_f32(w3), x_lo.w));
        sum = __fadd_rn(sum, __fmul_rn(afmoe_tc_bf16_to_f32(w4), x_hi.x));
        sum = __fadd_rn(sum, __fmul_rn(afmoe_tc_bf16_to_f32(w5), x_hi.y));
        sum = __fadd_rn(sum, __fmul_rn(afmoe_tc_bf16_to_f32(w6), x_hi.z));
        sum = __fadd_rn(sum, __fmul_rn(afmoe_tc_bf16_to_f32(w7), x_hi.w));
    }

    for (int col = vec_cols + threadIdx.x; col < cols; col += blockDim.x) {
        sum = __fadd_rn(sum, __fmul_rn(afmoe_tc_bf16_to_f32(w_row[col]), x[col]));
    }

    __shared__ float smem_warps[AFMOE_TC_MAX_WARPS];
    float total = afmoe_tc_block_reduce_sum(sum, smem_warps);
    if (threadIdx.x == 0) {
        out[row] = round_output ? afmoe_tc_round_bf16(total) : total;
    }
}

// 2. afmoe_gemv_gate_up_bf16_vec8: 1-row-per-CTA fused gate_proj + up_proj +
// silu(gate)*up SwiGLU GEMV. Reads x once per uint4 chunk, loads gate[row] and
// up[row] via uint4, and outputs BF16-rounded SwiGLU activation.
extern "C" __global__ void afmoe_gemv_gate_up_bf16_vec8(
    const float* __restrict__ x,
    const unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ up,
    float* __restrict__ activation,
    int hidden, int intermediate
) {
    int row = blockIdx.x;
    if (row >= intermediate || hidden <= 0) return;

    const unsigned short* g_row = gate + (unsigned long long)row * hidden;
    const unsigned short* u_row = up + (unsigned long long)row * hidden;
    float g_sum = 0.0f;
    float u_sum = 0.0f;

    int vec_cols = hidden & ~7;
    const uint4* g_vec = reinterpret_cast<const uint4*>(g_row);
    const uint4* u_vec = reinterpret_cast<const uint4*>(u_row);
    const float4* x_vec = reinterpret_cast<const float4*>(x);
    int num_vec = vec_cols >> 3;

    for (int v = threadIdx.x; v < num_vec; v += blockDim.x) {
        uint4 g8 = g_vec[v];
        uint4 u8 = u_vec[v];
        float4 x_lo = x_vec[v * 2];
        float4 x_hi = x_vec[v * 2 + 1];

        g_sum = __fadd_rn(g_sum, __fmul_rn(afmoe_tc_bf16_to_f32((unsigned short)(g8.x & 0xffffu)), x_lo.x));
        g_sum = __fadd_rn(g_sum, __fmul_rn(afmoe_tc_bf16_to_f32((unsigned short)(g8.x >> 16)), x_lo.y));
        g_sum = __fadd_rn(g_sum, __fmul_rn(afmoe_tc_bf16_to_f32((unsigned short)(g8.y & 0xffffu)), x_lo.z));
        g_sum = __fadd_rn(g_sum, __fmul_rn(afmoe_tc_bf16_to_f32((unsigned short)(g8.y >> 16)), x_lo.w));
        g_sum = __fadd_rn(g_sum, __fmul_rn(afmoe_tc_bf16_to_f32((unsigned short)(g8.z & 0xffffu)), x_hi.x));
        g_sum = __fadd_rn(g_sum, __fmul_rn(afmoe_tc_bf16_to_f32((unsigned short)(g8.z >> 16)), x_hi.y));
        g_sum = __fadd_rn(g_sum, __fmul_rn(afmoe_tc_bf16_to_f32((unsigned short)(g8.w & 0xffffu)), x_hi.z));
        g_sum = __fadd_rn(g_sum, __fmul_rn(afmoe_tc_bf16_to_f32((unsigned short)(g8.w >> 16)), x_hi.w));

        u_sum = __fadd_rn(u_sum, __fmul_rn(afmoe_tc_bf16_to_f32((unsigned short)(u8.x & 0xffffu)), x_lo.x));
        u_sum = __fadd_rn(u_sum, __fmul_rn(afmoe_tc_bf16_to_f32((unsigned short)(u8.x >> 16)), x_lo.y));
        u_sum = __fadd_rn(u_sum, __fmul_rn(afmoe_tc_bf16_to_f32((unsigned short)(u8.y & 0xffffu)), x_lo.z));
        u_sum = __fadd_rn(u_sum, __fmul_rn(afmoe_tc_bf16_to_f32((unsigned short)(u8.y >> 16)), x_lo.w));
        u_sum = __fadd_rn(u_sum, __fmul_rn(afmoe_tc_bf16_to_f32((unsigned short)(u8.z & 0xffffu)), x_hi.x));
        u_sum = __fadd_rn(u_sum, __fmul_rn(afmoe_tc_bf16_to_f32((unsigned short)(u8.z >> 16)), x_hi.y));
        u_sum = __fadd_rn(u_sum, __fmul_rn(afmoe_tc_bf16_to_f32((unsigned short)(u8.w & 0xffffu)), x_hi.z));
        u_sum = __fadd_rn(u_sum, __fmul_rn(afmoe_tc_bf16_to_f32((unsigned short)(u8.w >> 16)), x_hi.w));
    }

    for (int col = vec_cols + threadIdx.x; col < hidden; col += blockDim.x) {
        float xv = x[col];
        g_sum = __fadd_rn(g_sum, __fmul_rn(afmoe_tc_bf16_to_f32(g_row[col]), xv));
        u_sum = __fadd_rn(u_sum, __fmul_rn(afmoe_tc_bf16_to_f32(u_row[col]), xv));
    }

    __shared__ float smem_warps[AFMOE_TC_MAX_WARPS];
    float g_total = afmoe_tc_block_reduce_sum(g_sum, smem_warps);
    __syncthreads();
    float u_total = afmoe_tc_block_reduce_sum(u_sum, smem_warps);
    if (threadIdx.x == 0) {
        activation[row] = afmoe_tc_swiglu(g_total, u_total);
    }
}

// 3. afmoe_gemv_mxfp8_vec16: 1-row-per-CTA vectorized MXFP8 (E4M3 weights +
// E8M0 per-32 block scales) GEMV for block-scaled AFMoE weights on sm_103a.
extern "C" __global__ void afmoe_gemv_mxfp8_vec16(
    const unsigned char* __restrict__ weight_e4m3,
    const unsigned char* __restrict__ scale_e8m0,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows, int cols, int round_output
) {
    int row = blockIdx.x;
    if (row >= rows || cols <= 0) return;

    int blocks_per_row = (cols + 31) >> 5;
    const unsigned char* w_row = weight_e4m3 + (unsigned long long)row * cols;
    const unsigned char* s_row = scale_e8m0 + (unsigned long long)row * blocks_per_row;
    float sum = 0.0f;

    int vec_cols = cols & ~15;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
    int num_vec = vec_cols >> 4;

    for (int v = threadIdx.x; v < num_vec; v += blockDim.x) {
        uint4 q16 = w_vec[v];
        float block_scale = afmoe_tc_e8m0_to_f32(s_row[v >> 1]);
        int base_col = v << 4;
        unsigned int words[4] = {q16.x, q16.y, q16.z, q16.w};
#pragma unroll
        for (int w = 0; w < 4; w++) {
            unsigned int word = words[w];
            float4 x4 = *reinterpret_cast<const float4*>(x + base_col + (w << 2));
            float w0 = __fmul_rn(afmoe_tc_e4m3_to_f32((unsigned char)(word & 0xffu)), block_scale);
            float w1 = __fmul_rn(afmoe_tc_e4m3_to_f32((unsigned char)((word >> 8) & 0xffu)), block_scale);
            float w2 = __fmul_rn(afmoe_tc_e4m3_to_f32((unsigned char)((word >> 16) & 0xffu)), block_scale);
            float w3 = __fmul_rn(afmoe_tc_e4m3_to_f32((unsigned char)(word >> 24)), block_scale);
            sum = __fadd_rn(sum, __fmul_rn(w0, x4.x));
            sum = __fadd_rn(sum, __fmul_rn(w1, x4.y));
            sum = __fadd_rn(sum, __fmul_rn(w2, x4.z));
            sum = __fadd_rn(sum, __fmul_rn(w3, x4.w));
        }
    }

    for (int col = vec_cols + threadIdx.x; col < cols; col += blockDim.x) {
        float block_scale = afmoe_tc_e8m0_to_f32(s_row[col >> 5]);
        float w = __fmul_rn(afmoe_tc_e4m3_to_f32(w_row[col]), block_scale);
        sum = __fadd_rn(sum, __fmul_rn(w, x[col]));
    }

    __shared__ float smem_warps[AFMOE_TC_MAX_WARPS];
    float total = afmoe_tc_block_reduce_sum(sum, smem_warps);
    if (threadIdx.x == 0) {
        out[row] = round_output ? afmoe_tc_round_bf16(total) : total;
    }
}

// Warp-level m16n8k16 BF16 Tensor Core MMA helper:
// Computes D[16, 8] += A[16, 16] * B^T[16, 8] using
// mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 on sm_80+ and exact
// lane-synchronous fallback on older/emulated targets.
__device__ __forceinline__ void afmoe_tc_mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    unsigned int a0, unsigned int a1, unsigned int a2, unsigned int a3,
    unsigned int b0, unsigned int b1,
    const unsigned short a_smem[AFMOE_MMA_M][AFMOE_MMA_K],
    const unsigned short b_smem[AFMOE_MMA_N][AFMOE_MMA_K],
    int lane
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    (void)a_smem;
    (void)b_smem;
    (void)lane;
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(d0), "f"(d1), "f"(d2), "f"(d3)
    );
#else
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1;
    int group_id = lane >> 2;
    int tid_in_group = lane & 3;
    int m0 = group_id;
    int m1 = group_id + 8;
    int n0 = (tid_in_group << 1);
    int n1 = n0 + 1;
#pragma unroll
    for (int k = 0; k < AFMOE_MMA_K; k++) {
        float am0 = afmoe_tc_bf16_to_f32(a_smem[m0][k]);
        float am1 = afmoe_tc_bf16_to_f32(a_smem[m1][k]);
        float bn0 = afmoe_tc_bf16_to_f32(b_smem[n0][k]);
        float bn1 = afmoe_tc_bf16_to_f32(b_smem[n1][k]);
        d0 = __fadd_rn(d0, __fmul_rn(am0, bn0));
        d1 = __fadd_rn(d1, __fmul_rn(am0, bn1));
        d2 = __fadd_rn(d2, __fmul_rn(am1, bn0));
        d3 = __fadd_rn(d3, __fmul_rn(am1, bn1));
    }
#endif
}

__device__ __forceinline__ unsigned int afmoe_tc_pack_bf16x2(unsigned short lo, unsigned short hi) {
    return ((unsigned int)lo) | (((unsigned int)hi) << 16);
}

// 4. afmoe_mma_linear_tokens_bf16: Tensor Core tiled GEMM for M-token verify
// (M=8) and prefill chunks (M=64) using mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32.
// Each warp computes a 16x8 output tile [m_base..m_base+15, n_base..n_base+7].
extern "C" __global__ void afmoe_mma_linear_tokens_bf16(
    const unsigned short* __restrict__ weight,
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows, int cols, int tokens, int round_output
) {
    if (rows <= 0 || cols <= 0 || tokens <= 0) return;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int warps_per_block = blockDim.x >> 5;
    if (warps_per_block < 1) return;

    int n_Base = (blockIdx.x * warps_per_block + warp_id) * AFMOE_MMA_N;
    int m_base = blockIdx.y * AFMOE_MMA_M;
    if (n_Base >= rows || m_base >= tokens) return;

    __shared__ unsigned short smem_a[AFMOE_TC_MAX_WARPS][AFMOE_MMA_M][AFMOE_MMA_K];
    __shared__ unsigned short smem_b[AFMOE_TC_MAX_WARPS][AFMOE_MMA_N][AFMOE_MMA_K];

    int group_id = lane >> 2;
    int tid_in_group = lane & 3;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int k_base = 0; k_base < cols; k_base += AFMOE_MMA_K) {
        // Cooperative load of A[16, 16] (from float32 activations rounded to BF16)
        // and B[8, 16] (from BF16 weight matrix rows) by the 32 lanes of the warp.
        for (int idx = lane; idx < AFMOE_MMA_M * AFMOE_MMA_K; idx += 32) {
            int m_i = idx >> 4;
            int k_i = idx & 15;
            int gm = m_base + m_i;
            int gk = k_base + k_i;
            unsigned short bits = 0;
            if (gm < tokens && gk < cols) {
                bits = afmoe_tc_f32_to_bf16_bits(x[(unsigned long long)gm * cols + gk]);
            }
            smem_a[warp_id][m_i][k_i] = bits;
        }
        for (int idx = lane; idx < AFMOE_MMA_N * AFMOE_MMA_K; idx += 32) {
            int n_i = idx >> 4;
            int k_i = idx & 15;
            int gn = n_Base + n_i;
            int gk = k_base + k_i;
            unsigned short bits = 0;
            if (gn < rows && gk < cols) {
                bits = weight[(unsigned long long)gn * cols + gk];
            }
            smem_b[warp_id][n_i][k_i] = bits;
        }
        __syncwarp();

        int k_lo = tid_in_group << 1;
        int k_hi = k_lo + 8;
        unsigned int a0 = afmoe_tc_pack_bf16x2(smem_a[warp_id][group_id][k_lo], smem_a[warp_id][group_id][k_lo + 1]);
        unsigned int a1 = afmoe_tc_pack_bf16x2(smem_a[warp_id][group_id + 8][k_lo], smem_a[warp_id][group_id + 8][k_lo + 1]);
        unsigned int a2 = afmoe_tc_pack_bf16x2(smem_a[warp_id][group_id][k_hi], smem_a[warp_id][group_id][k_hi + 1]);
        unsigned int a3 = afmoe_tc_pack_bf16x2(smem_a[warp_id][group_id + 8][k_hi], smem_a[warp_id][group_id + 8][k_hi + 1]);

        unsigned int b0 = afmoe_tc_pack_bf16x2(smem_b[warp_id][group_id][k_lo], smem_b[warp_id][group_id][k_lo + 1]);
        unsigned int b1 = afmoe_tc_pack_bf16x2(smem_b[warp_id][group_id][k_hi], smem_b[warp_id][group_id][k_hi + 1]);

        afmoe_tc_mma_m16n8k16_bf16(
            d0, d1, d2, d3,
            a0, a1, a2, a3,
            b0, b1,
            smem_a[warp_id], smem_b[warp_id], lane
        );
        __syncwarp();
    }

    int m0 = m_base + group_id;
    int m1 = m_base + group_id + 8;
    int n0 = n_Base + (tid_in_group << 1);
    int n1 = n0 + 1;

    if (m0 < tokens) {
        if (n0 < rows) out[(unsigned long long)m0 * rows + n0] = round_output ? afmoe_tc_round_bf16(d0) : d0;
        if (n1 < rows) out[(unsigned long long)m0 * rows + n1] = round_output ? afmoe_tc_round_bf16(d1) : d1;
    }
    if (m1 < tokens) {
        if (n0 < rows) out[(unsigned long long)m1 * rows + n0] = round_output ? afmoe_tc_round_bf16(d2) : d2;
        if (n1 < rows) out[(unsigned long long)m1 * rows + n1] = round_output ? afmoe_tc_round_bf16(d3) : d3;
    }
}

// 5. afmoe_grouped_moe_gate_up_mma_bf16: Persistent tile-scheduled Grouped MoE
// GEMM for fused gate_proj + up_proj + SwiGLU across all active experts in a
// single kernel launch.
extern "C" __global__ void afmoe_grouped_moe_gate_up_mma_bf16(
    const float* __restrict__ x,
    const unsigned long long* __restrict__ expert_gate_ptrs,
    const unsigned long long* __restrict__ expert_up_ptrs,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_slots,
    float* __restrict__ activation,
    int hidden, int intermediate, int num_experts, int top_k
) {
    if (hidden <= 0 || intermediate <= 0 || num_experts <= 0 || top_k <= 0) return;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int warps_per_block = blockDim.x >> 5;
    if (warps_per_block < 1) return;

    int global_warp = blockIdx.x * warps_per_block + warp_id;
    int total_warps = gridDim.x * warps_per_block;
    int n_tiles_per_expert = (intermediate - 1) / AFMOE_MMA_N + 1;

    __shared__ unsigned short smem_a[AFMOE_TC_MAX_WARPS][AFMOE_MMA_M][AFMOE_MMA_K];
    __shared__ unsigned short smem_g[AFMOE_TC_MAX_WARPS][AFMOE_MMA_N][AFMOE_MMA_K];
    __shared__ unsigned short smem_u[AFMOE_TC_MAX_WARPS][AFMOE_MMA_N][AFMOE_MMA_K];

    int group_id = lane >> 2;
    int tid_in_group = lane & 3;

    // Persistent tile schedule across all active experts' (m_tile, n_tile)
    long long tile_cursor = 0;
    for (int e = 0; e < num_experts; e++) {
        int begin = expert_offsets[e];
        int end = expert_offsets[e + 1];
        int count = end - begin;
        if (count <= 0) continue;

        int m_tiles = (count - 1) / AFMOE_MMA_M + 1;
        long long expert_tiles = (long long)m_tiles * n_tiles_per_expert;

        const unsigned short* gate_w = reinterpret_cast<const unsigned short*>(expert_gate_ptrs[e]);
        const unsigned short* up_w = reinterpret_cast<const unsigned short*>(expert_up_ptrs[e]);

        int rem = tile_cursor % total_warps;
        int first_local = global_warp - rem;
        if (first_local < 0) first_local += total_warps;
        for (long long local_tile = first_local; local_tile < expert_tiles; local_tile += total_warps) {
            int m_tile = local_tile / n_tiles_per_expert;
            int n_tile = local_tile % n_tiles_per_expert;
            int m_start = begin + m_tile * AFMOE_MMA_M;
            int n_base = n_tile * AFMOE_MMA_N;

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

            for (int k_base = 0; k_base < hidden; k_base += AFMOE_MMA_K) {
                for (int idx = lane; idx < AFMOE_MMA_M * AFMOE_MMA_K; idx += 32) {
                    int m_i = idx >> 4;
                    int k_i = idx & 15;
                    int route_pos = m_start + m_i;
                    int gk = k_base + k_i;
                    unsigned short bits = 0;
                    if (route_pos < end && gk < hidden) {
                        int route = sorted_token_slots[route_pos];
                        int token = route / top_k;
                        bits = afmoe_tc_f32_to_bf16_bits(x[(unsigned long long)token * hidden + gk]);
                    }
                    smem_a[warp_id][m_i][k_i] = bits;
                }
                for (int idx = lane; idx < AFMOE_MMA_N * AFMOE_MMA_K; idx += 32) {
                    int n_i = idx >> 4;
                    int k_i = idx & 15;
                    int gn = n_base + n_i;
                    int gk = k_base + k_i;
                    unsigned short g_bits = 0, u_bits = 0;
                    if (gn < intermediate && gk < hidden) {
                        unsigned long long w_idx = (unsigned long long)gn * hidden + gk;
                        g_bits = gate_w[w_idx];
                        u_bits = up_w[w_idx];
                    }
                    smem_g[warp_id][n_i][k_i] = g_bits;
                    smem_u[warp_id][n_i][k_i] = u_bits;
                }
                __syncwarp();

                int k_lo = tid_in_group << 1;
                int k_hi = k_lo + 8;
                unsigned int a0 = afmoe_tc_pack_bf16x2(smem_a[warp_id][group_id][k_lo], smem_a[warp_id][group_id][k_lo + 1]);
                unsigned int a1 = afmoe_tc_pack_bf16x2(smem_a[warp_id][group_id + 8][k_lo], smem_a[warp_id][group_id + 8][k_lo + 1]);
                unsigned int a2 = afmoe_tc_pack_bf16x2(smem_a[warp_id][group_id][k_hi], smem_a[warp_id][group_id][k_hi + 1]);
                unsigned int a3 = afmoe_tc_pack_bf16x2(smem_a[warp_id][group_id + 8][k_hi], smem_a[warp_id][group_id + 8][k_hi + 1]);

                unsigned int gb0 = afmoe_tc_pack_bf16x2(smem_g[warp_id][group_id][k_lo], smem_g[warp_id][group_id][k_lo + 1]);
                unsigned int gb1 = afmoe_tc_pack_bf16x2(smem_g[warp_id][group_id][k_hi], smem_g[warp_id][group_id][k_hi + 1]);

                unsigned int ub0 = afmoe_tc_pack_bf16x2(smem_u[warp_id][group_id][k_lo], smem_u[warp_id][group_id][k_lo + 1]);
                unsigned int ub1 = afmoe_tc_pack_bf16x2(smem_u[warp_id][group_id][k_hi], smem_u[warp_id][group_id][k_hi + 1]);

                afmoe_tc_mma_m16n8k16_bf16(
                    g0, g1, g2, g3,
                    a0, a1, a2, a3,
                    gb0, gb1,
                    smem_a[warp_id], smem_g[warp_id], lane
                );
                afmoe_tc_mma_m16n8k16_bf16(
                    u0, u1, u2, u3,
                    a0, a1, a2, a3,
                    ub0, ub1,
                    smem_a[warp_id], smem_u[warp_id], lane
                );
                __syncwarp();
            }

            int r_pos0 = m_start + group_id;
            int r_pos1 = m_start + group_id + 8;
            int n0 = n_base + (tid_in_group << 1);
            int n1 = n0 + 1;

            if (r_pos0 < end) {
                int route0 = sorted_token_slots[r_pos0];
                if (n0 < intermediate) activation[(unsigned long long)route0 * intermediate + n0] = afmoe_tc_swiglu(g0, u0);
                if (n1 < intermediate) activation[(unsigned long long)route0 * intermediate + n1] = afmoe_tc_swiglu(g1, u1);
            }
            if (r_pos1 < end) {
                int route1 = sorted_token_slots[r_pos1];
                if (n0 < intermediate) activation[(unsigned long long)route1 * intermediate + n0] = afmoe_tc_swiglu(g2, u2);
                if (n1 < intermediate) activation[(unsigned long long)route1 * intermediate + n1] = afmoe_tc_swiglu(g3, u3);
            }
        }
        tile_cursor += expert_tiles;
    }
}

// 6. afmoe_grouped_moe_down_mma_bf16: Persistent tile-scheduled Grouped MoE
// GEMM for down_proj across all active experts in a single launch.
extern "C" __global__ void afmoe_grouped_moe_down_mma_bf16(
    const float* __restrict__ activation,
    const unsigned long long* __restrict__ expert_down_ptrs,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_slots,
    float* __restrict__ output,
    int intermediate, int hidden, int num_experts
) {
    if (intermediate <= 0 || hidden <= 0 || num_experts <= 0) return;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int warps_per_block = blockDim.x >> 5;
    if (warps_per_block < 1) return;

    int global_warp = blockIdx.x * warps_per_block + warp_id;
    int total_warps = gridDim.x * warps_per_block;
    int n_tiles_per_expert = (hidden - 1) / AFMOE_MMA_N + 1;

    __shared__ unsigned short smem_a[AFMOE_TC_MAX_WARPS][AFMOE_MMA_M][AFMOE_MMA_K];
    __shared__ unsigned short smem_b[AFMOE_TC_MAX_WARPS][AFMOE_MMA_N][AFMOE_MMA_K];

    int group_id = lane >> 2;
    int tid_in_group = lane & 3;

    long long tile_cursor = 0;
    for (int e = 0; e < num_experts; e++) {
        int begin = expert_offsets[e];
        int end = expert_offsets[e + 1];
        int count = end - begin;
        if (count <= 0) continue;

        int m_tiles = (count - 1) / AFMOE_MMA_M + 1;
        long long expert_tiles = (long long)m_tiles * n_tiles_per_expert;

        const unsigned short* down_w = reinterpret_cast<const unsigned short*>(expert_down_ptrs[e]);

        int rem = tile_cursor % total_warps;
        int first_local = global_warp - rem;
        if (first_local < 0) first_local += total_warps;
        for (long long local_tile = first_local; local_tile < expert_tiles; local_tile += total_warps) {
            int m_tile = local_tile / n_tiles_per_expert;
            int n_tile = local_tile % n_tiles_per_expert;
            int m_start = begin + m_tile * AFMOE_MMA_M;
            int n_base = n_tile * AFMOE_MMA_N;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

            for (int k_base = 0; k_base < intermediate; k_base += AFMOE_MMA_K) {
                for (int idx = lane; idx < AFMOE_MMA_M * AFMOE_MMA_K; idx += 32) {
                    int m_i = idx >> 4;
                    int k_i = idx & 15;
                    int route_pos = m_start + m_i;
                    int gk = k_base + k_i;
                    unsigned short bits = 0;
                    if (route_pos < end && gk < intermediate) {
                        int route = sorted_token_slots[route_pos];
                        bits = afmoe_tc_f32_to_bf16_bits(activation[(unsigned long long)route * intermediate + gk]);
                    }
                    smem_a[warp_id][m_i][k_i] = bits;
                }
                for (int idx = lane; idx < AFMOE_MMA_N * AFMOE_MMA_K; idx += 32) {
                    int n_i = idx >> 4;
                    int k_i = idx & 15;
                    int gn = n_base + n_i;
                    int gk = k_base + k_i;
                    unsigned short bits = 0;
                    if (gn < hidden && gk < intermediate) {
                        bits = down_w[(unsigned long long)gn * intermediate + gk];
                    }
                    smem_b[warp_id][n_i][k_i] = bits;
                }
                __syncwarp();

                int k_lo = tid_in_group << 1;
                int k_hi = k_lo + 8;
                unsigned int a0 = afmoe_tc_pack_bf16x2(smem_a[warp_id][group_id][k_lo], smem_a[warp_id][group_id][k_lo + 1]);
                unsigned int a1 = afmoe_tc_pack_bf16x2(smem_a[warp_id][group_id + 8][k_lo], smem_a[warp_id][group_id + 8][k_lo + 1]);
                unsigned int a2 = afmoe_tc_pack_bf16x2(smem_a[warp_id][group_id][k_hi], smem_a[warp_id][group_id][k_hi + 1]);
                unsigned int a3 = afmoe_tc_pack_bf16x2(smem_a[warp_id][group_id + 8][k_hi], smem_a[warp_id][group_id + 8][k_hi + 1]);

                unsigned int b0 = afmoe_tc_pack_bf16x2(smem_b[warp_id][group_id][k_lo], smem_b[warp_id][group_id][k_lo + 1]);
                unsigned int b1 = afmoe_tc_pack_bf16x2(smem_b[warp_id][group_id][k_hi], smem_b[warp_id][group_id][k_hi + 1]);

                afmoe_tc_mma_m16n8k16_bf16(
                    d0, d1, d2, d3,
                    a0, a1, a2, a3,
                    b0, b1,
                    smem_a[warp_id], smem_b[warp_id], lane
                );
                __syncwarp();
            }

            int r_pos0 = m_start + group_id;
            int r_pos1 = m_start + group_id + 8;
            int n0 = n_base + (tid_in_group << 1);
            int n1 = n0 + 1;

            if (r_pos0 < end) {
                int route0 = sorted_token_slots[r_pos0];
                if (n0 < hidden) output[(unsigned long long)route0 * hidden + n0] = afmoe_tc_round_bf16(d0);
                if (n1 < hidden) output[(unsigned long long)route0 * hidden + n1] = afmoe_tc_round_bf16(d1);
            }
            if (r_pos1 < end) {
                int route1 = sorted_token_slots[r_pos1];
                if (n0 < hidden) output[(unsigned long long)route1 * hidden + n0] = afmoe_tc_round_bf16(d2);
                if (n1 < hidden) output[(unsigned long long)route1 * hidden + n1] = afmoe_tc_round_bf16(d3);
            }
        }
        tile_cursor += expert_tiles;
    }
}

// 7. afmoe_grouped_moe_gate_up_mxfp8: Persistent tile-scheduled Grouped MoE
// Gate+Up+SwiGLU kernel for MXFP8 (E4M3 weights + E8M0 per-32 block scales)
// on sm_103a.
extern "C" __global__ void afmoe_grouped_moe_gate_up_mxfp8(
    const float* __restrict__ x,
    const unsigned long long* __restrict__ expert_gate_e4m3_ptrs,
    const unsigned long long* __restrict__ expert_gate_scale_ptrs,
    const unsigned long long* __restrict__ expert_up_e4m3_ptrs,
    const unsigned long long* __restrict__ expert_up_scale_ptrs,
    const int* __restrict__ expert_offsets,
    const int* __restrict__ sorted_token_slots,
    float* __restrict__ activation,
    int hidden, int intermediate, int num_experts, int top_k
) {
    if (hidden <= 0 || intermediate <= 0 || num_experts <= 0 || top_k <= 0) return;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    int warps_per_block = blockDim.x >> 5;
    if (warps_per_block < 1) return;

    int global_warp = blockIdx.x * warps_per_block + warp_id;
    int total_warps = gridDim.x * warps_per_block;
    int n_tiles_per_expert = (intermediate - 1) / AFMOE_MMA_N + 1;
    int blocks_per_row = (hidden + 31) >> 5;

    __shared__ unsigned short smem_a[AFMOE_TC_MAX_WARPS][AFMOE_MMA_M][AFMOE_MMA_K];
    __shared__ unsigned short smem_g[AFMOE_TC_MAX_WARPS][AFMOE_MMA_N][AFMOE_MMA_K];
    __shared__ unsigned short smem_u[AFMOE_TC_MAX_WARPS][AFMOE_MMA_N][AFMOE_MMA_K];

    int group_id = lane >> 2;
    int tid_in_group = lane & 3;

    long long tile_cursor = 0;
    for (int e = 0; e < num_experts; e++) {
        int begin = expert_offsets[e];
        int end = expert_offsets[e + 1];
        int count = end - begin;
        if (count <= 0) continue;

        int m_tiles = (count - 1) / AFMOE_MMA_M + 1;
        long long expert_tiles = (long long)m_tiles * n_tiles_per_expert;

        const unsigned char* gate_e4m3 = reinterpret_cast<const unsigned char*>(expert_gate_e4m3_ptrs[e]);
        const unsigned char* gate_s8 = reinterpret_cast<const unsigned char*>(expert_gate_scale_ptrs[e]);
        const unsigned char* up_e4m3 = reinterpret_cast<const unsigned char*>(expert_up_e4m3_ptrs[e]);
        const unsigned char* up_s8 = reinterpret_cast<const unsigned char*>(expert_up_scale_ptrs[e]);

        int rem = tile_cursor % total_warps;
        int first_local = global_warp - rem;
        if (first_local < 0) first_local += total_warps;
        for (long long local_tile = first_local; local_tile < expert_tiles; local_tile += total_warps) {
            int m_tile = local_tile / n_tiles_per_expert;
            int n_tile = local_tile % n_tiles_per_expert;
            int m_start = begin + m_tile * AFMOE_MMA_M;
            int n_base = n_tile * AFMOE_MMA_N;

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f;

            for (int k_base = 0; k_base < hidden; k_base += AFMOE_MMA_K) {
                for (int idx = lane; idx < AFMOE_MMA_M * AFMOE_MMA_K; idx += 32) {
                    int m_i = idx >> 4;
                    int k_i = idx & 15;
                    int route_pos = m_start + m_i;
                    int gk = k_base + k_i;
                    unsigned short bits = 0;
                    if (route_pos < end && gk < hidden) {
                        int route = sorted_token_slots[route_pos];
                        int token = route / top_k;
                        bits = afmoe_tc_f32_to_bf16_bits(x[(unsigned long long)token * hidden + gk]);
                    }
                    smem_a[warp_id][m_i][k_i] = bits;
                }
                for (int idx = lane; idx < AFMOE_MMA_N * AFMOE_MMA_K; idx += 32) {
                    int n_i = idx >> 4;
                    int k_i = idx & 15;
                    int gn = n_base + n_i;
                    int gk = k_base + k_i;
                    unsigned short g_bits = 0, u_bits = 0;
                    if (gn < intermediate && gk < hidden) {
                        unsigned long long w_idx = (unsigned long long)gn * hidden + gk;
                        unsigned long long s_idx = (unsigned long long)gn * blocks_per_row + (gk >> 5);
                        float g_val = __fmul_rn(afmoe_tc_e4m3_to_f32(gate_e4m3[w_idx]), afmoe_tc_e8m0_to_f32(gate_s8[s_idx]));
                        float u_val = __fmul_rn(afmoe_tc_e4m3_to_f32(up_e4m3[w_idx]), afmoe_tc_e8m0_to_f32(up_s8[s_idx]));
                        g_bits = afmoe_tc_f32_to_bf16_bits(g_val);
                        u_bits = afmoe_tc_f32_to_bf16_bits(u_val);
                    }
                    smem_g[warp_id][n_i][k_i] = g_bits;
                    smem_u[warp_id][n_i][k_i] = u_bits;
                }
                __syncwarp();

                int k_lo = tid_in_group << 1;
                int k_hi = k_lo + 8;
                unsigned int a0 = afmoe_tc_pack_bf16x2(smem_a[warp_id][group_id][k_lo], smem_a[warp_id][group_id][k_lo + 1]);
                unsigned int a1 = afmoe_tc_pack_bf16x2(smem_a[warp_id][group_id + 8][k_lo], smem_a[warp_id][group_id + 8][k_lo + 1]);
                unsigned int a2 = afmoe_tc_pack_bf16x2(smem_a[warp_id][group_id][k_hi], smem_a[warp_id][group_id][k_hi + 1]);
                unsigned int a3 = afmoe_tc_pack_bf16x2(smem_a[warp_id][group_id + 8][k_hi], smem_a[warp_id][group_id + 8][k_hi + 1]);

                unsigned int gb0 = afmoe_tc_pack_bf16x2(smem_g[warp_id][group_id][k_lo], smem_g[warp_id][group_id][k_lo + 1]);
                unsigned int gb1 = afmoe_tc_pack_bf16x2(smem_g[warp_id][group_id][k_hi], smem_g[warp_id][group_id][k_hi + 1]);

                unsigned int ub0 = afmoe_tc_pack_bf16x2(smem_u[warp_id][group_id][k_lo], smem_u[warp_id][group_id][k_lo + 1]);
                unsigned int ub1 = afmoe_tc_pack_bf16x2(smem_u[warp_id][group_id][k_hi], smem_u[warp_id][group_id][k_hi + 1]);

                afmoe_tc_mma_m16n8k16_bf16(
                    g0, g1, g2, g3,
                    a0, a1, a2, a3,
                    gb0, gb1,
                    smem_a[warp_id], smem_g[warp_id], lane
                );
                afmoe_tc_mma_m16n8k16_bf16(
                    u0, u1, u2, u3,
                    a0, a1, a2, a3,
                    ub0, ub1,
                    smem_a[warp_id], smem_u[warp_id], lane
                );
                __syncwarp();
            }

            int r_pos0 = m_start + group_id;
            int r_pos1 = m_start + group_id + 8;
            int n0 = n_base + (tid_in_group << 1);
            int n1 = n0 + 1;

            if (r_pos0 < end) {
                int route0 = sorted_token_slots[r_pos0];
                if (n0 < intermediate) activation[(unsigned long long)route0 * intermediate + n0] = afmoe_tc_swiglu(g0, u0);
                if (n1 < intermediate) activation[(unsigned long long)route0 * intermediate + n1] = afmoe_tc_swiglu(g1, u1);
            }
            if (r_pos1 < end) {
                int route1 = sorted_token_slots[r_pos1];
                if (n0 < intermediate) activation[(unsigned long long)route1 * intermediate + n0] = afmoe_tc_swiglu(g2, u2);
                if (n1 < intermediate) activation[(unsigned long long)route1 * intermediate + n1] = afmoe_tc_swiglu(g3, u3);
            }
        }
        tile_cursor += expert_tiles;
    }
}
