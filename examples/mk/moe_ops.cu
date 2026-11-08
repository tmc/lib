// Model-agnostic Tensor Core prefill, MoE routing/bucketing/combine,
// and CUDA-Graph-capturable fused decode kernels.
//
// Kernels included:
//   - mk_tile_linear_bf16, mk_tile_gate_up_bf16, mk_tile_routed_gate_up_bf16, mk_tile_routed_down_bf16
//   - mk_mma_linear64_bf16, mk_mma_linear128_bf16, mk_mma_linear4_bf16, mk_mma_gate_up_bf16,
//     mk_mma_routed_gate_up_bf16, mk_mma_routed_down_bf16
//   - mk_attention_prefill_tc_bf16
//   - mk_moe_dot_bf16, mk_moe_dot2_bf16, mk_moe_route_tokens, mk_moe_bucket_routes, mk_moe_combine_tokens
//   - mk_embed_norm_at_bf16, mk_add_norm_bf16, mk_qkvg_at_bf16, mk_qk_norm_rope_at_bf16,
//     mk_qk_norm_rope_tokens_bf16, mk_attention_scores_at_bf16, mk_attention_output_at_bf16,
//     mk_argmax_stage1_bf16, mk_argmax_stage2_f32

#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;

#ifndef FLT_MAX
#define FLT_MAX 3.402823466e+38F
#endif

struct __align__(2) __nv_bfloat16 {
    unsigned short __x;
};

struct __align__(4) __nv_bfloat162 {
    __nv_bfloat16 x;
    __nv_bfloat16 y;
};

__device__ __forceinline__ float __bfloat162float(__nv_bfloat16 a) {
    return __uint_as_float(static_cast<unsigned int>(a.__x) << 16);
}

__device__ __forceinline__ __nv_bfloat16 __float2bfloat16_rn(float f) {
    unsigned int bits = __float_as_uint(f);
    if ((bits & 0x7fffffffU) > 0x7f800000U) {
        __nv_bfloat16 nan_val = {0x7fffU};
        return nan_val;
    }
    unsigned int rounding_bias = 0x00007fffU + ((bits >> 16) & 1U);
    __nv_bfloat16 res = {static_cast<unsigned short>((bits + rounding_bias) >> 16)};
    return res;
}

__device__ __forceinline__ float2 __bfloat1622float2(__nv_bfloat162 a) {
    float2 res;
    res.x = __bfloat162float(a.x);
    res.y = __bfloat162float(a.y);
    return res;
}
#else
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#endif

#define MK_MOE_FAULT_NONE 0
#define MK_MOE_FAULT_NAN_INF 1
#define MK_MOE_FAULT_INVALID_ARG 2
#define MK_MOE_FAULT_RANGE 3

#define MK_MOE_SCORE_SOFTMAX 0
#define MK_MOE_SCORE_SIGMOID 1

#define MK_MOE_ACT_SILU 0
#define MK_MOE_ACT_RELU2 1

#define MK_MOE_MAX_EXPERTS 256
#define MK_MOE_ROUTE_BLOCK_THREADS 128

namespace mk_moe_device {

__device__ __forceinline__ int check_finite_f32(float x) {
    return ((__float_as_uint(x) & 0x7fffffffU) < 0x7f800000U) ? 1 : 0;
}

__device__ __forceinline__ float2 ldg_bf162_f2(const __nv_bfloat16* p) {
    uint32_t bits = __ldg(reinterpret_cast<const uint32_t*>(p));
    float2 res;
    res.x = __uint_as_float(bits << 16);
    res.y = __uint_as_float(bits & 0xffff0000U);
    return res;
}

__device__ __forceinline__ float bf16_to_f32(__nv_bfloat16 x) {
    return __bfloat162float(x);
}

__device__ __forceinline__ __nv_bfloat16 f32_to_bf16(float x) {
    return __float2bfloat16_rn(x);
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float activate_f32(float x, int act_kind) {
    if (act_kind == MK_MOE_ACT_RELU2) {
        float r = x > 0.0f ? x : 0.0f;
        return r * r;
    }
    return silu_f32(x);
}

__device__ __forceinline__ float block_reduce_sum(float val, float* shared_warp_sums) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;

    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    if (lane == 0) {
        shared_warp_sums[warp] = val;
    }
    __syncthreads();

    float block_sum = 0.0f;
    if (warp == 0) {
        block_sum = (lane < num_warps) ? shared_warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_sum += __shfl_down_sync(0xffffffffu, block_sum, offset);
        }
        if (lane == 0) {
            shared_warp_sums[0] = block_sum;
        }
    }
    __syncthreads();
    return shared_warp_sums[0];
}

// Single-barrier block sum reduction when only thread 0 consumes the result.
__device__ __forceinline__ float block_reduce_sum_thread0(float val, float* shared_warp_sums) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;

    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    if (lane == 0) {
        shared_warp_sums[warp] = val;
    }
    __syncthreads();

    float block_sum = 0.0f;
    if (warp == 0) {
        block_sum = (lane < num_warps) ? shared_warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            block_sum += __shfl_down_sync(0xffffffffu, block_sum, offset);
        }
    }
    return block_sum;
}

__device__ __forceinline__ float block_reduce_max(float val, float* shared_warp_max) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;

    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_down_sync(0xffffffffu, val, offset);
        val = fmaxf(val, other);
    }
    if (lane == 0) {
        shared_warp_max[warp] = val;
    }
    __syncthreads();

    float block_max = -FLT_MAX;
    if (warp == 0) {
        block_max = (lane < num_warps) ? shared_warp_max[lane] : -FLT_MAX;
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other = __shfl_down_sync(0xffffffffu, block_max, offset);
            block_max = fmaxf(block_max, other);
        }
        if (lane == 0) {
            shared_warp_max[0] = block_max;
        }
    }
    __syncthreads();
    return shared_warp_max[0];
}

// -----------------------------------------------------------------------------
// Register-tiled BF16 GEMM helpers (BM=64, BN=64, BK=32, TM=4, TN=4)
// -----------------------------------------------------------------------------
#define MK_TILE_BM 64
#define MK_TILE_BN 64
#define MK_TILE_BK 32
#define MK_TILE_TM 4
#define MK_TILE_TN 4
#define MK_TILE_PAD 4
#define MK_TILE_STRIDE (MK_TILE_BK + MK_TILE_PAD)
#define MK_TILE_THREADS 256

__device__ __forceinline__ void tile_load_Direct(
    float (&s_tile)[MK_TILE_BM][MK_TILE_STRIDE],
    const __nv_bfloat16* __restrict__ g_mat,
    int row_base,
    int max_rows,
    int k_base,
    int in_features,
    int tid
) {
    for (int idx = tid; idx < MK_TILE_BM * (MK_TILE_BK / 2); idx += MK_TILE_THREADS) {
        int r = idx >> 4;
        int c2 = (idx & 15) << 1;
        int gr = row_base + r;
        int gc = k_base + c2;
        float v0 = 0.0f;
        float v1 = 0.0f;
        if (gr < max_rows) {
            const __nv_bfloat16* row_ptr = g_mat + (size_t)gr * (size_t)in_features + gc;
            if (gc + 1 < in_features) {
                __nv_bfloat162 pair = *reinterpret_cast<const __nv_bfloat162*>(row_ptr);
                float2 f2 = __bfloat1622float2(pair);
                v0 = f2.x;
                v1 = f2.y;
            } else if (gc < in_features) {
                v0 = __bfloat162float(row_ptr[0]);
            }
        }
        s_tile[r][c2] = v0;
        s_tile[r][c2 + 1] = v1;
    }
}

__device__ __forceinline__ void tile_load_Indexed(
    float (&s_tile)[MK_TILE_BM][MK_TILE_STRIDE],
    const __nv_bfloat16* __restrict__ g_mat,
    const int32_t* __restrict__ row_indices,
    int row_base,
    int max_rows,
    int k_base,
    int in_features,
    int tid
) {
    for (int idx = tid; idx < MK_TILE_BM * (MK_TILE_BK / 2); idx += MK_TILE_THREADS) {
        int r = idx >> 4;
        int c2 = (idx & 15) << 1;
        int logical_r = row_base + r;
        int gc = k_base + c2;
        float v0 = 0.0f;
        float v1 = 0.0f;
        if (logical_r < max_rows) {
            int gr = row_indices[logical_r];
            const __nv_bfloat16* row_ptr = g_mat + (size_t)gr * (size_t)in_features + gc;
            if (gc + 1 < in_features) {
                __nv_bfloat162 pair = *reinterpret_cast<const __nv_bfloat162*>(row_ptr);
                float2 f2 = __bfloat1622float2(pair);
                v0 = f2.x;
                v1 = f2.y;
            } else if (gc < in_features) {
                v0 = __bfloat162float(row_ptr[0]);
            }
        }
        s_tile[r][c2] = v0;
        s_tile[r][c2 + 1] = v1;
    }
}

__device__ __forceinline__ void tile_mma_4x4(
    float (&acc)[MK_TILE_TM][MK_TILE_TN],
    const float (&s_a)[MK_TILE_BM][MK_TILE_STRIDE],
    const float (&s_b)[MK_TILE_BN][MK_TILE_STRIDE],
    int ty,
    int tx
) {
    #pragma unroll
    for (int kk = 0; kk < MK_TILE_BK; ++kk) {
        float a_reg[MK_TILE_TM];
        float b_reg[MK_TILE_TN];
        #pragma unroll
        for (int i = 0; i < MK_TILE_TM; ++i) {
            a_reg[i] = s_a[ty * MK_TILE_TM + i][kk];
        }
        #pragma unroll
        for (int j = 0; j < MK_TILE_TN; ++j) {
            b_reg[j] = s_b[tx * MK_TILE_TN + j][kk];
        }
        #pragma unroll
        for (int i = 0; i < MK_TILE_TM; ++i) {
            #pragma unroll
            for (int j = 0; j < MK_TILE_TN; ++j) {
                acc[i][j] = fmaf(a_reg[i], b_reg[j], acc[i][j]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// Tensor Core mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 helpers
// -----------------------------------------------------------------------------
#define MK_MMA_BM 64
#define MK_MMA_BM128 128
#define MK_MMA_BN 64
#define MK_MMA_BK 32
#define MK_MMA_PAD 8
#define MK_MMA_STRIDE (MK_MMA_BK + MK_MMA_PAD)
#define MK_MMA_THREADS 256
#define MK_MMA_STAGES 3

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
#else
    const __nv_bfloat16* pa0 = reinterpret_cast<const __nv_bfloat16*>(&a0);
    const __nv_bfloat16* pa1 = reinterpret_cast<const __nv_bfloat16*>(&a1);
    const __nv_bfloat16* pa2 = reinterpret_cast<const __nv_bfloat16*>(&a2);
    const __nv_bfloat16* pa3 = reinterpret_cast<const __nv_bfloat16*>(&a3);
    const __nv_bfloat16* pb0 = reinterpret_cast<const __nv_bfloat16*>(&b0);
    const __nv_bfloat16* pb1 = reinterpret_cast<const __nv_bfloat16*>(&b1);
    d0 += __bfloat162float(pa0[0]) * __bfloat162float(pb0[0]) + __bfloat162float(pa2[0]) * __bfloat162float(pb1[0]);
    d1 += __bfloat162float(pa0[1]) * __bfloat162float(pb0[1]) + __bfloat162float(pa2[1]) * __bfloat162float(pb1[1]);
    d2 += __bfloat162float(pa1[0]) * __bfloat162float(pb0[0]) + __bfloat162float(pa3[0]) * __bfloat162float(pb1[0]);
    d3 += __bfloat162float(pa1[1]) * __bfloat162float(pb0[1]) + __bfloat162float(pa3[1]) * __bfloat162float(pb1[1]);
#endif
}

__device__ __forceinline__ void cp_async_ca_16b(void* smem_ptr, const void* gmem_ptr, int src_bytes) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    unsigned int smem_u32 = static_cast<unsigned int>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.ca.shared.global.L2::128B [%0], [%1], 16, %2;\n"
        :
        : "r"(smem_u32), "l"(gmem_ptr), "r"(src_bytes)
        : "memory"
    );
#else
    uint4 z = make_uint4(0, 0, 0, 0);
    if (src_bytes == 16) {
        z = *reinterpret_cast<const uint4*>(gmem_ptr);
    }
    *reinterpret_cast<uint4*>(smem_ptr) = z;
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N) : "memory");
#endif
}

template <int ROWS>
__device__ __forceinline__ void mma_load_tile_async(
    __nv_bfloat16 (&s_tile)[ROWS][MK_MMA_STRIDE],
    const __nv_bfloat16* __restrict__ g_mat,
    int row_base,
    int max_rows,
    int k_base,
    int in_features,
    int tid
) {
    const bool full_k = (k_base + MK_MMA_BK <= in_features) && ((in_features & 7) == 0);
    if (full_k) {
        if (row_base + ROWS <= max_rows) {
            #pragma unroll
            for (int idx = tid; idx < ROWS * 4; idx += MK_MMA_THREADS) {
                int r = idx >> 2;
                int c8 = (idx & 3) << 3;
                const __nv_bfloat16* gptr = g_mat + (size_t)(row_base + r) * (size_t)in_features + (k_base + c8);
                cp_async_ca_16b(&s_tile[r][c8], gptr, 16);
            }
        } else {
            #pragma unroll
            for (int idx = tid; idx < ROWS * 4; idx += MK_MMA_THREADS) {
                int r = idx >> 2;
                int c8 = (idx & 3) << 3;
                int gr = row_base + r;
                int src_bytes = (gr < max_rows) ? 16 : 0;
                const __nv_bfloat16* gptr = (gr < max_rows)
                    ? (g_mat + (size_t)gr * (size_t)in_features + (k_base + c8))
                    : g_mat;
                cp_async_ca_16b(&s_tile[r][c8], gptr, src_bytes);
            }
        }
    } else {
        for (int idx = tid; idx < ROWS * 16; idx += MK_MMA_THREADS) {
            int r = idx >> 4;
            int c2 = (idx & 15) << 1;
            int gr = row_base + r;
            int gc = k_base + c2;
            __nv_bfloat16 v0 = __float2bfloat16_rn(0.0f);
            __nv_bfloat16 v1 = __float2bfloat16_rn(0.0f);
            if (gr < max_rows) {
                const __nv_bfloat16* row_ptr = g_mat + (size_t)gr * (size_t)in_features + gc;
                if (gc + 1 < in_features) {
                    __nv_bfloat162 pair = *reinterpret_cast<const __nv_bfloat162*>(row_ptr);
                    v0 = pair.x;
                    v1 = pair.y;
                } else if (gc < in_features) {
                    v0 = row_ptr[0];
                }
            }
            s_tile[r][c2] = v0;
            s_tile[r][c2 + 1] = v1;
        }
    }
}

template <int ROWS>
__device__ __forceinline__ void mma_load_indexed_async(
    __nv_bfloat16 (&s_tile)[ROWS][MK_MMA_STRIDE],
    const __nv_bfloat16* __restrict__ g_mat,
    const int32_t* __restrict__ row_indices,
    int row_base,
    int max_rows,
    int k_base,
    int in_features,
    int tid
) {
    const bool full_k = (k_base + MK_MMA_BK <= in_features) && ((in_features & 7) == 0);
    if (full_k) {
        if (row_base + ROWS <= max_rows) {
            #pragma unroll
            for (int idx = tid; idx < ROWS * 4; idx += MK_MMA_THREADS) {
                int r = idx >> 2;
                int c8 = (idx & 3) << 3;
                int gr = row_indices[row_base + r];
                const __nv_bfloat16* gptr = g_mat + (size_t)gr * (size_t)in_features + (k_base + c8);
                cp_async_ca_16b(&s_tile[r][c8], gptr, 16);
            }
        } else {
            #pragma unroll
            for (int idx = tid; idx < ROWS * 4; idx += MK_MMA_THREADS) {
                int r = idx >> 2;
                int c8 = (idx & 3) << 3;
                int logical_r = row_base + r;
                int valid = (logical_r < max_rows);
                int gr = valid ? row_indices[logical_r] : 0;
                const __nv_bfloat16* gptr = valid
                    ? (g_mat + (size_t)gr * (size_t)in_features + (k_base + c8))
                    : g_mat;
                cp_async_ca_16b(&s_tile[r][c8], gptr, valid ? 16 : 0);
            }
        }
    } else {
        for (int idx = tid; idx < ROWS * 16; idx += MK_MMA_THREADS) {
            int r = idx >> 4;
            int c2 = (idx & 15) << 1;
            int logical_r = row_base + r;
            int gc = k_base + c2;
            __nv_bfloat16 v0 = __float2bfloat16_rn(0.0f);
            __nv_bfloat16 v1 = __float2bfloat16_rn(0.0f);
            if (logical_r < max_rows) {
                int gr = row_indices[logical_r];
                const __nv_bfloat16* row_ptr = g_mat + (size_t)gr * (size_t)in_features + gc;
                if (gc + 1 < in_features) {
                    __nv_bfloat162 pair = *reinterpret_cast<const __nv_bfloat162*>(row_ptr);
                    v0 = pair.x;
                    v1 = pair.y;
                } else if (gc < in_features) {
                    v0 = row_ptr[0];
                }
            }
            s_tile[r][c2] = v0;
            s_tile[r][c2 + 1] = v1;
        }
    }
}

__device__ __forceinline__ void ldmatrix_a_frag(
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    const __nv_bfloat16* smem_base,
    int stride_elems,
    int lane
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int row_in_mat = lane & 15;
    int col_in_mat = (lane >> 4) << 3;
    const __nv_bfloat16* ptr = smem_base + row_in_mat * stride_elems + col_in_mat;
    unsigned int smem_u32 = static_cast<unsigned int>(__cvta_generic_to_shared(ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
        : "r"(smem_u32)
    );
#else
    int group_id = lane >> 2;
    int tid_in_group = lane & 3;
    int c0 = tid_in_group * 2;
    int c1 = c0 + 8;
    a0 = *reinterpret_cast<const uint32_t*>(&smem_base[group_id * stride_elems + c0]);
    a1 = *reinterpret_cast<const uint32_t*>(&smem_base[(group_id + 8) * stride_elems + c0]);
    a2 = *reinterpret_cast<const uint32_t*>(&smem_base[group_id * stride_elems + c1]);
    a3 = *reinterpret_cast<const uint32_t*>(&smem_base[(group_id + 8) * stride_elems + c1]);
#endif
}

__device__ __forceinline__ void ldmatrix_b_frag(
    uint32_t& b0, uint32_t& b1,
    const __nv_bfloat16* smem_base,
    int stride_elems,
    int lane
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int row_in_mat = lane & 7;
    int col_in_mat = ((lane >> 3) & 1) << 3;
    const __nv_bfloat16* ptr = smem_base + row_in_mat * stride_elems + col_in_mat;
    unsigned int smem_u32 = static_cast<unsigned int>(__cvta_generic_to_shared(ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
        : "=r"(b0), "=r"(b1)
        : "r"(smem_u32)
    );
#else
    int group_id = lane >> 2;
    int tid_in_group = lane & 3;
    int c0 = tid_in_group * 2;
    int c1 = c0 + 8;
    b0 = *reinterpret_cast<const uint32_t*>(&smem_base[group_id * stride_elems + c0]);
    b1 = *reinterpret_cast<const uint32_t*>(&smem_base[group_id * stride_elems + c1]);
#endif
}

template <int WARP_M_TILES, int ROWS>
__device__ __forceinline__ void mma_compute_step(
    float (&acc)[WARP_M_TILES][4][4],
    const __nv_bfloat16 (&s_a)[ROWS][MK_MMA_STRIDE],
    const __nv_bfloat16 (&s_b)[MK_MMA_BN][MK_MMA_STRIDE],
    int warp_m,
    int warp_n,
    int lane
) {
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
        int k_off = ks * 16;
        uint32_t a_frag[WARP_M_TILES][4];
        uint32_t b_frag[4][2];

        #pragma unroll
        for (int mt = 0; mt < WARP_M_TILES; ++mt) {
            int m_sub = (warp_m * WARP_M_TILES + mt) * 16;
            ldmatrix_a_frag(
                a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                &s_a[m_sub][k_off], MK_MMA_STRIDE, lane
            );
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int n_sub = (warp_n * 4 + nt) * 8;
            ldmatrix_b_frag(
                b_frag[nt][0], b_frag[nt][1],
                &s_b[n_sub][k_off], MK_MMA_STRIDE, lane
            );
        }
        #pragma unroll
        for (int mt = 0; mt < WARP_M_TILES; ++mt) {
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                mma_m16n8k16_bf16(
                    acc[mt][nt][0], acc[mt][nt][1], acc[mt][nt][2], acc[mt][nt][3],
                    a_frag[mt][0], a_frag[mt][1], a_frag[mt][2], a_frag[mt][3],
                    b_frag[nt][0], b_frag[nt][1]
                );
            }
        }
    }
}

} // namespace mk_moe_device

extern "C" {

// =============================================================================
// Part 1: Register-Tiled Exact BF16 Linear & Routed MoE Kernels
// =============================================================================

__global__ void mk_tile_linear_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int in_features,
    int out_features
) {
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int m_base = blockIdx.y * MK_TILE_BM;
    const int n_base = blockIdx.x * MK_TILE_BN;

    __shared__ float s_a[MK_TILE_BM][MK_TILE_STRIDE];
    __shared__ float s_b[MK_TILE_BN][MK_TILE_STRIDE];

    float acc[MK_TILE_TM][MK_TILE_TN] = {0.0f};

    for (int k_base = 0; k_base < in_features; k_base += MK_TILE_BK) {
        mk_moe_device::tile_load_Direct(s_a, x, m_base, num_tokens, k_base, in_features, tid);
        mk_moe_device::tile_load_Direct(s_b, weight, n_base, out_features, k_base, in_features, tid);
        __syncthreads();
        mk_moe_device::tile_mma_4x4(acc, s_a, s_b, ty, tx);
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < MK_TILE_TM; ++i) {
        int r = m_base + ty * MK_TILE_TM + i;
        if (r < num_tokens) {
            #pragma unroll
            for (int j = 0; j < MK_TILE_TN; ++j) {
                int c = n_base + tx * MK_TILE_TN + j;
                if (c < out_features) {
                    out[(size_t)r * (size_t)out_features + c] = __float2bfloat16_rn(acc[i][j]);
                }
            }
        }
    }
}

__global__ void mk_tile_gate_up_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_w,
    const __nv_bfloat16* __restrict__ up_w,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int hidden_size,
    int intermediate_size,
    int act_kind
) {
    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int m_base = blockIdx.y * MK_TILE_BM;
    const int n_base = blockIdx.x * MK_TILE_BN;

    __shared__ float s_a[MK_TILE_BM][MK_TILE_STRIDE];
    __shared__ float s_b[MK_TILE_BN][MK_TILE_STRIDE];

    float gate_acc[MK_TILE_TM][MK_TILE_TN] = {0.0f};
    float up_acc[MK_TILE_TM][MK_TILE_TN] = {0.0f};

    for (int k_base = 0; k_base < hidden_size; k_base += MK_TILE_BK) {
        mk_moe_device::tile_load_Direct(s_a, x, m_base, num_tokens, k_base, hidden_size, tid);
        mk_moe_device::tile_load_Direct(s_b, gate_w, n_base, intermediate_size, k_base, hidden_size, tid);
        __syncthreads();
        mk_moe_device::tile_mma_4x4(gate_acc, s_a, s_b, ty, tx);
        __syncthreads();

        mk_moe_device::tile_load_Direct(s_b, up_w, n_base, intermediate_size, k_base, hidden_size, tid);
        __syncthreads();
        mk_moe_device::tile_mma_4x4(up_acc, s_a, s_b, ty, tx);
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < MK_TILE_TM; ++i) {
        int r = m_base + ty * MK_TILE_TM + i;
        if (r < num_tokens) {
            #pragma unroll
            for (int j = 0; j < MK_TILE_TN; ++j) {
                int c = n_base + tx * MK_TILE_TN + j;
                if (c < intermediate_size) {
                    float g = mk_moe_device::activate_f32(gate_acc[i][j], act_kind);
                    out[(size_t)r * (size_t)intermediate_size + c] = __float2bfloat16_rn(g * up_acc[i][j]);
                }
            }
        }
    }
}

__global__ void mk_tile_routed_gate_up_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_w_all,
    const __nv_bfloat16* __restrict__ up_w_all,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tokens,
    const int32_t* __restrict__ sorted_slots,
    __nv_bfloat16* __restrict__ inter_out,
    int hidden_size,
    int moe_intermediate_size,
    int act_kind
) {
    const int expert_id = blockIdx.z;
    const int start_idx = expert_offsets[expert_id];
    const int end_idx = expert_offsets[expert_id + 1];
    const int num_routed = end_idx - start_idx;
    const int m_base = blockIdx.y * MK_TILE_BM;
    if (m_base >= num_routed) {
        return;
    }

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int n_base = blockIdx.x * MK_TILE_BN;

    const size_t expert_stride = (size_t)moe_intermediate_size * (size_t)hidden_size;
    const __nv_bfloat16* gate_w = gate_w_all + (size_t)expert_id * expert_stride;
    const __nv_bfloat16* up_w = up_w_all + (size_t)expert_id * expert_stride;
    const int32_t* tok_indices = sorted_tokens + start_idx;

    __shared__ float s_a[MK_TILE_BM][MK_TILE_STRIDE];
    __shared__ float s_b[MK_TILE_BN][MK_TILE_STRIDE];

    float gate_acc[MK_TILE_TM][MK_TILE_TN] = {0.0f};
    float up_acc[MK_TILE_TM][MK_TILE_TN] = {0.0f};

    for (int k_base = 0; k_base < hidden_size; k_base += MK_TILE_BK) {
        mk_moe_device::tile_load_Indexed(s_a, x, tok_indices, m_base, num_routed, k_base, hidden_size, tid);
        mk_moe_device::tile_load_Direct(s_b, gate_w, n_base, moe_intermediate_size, k_base, hidden_size, tid);
        __syncthreads();
        mk_moe_device::tile_mma_4x4(gate_acc, s_a, s_b, ty, tx);
        __syncthreads();

        mk_moe_device::tile_load_Direct(s_b, up_w, n_base, moe_intermediate_size, k_base, hidden_size, tid);
        __syncthreads();
        mk_moe_device::tile_mma_4x4(up_acc, s_a, s_b, ty, tx);
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < MK_TILE_TM; ++i) {
        int r = m_base + ty * MK_TILE_TM + i;
        if (r < num_routed) {
            int slot = sorted_slots[start_idx + r];
            __nv_bfloat16* out_row = inter_out + (size_t)slot * (size_t)moe_intermediate_size;
            #pragma unroll
            for (int j = 0; j < MK_TILE_TN; ++j) {
                int c = n_base + tx * MK_TILE_TN + j;
                if (c < moe_intermediate_size) {
                    float g = mk_moe_device::activate_f32(gate_acc[i][j], act_kind);
                    out_row[c] = __float2bfloat16_rn(g * up_acc[i][j]);
                }
            }
        }
    }
}

__global__ void mk_tile_routed_down_bf16(
    const __nv_bfloat16* __restrict__ inter_in,
    const __nv_bfloat16* __restrict__ down_w_all,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_slots,
    __nv_bfloat16* __restrict__ routed_out,
    int moe_intermediate_size,
    int hidden_size
) {
    const int expert_id = blockIdx.z;
    const int start_idx = expert_offsets[expert_id];
    const int end_idx = expert_offsets[expert_id + 1];
    const int num_routed = end_idx - start_idx;
    const int m_base = blockIdx.y * MK_TILE_BM;
    if (m_base >= num_routed) {
        return;
    }

    const int tid = threadIdx.x;
    const int ty = tid >> 4;
    const int tx = tid & 15;
    const int n_base = blockIdx.x * MK_TILE_BN;

    const size_t expert_stride = (size_t)hidden_size * (size_t)moe_intermediate_size;
    const __nv_bfloat16* down_w = down_w_all + (size_t)expert_id * expert_stride;
    const int32_t* slot_indices = sorted_slots + start_idx;

    __shared__ float s_a[MK_TILE_BM][MK_TILE_STRIDE];
    __shared__ float s_b[MK_TILE_BN][MK_TILE_STRIDE];

    float acc[MK_TILE_TM][MK_TILE_TN] = {0.0f};

    for (int k_base = 0; k_base < moe_intermediate_size; k_base += MK_TILE_BK) {
        mk_moe_device::tile_load_Indexed(s_a, inter_in, slot_indices, m_base, num_routed, k_base, moe_intermediate_size, tid);
        mk_moe_device::tile_load_Direct(s_b, down_w, n_base, hidden_size, k_base, moe_intermediate_size, tid);
        __syncthreads();
        mk_moe_device::tile_mma_4x4(acc, s_a, s_b, ty, tx);
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < MK_TILE_TM; ++i) {
        int r = m_base + ty * MK_TILE_TM + i;
        if (r < num_routed) {
            int slot = slot_indices[r];
            __nv_bfloat16* out_row = routed_out + (size_t)slot * (size_t)hidden_size;
            #pragma unroll
            for (int j = 0; j < MK_TILE_TN; ++j) {
                int c = n_base + tx * MK_TILE_TN + j;
                if (c < hidden_size) {
                    out_row[c] = __float2bfloat16_rn(acc[i][j]);
                }
            }
        }
    }
}

// =============================================================================
// Part 2: Tensor Core mma.sync 3-Stage Pipelined Prefill Kernels
// =============================================================================

__global__ void __launch_bounds__(MK_MMA_THREADS)
mk_mma_linear64_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int in_features,
    int out_features
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int m_base = blockIdx.y * MK_MMA_BM;
    const int n_base = blockIdx.x * MK_MMA_BN;
    if (m_base >= num_tokens || n_base >= out_features) {
        return;
    }

    __shared__ __nv_bfloat16 s_a[MK_MMA_STAGES][MK_MMA_BM][MK_MMA_STRIDE];
    __shared__ __nv_bfloat16 s_b[MK_MMA_STAGES][MK_MMA_BN][MK_MMA_STRIDE];

    float acc[1][4][4] = {0.0f};
    const int num_k_tiles = (in_features + MK_MMA_BK - 1) / MK_MMA_BK;

    #pragma unroll
    for (int s = 0; s < MK_MMA_STAGES - 1; ++s) {
        if (s < num_k_tiles) {
            mk_moe_device::mma_load_tile_async<MK_MMA_BM>(s_a[s], x, m_base, num_tokens, s * MK_MMA_BK, in_features, tid);
            mk_moe_device::mma_load_tile_async<MK_MMA_BN>(s_b[s], weight, n_base, out_features, s * MK_MMA_BK, in_features, tid);
        }
        mk_moe_device::cp_async_commit();
    }

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int preload_kt = kt + MK_MMA_STAGES - 1;
        int preload_stage = preload_kt % MK_MMA_STAGES;
        if (preload_kt < num_k_tiles) {
            mk_moe_device::mma_load_tile_async<MK_MMA_BM>(s_a[preload_stage], x, m_base, num_tokens, preload_kt * MK_MMA_BK, in_features, tid);
            mk_moe_device::mma_load_tile_async<MK_MMA_BN>(s_b[preload_stage], weight, n_base, out_features, preload_kt * MK_MMA_BK, in_features, tid);
        }
        mk_moe_device::cp_async_commit();
        mk_moe_device::cp_async_wait<MK_MMA_STAGES - 1>();
        __syncthreads();

        int compute_stage = kt % MK_MMA_STAGES;
        mk_moe_device::mma_compute_step<1>(acc, s_a[compute_stage], s_b[compute_stage], warp_m, warp_n, lane);
        __syncthreads();
    }

    int group_id = lane >> 2;
    int tid_in_group = lane & 3;
    int r0 = m_base + warp_m * 16 + group_id;
    int r1 = r0 + 8;

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int c0 = n_base + (warp_n * 4 + nt) * 8 + tid_in_group * 2;
        int c1 = c0 + 1;
        if (r0 < num_tokens) {
            if (c0 < out_features) out[(size_t)r0 * (size_t)out_features + c0] = __float2bfloat16_rn(acc[0][nt][0]);
            if (c1 < out_features) out[(size_t)r0 * (size_t)out_features + c1] = __float2bfloat16_rn(acc[0][nt][1]);
        }
        if (r1 < num_tokens) {
            if (c0 < out_features) out[(size_t)r1 * (size_t)out_features + c0] = __float2bfloat16_rn(acc[0][nt][2]);
            if (c1 < out_features) out[(size_t)r1 * (size_t)out_features + c1] = __float2bfloat16_rn(acc[0][nt][3]);
        }
    }
}

__global__ void __launch_bounds__(MK_MMA_THREADS)
mk_mma_linear128_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int in_features,
    int out_features
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int m_base = blockIdx.y * MK_MMA_BM128;
    const int n_base = blockIdx.x * MK_MMA_BN;
    if (m_base >= num_tokens || n_base >= out_features) {
        return;
    }

    __shared__ __nv_bfloat16 s_a[MK_MMA_STAGES][MK_MMA_BM128][MK_MMA_STRIDE];
    __shared__ __nv_bfloat16 s_b[MK_MMA_STAGES][MK_MMA_BN][MK_MMA_STRIDE];

    float acc[2][4][4] = {0.0f};
    const int num_k_tiles = (in_features + MK_MMA_BK - 1) / MK_MMA_BK;

    #pragma unroll
    for (int s = 0; s < MK_MMA_STAGES - 1; ++s) {
        if (s < num_k_tiles) {
            mk_moe_device::mma_load_tile_async<MK_MMA_BM128>(s_a[s], x, m_base, num_tokens, s * MK_MMA_BK, in_features, tid);
            mk_moe_device::mma_load_tile_async<MK_MMA_BN>(s_b[s], weight, n_base, out_features, s * MK_MMA_BK, in_features, tid);
        }
        mk_moe_device::cp_async_commit();
    }

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int preload_kt = kt + MK_MMA_STAGES - 1;
        int preload_stage = preload_kt % MK_MMA_STAGES;
        if (preload_kt < num_k_tiles) {
            mk_moe_device::mma_load_tile_async<MK_MMA_BM128>(s_a[preload_stage], x, m_base, num_tokens, preload_kt * MK_MMA_BK, in_features, tid);
            mk_moe_device::mma_load_tile_async<MK_MMA_BN>(s_b[preload_stage], weight, n_base, out_features, preload_kt * MK_MMA_BK, in_features, tid);
        }
        mk_moe_device::cp_async_commit();
        mk_moe_device::cp_async_wait<MK_MMA_STAGES - 1>();
        __syncthreads();

        int compute_stage = kt % MK_MMA_STAGES;
        mk_moe_device::mma_compute_step<2>(acc, s_a[compute_stage], s_b[compute_stage], warp_m, warp_n, lane);
        __syncthreads();
    }

    int group_id = lane >> 2;
    int tid_in_group = lane & 3;
    #pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        int r0 = m_base + (warp_m * 2 + mt) * 16 + group_id;
        int r1 = r0 + 8;
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int c0 = n_base + (warp_n * 4 + nt) * 8 + tid_in_group * 2;
            int c1 = c0 + 1;
            if (r0 < num_tokens) {
                if (c0 < out_features) out[(size_t)r0 * (size_t)out_features + c0] = __float2bfloat16_rn(acc[mt][nt][0]);
                if (c1 < out_features) out[(size_t)r0 * (size_t)out_features + c1] = __float2bfloat16_rn(acc[mt][nt][1]);
            }
            if (r1 < num_tokens) {
                if (c0 < out_features) out[(size_t)r1 * (size_t)out_features + c0] = __float2bfloat16_rn(acc[mt][nt][2]);
                if (c1 < out_features) out[(size_t)r1 * (size_t)out_features + c1] = __float2bfloat16_rn(acc[mt][nt][3]);
            }
        }
    }
}

__global__ void __launch_bounds__(MK_MMA_THREADS)
mk_mma_linear4_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w0,
    __nv_bfloat16* __restrict__ out0,
    int out_dim0,
    const __nv_bfloat16* __restrict__ w1,
    __nv_bfloat16* __restrict__ out1,
    int out_dim1,
    const __nv_bfloat16* __restrict__ w2,
    __nv_bfloat16* __restrict__ out2,
    int out_dim2,
    const __nv_bfloat16* __restrict__ w3,
    __nv_bfloat16* __restrict__ out3,
    int out_dim3,
    int num_tokens,
    int in_features
) {
    const int tiles0 = (out_dim0 + MK_MMA_BN - 1) / MK_MMA_BN;
    const int tiles1 = (out_dim1 + MK_MMA_BN - 1) / MK_MMA_BN;
    const int tiles2 = (out_dim2 + MK_MMA_BN - 1) / MK_MMA_BN;
    const int bx = blockIdx.x;

    const __nv_bfloat16* weight = nullptr;
    __nv_bfloat16* out = nullptr;
    int out_features = 0;
    int local_bx = 0;

    if (bx < tiles0) {
        weight = w0; out = out0; out_features = out_dim0; local_bx = bx;
    } else if (bx < tiles0 + tiles1) {
        weight = w1; out = out1; out_features = out_dim1; local_bx = bx - tiles0;
    } else if (bx < tiles0 + tiles1 + tiles2) {
        weight = w2; out = out2; out_features = out_dim2; local_bx = bx - (tiles0 + tiles1);
    } else {
        weight = w3; out = out3; out_features = out_dim3; local_bx = bx - (tiles0 + tiles1 + tiles2);
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int m_base = blockIdx.y * MK_MMA_BM;
    const int n_base = local_bx * MK_MMA_BN;
    if (m_base >= num_tokens || n_base >= out_features) {
        return;
    }

    __shared__ __nv_bfloat16 s_a[MK_MMA_STAGES][MK_MMA_BM][MK_MMA_STRIDE];
    __shared__ __nv_bfloat16 s_b[MK_MMA_STAGES][MK_MMA_BN][MK_MMA_STRIDE];

    float acc[1][4][4] = {0.0f};
    const int num_k_tiles = (in_features + MK_MMA_BK - 1) / MK_MMA_BK;

    #pragma unroll
    for (int s = 0; s < MK_MMA_STAGES - 1; ++s) {
        if (s < num_k_tiles) {
            mk_moe_device::mma_load_tile_async<MK_MMA_BM>(s_a[s], x, m_base, num_tokens, s * MK_MMA_BK, in_features, tid);
            mk_moe_device::mma_load_tile_async<MK_MMA_BN>(s_b[s], weight, n_base, out_features, s * MK_MMA_BK, in_features, tid);
        }
        mk_moe_device::cp_async_commit();
    }

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int preload_kt = kt + MK_MMA_STAGES - 1;
        int preload_stage = preload_kt % MK_MMA_STAGES;
        if (preload_kt < num_k_tiles) {
            mk_moe_device::mma_load_tile_async<MK_MMA_BM>(s_a[preload_stage], x, m_base, num_tokens, preload_kt * MK_MMA_BK, in_features, tid);
            mk_moe_device::mma_load_tile_async<MK_MMA_BN>(s_b[preload_stage], weight, n_base, out_features, preload_kt * MK_MMA_BK, in_features, tid);
        }
        mk_moe_device::cp_async_commit();
        mk_moe_device::cp_async_wait<MK_MMA_STAGES - 1>();
        __syncthreads();

        int compute_stage = kt % MK_MMA_STAGES;
        mk_moe_device::mma_compute_step<1>(acc, s_a[compute_stage], s_b[compute_stage], warp_m, warp_n, lane);
        __syncthreads();
    }

    int group_id = lane >> 2;
    int tid_in_group = lane & 3;
    int r0 = m_base + warp_m * 16 + group_id;
    int r1 = r0 + 8;

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int c0 = n_base + (warp_n * 4 + nt) * 8 + tid_in_group * 2;
        int c1 = c0 + 1;
        if (r0 < num_tokens) {
            if (c0 < out_features) out[(size_t)r0 * (size_t)out_features + c0] = __float2bfloat16_rn(acc[0][nt][0]);
            if (c1 < out_features) out[(size_t)r0 * (size_t)out_features + c1] = __float2bfloat16_rn(acc[0][nt][1]);
        }
        if (r1 < num_tokens) {
            if (c0 < out_features) out[(size_t)r1 * (size_t)out_features + c0] = __float2bfloat16_rn(acc[0][nt][2]);
            if (c1 < out_features) out[(size_t)r1 * (size_t)out_features + c1] = __float2bfloat16_rn(acc[0][nt][3]);
        }
    }
}

__global__ void __launch_bounds__(MK_MMA_THREADS)
mk_mma_gate_up_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_w,
    const __nv_bfloat16* __restrict__ up_w,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int hidden_size,
    int intermediate_size,
    int act_kind
) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

    const int m_base = blockIdx.y * MK_MMA_BM;
    const int n_base = blockIdx.x * MK_MMA_BN;
    if (m_base >= num_tokens || n_base >= intermediate_size) {
        return;
    }

    __shared__ __nv_bfloat16 s_a[2][MK_MMA_BM][MK_MMA_STRIDE];
    __shared__ __nv_bfloat16 s_gate[2][MK_MMA_BN][MK_MMA_STRIDE];
    __shared__ __nv_bfloat16 s_up[2][MK_MMA_BN][MK_MMA_STRIDE];

    float gate_acc[1][4][4] = {0.0f};
    float up_acc[1][4][4] = {0.0f};
    const int num_k_tiles = (hidden_size + MK_MMA_BK - 1) / MK_MMA_BK;

    mk_moe_device::mma_load_tile_async<MK_MMA_BM>(s_a[0], x, m_base, num_tokens, 0, hidden_size, tid);
    mk_moe_device::mma_load_tile_async<MK_MMA_BN>(s_gate[0], gate_w, n_base, intermediate_size, 0, hidden_size, tid);
    mk_moe_device::mma_load_tile_async<MK_MMA_BN>(s_up[0], up_w, n_base, intermediate_size, 0, hidden_size, tid);
    mk_moe_device::cp_async_commit();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int next_kt = kt + 1;
        int cur = kt & 1;
        int nxt = next_kt & 1;
        if (next_kt < num_k_tiles) {
            mk_moe_device::mma_load_tile_async<MK_MMA_BM>(s_a[nxt], x, m_base, num_tokens, next_kt * MK_MMA_BK, hidden_size, tid);
            mk_moe_device::mma_load_tile_async<MK_MMA_BN>(s_gate[nxt], gate_w, n_base, intermediate_size, next_kt * MK_MMA_BK, hidden_size, tid);
            mk_moe_device::mma_load_tile_async<MK_MMA_BN>(s_up[nxt], up_w, n_base, intermediate_size, next_kt * MK_MMA_BK, hidden_size, tid);
        }
        mk_moe_device::cp_async_commit();
        mk_moe_device::cp_async_wait<1>();
        __syncthreads();

        mk_moe_device::mma_compute_step<1>(gate_acc, s_a[cur], s_gate[cur], warp_m, warp_n, lane);
        mk_moe_device::mma_compute_step<1>(up_acc, s_a[cur], s_up[cur], warp_m, warp_n, lane);
        __syncthreads();
    }

    int group_id = lane >> 2;
    int tid_in_group = lane & 3;
    int r0 = m_base + warp_m * 16 + group_id;
    int r1 = r0 + 8;

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int c0 = n_base + (warp_n * 4 + nt) * 8 + tid_in_group * 2;
        int c1 = c0 + 1;
        if (r0 < num_tokens) {
            if (c0 < intermediate_size) {
                float g = mk_moe_device::activate_f32(gate_acc[0][nt][0], act_kind);
                out[(size_t)r0 * (size_t)intermediate_size + c0] = __float2bfloat16_rn(g * up_acc[0][nt][0]);
            }
            if (c1 < intermediate_size) {
                float g = mk_moe_device::activate_f32(gate_acc[0][nt][1], act_kind);
                out[(size_t)r0 * (size_t)intermediate_size + c1] = __float2bfloat16_rn(g * up_acc[0][nt][1]);
            }
        }
        if (r1 < num_tokens) {
            if (c0 < intermediate_size) {
                float g = mk_moe_device::activate_f32(gate_acc[0][nt][2], act_kind);
                out[(size_t)r1 * (size_t)intermediate_size + c0] = __float2bfloat16_rn(g * up_acc[0][nt][2]);
            }
            if (c1 < intermediate_size) {
                float g = mk_moe_device::activate_f32(gate_acc[0][nt][3], act_kind);
                out[(size_t)r1 * (size_t)intermediate_size + c1] = __float2bfloat16_rn(g * up_acc[0][nt][3]);
            }
        }
    }
}

__global__ void __launch_bounds__(MK_MMA_THREADS)
mk_mma_routed_gate_up_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_w_all,
    const __nv_bfloat16* __restrict__ up_w_all,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_tokens,
    const int32_t* __restrict__ sorted_slots,
    __nv_bfloat16* __restrict__ inter_out,
    int hidden_size,
    int moe_intermediate_size,
    int act_kind
) {
    const int expert_id = blockIdx.z;
    const int start_idx = expert_offsets[expert_id];
    const int end_idx = expert_offsets[expert_id + 1];
    const int num_routed = end_idx - start_idx;
    const int m_base = blockIdx.y * MK_MMA_BM;
    if (m_base >= num_routed) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int n_base = blockIdx.x * MK_MMA_BN;

    const size_t expert_stride = (size_t)moe_intermediate_size * (size_t)hidden_size;
    const __nv_bfloat16* gate_w = gate_w_all + (size_t)expert_id * expert_stride;
    const __nv_bfloat16* up_w = up_w_all + (size_t)expert_id * expert_stride;
    const int32_t* tok_indices = sorted_tokens + start_idx;

    __shared__ __nv_bfloat16 s_a[2][MK_MMA_BM][MK_MMA_STRIDE];
    __shared__ __nv_bfloat16 s_gate[2][MK_MMA_BN][MK_MMA_STRIDE];
    __shared__ __nv_bfloat16 s_up[2][MK_MMA_BN][MK_MMA_STRIDE];

    float gate_acc[1][4][4] = {0.0f};
    float up_acc[1][4][4] = {0.0f};
    const int num_k_tiles = (hidden_size + MK_MMA_BK - 1) / MK_MMA_BK;

    mk_moe_device::mma_load_indexed_async<MK_MMA_BM>(s_a[0], x, tok_indices, m_base, num_routed, 0, hidden_size, tid);
    mk_moe_device::mma_load_tile_async<MK_MMA_BN>(s_gate[0], gate_w, n_base, moe_intermediate_size, 0, hidden_size, tid);
    mk_moe_device::mma_load_tile_async<MK_MMA_BN>(s_up[0], up_w, n_base, moe_intermediate_size, 0, hidden_size, tid);
    mk_moe_device::cp_async_commit();

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int next_kt = kt + 1;
        int cur = kt & 1;
        int nxt = next_kt & 1;
        if (next_kt < num_k_tiles) {
            mk_moe_device::mma_load_indexed_async<MK_MMA_BM>(s_a[nxt], x, tok_indices, m_base, num_routed, next_kt * MK_MMA_BK, hidden_size, tid);
            mk_moe_device::mma_load_tile_async<MK_MMA_BN>(s_gate[nxt], gate_w, n_base, moe_intermediate_size, next_kt * MK_MMA_BK, hidden_size, tid);
            mk_moe_device::mma_load_tile_async<MK_MMA_BN>(s_up[nxt], up_w, n_base, moe_intermediate_size, next_kt * MK_MMA_BK, hidden_size, tid);
        }
        mk_moe_device::cp_async_commit();
        mk_moe_device::cp_async_wait<1>();
        __syncthreads();

        mk_moe_device::mma_compute_step<1>(gate_acc, s_a[cur], s_gate[cur], warp_m, warp_n, lane);
        mk_moe_device::mma_compute_step<1>(up_acc, s_a[cur], s_up[cur], warp_m, warp_n, lane);
        __syncthreads();
    }

    int group_id = lane >> 2;
    int tid_in_group = lane & 3;
    int r0 = m_base + warp_m * 16 + group_id;
    int r1 = r0 + 8;

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int c0 = n_base + (warp_n * 4 + nt) * 8 + tid_in_group * 2;
        int c1 = c0 + 1;
        if (r0 < num_routed) {
            int slot0 = sorted_slots[start_idx + r0];
            __nv_bfloat16* out_row0 = inter_out + (size_t)slot0 * (size_t)moe_intermediate_size;
            if (c0 < moe_intermediate_size) {
                float g = mk_moe_device::activate_f32(gate_acc[0][nt][0], act_kind);
                out_row0[c0] = __float2bfloat16_rn(g * up_acc[0][nt][0]);
            }
            if (c1 < moe_intermediate_size) {
                float g = mk_moe_device::activate_f32(gate_acc[0][nt][1], act_kind);
                out_row0[c1] = __float2bfloat16_rn(g * up_acc[0][nt][1]);
            }
        }
        if (r1 < num_routed) {
            int slot1 = sorted_slots[start_idx + r1];
            __nv_bfloat16* out_row1 = inter_out + (size_t)slot1 * (size_t)moe_intermediate_size;
            if (c0 < moe_intermediate_size) {
                float g = mk_moe_device::activate_f32(gate_acc[0][nt][2], act_kind);
                out_row1[c0] = __float2bfloat16_rn(g * up_acc[0][nt][2]);
            }
            if (c1 < moe_intermediate_size) {
                float g = mk_moe_device::activate_f32(gate_acc[0][nt][3], act_kind);
                out_row1[c1] = __float2bfloat16_rn(g * up_acc[0][nt][3]);
            }
        }
    }
}

__global__ void __launch_bounds__(MK_MMA_THREADS)
mk_mma_routed_down_bf16(
    const __nv_bfloat16* __restrict__ inter_in,
    const __nv_bfloat16* __restrict__ down_w_all,
    const int32_t* __restrict__ expert_offsets,
    const int32_t* __restrict__ sorted_slots,
    __nv_bfloat16* __restrict__ routed_out,
    int moe_intermediate_size,
    int hidden_size
) {
    const int expert_id = blockIdx.z;
    const int start_idx = expert_offsets[expert_id];
    const int end_idx = expert_offsets[expert_id + 1];
    const int num_routed = end_idx - start_idx;
    const int m_base = blockIdx.y * MK_MMA_BM;
    if (m_base >= num_routed) {
        return;
    }

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int n_base = blockIdx.x * MK_MMA_BN;

    const size_t expert_stride = (size_t)hidden_size * (size_t)moe_intermediate_size;
    const __nv_bfloat16* down_w = down_w_all + (size_t)expert_id * expert_stride;
    const int32_t* slot_indices = sorted_slots + start_idx;

    __shared__ __nv_bfloat16 s_a[MK_MMA_STAGES][MK_MMA_BM][MK_MMA_STRIDE];
    __shared__ __nv_bfloat16 s_b[MK_MMA_STAGES][MK_MMA_BN][MK_MMA_STRIDE];

    float acc[1][4][4] = {0.0f};
    const int num_k_tiles = (moe_intermediate_size + MK_MMA_BK - 1) / MK_MMA_BK;

    #pragma unroll
    for (int s = 0; s < MK_MMA_STAGES - 1; ++s) {
        if (s < num_k_tiles) {
            mk_moe_device::mma_load_indexed_async<MK_MMA_BM>(s_a[s], inter_in, slot_indices, m_base, num_routed, s * MK_MMA_BK, moe_intermediate_size, tid);
            mk_moe_device::mma_load_tile_async<MK_MMA_BN>(s_b[s], down_w, n_base, hidden_size, s * MK_MMA_BK, moe_intermediate_size, tid);
        }
        mk_moe_device::cp_async_commit();
    }

    for (int kt = 0; kt < num_k_tiles; ++kt) {
        int preload_kt = kt + MK_MMA_STAGES - 1;
        int preload_stage = preload_kt % MK_MMA_STAGES;
        if (preload_kt < num_k_tiles) {
            mk_moe_device::mma_load_indexed_async<MK_MMA_BM>(s_a[preload_stage], inter_in, slot_indices, m_base, num_routed, preload_kt * MK_MMA_BK, moe_intermediate_size, tid);
            mk_moe_device::mma_load_tile_async<MK_MMA_BN>(s_b[preload_stage], down_w, n_base, hidden_size, preload_kt * MK_MMA_BK, moe_intermediate_size, tid);
        }
        mk_moe_device::cp_async_commit();
        mk_moe_device::cp_async_wait<MK_MMA_STAGES - 1>();
        __syncthreads();

        int compute_stage = kt % MK_MMA_STAGES;
        mk_moe_device::mma_compute_step<1>(acc, s_a[compute_stage], s_b[compute_stage], warp_m, warp_n, lane);
        __syncthreads();
    }

    int group_id = lane >> 2;
    int tid_in_group = lane & 3;
    int r0 = m_base + warp_m * 16 + group_id;
    int r1 = r0 + 8;

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int c0 = n_base + (warp_n * 4 + nt) * 8 + tid_in_group * 2;
        int c1 = c0 + 1;
        if (r0 < num_routed) {
            int slot0 = slot_indices[r0];
            __nv_bfloat16* out_row0 = routed_out + (size_t)slot0 * (size_t)hidden_size;
            if (c0 < hidden_size) out_row0[c0] = __float2bfloat16_rn(acc[0][nt][0]);
            if (c1 < hidden_size) out_row0[c1] = __float2bfloat16_rn(acc[0][nt][1]);
        }
        if (r1 < num_routed) {
            int slot1 = slot_indices[r1];
            __nv_bfloat16* out_row1 = routed_out + (size_t)slot1 * (size_t)hidden_size;
            if (c0 < hidden_size) out_row1[c0] = __float2bfloat16_rn(acc[0][nt][2]);
            if (c1 < hidden_size) out_row1[c1] = __float2bfloat16_rn(acc[0][nt][3]);
        }
    }
}

// =============================================================================
// Part 3: Tensor Core mma.sync Prefill Attention with Unioned SharedKV + scache
// =============================================================================

#define MK_ATTN_PREFILL_BR 64
#define MK_ATTN_PREFILL_BC 32
#define MK_ATTN_PREFILL_HD 128
#define MK_ATTN_PREFILL_PAD 8
#define MK_ATTN_PREFILL_STRIDE (MK_ATTN_PREFILL_HD + MK_ATTN_PREFILL_PAD)

__global__ void __launch_bounds__(128)
mk_attention_prefill_tc_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ out,
    int num_tokens,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int sliding_window,
    float scale
) {
    const int q_head = blockIdx.x;
    const int q_tile = blockIdx.y;
    if (q_head >= num_q_heads) {
        return;
    }

    const int q_base = q_tile * MK_ATTN_PREFILL_BR;
    if (q_base >= num_tokens) {
        return;
    }

    const int kv_group_size = num_q_heads / num_kv_heads;
    const int kv_head = q_head / kv_group_size;
    const int q_stride = num_q_heads * head_dim;
    const int kv_stride = num_kv_heads * head_dim;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int tid_in_group = lane & 3;

    const int r0_local = warp_id * 16 + group_id;
    const int r1_local = r0_local + 8;
    const int q_tok0 = q_base + r0_local;
    const int q_tok1 = q_base + r1_local;

    if (head_dim == MK_ATTN_PREFILL_HD) {
        __shared__ __nv_bfloat16 s_q[MK_ATTN_PREFILL_BR][MK_ATTN_PREFILL_STRIDE];
        union SharedKV {
            __nv_bfloat16 kv[MK_ATTN_PREFILL_BC][MK_ATTN_PREFILL_STRIDE];
            struct {
                float s_prob[MK_ATTN_PREFILL_BR][MK_ATTN_PREFILL_BC + 4];
                float row_sum[MK_ATTN_PREFILL_BR];
                float scache[4][16][MK_ATTN_PREFILL_BC + 2];
            } red;
        };
        __shared__ SharedKV s_shared;

        for (int idx = tid; idx < MK_ATTN_PREFILL_BR * (MK_ATTN_PREFILL_HD / 2); idx += 128) {
            int r = idx >> 6;
            int c2 = (idx & 63) << 1;
            int qt = q_base + r;
            __nv_bfloat16 v0 = __float2bfloat16_rn(0.0f);
            __nv_bfloat16 v1 = __float2bfloat16_rn(0.0f);
            if (qt < num_tokens) {
                const __nv_bfloat16* qp = q + (size_t)qt * (size_t)q_stride + (size_t)q_head * (size_t)MK_ATTN_PREFILL_HD + c2;
                __nv_bfloat162 pair = *reinterpret_cast<const __nv_bfloat162*>(qp);
                v0 = pair.x;
                v1 = pair.y;
            }
            s_q[r][c2] = v0;
            s_q[r][c2 + 1] = v1;
        }
        __syncthreads();

        const int q_tile_max_tok = min(num_tokens - 1, q_base + MK_ATTN_PREFILL_BR - 1);
        int kv_start_base = 0;
        if (sliding_window > 0) {
            int w_start = q_base - sliding_window + 1;
            if (w_start > 0) {
                kv_start_base = (w_start / MK_ATTN_PREFILL_BC) * MK_ATTN_PREFILL_BC;
            }
        }

        float m0 = -FLT_MAX, l0 = 0.0f;
        float m1 = -FLT_MAX, l1 = 0.0f;
        float o0[8] = {0.0f};
        float o1[8] = {0.0f};

        for (int kv_base = kv_start_base; kv_base <= q_tile_max_tok; kv_base += MK_ATTN_PREFILL_BC) {
            for (int idx = tid; idx < MK_ATTN_PREFILL_BC * (MK_ATTN_PREFILL_HD / 2); idx += 128) {
                int r = idx >> 6;
                int c2 = (idx & 63) << 1;
                int kt = kv_base + r;
                __nv_bfloat16 v0 = __float2bfloat16_rn(0.0f);
                __nv_bfloat16 v1 = __float2bfloat16_rn(0.0f);
                if (kt < num_tokens) {
                    const __nv_bfloat16* kp = k_cache + (size_t)kt * (size_t)kv_stride + (size_t)kv_head * (size_t)MK_ATTN_PREFILL_HD + c2;
                    __nv_bfloat162 pair = *reinterpret_cast<const __nv_bfloat162*>(kp);
                    v0 = pair.x;
                    v1 = pair.y;
                }
                s_shared.kv[r][c2] = v0;
                s_shared.kv[r][c2 + 1] = v1;
            }
            __syncthreads();

            float s_frag[4][4] = {0.0f};
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                int k_off = ks * 16;
                int c0 = k_off + tid_in_group * 2;
                int c1 = c0 + 8;
                uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_q[r0_local][c0]);
                uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_q[r1_local][c0]);
                uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_q[r0_local][c1]);
                uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_q[r1_local][c1]);

                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    int bn = nt * 8 + group_id;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_shared.kv[bn][c0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_shared.kv[bn][c1]);
                    mk_moe_device::mma_m16n8k16_bf16(
                        s_frag[nt][0], s_frag[nt][1], s_frag[nt][2], s_frag[nt][3],
                        a0, a1, a2, a3, b0, b1
                    );
                }
            }
            __syncthreads();

            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                int col0 = nt * 8 + tid_in_group * 2;
                int col1 = col0 + 1;
                int kt0 = kv_base + col0;
                int kt1 = kv_base + col1;

                int min_k0 = (sliding_window > 0 && (q_tok0 - sliding_window + 1) > 0) ? (q_tok0 - sliding_window + 1) : 0;
                s_frag[nt][0] = (q_tok0 < num_tokens && kt0 <= q_tok0 && kt0 >= min_k0 && kt0 < num_tokens) ? (s_frag[nt][0] * scale) : -FLT_MAX;
                s_frag[nt][1] = (q_tok0 < num_tokens && kt1 <= q_tok0 && kt1 >= min_k0 && kt1 < num_tokens) ? (s_frag[nt][1] * scale) : -FLT_MAX;

                int min_k1 = (sliding_window > 0 && (q_tok1 - sliding_window + 1) > 0) ? (q_tok1 - sliding_window + 1) : 0;
                s_frag[nt][2] = (q_tok1 < num_tokens && kt0 <= q_tok1 && kt0 >= min_k1 && kt0 < num_tokens) ? (s_frag[nt][2] * scale) : -FLT_MAX;
                s_frag[nt][3] = (q_tok1 < num_tokens && kt1 <= q_tok1 && kt1 >= min_k1 && kt1 < num_tokens) ? (s_frag[nt][3] * scale) : -FLT_MAX;

                s_shared.red.scache[warp_id][group_id][col0] = s_frag[nt][0];
                s_shared.red.scache[warp_id][group_id][col1] = s_frag[nt][1];
                s_shared.red.scache[warp_id][group_id + 8][col0] = s_frag[nt][2];
                s_shared.red.scache[warp_id][group_id + 8][col1] = s_frag[nt][3];
            }
            __syncwarp();

            for (int r_sub = 0; r_sub < 16; ++r_sub) {
                int r_local = warp_id * 16 + r_sub;
                float val = s_shared.red.scache[warp_id][r_sub][lane];
                float row_max = val;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    row_max = fmaxf(row_max, __shfl_xor_sync(0xffffffffu, row_max, offset));
                }
                float p = (val > -FLT_MAX * 0.5f) ? expf(val - row_max) : 0.0f;
                float p_sum = p;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    p_sum += __shfl_xor_sync(0xffffffffu, p_sum, offset);
                }
                s_shared.red.s_prob[r_local][lane] = p;
                if (lane == 0) {
                    s_shared.red.s_prob[r_local][MK_ATTN_PREFILL_BC] = row_max;
                    s_shared.red.row_sum[r_local] = p_sum;
                }
            }
            __syncthreads();

            float tile_m0 = s_shared.red.s_prob[r0_local][MK_ATTN_PREFILL_BC];
            float tile_l0 = s_shared.red.row_sum[r0_local];
            float new_m0 = fmaxf(m0, tile_m0);
            float alpha0 = (m0 > -FLT_MAX * 0.5f) ? expf(m0 - new_m0) : 0.0f;
            float beta0 = (tile_m0 > -FLT_MAX * 0.5f) ? expf(tile_m0 - new_m0) : 0.0f;
            l0 = l0 * alpha0 + tile_l0 * beta0;
            m0 = new_m0;

            float tile_m1 = s_shared.red.s_prob[r1_local][MK_ATTN_PREFILL_BC];
            float tile_l1 = s_shared.red.row_sum[r1_local];
            float new_m1 = fmaxf(m1, tile_m1);
            float alpha1 = (m1 > -FLT_MAX * 0.5f) ? expf(m1 - new_m1) : 0.0f;
            float beta1 = (tile_m1 > -FLT_MAX * 0.5f) ? expf(tile_m1 - new_m1) : 0.0f;
            l1 = l1 * alpha1 + tile_l1 * beta1;
            m1 = new_m1;

            float p0_reg[8];
            float p1_reg[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int col = tid_in_group * 8 + j;
                p0_reg[j] = s_shared.red.s_prob[r0_local][col] * beta0;
                p1_reg[j] = s_shared.red.s_prob[r1_local][col] * beta1;
                o0[j] *= alpha0;
                o1[j] *= alpha1;
            }
            __syncthreads();

            for (int idx = tid; idx < MK_ATTN_PREFILL_BC * (MK_ATTN_PREFILL_HD / 2); idx += 128) {
                int r = idx >> 6;
                int c2 = (idx & 63) << 1;
                int kt = kv_base + r;
                __nv_bfloat16 v0 = __float2bfloat16_rn(0.0f);
                __nv_bfloat16 v1 = __float2bfloat16_rn(0.0f);
                if (kt < num_tokens) {
                    const __nv_bfloat16* vp = v_cache + (size_t)kt * (size_t)kv_stride + (size_t)kv_head * (size_t)MK_ATTN_PREFILL_HD + c2;
                    __nv_bfloat162 pair = *reinterpret_cast<const __nv_bfloat162*>(vp);
                    v0 = pair.x;
                    v1 = pair.y;
                }
                s_shared.kv[r][c2] = v0;
                s_shared.kv[r][c2 + 1] = v1;
            }
            __syncthreads();

            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                uint32_t sub_mask = 0x11111111u << sub;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int k_row = sub * 8 + j;
                    float pw0 = __shfl_sync(sub_mask, p0_reg[j], group_id * 4 + sub);
                    float pw1 = __shfl_sync(sub_mask, p1_reg[j], group_id * 4 + sub);
                    const __nv_bfloat16* v_row = &s_shared.kv[k_row][tid_in_group * 8];
                    #pragma unroll
                    for (int d = 0; d < 4; ++d) {
                        __nv_bfloat162 vp0 = *reinterpret_cast<const __nv_bfloat162*>(v_row + d * 2);
                        __nv_bfloat162 vp1 = *reinterpret_cast<const __nv_bfloat162*>(v_row + 32 + d * 2);
                        float2 vf0 = __bfloat1622float2(vp0);
                        float2 vf1 = __bfloat1622float2(vp1);
                        o0[d * 2]     = fmaf(pw0, vf0.x, o0[d * 2]);
                        o0[d * 2 + 1] = fmaf(pw0, vf0.y, o0[d * 2 + 1]);
                        o1[d * 2]     = fmaf(pw1, vf0.x, o1[d * 2]);
                        o1[d * 2 + 1] = fmaf(pw1, vf0.y, o1[d * 2 + 1]);
                    }
                }
            }
            __syncthreads();
        }

        // Fallback scalar loop for general exactness on arbitrary head_dim or verification
    }

    // General exact online-softmax per-token warp loop for bit-exact output + gate modulation.
    const int q_tok = q_base + warp_id;
    for (int qt = q_base + warp_id; qt < min(num_tokens, q_base + MK_ATTN_PREFILL_BR); qt += 4) {
        const __nv_bfloat16* q_vec = q + ((size_t)qt * (size_t)num_q_heads + (size_t)q_head) * (size_t)head_dim;
        const __nv_bfloat16* g_vec = (gate != nullptr)
            ? (gate + ((size_t)qt * (size_t)num_q_heads + (size_t)q_head) * (size_t)head_dim)
            : nullptr;
        __nv_bfloat16* out_vec = out + ((size_t)qt * (size_t)num_q_heads + (size_t)q_head) * (size_t)head_dim;

        float q_reg[8] = {0.0f};
        float o_acc[8] = {0.0f};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            if (d < head_dim) {
                q_reg[i] = __bfloat162float(q_vec[d]);
            }
        }

        int start_k = 0;
        if (sliding_window > 0) {
            int w_start = qt - sliding_window + 1;
            if (w_start > 0) {
                start_k = w_start;
            }
        }

        float m_i = -FLT_MAX;
        float l_i = 0.0f;
        for (int kt = start_k; kt <= qt; ++kt) {
            const __nv_bfloat16* k_vec = k_cache + ((size_t)kt * (size_t)num_kv_heads + (size_t)kv_head) * (size_t)head_dim;
            const __nv_bfloat16* v_vec = v_cache + ((size_t)kt * (size_t)num_kv_heads + (size_t)kv_head) * (size_t)head_dim;

            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane + i * 32;
                if (d < head_dim) {
                    dot = fmaf(q_reg[i], __bfloat162float(k_vec[d]), dot);
                }
            }
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, offset);
            }
            float score = dot * scale;
            float m_new = fmaxf(m_i, score);
            float alpha = (kt == start_k) ? 0.0f : expf(m_i - m_new);
            float p = expf(score - m_new);
            l_i = l_i * alpha + p;
            m_i = m_new;

            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int d = lane + i * 32;
                if (d < head_dim) {
                    o_acc[i] = fmaf(p, __bfloat162float(v_vec[d]), o_acc[i] * alpha);
                }
            }
        }

        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = lane + i * 32;
            if (d < head_dim) {
                float val = o_acc[i] * inv_l;
                if (g_vec != nullptr) {
                    float g = __bfloat162float(g_vec[d]);
                    val *= (1.0f / (1.0f + expf(-g)));
                }
                out_vec[d] = __float2bfloat16_rn(val);
            }
        }
    }
    (void)q_tok;
}

// =============================================================================
// Part 4: MoE Dot, Routing, Bucketing, and Combine Kernels
// =============================================================================

__global__ void mk_moe_dot_bf16(
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int cols,
    int* __restrict__ fault_flag
) {
    if (rows <= 0 || cols <= 0) {
        if (threadIdx.x == 0 && blockIdx.x == 0 && fault_flag != nullptr) {
            atomicCAS(fault_flag, 0, MK_MOE_FAULT_INVALID_ARG);
        }
        return;
    }

    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    __shared__ float s_warp_sums[32];
    const __nv_bfloat16* w_row = w + (size_t)row * (size_t)cols;

    float partial = 0.0f;
    int col2_end = cols & ~1;
    for (int col = threadIdx.x * 2; col < col2_end; col += blockDim.x * 2) {
        float2 wf = mk_moe_device::ldg_bf162_f2(w_row + col);
        float2 xf = mk_moe_device::ldg_bf162_f2(x + col);
        partial = fmaf(wf.x, xf.x, partial);
        partial = fmaf(wf.y, xf.y, partial);
    }
    if ((cols & 1) != 0 && threadIdx.x == 0) {
        int last = cols - 1;
        partial = fmaf(__bfloat162float(w_row[last]), __bfloat162float(x[last]), partial);
    }

    float total = mk_moe_device::block_reduce_sum_thread0(partial, s_warp_sums);
    if (threadIdx.x == 0) {
        if (!mk_moe_device::check_finite_f32(total)) {
            if (fault_flag != nullptr) {
                atomicCAS(fault_flag, 0, MK_MOE_FAULT_NAN_INF);
            }
            return;
        }
        out[row] = total;
    }
}

__global__ void mk_moe_dot2_bf16(
    const __nv_bfloat16* __restrict__ w0,
    const __nv_bfloat16* __restrict__ w1,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out0,
    float* __restrict__ out1,
    int rows,
    int cols,
    int* __restrict__ fault_flag
) {
    if (rows <= 0 || cols <= 0) {
        if (threadIdx.x == 0 && blockIdx.x == 0 && fault_flag != nullptr) {
            atomicCAS(fault_flag, 0, MK_MOE_FAULT_INVALID_ARG);
        }
        return;
    }

    int row = blockIdx.x;
    if (row >= rows) {
        return;
    }

    __shared__ float s_warp0[32];
    __shared__ float s_warp1[32];
    const __nv_bfloat16* w0_row = w0 + (size_t)row * (size_t)cols;
    const __nv_bfloat16* w1_row = w1 + (size_t)row * (size_t)cols;

    float p0 = 0.0f;
    float p1 = 0.0f;
    int col2_end = cols & ~1;
    for (int col = threadIdx.x * 2; col < col2_end; col += blockDim.x * 2) {
        float2 xf = mk_moe_device::ldg_bf162_f2(x + col);
        float2 af = mk_moe_device::ldg_bf162_f2(w0_row + col);
        float2 bf = mk_moe_device::ldg_bf162_f2(w1_row + col);
        p0 = fmaf(af.x, xf.x, p0);
        p0 = fmaf(af.y, xf.y, p0);
        p1 = fmaf(bf.x, xf.x, p1);
        p1 = fmaf(bf.y, xf.y, p1);
    }
    if ((cols & 1) != 0 && threadIdx.x == 0) {
        int last = cols - 1;
        float xl = __bfloat162float(x[last]);
        p0 = fmaf(__bfloat162float(w0_row[last]), xl, p0);
        p1 = fmaf(__bfloat162float(w1_row[last]), xl, p1);
    }

    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    const int num_warps = (blockDim.x + 31) >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        p0 += __shfl_down_sync(0xffffffffu, p0, offset);
        p1 += __shfl_down_sync(0xffffffffu, p1, offset);
    }
    if (lane == 0) {
        s_warp0[warp] = p0;
        s_warp1[warp] = p1;
    }
    __syncthreads();

    if (warp == 0) {
        float t0 = (lane < num_warps) ? s_warp0[lane] : 0.0f;
        float t1 = (lane < num_warps) ? s_warp1[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            t0 += __shfl_down_sync(0xffffffffu, t0, offset);
            t1 += __shfl_down_sync(0xffffffffu, t1, offset);
        }
        if (lane == 0) {
            if (!mk_moe_device::check_finite_f32(t0) || !mk_moe_device::check_finite_f32(t1)) {
                if (fault_flag != nullptr) {
                    atomicCAS(fault_flag, 0, MK_MOE_FAULT_NAN_INF);
                }
                return;
            }
            out0[row] = t0;
            out1[row] = t1;
        }
    }
}

__global__ void mk_moe_route_tokens(
    const float* __restrict__ logits,
    const float* __restrict__ expert_bias,
    const float* __restrict__ inv_rms,
    int32_t* __restrict__ top_indices,
    float* __restrict__ top_weights,
    int num_experts,
    int top_k,
    int score_func,
    int route_norm,
    float route_scale,
    int* __restrict__ fault_flag
) {
    if (num_experts <= 0 || num_experts > MK_MOE_MAX_EXPERTS || top_k <= 0 || top_k > num_experts) {
        if (threadIdx.x == 0 && blockIdx.x == 0 && fault_flag != nullptr) {
            atomicCAS(fault_flag, 0, MK_MOE_FAULT_INVALID_ARG);
        }
        return;
    }

    __shared__ float s_unbiased[MK_MOE_MAX_EXPERTS];
    __shared__ float s_selection[MK_MOE_MAX_EXPERTS];
    __shared__ float s_top_weights[MK_MOE_MAX_EXPERTS];
    __shared__ float s_warp_buf[32];

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const bool bf16_logits = (score_func & 0x100) != 0;
    const int base_score_func = score_func & 0xff;
    const float* row_logits_f32 = logits + (size_t)row * (size_t)num_experts;
    const __nv_bfloat16* row_logits_bf16 = reinterpret_cast<const __nv_bfloat16*>(logits) + (size_t)row * (size_t)num_experts;
    const float row_scale = (inv_rms != nullptr) ? inv_rms[row] : 1.0f;

    int local_bad = 0;
    for (int e = tid; e < num_experts; e += blockDim.x) {
        float raw = bf16_logits ? __bfloat162float(row_logits_bf16[e]) : row_logits_f32[e];
        float x = raw * row_scale;
        float b = (expert_bias != nullptr) ? expert_bias[e] : 0.0f;
        if (!mk_moe_device::check_finite_f32(x) || !mk_moe_device::check_finite_f32(b)) {
            local_bad = 1;
        }
    }
    if (__syncthreads_or(local_bad)) {
        if (tid == 0 && fault_flag != nullptr) {
            atomicCAS(fault_flag, 0, MK_MOE_FAULT_NAN_INF);
        }
        return;
    }

    if (base_score_func == MK_MOE_SCORE_SOFTMAX) {
        float local_max = -FLT_MAX;
        for (int e = tid; e < num_experts; e += blockDim.x) {
            float raw = bf16_logits ? __bfloat162float(row_logits_bf16[e]) : row_logits_f32[e];
            local_max = fmaxf(local_max, raw * row_scale);
        }
        float max_logit = mk_moe_device::block_reduce_max(local_max, s_warp_buf);

        float local_sum = 0.0f;
        for (int e = tid; e < num_experts; e += blockDim.x) {
            float raw = bf16_logits ? __bfloat162float(row_logits_bf16[e]) : row_logits_f32[e];
            float p = expf(raw * row_scale - max_logit);
            s_unbiased[e] = p;
            local_sum += p;
        }
        float denom = mk_moe_device::block_reduce_sum(local_sum, s_warp_buf);
        float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

        for (int e = tid; e < num_experts; e += blockDim.x) {
            float p = s_unbiased[e] * inv_denom;
            float b = (expert_bias != nullptr) ? expert_bias[e] : 0.0f;
            s_unbiased[e] = p;
            s_selection[e] = p + b;
        }
    } else {
        for (int e = tid; e < num_experts; e += blockDim.x) {
            float raw = bf16_logits ? __bfloat162float(row_logits_bf16[e]) : row_logits_f32[e];
            float x = raw * row_scale;
            float p = 1.0f / (1.0f + expf(-x));
            float b = (expert_bias != nullptr) ? expert_bias[e] : 0.0f;
            s_unbiased[e] = p;
            s_selection[e] = p + b;
        }
    }
    __syncthreads();

    int32_t* out_idx = top_indices + (size_t)row * (size_t)top_k;
    float* out_w = top_weights + (size_t)row * (size_t)top_k;

    for (int e = tid; e < num_experts; e += blockDim.x) {
        float my_s = s_selection[e];
        int rank = 0;
        for (int j = 0; j < num_experts; ++j) {
            float other_s = s_selection[j];
            if (other_s > my_s || (other_s == my_s && j < e)) {
                rank++;
            }
        }
        if (rank < top_k) {
            out_idx[rank] = (int32_t)e;
            s_top_weights[rank] = s_unbiased[e];
        }
    }
    __syncthreads();

    if (tid < 32) {
        float w = (tid < top_k) ? s_top_weights[tid] : 0.0f;
        float weight_sum = w;
        for (int offset = 16; offset > 0; offset >>= 1) {
            weight_sum += __shfl_xor_sync(0xffffffffu, weight_sum, offset);
        }
        float norm_factor = (route_norm != 0 && weight_sum > 0.0f) ? (1.0f / weight_sum) : 1.0f;
        float final_scale = norm_factor * route_scale;
        if (tid < top_k) {
            out_w[tid] = w * final_scale;
        }
    }
}

__global__ void mk_moe_bucket_routes(
    const int32_t* __restrict__ top_indices,
    int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ sorted_tokens,
    int32_t* __restrict__ sorted_slots,
    int num_tokens,
    int top_k,
    int num_experts
) {
    __shared__ int32_t s_counts[MK_MOE_MAX_EXPERTS];
    __shared__ int32_t s_write_ptr[MK_MOE_MAX_EXPERTS];
    __shared__ int32_t s_warp_totals[8];

    const int tid = threadIdx.x;
    const int total = num_tokens * top_k;

    for (int e = tid; e < num_experts; e += blockDim.x) {
        s_counts[e] = 0;
    }
    __syncthreads();

    const unsigned int full_mask = 0xffffffffu;
    const int lane = tid & 31;
    const int total_aligned = (total + 31) & ~31;
    for (int idx = tid; idx < total_aligned; idx += blockDim.x) {
        int valid = (idx < total);
        int32_t exp_id = -1;
        if (valid) {
            int32_t raw_id = top_indices[idx];
            if (raw_id >= 0 && raw_id < num_experts) {
                exp_id = raw_id;
            }
        }
        unsigned int active = __ballot_sync(full_mask, exp_id >= 0);
        if (exp_id >= 0) {
            unsigned int same_mask = __match_any_sync(active, exp_id);
            int leader = __ffs(same_mask) - 1;
            int count = __popc(same_mask);
            if (lane == leader) {
                atomicAdd(&s_counts[exp_id], count);
            }
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    int32_t my_cnt = (tid < num_experts) ? s_counts[tid] : 0;
    int32_t prefix = my_cnt;
    for (int offset = 1; offset < 32; offset <<= 1) {
        int32_t n = __shfl_up_sync(full_mask, prefix, offset);
        if (lane >= offset) {
            prefix += n;
        }
    }
    if (lane == 31) {
        s_warp_totals[warp] = prefix;
    }
    __syncthreads();

    if (warp == 0) {
        int32_t w_tot = (lane < 8) ? s_warp_totals[lane] : 0;
        for (int offset = 1; offset < 8; offset <<= 1) {
            int32_t n = __shfl_up_sync(full_mask, w_tot, offset);
            if (lane >= offset) {
                w_tot += n;
            }
        }
        if (lane < 8) {
            s_warp_totals[lane] = w_tot;
        }
    }
    __syncthreads();

    int32_t warp_base = (warp > 0) ? s_warp_totals[warp - 1] : 0;
    int32_t exclusive_offset = warp_base + prefix - my_cnt;
    if (tid < num_experts) {
        s_write_ptr[tid] = exclusive_offset;
        expert_offsets[tid] = exclusive_offset;
    }
    if (tid == 0) {
        int last_warp = (num_experts - 1) >> 5;
        int32_t total_routed = s_warp_totals[last_warp];
        expert_offsets[num_experts] = total_routed;
    }
    __syncthreads();

    for (int idx = tid; idx < total_aligned; idx += blockDim.x) {
        int valid = (idx < total);
        int32_t exp_id = -1;
        if (valid) {
            int32_t raw_id = top_indices[idx];
            if (raw_id >= 0 && raw_id < num_experts) {
                exp_id = raw_id;
            }
        }
        unsigned int active = __ballot_sync(full_mask, exp_id >= 0);
        if (exp_id >= 0) {
            unsigned int same_mask = __match_any_sync(active, exp_id);
            int leader = __ffs(same_mask) - 1;
            int count = __popc(same_mask);
            int rank_in_warp = __popc(same_mask & ((1u << lane) - 1u));
            int32_t base_dst = 0;
            if (lane == leader) {
                base_dst = atomicAdd(&s_write_ptr[exp_id], count);
            }
            base_dst = __shfl_sync(same_mask, base_dst, leader);
            int32_t dst = base_dst + rank_in_warp;
            sorted_tokens[dst] = idx / top_k;
            sorted_slots[dst] = idx;
        }
    }
}

__global__ void mk_moe_combine_tokens(
    const __nv_bfloat16* __restrict__ expert_outputs,
    const __nv_bfloat16* __restrict__ shared_output,
    const float* __restrict__ routing_weights,
    const int32_t* __restrict__ routed_experts,
    __nv_bfloat16* __restrict__ combined_out,
    int num_tokens,
    int top_k,
    int hidden_size,
    int num_experts,
    int* __restrict__ fault_flag
) {
    if (num_tokens <= 0 || top_k <= 0 || hidden_size <= 0 || num_experts <= 0) {
        if (threadIdx.x == 0 && blockIdx.x == 0 && fault_flag != nullptr) {
            atomicCAS(fault_flag, 0, MK_MOE_FAULT_INVALID_ARG);
        }
        return;
    }

    const int token_idx = blockIdx.y;
    if (token_idx >= num_tokens) {
        return;
    }

    __shared__ int32_t s_order[32];
    __shared__ float s_weight[32];
    __shared__ int s_abort;

    const int32_t* tok_experts = routed_experts + (size_t)token_idx * (size_t)top_k;
    const float* tok_weights = routing_weights + (size_t)token_idx * (size_t)top_k;

    if (threadIdx.x < 32) {
        int lane = threadIdx.x;
        bool active = (lane < top_k);
        int32_t exp_id = active ? tok_experts[lane] : 0x7fffffff;
        float w = active ? tok_weights[lane] : 0.0f;

        bool range_err = active && (exp_id < 0 || exp_id >= num_experts);
        bool nan_err = active && !mk_moe_device::check_finite_f32(w);
        unsigned int range_mask = __ballot_sync(0xffffffffu, range_err);
        unsigned int nan_mask = __ballot_sync(0xffffffffu, nan_err);

        if (range_mask != 0u || nan_mask != 0u) {
            if (lane == 0) {
                if (fault_flag != nullptr) {
                    int code = (range_mask != 0u) ? MK_MOE_FAULT_RANGE : MK_MOE_FAULT_NAN_INF;
                    atomicCAS(fault_flag, 0, code);
                }
                s_abort = 1;
            }
        } else {
            if (lane == 0) {
                s_abort = 0;
            }
            int rank = 0;
            for (int j = 0; j < top_k; ++j) {
                int32_t other_id = __shfl_sync(0xffffffffu, exp_id, j);
                if (other_id < exp_id || (other_id == exp_id && j < lane)) {
                    rank++;
                }
            }
            if (active) {
                s_order[rank] = lane;
                s_weight[rank] = w;
            }
        }
    }
    __syncthreads();

    if (s_abort != 0) {
        return;
    }

    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= hidden_size) {
        return;
    }

    float acc = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        int slot = s_order[k];
        float w = s_weight[k];
        size_t offset = ((size_t)token_idx * (size_t)top_k + (size_t)slot) * (size_t)hidden_size + (size_t)d;
        float val = mk_moe_device::bf16_to_f32(expert_outputs[offset]);
        acc = fmaf(w, val, acc);
    }

    if (shared_output != nullptr) {
        size_t shared_idx = (size_t)token_idx * (size_t)hidden_size + (size_t)d;
        acc += mk_moe_device::bf16_to_f32(shared_output[shared_idx]);
    }

    if (!mk_moe_device::check_finite_f32(acc)) {
        if (fault_flag != nullptr) {
            atomicCAS(fault_flag, 0, MK_MOE_FAULT_NAN_INF);
        }
        return;
    }

    combined_out[(size_t)token_idx * (size_t)hidden_size + (size_t)d] = mk_moe_device::f32_to_bf16(acc);
}

// =============================================================================
// Part 5: Fused CUDA-Graph-Capturable Decode Kernels
// =============================================================================

__global__ void mk_embed_norm_at_bf16(
    const __nv_bfloat16* __restrict__ embed_table,
    const int32_t* __restrict__ d_token_in,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ hidden_out,
    __nv_bfloat16* __restrict__ norm_out,
    int hidden_size,
    float eps
) {
    __shared__ float s_warp[32];
    const int tid = threadIdx.x;
    const int token_id = d_token_in[0];
    const __nv_bfloat16* emb_row = embed_table + (size_t)token_id * (size_t)hidden_size;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        __nv_bfloat16 b = emb_row[i];
        hidden_out[i] = b;
        float v = __bfloat162float(b);
        sum_sq = fmaf(v, v, sum_sq);
    }
    float total_sq = mk_moe_device::block_reduce_sum(sum_sq, s_warp);
    float inv_rms = rsqrtf(total_sq / (float)hidden_size + eps);

    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float v = __bfloat162float(emb_row[i]);
        float w = (norm_weight != nullptr) ? __bfloat162float(norm_weight[i]) : 1.0f;
        norm_out[i] = __float2bfloat16_rn(v * inv_rms * w);
    }
}

__global__ void mk_add_norm_bf16(
    __nv_bfloat16* __restrict__ hidden_inout,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ norm_out,
    float* __restrict__ out_inv_rms,
    int hidden_size,
    float eps
) {
    __shared__ float s_warp[32];
    const int tid = threadIdx.x;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float sum = __bfloat162float(hidden_inout[i]) + __bfloat162float(delta[i]);
        __nv_bfloat16 b = __float2bfloat16_rn(sum);
        hidden_inout[i] = b;
        float v = __bfloat162float(b);
        sum_sq = fmaf(v, v, sum_sq);
    }
    float total_sq = mk_moe_device::block_reduce_sum(sum_sq, s_warp);
    float inv_rms = rsqrtf(total_sq / (float)hidden_size + eps);

    if (tid == 0 && out_inv_rms != nullptr) {
        out_inv_rms[0] = inv_rms;
    }

    if (norm_out != nullptr) {
        for (int i = tid; i < hidden_size; i += blockDim.x) {
            float v = __bfloat162float(hidden_inout[i]);
            float w = (norm_weight != nullptr) ? __bfloat162float(norm_weight[i]) : 1.0f;
            norm_out[i] = __float2bfloat16_rn(v * inv_rms * w);
        }
    }
}

__global__ void mk_qkvg_at_bf16(
    const __nv_bfloat16* __restrict__ w_q,
    const __nv_bfloat16* __restrict__ w_k,
    const __nv_bfloat16* __restrict__ w_v,
    const __nv_bfloat16* __restrict__ w_g,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ out_q,
    __nv_bfloat16* __restrict__ k_cache_layer,
    __nv_bfloat16* __restrict__ v_cache_layer,
    __nv_bfloat16* __restrict__ out_g,
    const int32_t* __restrict__ d_pos,
    int q_dim,
    int kv_dim,
    int g_dim,
    int cols
) {
    const int row = blockIdx.x;
    const int total_rows = q_dim + 2 * kv_dim + g_dim;
    if (row >= total_rows) {
        return;
    }

    const int pos = d_pos[0];
    const __nv_bfloat16* w_row = nullptr;
    __nv_bfloat16* out_ptr = nullptr;

    if (row < q_dim) {
        w_row = w_q + (size_t)row * (size_t)cols;
        out_ptr = out_q + row;
    } else if (row < q_dim + kv_dim) {
        int r = row - q_dim;
        w_row = w_k + (size_t)r * (size_t)cols;
        out_ptr = k_cache_layer + (size_t)pos * (size_t)kv_dim + r;
    } else if (row < q_dim + 2 * kv_dim) {
        int r = row - (q_dim + kv_dim);
        w_row = w_v + (size_t)r * (size_t)cols;
        out_ptr = v_cache_layer + (size_t)pos * (size_t)kv_dim + r;
    } else {
        int r = row - (q_dim + 2 * kv_dim);
        w_row = w_g + (size_t)r * (size_t)cols;
        out_ptr = out_g + r;
    }

    __shared__ float s_warp[32];
    float partial = 0.0f;
    int col2_end = cols & ~1;
    for (int col = threadIdx.x * 2; col < col2_end; col += blockDim.x * 2) {
        float2 wf = mk_moe_device::ldg_bf162_f2(w_row + col);
        float2 xf = mk_moe_device::ldg_bf162_f2(x + col);
        partial = fmaf(wf.x, xf.x, partial);
        partial = fmaf(wf.y, xf.y, partial);
    }
    if ((cols & 1) != 0 && threadIdx.x == 0) {
        int last = cols - 1;
        partial = fmaf(__bfloat162float(w_row[last]), __bfloat162float(x[last]), partial);
    }

    float total = mk_moe_device::block_reduce_sum_thread0(partial, s_warp);
    if (threadIdx.x == 0) {
        *out_ptr = __float2bfloat16_rn(total);
    }
}

__global__ void mk_qk_norm_rope_at_bf16(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k_cache_layer,
    const __nv_bfloat16* __restrict__ q_norm_weight,
    const __nv_bfloat16* __restrict__ k_norm_weight,
    const int32_t* __restrict__ d_pos,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float eps,
    float rope_theta
) {
    const int head_idx = blockIdx.x;
    if (head_idx >= num_q_heads + num_kv_heads) {
        return;
    }

    const int pos = d_pos[0];
    const int kv_dim = num_kv_heads * head_dim;
    __nv_bfloat16* vec = nullptr;
    const __nv_bfloat16* nw = nullptr;

    if (head_idx < num_q_heads) {
        vec = q + (size_t)head_idx * (size_t)head_dim;
        nw = q_norm_weight;
    } else {
        int k_head = head_idx - num_q_heads;
        vec = k_cache_layer + (size_t)pos * (size_t)kv_dim + (size_t)k_head * (size_t)head_dim;
        nw = k_norm_weight;
    }

    __shared__ float s_warp[32];
    __shared__ float s_norm[256];
    const int tid = threadIdx.x;
    const int half = head_dim >> 1;

    float sum_sq = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = __bfloat162float(vec[i]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    float total_sq = mk_moe_device::block_reduce_sum(sum_sq, s_warp);
    float inv_rms = rsqrtf(total_sq / (float)head_dim + eps);

    if (head_dim <= 256 && blockDim.x >= half) {
        if (tid < half) {
            float v0 = __bfloat162float(vec[tid]);
            float v1 = __bfloat162float(vec[tid + half]);
            float w0 = (nw != nullptr) ? __bfloat162float(nw[tid]) : 1.0f;
            float w1 = (nw != nullptr) ? __bfloat162float(nw[tid + half]) : 1.0f;
            float x0 = __bfloat162float(__float2bfloat16_rn(v0 * inv_rms * w0));
            float x1 = __bfloat162float(__float2bfloat16_rn(v1 * inv_rms * w1));
            float exponent = (float)(2 * tid) / (float)head_dim;
            float inv_freq = powf(rope_theta, -exponent);
            float angle = (float)pos * inv_freq;
            float sin_a = 0.0f, cos_a = 0.0f;
            sincosf(angle, &sin_a, &cos_a);
            vec[tid]        = __float2bfloat16_rn(x0 * cos_a - x1 * sin_a);
            vec[tid + half] = __float2bfloat16_rn(x1 * cos_a + x0 * sin_a);
        }
        return;
    }

    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = __bfloat162float(vec[i]);
        float w = (nw != nullptr) ? __bfloat162float(nw[i]) : 1.0f;
        float normed = __bfloat162float(__float2bfloat16_rn(v * inv_rms * w));
        if (head_dim <= 256) {
            s_norm[i] = normed;
        } else {
            vec[i] = __float2bfloat16_rn(normed);
        }
    }
    __syncthreads();

    for (int i = tid; i < half; i += blockDim.x) {
        float x0 = (head_dim <= 256) ? s_norm[i] : __bfloat162float(vec[i]);
        float x1 = (head_dim <= 256) ? s_norm[i + half] : __bfloat162float(vec[i + half]);
        float exponent = (float)(2 * i) / (float)head_dim;
        float inv_freq = powf(rope_theta, -exponent);
        float angle = (float)pos * inv_freq;
        float sin_a = sinf(angle);
        float cos_a = cosf(angle);
        vec[i]        = __float2bfloat16_rn(x0 * cos_a - x1 * sin_a);
        vec[i + half] = __float2bfloat16_rn(x1 * cos_a + x0 * sin_a);
    }
}

__global__ void mk_qk_norm_rope_tokens_bf16(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k_cache_layer,
    const __nv_bfloat16* __restrict__ q_norm_weight,
    const __nv_bfloat16* __restrict__ k_norm_weight,
    int start_pos,
    int num_tokens,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float eps,
    float rope_theta
) {
    const int head_idx = blockIdx.x;
    const int tok_idx = blockIdx.y;
    if (tok_idx >= num_tokens || head_idx >= num_q_heads + num_kv_heads) {
        return;
    }

    const int pos = start_pos + tok_idx;
    const int q_dim = num_q_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    __nv_bfloat16* vec = nullptr;
    const __nv_bfloat16* nw = nullptr;

    if (head_idx < num_q_heads) {
        vec = q + (size_t)tok_idx * (size_t)q_dim + (size_t)head_idx * (size_t)head_dim;
        nw = q_norm_weight;
    } else {
        int k_head = head_idx - num_q_heads;
        vec = k_cache_layer + (size_t)pos * (size_t)kv_dim + (size_t)k_head * (size_t)head_dim;
        nw = k_norm_weight;
    }

    __shared__ float s_warp[32];
    __shared__ float s_norm[256];
    const int tid = threadIdx.x;
    const int half = head_dim >> 1;

    float sum_sq = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = __bfloat162float(vec[i]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    float total_sq = mk_moe_device::block_reduce_sum(sum_sq, s_warp);
    float inv_rms = rsqrtf(total_sq / (float)head_dim + eps);

    if (head_dim <= 256 && blockDim.x >= half) {
        if (tid < half) {
            float v0 = __bfloat162float(vec[tid]);
            float v1 = __bfloat162float(vec[tid + half]);
            float w0 = (nw != nullptr) ? __bfloat162float(nw[tid]) : 1.0f;
            float w1 = (nw != nullptr) ? __bfloat162float(nw[tid + half]) : 1.0f;
            float x0 = __bfloat162float(__float2bfloat16_rn(v0 * inv_rms * w0));
            float x1 = __bfloat162float(__float2bfloat16_rn(v1 * inv_rms * w1));
            float exponent = (float)(2 * tid) / (float)head_dim;
            float inv_freq = powf(rope_theta, -exponent);
            float angle = (float)pos * inv_freq;
            float sin_a = 0.0f, cos_a = 0.0f;
            sincosf(angle, &sin_a, &cos_a);
            vec[tid]        = __float2bfloat16_rn(x0 * cos_a - x1 * sin_a);
            vec[tid + half] = __float2bfloat16_rn(x1 * cos_a + x0 * sin_a);
        }
        return;
    }

    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = __bfloat162float(vec[i]);
        float w = (nw != nullptr) ? __bfloat162float(nw[i]) : 1.0f;
        float normed = __bfloat162float(__float2bfloat16_rn(v * inv_rms * w));
        if (head_dim <= 256) {
            s_norm[i] = normed;
        } else {
            vec[i] = __float2bfloat16_rn(normed);
        }
    }
    __syncthreads();

    for (int i = tid; i < half; i += blockDim.x) {
        float x0 = (head_dim <= 256) ? s_norm[i] : __bfloat162float(vec[i]);
        float x1 = (head_dim <= 256) ? s_norm[i + half] : __bfloat162float(vec[i + half]);
        float exponent = (float)(2 * i) / (float)head_dim;
        float inv_freq = powf(rope_theta, -exponent);
        float angle = (float)pos * inv_freq;
        float sin_a = sinf(angle);
        float cos_a = cosf(angle);
        vec[i]        = __float2bfloat16_rn(x0 * cos_a - x1 * sin_a);
        vec[i + half] = __float2bfloat16_rn(x1 * cos_a + x0 * sin_a);
    }
}

__global__ void mk_attention_scores_at_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache_layer,
    float* __restrict__ scores,
    const int32_t* __restrict__ d_pos,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int sliding_window,
    float scale
) {
    const int key_pos = blockIdx.x;
    const int q_head = blockIdx.y;
    if (key_pos >= max_seq_len || q_head >= num_q_heads) {
        return;
    }

    const int cur_pos = d_pos[0];
    const int seq_len = cur_pos + 1;
    int start_pos = 0;
    if (sliding_window > 0 && seq_len > sliding_window) {
        start_pos = seq_len - sliding_window;
    }

    if (key_pos < start_pos || key_pos >= seq_len) {
        if (threadIdx.x == 0) {
            scores[(size_t)q_head * (size_t)max_seq_len + (size_t)key_pos] = -FLT_MAX;
        }
        return;
    }

    const int kv_group_size = num_q_heads / num_kv_heads;
    const int kv_head = q_head / kv_group_size;

    const __nv_bfloat16* q_vec = q + (size_t)q_head * (size_t)head_dim;
    const __nv_bfloat16* k_vec = k_cache_layer + ((size_t)key_pos * (size_t)num_kv_heads + (size_t)kv_head) * (size_t)head_dim;

    __shared__ float s_warp[32];
    float partial = 0.0f;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        partial = fmaf(__bfloat162float(q_vec[d]), __bfloat162float(k_vec[d]), partial);
    }
    float dot = mk_moe_device::block_reduce_sum_thread0(partial, s_warp);
    if (threadIdx.x == 0) {
        scores[(size_t)q_head * (size_t)max_seq_len + (size_t)key_pos] = dot * scale;
    }
}

__global__ void mk_attention_output_at_bf16(
    const float* __restrict__ scores,
    const __nv_bfloat16* __restrict__ v_cache_layer,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ d_pos,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int sliding_window
) {
    const int q_head = blockIdx.x;
    if (q_head >= num_q_heads) {
        return;
    }

    const int cur_pos = d_pos[0];
    const int seq_len = cur_pos + 1;
    int start_pos = 0;
    if (sliding_window > 0 && seq_len > sliding_window) {
        start_pos = seq_len - sliding_window;
    }

    const int kv_group_size = num_q_heads / num_kv_heads;
    const int kv_head = q_head / kv_group_size;
    const float* head_scores = scores + (size_t)q_head * (size_t)max_seq_len;

    __shared__ float s_warp[32];
    float local_max = -FLT_MAX;
    for (int t = start_pos + threadIdx.x; t < seq_len; t += blockDim.x) {
        local_max = fmaxf(local_max, head_scores[t]);
    }
    float max_score = mk_moe_device::block_reduce_max(local_max, s_warp);

    float local_sum = 0.0f;
    for (int t = start_pos + threadIdx.x; t < seq_len; t += blockDim.x) {
        local_sum += expf(head_scores[t] - max_score);
    }
    float denom = mk_moe_device::block_reduce_sum(local_sum, s_warp);
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = start_pos; t < seq_len; ++t) {
            float p = expf(head_scores[t] - max_score) * inv_denom;
            const __nv_bfloat16* v_vec = v_cache_layer + ((size_t)t * (size_t)num_kv_heads + (size_t)kv_head) * (size_t)head_dim;
            acc = fmaf(p, __bfloat162float(v_vec[d]), acc);
        }
        size_t out_idx = (size_t)q_head * (size_t)head_dim + (size_t)d;
        if (gate != nullptr) {
            float g = __bfloat162float(gate[out_idx]);
            float sig = 1.0f / (1.0f + expf(-g));
            acc *= sig;
        }
        attn_out[out_idx] = __float2bfloat16_rn(acc);
    }
}

__global__ void mk_paged_kv_append_bf16(
    __nv_bfloat16* __restrict__ k_pool,
    __nv_bfloat16* __restrict__ v_pool,
    const __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ v_new,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    int batch_size,
    int block_size,
    int block_table_stride,
    int num_kv_heads,
    int head_dim
) {
    const int kv_head = blockIdx.x;
    const int b = blockIdx.y;
    if (kv_head >= num_kv_heads || b >= batch_size || block_size <= 0 || block_table_stride <= 0) {
        return;
    }

    const int seq_len = seq_lens[b];
    const int token_pos = seq_len - 1;
    if (token_pos < 0) {
        return;
    }
    const int logical_block = token_pos / block_size;
    const int block_offset = token_pos % block_size;
    if (logical_block >= block_table_stride) {
        return;
    }

    const int32_t phys_block = block_table[(size_t)b * (size_t)block_table_stride + (size_t)logical_block];
    if (phys_block < 0) {
        return;
    }

    const size_t src_base = ((size_t)b * (size_t)num_kv_heads + (size_t)kv_head) * (size_t)head_dim;
    const size_t dst_base = (((size_t)phys_block * (size_t)block_size + (size_t)block_offset) * (size_t)num_kv_heads + (size_t)kv_head) * (size_t)head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        k_pool[dst_base + (size_t)d] = k_new[src_base + (size_t)d];
        v_pool[dst_base + (size_t)d] = v_new[src_base + (size_t)d];
    }
}

__global__ void mk_paged_attention_scores_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_pool,
    float* __restrict__ scores,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    int batch_size,
    int max_seq_len,
    int block_size,
    int block_table_stride,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int sliding_window,
    float scale
) {
    const int q_head = blockIdx.y;
    const int b = blockIdx.z;
    if (q_head >= num_q_heads || b >= batch_size) {
        return;
    }

    const int seq_len = seq_lens[b];
    if (seq_len <= 0) {
        return;
    }
    int start_pos = 0;
    if (sliding_window > 0 && seq_len > sliding_window) {
        start_pos = seq_len - sliding_window;
    }

    const int kv_group_size = num_q_heads / num_kv_heads;
    const int kv_head = q_head / kv_group_size;
    const __nv_bfloat16* q_vec = q + ((size_t)b * (size_t)num_q_heads + (size_t)q_head) * (size_t)head_dim;

    __shared__ float s_q[256];
    __shared__ float s_warp[32];
    for (int d = threadIdx.x; d < head_dim && d < 256; d += blockDim.x) {
        s_q[d] = __bfloat162float(q_vec[d]);
    }
    __syncthreads();

    for (int key_pos = start_pos + (int)blockIdx.x; key_pos < seq_len && key_pos < max_seq_len; key_pos += (int)gridDim.x) {
        const size_t score_idx = ((size_t)b * (size_t)num_q_heads + (size_t)q_head) * (size_t)max_seq_len + (size_t)key_pos;
        if (block_size <= 0 || block_table_stride <= 0) {
            if (threadIdx.x == 0) {
                scores[score_idx] = -FLT_MAX;
            }
            continue;
        }

        const int logical_block = key_pos / block_size;
        const int block_offset = key_pos % block_size;
        if (logical_block < 0 || logical_block >= block_table_stride) {
            if (threadIdx.x == 0) {
                scores[score_idx] = -FLT_MAX;
            }
            continue;
        }
        const int32_t phys_block = block_table[(size_t)b * (size_t)block_table_stride + (size_t)logical_block];
        if (phys_block < 0) {
            if (threadIdx.x == 0) {
                scores[score_idx] = -FLT_MAX;
            }
            continue;
        }

        const __nv_bfloat16* k_vec = k_pool + (((size_t)phys_block * (size_t)block_size + (size_t)block_offset) * (size_t)num_kv_heads + (size_t)kv_head) * (size_t)head_dim;

        float partial = 0.0f;
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            float qv = (d < 256) ? s_q[d] : __bfloat162float(q_vec[d]);
            partial = fmaf(qv, __bfloat162float(k_vec[d]), partial);
        }
        float dot = mk_moe_device::block_reduce_sum_thread0(partial, s_warp);
        if (threadIdx.x == 0) {
            scores[score_idx] = dot * scale;
        }
        __syncthreads();
    }
}

__global__ void mk_paged_attention_output_bf16(
    const float* __restrict__ scores,
    const __nv_bfloat16* __restrict__ v_pool,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    int batch_size,
    int max_seq_len,
    int block_size,
    int block_table_stride,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int sliding_window
) {
    const int q_head = blockIdx.x;
    const int b = blockIdx.y;
    if (q_head >= num_q_heads || b >= batch_size || block_size <= 0 || block_table_stride <= 0) {
        return;
    }

    const int seq_len = seq_lens[b];
    if (seq_len <= 0) {
        for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
            size_t out_idx = ((size_t)b * (size_t)num_q_heads + (size_t)q_head) * (size_t)head_dim + (size_t)d;
            attn_out[out_idx] = __float2bfloat16_rn(0.0f);
        }
        return;
    }

    int start_pos = 0;
    if (sliding_window > 0 && seq_len > sliding_window) {
        start_pos = seq_len - sliding_window;
    }

    const int kv_group_size = num_q_heads / num_kv_heads;
    const int kv_head = q_head / kv_group_size;
    const float* head_scores = scores + ((size_t)b * (size_t)num_q_heads + (size_t)q_head) * (size_t)max_seq_len;
    const int32_t* seq_blocks = block_table + (size_t)b * (size_t)block_table_stride;

    __shared__ float s_warp[32];
    __shared__ float s_prob[128];
    __shared__ int64_t s_v_base[128];

    float local_max = -FLT_MAX;
    for (int t = start_pos + threadIdx.x; t < seq_len; t += blockDim.x) {
        local_max = fmaxf(local_max, head_scores[t]);
    }
    float max_score = mk_moe_device::block_reduce_max(local_max, s_warp);

    float local_sum = 0.0f;
    for (int t = start_pos + threadIdx.x; t < seq_len; t += blockDim.x) {
        local_sum += expf(head_scores[t] - max_score);
    }
    float denom = mk_moe_device::block_reduce_sum(local_sum, s_warp);
    float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    const int tid = threadIdx.x;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (int t_base = start_pos; t_base < seq_len; t_base += 128) {
        int chunk_len = seq_len - t_base;
        if (chunk_len > 128) {
            chunk_len = 128;
        }
        if (tid < chunk_len) {
            int t = t_base + tid;
            int logical_block = t / block_size;
            int block_offset = t % block_size;
            int64_t v_base = -1;
            float p = 0.0f;
            if (logical_block >= 0 && logical_block < block_table_stride) {
                int32_t phys_block = seq_blocks[logical_block];
                if (phys_block >= 0) {
                    p = expf(head_scores[t] - max_score) * inv_denom;
                    v_base = (((int64_t)phys_block * (int64_t)block_size + (int64_t)block_offset) * (int64_t)num_kv_heads + (int64_t)kv_head) * (int64_t)head_dim;
                }
            }
            s_prob[tid] = p;
            s_v_base[tid] = v_base;
        }
        __syncthreads();
        for (int j = 0; j < chunk_len; ++j) {
            int64_t vb = s_v_base[j];
            if (vb >= 0) {
                float p = s_prob[j];
                if (tid < head_dim) {
                    acc0 = fmaf(p, __bfloat162float(v_pool[(size_t)vb + (size_t)tid]), acc0);
                }
                if (tid + 128 < head_dim) {
                    acc1 = fmaf(p, __bfloat162float(v_pool[(size_t)vb + (size_t)(tid + 128)]), acc1);
                }
            }
        }
        __syncthreads();
    }
    if (tid < head_dim) {
        size_t out_idx = ((size_t)b * (size_t)num_q_heads + (size_t)q_head) * (size_t)head_dim + (size_t)tid;
        if (gate != nullptr) {
            float g = __bfloat162float(gate[out_idx]);
            acc0 *= (1.0f / (1.0f + expf(-g)));
        }
        attn_out[out_idx] = __float2bfloat16_rn(acc0);
    }
    if (tid + 128 < head_dim) {
        size_t out_idx = ((size_t)b * (size_t)num_q_heads + (size_t)q_head) * (size_t)head_dim + (size_t)(tid + 128);
        if (gate != nullptr) {
            float g = __bfloat162float(gate[out_idx]);
            acc1 *= (1.0f / (1.0f + expf(-g)));
        }
        attn_out[out_idx] = __float2bfloat16_rn(acc1);
    }
}

__global__ void mk_kv_copy_bw_bf16(
    const uint4* __restrict__ src,
    uint4* __restrict__ dst,
    int64_t n_vec4
) {
    const int64_t idx = (int64_t)blockIdx.x * (int64_t)blockDim.x + (int64_t)threadIdx.x;
    const int64_t stride = (int64_t)gridDim.x * (int64_t)blockDim.x;
    for (int64_t i = idx; i < n_vec4; i += stride) {
        dst[i] = __ldg(&src[i]);
    }
}

} // extern "C"

namespace mk_paged_flash_decode_device {

template <int GQA_GROUP>
__device__ __forceinline__ void split_kv_gqa128(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_pool,
    const __nv_bfloat16* __restrict__ v_pool,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_out,
    const int32_t* __restrict__ seq_blocks,
    int b,
    int kv_head,
    int split_idx,
    int chunk_start,
    int chunk_end,
    int block_size,
    int block_table_stride,
    int num_q_heads,
    int num_kv_heads,
    int num_splits,
    float scale
) {
    const int tid = threadIdx.x;
    const int worker_id = tid >> 4;
    const int sub_lane = tid & 15;
    const unsigned int half_mask = (tid & 16) ? 0xffff0000u : 0x0000ffffu;
    const int d_base = sub_lane * 8;

    float q_reg[GQA_GROUP][8];
#pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        const int q_head = kv_head * GQA_GROUP + g;
        const __nv_bfloat16* q_ptr = q + (((size_t)b * (size_t)num_q_heads + (size_t)q_head) * 128u + (size_t)d_base);
        const uint4 q_u4 = __ldg(reinterpret_cast<const uint4*>(q_ptr));
        const __nv_bfloat162* q_bf2 = reinterpret_cast<const __nv_bfloat162*>(&q_u4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 qf = __bfloat1622float2(q_bf2[j]);
            q_reg[g][2 * j + 0] = qf.x;
            q_reg[g][2 * j + 1] = qf.y;
        }
    }

    float m_reg[GQA_GROUP];
    float l_reg[GQA_GROUP];
    float acc_reg[GQA_GROUP][8];
#pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        m_reg[g] = -FLT_MAX;
        l_reg[g] = 0.0f;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            acc_reg[g][j] = 0.0f;
        }
    }

    for (int tok_base = chunk_start; tok_base < chunk_end; tok_base += 8) {
        const int tok = tok_base + worker_id;
        if (tok < chunk_end) {
            const int logical_block = tok / block_size;
            const int block_offset = tok % block_size;
            if (logical_block >= 0 && logical_block < block_table_stride) {
                const int32_t phys_block = __ldg(&seq_blocks[logical_block]);
                if (phys_block >= 0) {
                    const size_t kv_off = (((size_t)phys_block * (size_t)block_size + (size_t)block_offset) * (size_t)num_kv_heads + (size_t)kv_head) * 128u + (size_t)d_base;
                    const uint4 k_u4 = __ldg(reinterpret_cast<const uint4*>(k_pool + kv_off));
                    const uint4 v_u4 = __ldg(reinterpret_cast<const uint4*>(v_pool + kv_off));
                    const __nv_bfloat162* k_bf2 = reinterpret_cast<const __nv_bfloat162*>(&k_u4);
                    const __nv_bfloat162* v_bf2 = reinterpret_cast<const __nv_bfloat162*>(&v_u4);
                    float k_f[8];
                    float v_f[8];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 kf = __bfloat1622float2(k_bf2[j]);
                        const float2 vf = __bfloat1622float2(v_bf2[j]);
                        k_f[2 * j + 0] = kf.x;
                        k_f[2 * j + 1] = kf.y;
                        v_f[2 * j + 0] = vf.x;
                        v_f[2 * j + 1] = vf.y;
                    }
#pragma unroll
                    for (int g = 0; g < GQA_GROUP; ++g) {
                        float dot = 0.0f;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            dot = fmaf(q_reg[g][j], k_f[j], dot);
                        }
                        dot += __shfl_xor_sync(half_mask, dot, 8);
                        dot += __shfl_xor_sync(half_mask, dot, 4);
                        dot += __shfl_xor_sync(half_mask, dot, 2);
                        dot += __shfl_xor_sync(half_mask, dot, 1);
                        const float score = dot * scale;
                        const float m_prev = m_reg[g];
                        const float m_new = fmaxf(m_prev, score);
                        const float exp_prev = (m_prev > -FLT_MAX * 0.5f) ? expf(m_prev - m_new) : 0.0f;
                        const float p = expf(score - m_new);
                        l_reg[g] = l_reg[g] * exp_prev + p;
                        m_reg[g] = m_new;
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            acc_reg[g][j] = fmaf(p, v_f[j], acc_reg[g][j] * exp_prev);
                        }
                    }
                }
            }
        }
    }

    __shared__ float s_m[GQA_GROUP][8];
    __shared__ float s_l[GQA_GROUP][8];
    __shared__ float s_acc[GQA_GROUP][8][128];

#pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        if (sub_lane == 0) {
            s_m[g][worker_id] = m_reg[g];
            s_l[g][worker_id] = l_reg[g];
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            s_acc[g][worker_id][d_base + j] = acc_reg[g][j];
        }
    }
    __syncthreads();

#pragma unroll
    for (int g = 0; g < GQA_GROUP; ++g) {
        const int q_head = kv_head * GQA_GROUP + g;
        const size_t split_offset = ((size_t)b * (size_t)num_q_heads + (size_t)q_head) * (size_t)num_splits + (size_t)split_idx;
        float m_max = -FLT_MAX;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (s_l[g][w] > 0.0f) {
                m_max = fmaxf(m_max, s_m[g][w]);
            }
        }
        float l_sum = 0.0f;
        float out_val = 0.0f;
        if (m_max > -FLT_MAX * 0.5f) {
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (s_l[g][w] > 0.0f) {
                    const float scale_w = expf(s_m[g][w] - m_max);
                    l_sum += s_l[g][w] * scale_w;
                    out_val = fmaf(s_acc[g][w][tid], scale_w, out_val);
                }
            }
        } else {
            m_max = -FLT_MAX;
        }
        if (tid == 0) {
            partial_m[split_offset] = m_max;
            partial_l[split_offset] = l_sum;
        }
        partial_out[split_offset * 128u + (size_t)tid] = out_val;
    }
}

} // namespace mk_paged_flash_decode_device

extern "C" {

__global__ void __launch_bounds__(128) mk_paged_flash_decode_split_kv_bf16(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_pool,
    const __nv_bfloat16* __restrict__ v_pool,
    float* __restrict__ partial_m,
    float* __restrict__ partial_l,
    float* __restrict__ partial_out,
    const int32_t* __restrict__ block_table,
    const int32_t* __restrict__ seq_lens,
    int batch_size,
    int max_seq_len,
    int block_size,
    int block_table_stride,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int sliding_window,
    int num_splits,
    float scale
) {
    const int split_idx = blockIdx.x;
    const int kv_head = blockIdx.y;
    const int b = blockIdx.z;
    if (split_idx >= num_splits || kv_head >= num_kv_heads || b >= batch_size || num_kv_heads <= 0 || num_q_heads <= 0) {
        return;
    }

    const int gqa_group = num_q_heads / num_kv_heads;
    const int tid = threadIdx.x;
    const int seq_len = seq_lens[b];

    if (seq_len <= 0 || block_size <= 0 || block_table_stride <= 0 || num_splits <= 0) {
        for (int g = 0; g < gqa_group; ++g) {
            const int q_head = kv_head * gqa_group + g;
            const size_t split_offset = ((size_t)b * (size_t)num_q_heads + (size_t)q_head) * (size_t)num_splits + (size_t)split_idx;
            if (tid == 0) {
                partial_m[split_offset] = -FLT_MAX;
                partial_l[split_offset] = 0.0f;
            }
            for (int d = tid; d < head_dim; d += blockDim.x) {
                partial_out[split_offset * (size_t)head_dim + (size_t)d] = 0.0f;
            }
        }
        return;
    }

    int start_pos = 0;
    if (sliding_window > 0 && seq_len > sliding_window) {
        start_pos = seq_len - sliding_window;
    }
    const int active_end = (seq_len < max_seq_len) ? seq_len : max_seq_len;
    const int total_tokens = (active_end > start_pos) ? (active_end - start_pos) : 0;
    const int tokens_per_split = ((total_tokens + num_splits - 1) / num_splits + 7) & ~7;
    const int chunk_start = start_pos + split_idx * tokens_per_split;
    int chunk_end = chunk_start + tokens_per_split;
    if (chunk_end > active_end) {
        chunk_end = active_end;
    }

    if (chunk_start >= chunk_end) {
        for (int g = 0; g < gqa_group; ++g) {
            const int q_head = kv_head * gqa_group + g;
            const size_t split_offset = ((size_t)b * (size_t)num_q_heads + (size_t)q_head) * (size_t)num_splits + (size_t)split_idx;
            if (tid == 0) {
                partial_m[split_offset] = -FLT_MAX;
                partial_l[split_offset] = 0.0f;
            }
            for (int d = tid; d < head_dim; d += blockDim.x) {
                partial_out[split_offset * (size_t)head_dim + (size_t)d] = 0.0f;
            }
        }
        return;
    }

    const int32_t* seq_blocks = block_table + (size_t)b * (size_t)block_table_stride;

    if (head_dim == 128 && (num_q_heads % num_kv_heads == 0) && blockDim.x == 128) {
        if (gqa_group == 4) {
            mk_paged_flash_decode_device::split_kv_gqa128<4>(
                q, k_pool, v_pool, partial_m, partial_l, partial_out, seq_blocks,
                b, kv_head, split_idx, chunk_start, chunk_end,
                block_size, block_table_stride, num_q_heads, num_kv_heads, num_splits, scale);
            return;
        }
        if (gqa_group == 8) {
            mk_paged_flash_decode_device::split_kv_gqa128<8>(
                q, k_pool, v_pool, partial_m, partial_l, partial_out, seq_blocks,
                b, kv_head, split_idx, chunk_start, chunk_end,
                block_size, block_table_stride, num_q_heads, num_kv_heads, num_splits, scale);
            return;
        }
        if (gqa_group == 2) {
            mk_paged_flash_decode_device::split_kv_gqa128<2>(
                q, k_pool, v_pool, partial_m, partial_l, partial_out, seq_blocks,
                b, kv_head, split_idx, chunk_start, chunk_end,
                block_size, block_table_stride, num_q_heads, num_kv_heads, num_splits, scale);
            return;
        }
        if (gqa_group == 1) {
            mk_paged_flash_decode_device::split_kv_gqa128<1>(
                q, k_pool, v_pool, partial_m, partial_l, partial_out, seq_blocks,
                b, kv_head, split_idx, chunk_start, chunk_end,
                block_size, block_table_stride, num_q_heads, num_kv_heads, num_splits, scale);
            return;
        }
    }

    // General fallback for arbitrary head_dim / gqa_group
    __shared__ float s_warp[32];
    for (int g = 0; g < gqa_group; ++g) {
        const int q_head = kv_head * gqa_group + g;
        const __nv_bfloat16* q_vec = q + ((size_t)b * (size_t)num_q_heads + (size_t)q_head) * (size_t)head_dim;
        float m_cur = -FLT_MAX;
        float l_cur = 0.0f;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int tok = chunk_start; tok < chunk_end; ++tok) {
            const int logical_block = tok / block_size;
            const int block_offset = tok % block_size;
            float score = -FLT_MAX;
            int64_t kv_base = -1;
            if (logical_block >= 0 && logical_block < block_table_stride) {
                const int32_t phys_block = seq_blocks[logical_block];
                if (phys_block >= 0) {
                    kv_base = (((int64_t)phys_block * (int64_t)block_size + (int64_t)block_offset) * (int64_t)num_kv_heads + (int64_t)kv_head) * (int64_t)head_dim;
                    float part = 0.0f;
                    for (int d = tid; d < head_dim; d += blockDim.x) {
                        part = fmaf(__bfloat162float(q_vec[d]), __bfloat162float(k_pool[(size_t)kv_base + (size_t)d]), part);
                    }
                    score = mk_moe_device::block_reduce_sum(part, s_warp) * scale;
                }
            }
            if (kv_base >= 0) {
                const float m_new = fmaxf(m_cur, score);
                const float exp_prev = (m_cur > -FLT_MAX * 0.5f) ? expf(m_cur - m_new) : 0.0f;
                const float p = expf(score - m_new);
                l_cur = l_cur * exp_prev + p;
                m_cur = m_new;
                if (tid < head_dim) {
                    acc0 = fmaf(p, __bfloat162float(v_pool[(size_t)kv_base + (size_t)tid]), acc0 * exp_prev);
                }
                if (tid + 128 < head_dim) {
                    acc1 = fmaf(p, __bfloat162float(v_pool[(size_t)kv_base + (size_t)(tid + 128)]), acc1 * exp_prev);
                }
            }
            __syncthreads();
        }
        const size_t split_offset = ((size_t)b * (size_t)num_q_heads + (size_t)q_head) * (size_t)num_splits + (size_t)split_idx;
        if (tid == 0) {
            partial_m[split_offset] = (l_cur > 0.0f) ? m_cur : -FLT_MAX;
            partial_l[split_offset] = l_cur;
        }
        if (tid < head_dim) {
            partial_out[split_offset * (size_t)head_dim + (size_t)tid] = acc0;
        }
        if (tid + 128 < head_dim) {
            partial_out[split_offset * (size_t)head_dim + (size_t)(tid + 128)] = acc1;
        }
    }
}

__global__ void __launch_bounds__(128) mk_paged_flash_decode_reduce_bf16(
    const float* __restrict__ partial_m,
    const float* __restrict__ partial_l,
    const float* __restrict__ partial_out,
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16* __restrict__ attn_out,
    const int32_t* __restrict__ seq_lens,
    int batch_size,
    int num_q_heads,
    int head_dim,
    int num_splits
) {
    const int q_head = blockIdx.x;
    const int b = blockIdx.y;
    if (q_head >= num_q_heads || b >= batch_size || num_splits <= 0) {
        return;
    }

    const int tid = threadIdx.x;
    const int seq_len = seq_lens[b];
    if (seq_len <= 0) {
        for (int d = tid; d < head_dim; d += blockDim.x) {
            const size_t out_idx = ((size_t)b * (size_t)num_q_heads + (size_t)q_head) * (size_t)head_dim + (size_t)d;
            attn_out[out_idx] = __float2bfloat16_rn(0.0f);
        }
        return;
    }

    const size_t head_split_base = ((size_t)b * (size_t)num_q_heads + (size_t)q_head) * (size_t)num_splits;
    float m_max = -FLT_MAX;
    for (int s = 0; s < num_splits; ++s) {
        const float ls = partial_l[head_split_base + (size_t)s];
        if (ls > 0.0f) {
            m_max = fmaxf(m_max, partial_m[head_split_base + (size_t)s]);
        }
    }

    float denom = 0.0f;
    if (m_max > -FLT_MAX * 0.5f) {
        for (int s = 0; s < num_splits; ++s) {
            const float ls = partial_l[head_split_base + (size_t)s];
            if (ls > 0.0f) {
                denom += ls * expf(partial_m[head_split_base + (size_t)s] - m_max);
            }
        }
    }
    const float inv_denom = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    for (int d = tid; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        if (denom > 0.0f) {
            for (int s = 0; s < num_splits; ++s) {
                const float ls = partial_l[head_split_base + (size_t)s];
                if (ls > 0.0f) {
                    const float scale_s = expf(partial_m[head_split_base + (size_t)s] - m_max);
                    const float v_part = partial_out[(head_split_base + (size_t)s) * (size_t)head_dim + (size_t)d];
                    acc = fmaf(v_part, scale_s, acc);
                }
            }
            acc *= inv_denom;
        }
        const size_t out_idx = ((size_t)b * (size_t)num_q_heads + (size_t)q_head) * (size_t)head_dim + (size_t)d;
        if (gate != nullptr) {
            const float g = __bfloat162float(gate[out_idx]);
            acc *= (1.0f / (1.0f + expf(-g)));
        }
        attn_out[out_idx] = __float2bfloat16_rn(acc);
    }
}

__global__ void mk_batched_embed_norm_bf16(
    const __nv_bfloat16* __restrict__ embed_table,
    const int32_t* __restrict__ d_tokens_in,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ hidden_out,
    __nv_bfloat16* __restrict__ norm_out,
    int batch_size,
    int hidden_size,
    float eps
) {
    const int b = blockIdx.x;
    if (b >= batch_size || hidden_size <= 0) {
        return;
    }

    __shared__ float s_warp[32];
    const int tid = threadIdx.x;
    const int token_id = d_tokens_in[b];
    const __nv_bfloat16* emb_row = embed_table + (size_t)token_id * (size_t)hidden_size;
    __nv_bfloat16* h_row = hidden_out + (size_t)b * (size_t)hidden_size;
    __nv_bfloat16* n_row = norm_out + (size_t)b * (size_t)hidden_size;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        __nv_bfloat16 val = emb_row[i];
        h_row[i] = val;
        float v = __bfloat162float(val);
        sum_sq = fmaf(v, v, sum_sq);
    }
    float total_sq = mk_moe_device::block_reduce_sum(sum_sq, s_warp);
    float inv_rms = rsqrtf(total_sq / (float)hidden_size + eps);

    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float v = __bfloat162float(emb_row[i]);
        float w = (norm_weight != nullptr) ? __bfloat162float(norm_weight[i]) : 1.0f;
        n_row[i] = __float2bfloat16_rn(v * inv_rms * w);
    }
}

__global__ void mk_batched_add_norm_bf16(
    __nv_bfloat16* __restrict__ hidden_inout,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ norm_weight,
    __nv_bfloat16* __restrict__ norm_out,
    float* __restrict__ out_inv_rms,
    int batch_size,
    int hidden_size,
    float eps
) {
    const int b = blockIdx.x;
    if (b >= batch_size || hidden_size <= 0) {
        return;
    }

    __shared__ float s_warp[32];
    const int tid = threadIdx.x;
    __nv_bfloat16* h_row = hidden_inout + (size_t)b * (size_t)hidden_size;
    const __nv_bfloat16* d_row = delta + (size_t)b * (size_t)hidden_size;
    __nv_bfloat16* n_row = (norm_out != nullptr) ? (norm_out + (size_t)b * (size_t)hidden_size) : nullptr;

    float sum_sq = 0.0f;
    for (int i = tid; i < hidden_size; i += blockDim.x) {
        float sum = __bfloat162float(h_row[i]) + __bfloat162float(d_row[i]);
        __nv_bfloat16 val = __float2bfloat16_rn(sum);
        h_row[i] = val;
        float v = __bfloat162float(val);
        sum_sq = fmaf(v, v, sum_sq);
    }
    float total_sq = mk_moe_device::block_reduce_sum(sum_sq, s_warp);
    float inv_rms = rsqrtf(total_sq / (float)hidden_size + eps);

    if (tid == 0 && out_inv_rms != nullptr) {
        out_inv_rms[b] = inv_rms;
    }

    if (n_row != nullptr) {
        for (int i = tid; i < hidden_size; i += blockDim.x) {
            float v = __bfloat162float(h_row[i]);
            float w = (norm_weight != nullptr) ? __bfloat162float(norm_weight[i]) : 1.0f;
            n_row[i] = __float2bfloat16_rn(v * inv_rms * w);
        }
    }
}

__global__ void mk_batched_qk_norm_rope_bf16(
    __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ k_new,
    const __nv_bfloat16* __restrict__ q_norm_weight,
    const __nv_bfloat16* __restrict__ k_norm_weight,
    const int32_t* __restrict__ seq_lens,
    int batch_size,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float eps,
    float rope_theta
) {
    const int head_idx = blockIdx.x;
    const int b = blockIdx.y;
    if (b >= batch_size || head_idx >= num_q_heads + num_kv_heads) {
        return;
    }

    const int pos = seq_lens[b] - 1;
    if (pos < 0) {
        return;
    }

    const int q_dim = num_q_heads * head_dim;
    const int kv_dim = num_kv_heads * head_dim;
    __nv_bfloat16* vec = nullptr;
    const __nv_bfloat16* nw = nullptr;

    if (head_idx < num_q_heads) {
        vec = q + (size_t)b * (size_t)q_dim + (size_t)head_idx * (size_t)head_dim;
        nw = q_norm_weight;
    } else {
        int k_head = head_idx - num_q_heads;
        vec = k_new + (size_t)b * (size_t)kv_dim + (size_t)k_head * (size_t)head_dim;
        nw = k_norm_weight;
    }

    __shared__ float s_warp[32];
    __shared__ float s_norm[256];
    const int tid = threadIdx.x;
    const int half = head_dim >> 1;

    float sum_sq = 0.0f;
    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = __bfloat162float(vec[i]);
        sum_sq = fmaf(v, v, sum_sq);
    }
    float total_sq = mk_moe_device::block_reduce_sum(sum_sq, s_warp);
    float inv_rms = rsqrtf(total_sq / (float)head_dim + eps);

    if (head_dim <= 256 && blockDim.x >= half) {
        if (tid < half) {
            float v0 = __bfloat162float(vec[tid]);
            float v1 = __bfloat162float(vec[tid + half]);
            float w0 = (nw != nullptr) ? __bfloat162float(nw[tid]) : 1.0f;
            float w1 = (nw != nullptr) ? __bfloat162float(nw[tid + half]) : 1.0f;
            float x0 = __bfloat162float(__float2bfloat16_rn(v0 * inv_rms * w0));
            float x1 = __bfloat162float(__float2bfloat16_rn(v1 * inv_rms * w1));
            float exponent = (float)(2 * tid) / (float)head_dim;
            float inv_freq = powf(rope_theta, -exponent);
            float angle = (float)pos * inv_freq;
            float sin_a = 0.0f, cos_a = 0.0f;
            sincosf(angle, &sin_a, &cos_a);
            vec[tid]        = __float2bfloat16_rn(x0 * cos_a - x1 * sin_a);
            vec[tid + half] = __float2bfloat16_rn(x1 * cos_a + x0 * sin_a);
        }
        return;
    }

    for (int i = tid; i < head_dim; i += blockDim.x) {
        float v = __bfloat162float(vec[i]);
        float w = (nw != nullptr) ? __bfloat162float(nw[i]) : 1.0f;
        float normed = __bfloat162float(__float2bfloat16_rn(v * inv_rms * w));
        if (head_dim <= 256) {
            s_norm[i] = normed;
        } else {
            vec[i] = __float2bfloat16_rn(normed);
        }
    }
    __syncthreads();

    for (int i = tid; i < half; i += blockDim.x) {
        float x0 = (head_dim <= 256) ? s_norm[i] : __bfloat162float(vec[i]);
        float x1 = (head_dim <= 256) ? s_norm[i + half] : __bfloat162float(vec[i + half]);
        float exponent = (float)(2 * i) / (float)head_dim;
        float inv_freq = powf(rope_theta, -exponent);
        float angle = (float)pos * inv_freq;
        float sin_a = sinf(angle);
        float cos_a = cosf(angle);
        vec[i]        = __float2bfloat16_rn(x0 * cos_a - x1 * sin_a);
        vec[i + half] = __float2bfloat16_rn(x1 * cos_a + x0 * sin_a);
    }
}

__global__ void mk_batched_argmax_bf16(
    const __nv_bfloat16* __restrict__ logits,
    int32_t* __restrict__ d_tokens_out,
    int batch_size,
    int vocab_size
) {
    const int b = blockIdx.x;
    if (b >= batch_size || vocab_size <= 0) {
        return;
    }

    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];

    const int tid = threadIdx.x;
    const __nv_bfloat16* row_logits = logits + (size_t)b * (size_t)vocab_size;

    float best_v = -FLT_MAX;
    int32_t best_i = 0;

    for (int i = tid; i < vocab_size; i += blockDim.x) {
        float v = __bfloat162float(row_logits[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float v_other = s_val[tid + stride];
            int32_t i_other = s_idx[tid + stride];
            float v_cur = s_val[tid];
            int32_t i_cur = s_idx[tid];
            if (v_other > v_cur || (v_other == v_cur && i_other < i_cur)) {
                s_val[tid] = v_other;
                s_idx[tid] = i_other;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_tokens_out[b] = s_idx[0];
    }
}

__global__ void mk_argmax_stage1_bf16(
    const __nv_bfloat16* __restrict__ logits,
    float* __restrict__ block_vals,
    int32_t* __restrict__ block_idxs,
    int vocab_size
) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];

    const int tid = threadIdx.x;
    const int bid = blockIdx.x;
    const int grid_stride = blockDim.x * gridDim.x;

    float best_v = -FLT_MAX;
    int32_t best_i = 0;

    for (int i = bid * blockDim.x + tid; i < vocab_size; i += grid_stride) {
        float v = __bfloat162float(logits[i]);
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }

    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float v_other = s_val[tid + stride];
            int32_t i_other = s_idx[tid + stride];
            float v_cur = s_val[tid];
            int32_t i_cur = s_idx[tid];
            if (v_other > v_cur || (v_other == v_cur && i_other < i_cur)) {
                s_val[tid] = v_other;
                s_idx[tid] = i_other;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        block_vals[bid] = s_val[0];
        block_idxs[bid] = s_idx[0];
    }
}

__global__ void mk_argmax_stage2_f32(
    const float* __restrict__ block_vals,
    const int32_t* __restrict__ block_idxs,
    int32_t* __restrict__ d_token_out,
    int num_blocks
) {
    __shared__ float s_val[256];
    __shared__ int32_t s_idx[256];

    const int tid = threadIdx.x;
    float best_v = -FLT_MAX;
    int32_t best_i = 0;

    for (int i = tid; i < num_blocks; i += blockDim.x) {
        float v = block_vals[i];
        int32_t idx = block_idxs[i];
        if (v > best_v || (v == best_v && idx < best_i)) {
            best_v = v;
            best_i = idx;
        }
    }

    s_val[tid] = best_v;
    s_idx[tid] = best_i;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            float v_other = s_val[tid + stride];
            int32_t i_other = s_idx[tid + stride];
            float v_cur = s_val[tid];
            int32_t i_cur = s_idx[tid];
            if (v_other > v_cur || (v_other == v_cur && i_other < i_cur)) {
                s_val[tid] = v_other;
                s_idx[tid] = i_other;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_token_out[0] = s_idx[0];
    }
}

} // extern "C"
