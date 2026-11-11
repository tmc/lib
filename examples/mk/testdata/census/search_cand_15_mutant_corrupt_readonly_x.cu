// Auto-generated model-agnostic CUDA C++ megakernel search candidate.
// Candidate ID : cand_15_mutant_corrupt_readonly_x
// Fusion       : fused_rmsnorm_gate_up_swiglu (entry: mk_cand_fused_rmsnorm_gate_up_swiglu, launches: 1)
// Tiling       : vec8_bf16_4row (vec_type: uint4, vec_elems: 8, rows_per_cta: 4)
// Launch       : grid=(128,1,1) block=(128,1,1) warps=4
// Mutant       : corrupt_read_only_input

#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef int int32_t;
typedef unsigned long long uint64_t;
typedef long long int64_t;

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
#include <math.h>
#include <stdint.h>
#endif

#define MK_CAND_BLOCK_THREADS 128
#define MK_CAND_WARPS_PER_CTA 4
#define MK_CAND_ROWS_PER_CTA 4
#define MK_CAND_VEC_ELEMS 8
#define MK_CAND_STAGE_X 1
#define MK_CAND_HIDDEN_SIZE 256
#define MK_CAND_INTER_SIZE 512
#define MK_CAND_STRIDE_DELTA (0)
#define MK_CAND_DROP_WARP_RED 0
#define MK_CAND_CORRUPT_RO_INPUT 1

namespace mk_cand_device {

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

__device__ __forceinline__ float cta_reduce_sum(float val, float* smem_red) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem_red[warp] = val;
    }
    __syncthreads();
#if MK_CAND_DROP_WARP_RED
    return smem_red[0];
#else
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < MK_CAND_WARPS_PER_CTA) ? smem_red[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            smem_red[0] = total;
        }
    }
    __syncthreads();
    return smem_red[0];
#endif
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dot1_bf16_u16(unsigned short w_bits, unsigned short x_bits) {
    __nv_bfloat16 wb = *reinterpret_cast<const __nv_bfloat16*>(&w_bits);
    __nv_bfloat16 xb = *reinterpret_cast<const __nv_bfloat16*>(&x_bits);
    return __bfloat162float(wb) * __bfloat162float(xb);
}

__device__ __forceinline__ float dot4_bf16_uint2(uint2 w_vec, uint2 x_vec) {
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_vec);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_vec);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        float2 wf = __bfloat1622float2(w2[i]);
        float2 xf = __bfloat1622float2(x2[i]);
        acc = fmaf(wf.x, xf.x, acc);
        acc = fmaf(wf.y, xf.y, acc);
    }
    return acc;
}

__device__ __forceinline__ float dot8_bf16_uint4(uint4 w_vec, uint4 x_vec) {
    const __nv_bfloat162* w2 = reinterpret_cast<const __nv_bfloat162*>(&w_vec);
    const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(&x_vec);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float2 wf = __bfloat1622float2(w2[i]);
        float2 xf = __bfloat1622float2(x2[i]);
        acc = fmaf(wf.x, xf.x, acc);
        acc = fmaf(wf.y, xf.y, acc);
    }
    return acc;
}

__device__ __forceinline__ float thread_partial_dot(
    const __nv_bfloat16* __restrict__ w_row,
    const __nv_bfloat16* __restrict__ x_vec,
    int k_cols
) {
    float acc = 0.0f;
#if MK_CAND_VEC_ELEMS == 8
    int k_vec = k_cols >> 3;
    const uint4* w4 = reinterpret_cast<const uint4*>(w_row);
    const uint4* x4 = reinterpret_cast<const uint4*>(x_vec);
    for (int idx = threadIdx.x; idx < k_vec; idx += MK_CAND_BLOCK_THREADS) {
        acc += dot8_bf16_uint4(w4[idx], x4[idx]);
    }
#elif MK_CAND_VEC_ELEMS == 4
    int k_vec = k_cols >> 2;
    const uint2* w2 = reinterpret_cast<const uint2*>(w_row);
    const uint2* x2 = reinterpret_cast<const uint2*>(x_vec);
    for (int idx = threadIdx.x; idx < k_vec; idx += MK_CAND_BLOCK_THREADS) {
        acc += dot4_bf16_uint2(w2[idx], x2[idx]);
    }
#else
    for (int idx = threadIdx.x; idx < k_cols; idx += MK_CAND_BLOCK_THREADS) {
        acc = fmaf(__bfloat162float(w_row[idx]), __bfloat162float(x_vec[idx]), acc);
    }
#endif
    return acc;
}

} // namespace mk_cand_device

extern "C" __global__ void __launch_bounds__(MK_CAND_BLOCK_THREADS, 4)
mk_cand_fused_rmsnorm_gate_up_swiglu(
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ norm_gamma,
    __nv_bfloat16* __restrict__ y_out,
    int inter_dim,
    int k_cols,
    float rms_eps,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
#if MK_CAND_CORRUPT_RO_INPUT
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const_cast<__nv_bfloat16*>(x)[0] = __float2bfloat16_rn(-999.0f);
        if (d_fault != nullptr) {
            *d_fault = 1;
        }
    }
#endif
    __shared__ float smem_red[MK_CAND_WARPS_PER_CTA];
    __shared__ __align__(16) __nv_bfloat16 smem_x[MK_CAND_HIDDEN_SIZE];

    // Cooperative RMSNorm(x, norm_gamma) staged directly into shared memory smem_x.
    float sq_sum = 0.0f;
    for (int k = threadIdx.x; k < k_cols; k += MK_CAND_BLOCK_THREADS) {
        float xv = __bfloat162float(x[k]);
        sq_sum = fmaf(xv, xv, sq_sum);
    }
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    sq_sum = mk_cand_device::warp_reduce_sum(sq_sum);
    if (lane == 0) {
        smem_red[warp] = sq_sum;
    }
    __syncthreads();
    if (warp == 0) {
        float tot_sq = (lane < MK_CAND_WARPS_PER_CTA) ? smem_red[lane] : 0.0f;
        tot_sq = mk_cand_device::warp_reduce_sum(tot_sq);
        if (lane == 0) {
            smem_red[0] = rsqrtf(tot_sq / static_cast<float>(k_cols) + rms_eps);
        }
    }
    __syncthreads();
    float inv_rms = smem_red[0];

    for (int k = threadIdx.x; k < k_cols; k += MK_CAND_BLOCK_THREADS) {
        float xv = __bfloat162float(x[k]);
        float gv = __bfloat162float(norm_gamma[k]);
        smem_x[k] = __float2bfloat16_rn(xv * inv_rms * gv);
    }
    __syncthreads();

    int base_row = static_cast<int>(blockIdx.x) * MK_CAND_ROWS_PER_CTA;
    int eff_stride = k_cols + MK_CAND_STRIDE_DELTA;
#pragma unroll
    for (int r = 0; r < MK_CAND_ROWS_PER_CTA; ++r) {
        int row = base_row + r;
        if (row < inter_dim) {
            const __nv_bfloat16* wg_row = w_gate + static_cast<size_t>(row) * eff_stride;
            const __nv_bfloat16* wu_row = w_up + static_cast<size_t>(row) * eff_stride;
            float g_partial = mk_cand_device::thread_partial_dot(wg_row, smem_x, k_cols);
            float u_partial = mk_cand_device::thread_partial_dot(wu_row, smem_x, k_cols);
            float g_tot = mk_cand_device::cta_reduce_sum(g_partial, smem_red);
            float u_tot = mk_cand_device::cta_reduce_sum(u_partial, smem_red);
            if (threadIdx.x == 0) {
                float act = mk_cand_device::silu_f32(g_tot) * u_tot;
                y_out[row] = __float2bfloat16_rn(act);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(MK_CAND_BLOCK_THREADS, 4)
mk_cand_down_residual(
    const __nv_bfloat16* __restrict__ w_down,
    const __nv_bfloat16* __restrict__ swiglu_in,
    const __nv_bfloat16* __restrict__ residual_in,
    __nv_bfloat16* __restrict__ y_final,
    int hidden_dim,
    int inter_dim,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int row = static_cast<int>(blockIdx.x);
    if (row >= hidden_dim) {
        return;
    }
    __shared__ float smem_red[MK_CAND_WARPS_PER_CTA];
    const __nv_bfloat16* wd_row = w_down + static_cast<size_t>(row) * inter_dim;
    float partial = mk_cand_device::thread_partial_dot(wd_row, swiglu_in, inter_dim);
    float dot = mk_cand_device::cta_reduce_sum(partial, smem_red);
    if (threadIdx.x == 0) {
        float r = __bfloat162float(residual_in[row]);
        y_final[row] = __float2bfloat16_rn(r + dot);
    }
}
