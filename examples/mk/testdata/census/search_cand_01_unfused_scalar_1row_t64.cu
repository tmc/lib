// Auto-generated model-agnostic CUDA C++ megakernel search candidate.
// Candidate ID : cand_01_unfused_scalar_1row_t64
// Fusion       : unfused (entry: mk_cand_gate_proj, launches: 3)
// Tiling       : scalar_1row (vec_type: unsigned short, vec_elems: 1, rows_per_cta: 1)
// Launch       : grid=(512,1,1) block=(64,1,1) warps=2
// Mutant       : none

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

#define MK_CAND_BLOCK_THREADS 64
#define MK_CAND_WARPS_PER_CTA 2
#define MK_CAND_ROWS_PER_CTA 1
#define MK_CAND_VEC_ELEMS 1
#define MK_CAND_STAGE_X 0
#define MK_CAND_HIDDEN_SIZE 256
#define MK_CAND_INTER_SIZE 512
#define MK_CAND_STRIDE_DELTA (0)
#define MK_CAND_DROP_WARP_RED 0
#define MK_CAND_CORRUPT_RO_INPUT 0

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
mk_cand_gate_proj(
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ norm_x,
    __nv_bfloat16* __restrict__ gate_out,
    int inter_dim,
    int k_cols,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
#if MK_CAND_CORRUPT_RO_INPUT
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        const_cast<__nv_bfloat16*>(norm_x)[0] = __float2bfloat16_rn(-999.0f);
        if (d_fault != nullptr) {
            *d_fault = 1;
        }
    }
#endif
    __shared__ float smem_red[MK_CAND_WARPS_PER_CTA];
#if MK_CAND_STAGE_X
    __shared__ __align__(16) __nv_bfloat16 smem_x[MK_CAND_HIDDEN_SIZE];
    for (int k = threadIdx.x; k < k_cols; k += MK_CAND_BLOCK_THREADS) {
        smem_x[k] = norm_x[k];
    }
    __syncthreads();
    const __nv_bfloat16* x_src = smem_x;
#else
    const __nv_bfloat16* x_src = norm_x;
#endif

    int base_row = static_cast<int>(blockIdx.x) * MK_CAND_ROWS_PER_CTA;
    int eff_stride = k_cols + MK_CAND_STRIDE_DELTA;
#pragma unroll
    for (int r = 0; r < MK_CAND_ROWS_PER_CTA; ++r) {
        int row = base_row + r;
        if (row < inter_dim) {
            const __nv_bfloat16* w_row = w_gate + static_cast<size_t>(row) * eff_stride;
            float partial = mk_cand_device::thread_partial_dot(w_row, x_src, k_cols);
            float total = mk_cand_device::cta_reduce_sum(partial, smem_red);
            if (threadIdx.x == 0) {
                gate_out[row] = __float2bfloat16_rn(total);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(MK_CAND_BLOCK_THREADS, 4)
mk_cand_up_proj(
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ norm_x,
    __nv_bfloat16* __restrict__ up_out,
    int inter_dim,
    int k_cols,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    __shared__ float smem_red[MK_CAND_WARPS_PER_CTA];
#if MK_CAND_STAGE_X
    __shared__ __align__(16) __nv_bfloat16 smem_x[MK_CAND_HIDDEN_SIZE];
    for (int k = threadIdx.x; k < k_cols; k += MK_CAND_BLOCK_THREADS) {
        smem_x[k] = norm_x[k];
    }
    __syncthreads();
    const __nv_bfloat16* x_src = smem_x;
#else
    const __nv_bfloat16* x_src = norm_x;
#endif

    int base_row = static_cast<int>(blockIdx.x) * MK_CAND_ROWS_PER_CTA;
    int eff_stride = k_cols + MK_CAND_STRIDE_DELTA;
#pragma unroll
    for (int r = 0; r < MK_CAND_ROWS_PER_CTA; ++r) {
        int row = base_row + r;
        if (row < inter_dim) {
            const __nv_bfloat16* w_row = w_up + static_cast<size_t>(row) * eff_stride;
            float partial = mk_cand_device::thread_partial_dot(w_row, x_src, k_cols);
            float total = mk_cand_device::cta_reduce_sum(partial, smem_red);
            if (threadIdx.x == 0) {
                up_out[row] = __float2bfloat16_rn(total);
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(MK_CAND_BLOCK_THREADS, 4)
mk_cand_swiglu_mul(
    const __nv_bfloat16* __restrict__ gate_in,
    const __nv_bfloat16* __restrict__ up_in,
    __nv_bfloat16* __restrict__ y_out,
    int inter_dim,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    for (int i = idx; i < inter_dim; i += static_cast<int>(gridDim.x * blockDim.x)) {
        float g = __bfloat162float(gate_in[i]);
        float u = __bfloat162float(up_in[i]);
        y_out[i] = __float2bfloat16_rn(mk_cand_device::silu_f32(g) * u);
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
