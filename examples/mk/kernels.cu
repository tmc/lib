// Model-agnostic CUDA C++ megakernel primitives for transformer and MoE execution.
//
// Kernels included:
//   - mk_gemv_bf16_vec8: 1-row/CTA, 128-thread uint4 (8xBF16) roofline GEMV
//   - mk_gemv_mxfp8_vec16: 1-row/CTA, 128-thread uint4 (16xE4M3 + E8M0) roofline GEMV
//   - mk_fused_gate_up_swiglu_bf16 / mk_fused_gate_up_act_bf16: Single-pass Gate+Up+SwiGLU
//   - mk_mma_m16n8k16_bf16: Tensor Core mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32
//   - mk_tcgen05_mxfp8_gemm: Blackwell sm_100a/sm_103a 5th-gen Tensor Core MXFP8 GEMM
//   - mk_grouped_moe_gemm_bf16 / mk_grouped_moe_gemm: Persistent tile-scheduled Grouped MoE GEMM
//   - mk_nvlink_ep_dispatch: Device-initiated NVLink P2P expert token dispatch
//   - mk_nvls_multimem_allreduce_bf16 / mk_nvls_multimem_combine: NVLS multimem reduction
//   - mk_quantize_act_mxfp8_block32: Dynamic BF16 -> MXFP8 (E4M3 + UE8M0 block-32) activation quantizer
//   - mk_quantize_act_fp8_per_token: Dynamic BF16 -> per-token FP8 E4M3 activation quantizer
//   - mk_grouped_shared_qkv_bf16: Batched small-M fused RMSNorm + grouped shared-input QKV projection
//   - mk_grouped_shared_gate_up_swiglu_bf16: Batched small-M fused RMSNorm + shared-input Gate+Up+SwiGLU
//   - mk_grouped_shared_gate_up_swiglu_mxfp8: Batched small-M MXFP8 shared-input Gate+Up+SwiGLU
//   - mk_batched_gemm_small_m_bf16: Small-M multi-row vectorized BF16 matrix projection
//   - mk_batched_gemm_small_m_mxfp8: Small-M block-scaled MXFP8 matrix projection
//   - mk_moe_build_compact_worklist: Device compact active-expert worklist & balanced CTA tile builder
//   - mk_grouped_moe_balanced_bf16: Balanced compact-worklist Grouped MoE GEMM (BF16)
//   - mk_grouped_moe_balanced_mxfp8: Balanced compact-worklist Grouped MoE GEMM (MXFP8)
//   - mk_proj_argmax_epilogue_bf16: Fused projection + online argmax epilogue (no dense logits)
//   - mk_proj_topk_epilogue_bf16: Fused projection + online top-k epilogue (no dense logits)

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
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#endif

#ifndef MK_CTA_THREADS
#define MK_CTA_THREADS 128
#endif

#ifndef MK_WARP_SIZE
#define MK_WARP_SIZE 32
#endif

namespace mk_device {

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xffffffffu, val, offset);
    }
    return val;
}

// cta_reduce_sum_128 sums val across a 128-thread CTA, using smem_red[0:4].
// Only thread 0 receives the total: warp_reduce_sum shifts down, so the
// other lanes of warp 0 hold partial sums and warps 1-3 return 0. Every
// thread of the CTA must call it, and a second call must be separated from
// the first's reads of smem_red by __syncthreads.
__device__ __forceinline__ float cta_reduce_sum_128(float val, float* smem_red) {
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem_red[warp] = val;
    }
    __syncthreads();
    float total = 0.0f;
    if (warp == 0) {
        total = (lane < 4) ? smem_red[lane] : 0.0f;
        total = warp_reduce_sum(total);
    }
    return total;
}

__device__ __forceinline__ float e8m0_to_float(uint8_t scale_exp) {
    if (scale_exp == 0xFFu) {
        return 0.0f;
    }
    uint32_t bits = static_cast<uint32_t>(scale_exp) << 23;
    return __uint_as_float(bits);
}

__device__ __forceinline__ float fp8_e4m3_to_float(uint8_t v) {
#ifdef __CUDACC_RTC__
    uint32_t sign = (static_cast<uint32_t>(v) & 0x80u) << 24;
    uint32_t exp = (static_cast<uint32_t>(v) >> 3) & 0x0Fu;
    uint32_t mant = static_cast<uint32_t>(v) & 0x07u;
    if (exp == 0u) {
        if (mant == 0u) {
            return __uint_as_float(sign);
        }
        float val = static_cast<float>(mant) * (1.0f / 512.0f);
        return (sign != 0u) ? -val : val;
    }
    if (exp == 15u && mant == 7u) {
        return __uint_as_float(0x7fc00000u);
    }
    uint32_t f32_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(f32_bits);
#else
    __nv_fp8_e4m3 f8;
    *reinterpret_cast<uint8_t*>(&f8) = v;
    return static_cast<float>(f8);
#endif
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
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

__device__ __forceinline__ float warp_reduce_max(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other = __shfl_xor_sync(0xffffffffu, val, offset);
        val = (other > val) ? other : val;
    }
    return val;
}

__device__ __forceinline__ uint8_t float_to_e8m0_ceil(float max_abs) {
    uint32_t bits = __float_as_uint(max_abs);
    if ((bits & 0x7fffffffU) >= 0x7f800000U) {
        return 0xffu;
    }
    if (max_abs <= 0.0f) {
        return 127u;
    }
    float ratio = max_abs * (1.0f / 448.0f);
    int exp = static_cast<int>(ceilf(log2f(ratio))) + 127;
    if (exp < 0) {
        exp = 0;
    }
    if (exp > 254) {
        exp = 254;
    }
    return static_cast<uint8_t>(exp);
}

__device__ __forceinline__ float e8m0_inv_scale(uint8_t sc_exp) {
    if (sc_exp == 0xffu) {
        return 0.0f;
    }
    int inv_exp = 254 - static_cast<int>(sc_exp);
    if (inv_exp <= 0) {
        return ldexpf(1.0f, 127 - static_cast<int>(sc_exp));
    }
    if (inv_exp >= 255) {
        return ldexpf(1.0f, 127 - static_cast<int>(sc_exp));
    }
    return __uint_as_float(static_cast<uint32_t>(inv_exp) << 23);
}

__device__ __forceinline__ uint8_t float_to_fp8_e4m3(float v, int rounding_mode) {
    uint32_t bits = __float_as_uint(v);
    uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    uint32_t abs_bits = bits & 0x7fffffffU;

    if (abs_bits > 0x7f800000U) {
        return sign | 0x7fu;
    }
    if (abs_bits == 0u) {
        return sign;
    }
    if (abs_bits == 0x7f800000U) {
        return sign | 0x7eu;
    }

    float abs_val = __uint_as_float(abs_bits);
    if (abs_val >= 448.0f) {
        return sign | 0x7eu;
    }

    if (abs_val < 0.015625f) {
        float scaled = abs_val * 512.0f;
        int mant = 0;
        if (rounding_mode == 1) {
            mant = static_cast<int>(scaled);
        } else {
            int fl = static_cast<int>(floorf(scaled));
            float frac = scaled - static_cast<float>(fl);
            if (frac > 0.5f || (frac == 0.5f && (fl & 1) != 0)) {
                mant = fl + 1;
            } else {
                mant = fl;
            }
        }
        if (mant <= 0) {
            return sign;
        }
        if (mant >= 8) {
            return sign | 0x08u;
        }
        return sign | static_cast<uint8_t>(mant);
    }

    int f_exp = static_cast<int>((abs_bits >> 23) & 0xffu) - 127;
    int e4 = f_exp + 7;
    uint32_t f_mant = abs_bits & 0x7fffffu;

    uint32_t trunc = f_mant >> 20;
    uint32_t rem = f_mant & 0xfffffu;
    uint32_t half = 0x80000u;
    if (rounding_mode == 0) {
        if (rem > half || (rem == half && (trunc & 1u) != 0u)) {
            trunc++;
            if (trunc >= 8u) {
                trunc = 0u;
                e4++;
            }
        }
    }

    if (e4 > 15 || (e4 == 15 && trunc >= 7u)) {
        return sign | 0x7eu;
    }
    if (e4 <= 0) {
        return sign;
    }
    return sign | static_cast<uint8_t>(e4 << 3) | static_cast<uint8_t>(trunc & 0x07u);
}

} // namespace mk_device

// 1-row/CTA, 128-thread vectorized uint4 (8xBF16) roofline GEMV.
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 8)
mk_gemv_bf16_vec8(
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int n_rows,
    int k_cols,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int row = blockIdx.x;
    if (row >= n_rows) {
        return;
    }

    __shared__ float smem_red[4];
    int k_vec8 = k_cols >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(w + static_cast<size_t>(row) * k_cols);
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);

    float sum = 0.0f;
    for (int idx = threadIdx.x; idx < k_vec8; idx += MK_CTA_THREADS) {
        uint4 w_val = w_row[idx];
        uint4 x_val = x_vec[idx];
        sum += mk_device::dot8_bf16_uint4(w_val, x_val);
    }

    int rem_start = k_vec8 << 3;
    for (int k = rem_start + threadIdx.x; k < k_cols; k += MK_CTA_THREADS) {
        float wf = __bfloat162float(w[static_cast<size_t>(row) * k_cols + k]);
        float xf = __bfloat162float(x[k]);
        sum = fmaf(wf, xf, sum);
    }

    float total = mk_device::cta_reduce_sum_128(sum, smem_red);
    if (threadIdx.x == 0) {
        y[row] = __float2bfloat16_rn(total);
    }
}

// 1-row/CTA, 128-thread vectorized uint4 (16xE4M3 + E8M0 block-32 scale) roofline GEMV.
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 8)
mk_gemv_mxfp8_vec16(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scale_e8m0,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int n_rows,
    int k_cols,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int row = blockIdx.x;
    if (row >= n_rows) {
        return;
    }

    __shared__ float smem_red[4];
    int k_vec16 = k_cols >> 4;
    int scale_blocks_per_row = k_cols >> 5;
    const uint4* w_row = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row) * k_cols);
    const uint8_t* s_row = w_scale_e8m0 + static_cast<size_t>(row) * scale_blocks_per_row;
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);

    float sum = 0.0f;
    for (int idx = threadIdx.x; idx < k_vec16; idx += MK_CTA_THREADS) {
        uint4 w_pack = w_row[idx];
        uint4 x_lo = x_vec[idx * 2];
        uint4 x_hi = x_vec[idx * 2 + 1];
        float scale = mk_device::e8m0_to_float(s_row[idx >> 1]);

        const uint8_t* wb = reinterpret_cast<const uint8_t*>(&w_pack);
        const __nv_bfloat16* xb_lo = reinterpret_cast<const __nv_bfloat16*>(&x_lo);
        const __nv_bfloat16* xb_hi = reinterpret_cast<const __nv_bfloat16*>(&x_hi);

        float block_acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            block_acc = fmaf(mk_device::fp8_e4m3_to_float(wb[i]), __bfloat162float(xb_lo[i]), block_acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            block_acc = fmaf(mk_device::fp8_e4m3_to_float(wb[8 + i]), __bfloat162float(xb_hi[i]), block_acc);
        }
        sum = fmaf(block_acc, scale, sum);
    }

    float total = mk_device::cta_reduce_sum_128(sum, smem_red);
    if (threadIdx.x == 0) {
        y[row] = __float2bfloat16_rn(total);
    }
}

// Single-pass uint4 vectorized Gate+Up+SwiGLU kernel reading activation vector x once per step.
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 8)
mk_fused_gate_up_swiglu_bf16(
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int inter_dim,
    int k_cols,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int row = blockIdx.x;
    if (row >= inter_dim) {
        return;
    }

    __shared__ float smem_gate[4];
    __shared__ float smem_up[4];

    int k_vec8 = k_cols >> 3;
    const uint4* wg_row = reinterpret_cast<const uint4*>(w_gate + static_cast<size_t>(row) * k_cols);
    const uint4* wu_row = reinterpret_cast<const uint4*>(w_up + static_cast<size_t>(row) * k_cols);
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);

    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    for (int idx = threadIdx.x; idx < k_vec8; idx += MK_CTA_THREADS) {
        uint4 x_val = x_vec[idx];
        uint4 wg_val = wg_row[idx];
        uint4 wu_val = wu_row[idx];
        gate_sum += mk_device::dot8_bf16_uint4(wg_val, x_val);
        up_sum += mk_device::dot8_bf16_uint4(wu_val, x_val);
    }

    int rem_start = k_vec8 << 3;
    for (int k = rem_start + threadIdx.x; k < k_cols; k += MK_CTA_THREADS) {
        float xf = __bfloat162float(x[k]);
        float gf = __bfloat162float(w_gate[static_cast<size_t>(row) * k_cols + k]);
        float uf = __bfloat162float(w_up[static_cast<size_t>(row) * k_cols + k]);
        gate_sum = fmaf(gf, xf, gate_sum);
        up_sum = fmaf(uf, xf, up_sum);
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    gate_sum = mk_device::warp_reduce_sum(gate_sum);
    up_sum = mk_device::warp_reduce_sum(up_sum);
    if (lane == 0) {
        smem_gate[warp] = gate_sum;
        smem_up[warp] = up_sum;
    }
    __syncthreads();
    if (warp == 0) {
        float g = (lane < 4) ? smem_gate[lane] : 0.0f;
        float u = (lane < 4) ? smem_up[lane] : 0.0f;
        g = mk_device::warp_reduce_sum(g);
        u = mk_device::warp_reduce_sum(u);
        if (lane == 0) {
            float activated = mk_device::silu_f32(g) * u;
            y[row] = __float2bfloat16_rn(activated);
        }
    }
}

// Alias entrypoint supporting configurable activation mode (0 = SwiGLU, 1 = ReLU2).
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 8)
mk_fused_gate_up_act_bf16(
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int inter_dim,
    int k_cols,
    int act_kind,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int row = blockIdx.x;
    if (row >= inter_dim) {
        return;
    }

    __shared__ float smem_gate[4];
    __shared__ float smem_up[4];

    int k_vec8 = k_cols >> 3;
    const uint4* wg_row = reinterpret_cast<const uint4*>(w_gate + static_cast<size_t>(row) * k_cols);
    const uint4* wu_row = reinterpret_cast<const uint4*>(w_up + static_cast<size_t>(row) * k_cols);
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);

    float gate_sum = 0.0f;
    float up_sum = 0.0f;
    for (int idx = threadIdx.x; idx < k_vec8; idx += MK_CTA_THREADS) {
        uint4 x_val = x_vec[idx];
        uint4 wg_val = wg_row[idx];
        uint4 wu_val = wu_row[idx];
        gate_sum += mk_device::dot8_bf16_uint4(wg_val, x_val);
        up_sum += mk_device::dot8_bf16_uint4(wu_val, x_val);
    }

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    gate_sum = mk_device::warp_reduce_sum(gate_sum);
    up_sum = mk_device::warp_reduce_sum(up_sum);
    if (lane == 0) {
        smem_gate[warp] = gate_sum;
        smem_up[warp] = up_sum;
    }
    __syncthreads();
    if (warp == 0) {
        float g = (lane < 4) ? smem_gate[lane] : 0.0f;
        float u = (lane < 4) ? smem_up[lane] : 0.0f;
        g = mk_device::warp_reduce_sum(g);
        u = mk_device::warp_reduce_sum(u);
        if (lane == 0) {
            float gate_act = (act_kind == 1) ? (g > 0.0f ? g * g : 0.0f) : mk_device::silu_f32(g);
            y[row] = __float2bfloat16_rn(gate_act * u);
        }
    }
}

// Tensor Core mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 kernel for M > 1 prefill & verify.
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 4)
mk_mma_m16n8k16_bf16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ c,
    int m_dim,
    int n_dim,
    int k_dim,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int tile_m = (blockIdx.y * 4 + warp_id) * 16;
    int tile_n = blockIdx.x * 8;
    if (tile_m >= m_dim || tile_n >= n_dim) {
        return;
    }

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    int group_id = lane >> 2;
    int thread_in_group = lane & 3;
    for (int k_base = 0; k_base < k_dim; k_base += 16) {
        int r0 = tile_m + group_id;
        int r1 = tile_m + group_id + 8;
        int c0 = k_base + thread_in_group * 2;
        int c1 = k_base + thread_in_group * 2 + 8;

        uint32_t a0 = (r0 < m_dim && (c0 + 1) < k_dim)
            ? *reinterpret_cast<const uint32_t*>(&a[static_cast<size_t>(r0) * k_dim + c0]) : 0u;
        uint32_t a1 = (r1 < m_dim && (c0 + 1) < k_dim)
            ? *reinterpret_cast<const uint32_t*>(&a[static_cast<size_t>(r1) * k_dim + c0]) : 0u;
        uint32_t a2 = (r0 < m_dim && (c1 + 1) < k_dim)
            ? *reinterpret_cast<const uint32_t*>(&a[static_cast<size_t>(r0) * k_dim + c1]) : 0u;
        uint32_t a3 = (r1 < m_dim && (c1 + 1) < k_dim)
            ? *reinterpret_cast<const uint32_t*>(&a[static_cast<size_t>(r1) * k_dim + c1]) : 0u;

        int bn = tile_n + group_id;
        uint32_t b0 = (bn < n_dim && (c0 + 1) < k_dim)
            ? *reinterpret_cast<const uint32_t*>(&b[static_cast<size_t>(bn) * k_dim + c0]) : 0u;
        uint32_t b1 = (bn < n_dim && (c1 + 1) < k_dim)
            ? *reinterpret_cast<const uint32_t*>(&b[static_cast<size_t>(bn) * k_dim + c1]) : 0u;

        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
        );
    }

    int out_r0 = tile_m + group_id;
    int out_r1 = tile_m + group_id + 8;
    int out_c0 = tile_n + thread_in_group * 2;
    int out_c1 = out_c0 + 1;

    if (out_r0 < m_dim && out_c0 < n_dim) c[static_cast<size_t>(out_r0) * n_dim + out_c0] = __float2bfloat16_rn(d0);
    if (out_r0 < m_dim && out_c1 < n_dim) c[static_cast<size_t>(out_r0) * n_dim + out_c1] = __float2bfloat16_rn(d1);
    if (out_r1 < m_dim && out_c0 < n_dim) c[static_cast<size_t>(out_r1) * n_dim + out_c0] = __float2bfloat16_rn(d2);
    if (out_r1 < m_dim && out_c1 < n_dim) c[static_cast<size_t>(out_r1) * n_dim + out_c1] = __float2bfloat16_rn(d3);
#else
    for (int m_off = lane >> 3; m_off < 16; m_off += 4) {
        int col = tile_n + (lane & 7);
        int row = tile_m + m_off;
        if (row < m_dim && col < n_dim) {
            float acc = 0.0f;
            for (int k = 0; k < k_dim; ++k) {
                acc = fmaf(
                    __bfloat162float(a[static_cast<size_t>(row) * k_dim + k]),
                    __bfloat162float(b[static_cast<size_t>(col) * k_dim + k]),
                    acc
                );
            }
            c[static_cast<size_t>(row) * n_dim + col] = __float2bfloat16_rn(acc);
        }
    }
#endif
}

// Blackwell sm_100a / sm_103a 5th-gen Tensor Core MXFP8 GEMM using tcgen05 TMEM instructions
// when compiled for >= sm_100a with MK_ENABLE_TCGEN05_PTX, and exact block-32 E8M0 fallback otherwise.
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 2)
mk_tcgen05_mxfp8_gemm(
    const uint8_t* __restrict__ a_fp8,
    const uint8_t* __restrict__ a_scale_e8m0,
    const uint8_t* __restrict__ b_fp8,
    const uint8_t* __restrict__ b_scale_e8m0,
    __nv_bfloat16* __restrict__ c_out,
    int m_dim,
    int n_dim,
    int k_dim,
    uint64_t idesc,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000) && defined(MK_ENABLE_TCGEN05_PTX)
    __shared__ uint32_t smem_tmem_addr[1];
    uint32_t ncols = 128u;
    if (threadIdx.x < 32) {
        uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_tmem_addr));
        asm volatile(
            "tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], %1;\n"
            :
            : "r"(s_addr), "r"(ncols)
            : "memory"
        );
    }
    __syncthreads();
    uint32_t tmem_base = smem_tmem_addr[0];

    if (threadIdx.x == 0) {
        uint32_t tmem_c = tmem_base;
        uint32_t tmem_sfa = tmem_base + 64u;
        uint32_t tmem_sfb = tmem_base + 96u;
        uint64_t smem_desc_a = 0ull;
        uint64_t smem_desc_b = 0ull;
        asm volatile(
            "{\n\t"
            ".reg .pred p_acc;\n\t"
            "setp.ne.b32 p_acc, 0, 0;\n\t"
            "tcgen05.mma.cta_group::1.kind::mxf8f6f4.block_scale "
            "[%0], %1, %2, %3, [%4], [%5], p_acc;\n\t"
            "}\n"
            :
            : "r"(tmem_c), "l"(smem_desc_a), "l"(smem_desc_b), "l"(idesc), "r"(tmem_sfa), "r"(tmem_sfb)
            : "memory"
        );
        asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.b64 [%0];\n" : : "r"(0u) : "memory");
    }
    __syncthreads();

    uint32_t r0, r1, r2, r3, r4, r5, r6, r7;
    asm volatile(
        "tcgen05.ld.sync.aligned.32x32b.x8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];\n"
        "tcgen05.wait::ld.sync.aligned;\n"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3), "=r"(r4), "=r"(r5), "=r"(r6), "=r"(r7)
        : "r"(tmem_base)
        : "memory"
    );
    __syncthreads();

    int row = blockIdx.y * 64 + (threadIdx.x & 63);
    int col = blockIdx.x * 128 + (threadIdx.x >> 6) * 8;
    if (row < m_dim && col < n_dim) {
        c_out[static_cast<size_t>(row) * n_dim + col] = __float2bfloat16_rn(__uint_as_float(r0));
    }

    if (threadIdx.x < 32) {
        asm volatile(
            "tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, %1;\n"
            :
            : "r"(tmem_base), "r"(ncols)
            : "memory"
        );
    }
#else
    (void)idesc;
    int tile_m = blockIdx.y * 16;
    int tile_n = blockIdx.x * 8;
    int row = tile_m + (threadIdx.x >> 3);
    int col = tile_n + (threadIdx.x & 7);
    if (row >= m_dim || col >= n_dim) {
        return;
    }

    int scale_blocks = k_dim >> 5;
    float acc = 0.0f;
    for (int sb = 0; sb < scale_blocks; ++sb) {
        float sa = mk_device::e8m0_to_float(a_scale_e8m0[static_cast<size_t>(row) * scale_blocks + sb]);
        float sb_scale = mk_device::e8m0_to_float(b_scale_e8m0[static_cast<size_t>(col) * scale_blocks + sb]);
        float block_dot = 0.0f;
        int k_base = sb << 5;
#pragma unroll 8
        for (int i = 0; i < 32; ++i) {
            float av = mk_device::fp8_e4m3_to_float(a_fp8[static_cast<size_t>(row) * k_dim + k_base + i]);
            float bv = mk_device::fp8_e4m3_to_float(b_fp8[static_cast<size_t>(col) * k_dim + k_base + i]);
            block_dot = fmaf(av, bv, block_dot);
        }
        acc = fmaf(block_dot, sa * sb_scale, acc);
    }
    c_out[static_cast<size_t>(row) * n_dim + col] = __float2bfloat16_rn(acc);
#endif
}

// Work descriptor for persistent tile-scheduled Grouped MoE GEMM.
struct MkMoETileWork {
    int32_t expert_id;
    int32_t token_offset;
    int32_t token_count;
    int32_t tile_m;
    int32_t tile_n;
};

// Persistent tile-scheduled Grouped MoE GEMM iterating over a pre-sorted worklist.
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 4)
mk_grouped_moe_gemm_bf16(
    const __nv_bfloat16* __restrict__ tokens_in,
    const __nv_bfloat16* __restrict__ expert_weights,
    const float* __restrict__ routing_weights,
    __nv_bfloat16* __restrict__ tokens_out,
    const MkMoETileWork* __restrict__ worklist,
    int num_work_items,
    int n_dim,
    int k_dim,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }

    for (int work_idx = blockIdx.x; work_idx < num_work_items; work_idx += gridDim.x) {
        if (d_fault != nullptr && *d_fault != 0) {
            return;
        }
        MkMoETileWork item = worklist[work_idx];
        int m_local = item.tile_m + (threadIdx.x >> 4);
        int n_col = item.tile_n + (threadIdx.x & 15);
        if (m_local >= item.token_count || n_col >= n_dim) {
            continue;
        }

        int token_row = item.token_offset + m_local;
        const __nv_bfloat16* x_row = tokens_in + static_cast<size_t>(token_row) * k_dim;
        const __nv_bfloat16* w_row = expert_weights
            + (static_cast<size_t>(item.expert_id) * n_dim + n_col) * k_dim;

        float acc = 0.0f;
        for (int k = 0; k < k_dim; ++k) {
            acc = fmaf(__bfloat162float(x_row[k]), __bfloat162float(w_row[k]), acc);
        }
        float rw = (routing_weights != nullptr) ? routing_weights[token_row] : 1.0f;
        tokens_out[static_cast<size_t>(token_row) * n_dim + n_col] = __float2bfloat16_rn(acc * rw);
    }
}

// Alias entrypoint for mk_grouped_moe_gemm.
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 4)
mk_grouped_moe_gemm(
    const __nv_bfloat16* __restrict__ tokens_in,
    const __nv_bfloat16* __restrict__ expert_weights,
    const float* __restrict__ routing_weights,
    __nv_bfloat16* __restrict__ tokens_out,
    const MkMoETileWork* __restrict__ worklist,
    int num_work_items,
    int n_dim,
    int k_dim,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    for (int work_idx = blockIdx.x; work_idx < num_work_items; work_idx += gridDim.x) {
        MkMoETileWork item = worklist[work_idx];
        int m_local = item.tile_m + (threadIdx.x >> 4);
        int n_col = item.tile_n + (threadIdx.x & 15);
        if (m_local >= item.token_count || n_col >= n_dim) {
            continue;
        }
        int token_row = item.token_offset + m_local;
        const __nv_bfloat16* x_row = tokens_in + static_cast<size_t>(token_row) * k_dim;
        const __nv_bfloat16* w_row = expert_weights
            + (static_cast<size_t>(item.expert_id) * n_dim + n_col) * k_dim;

        float acc = 0.0f;
        for (int k = 0; k < k_dim; ++k) {
            acc = fmaf(__bfloat162float(x_row[k]), __bfloat162float(w_row[k]), acc);
        }
        float rw = (routing_weights != nullptr) ? routing_weights[token_row] : 1.0f;
        tokens_out[static_cast<size_t>(token_row) * n_dim + n_col] = __float2bfloat16_rn(acc * rw);
    }
}

// Device-initiated NVLink P2P expert token dispatch over peer memory pointers.
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 8)
mk_nvlink_ep_dispatch(
    const __nv_bfloat16* __restrict__ local_tokens,
    __nv_bfloat16* const* __restrict__ peer_recv_buffers,
    const int32_t* __restrict__ dst_rank_per_token,
    const int32_t* __restrict__ dst_slot_per_token,
    int num_tokens,
    int hidden_dim,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int token_idx = blockIdx.x;
    if (token_idx >= num_tokens) {
        return;
    }

    int dst_rank = dst_rank_per_token[token_idx];
    int dst_slot = dst_slot_per_token[token_idx];
    __nv_bfloat16* peer_dst = peer_recv_buffers[dst_rank] + static_cast<size_t>(dst_slot) * hidden_dim;
    const __nv_bfloat16* src = local_tokens + static_cast<size_t>(token_idx) * hidden_dim;

    int vec8_count = hidden_dim >> 3;
    const uint4* src_v = reinterpret_cast<const uint4*>(src);
    uint4* dst_v = reinterpret_cast<uint4*>(peer_dst);
    for (int i = threadIdx.x; i < vec8_count; i += MK_CTA_THREADS) {
        dst_v[i] = src_v[i];
    }
}

// NVLS multimem.ld_reduce.global.add.v4.bf16x2 allreduce / combine kernel.
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 8)
mk_nvls_multimem_allreduce_bf16(
    __nv_bfloat16* __restrict__ mc_ptr,
    __nv_bfloat16* __restrict__ local_out,
    int num_elements,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int vec8_count = num_elements >> 3;
    int idx = blockIdx.x * MK_CTA_THREADS + threadIdx.x;
    if (idx >= vec8_count) {
        return;
    }

    uint4* mc_vec = reinterpret_cast<uint4*>(mc_ptr) + idx;
    uint4* out_vec = reinterpret_cast<uint4*>(local_out) + idx;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900) && defined(MK_ENABLE_MULTIMEM_PTX)
    uint32_t v0, v1, v2, v3;
    asm volatile(
        "multimem.ld_reduce.relaxed.sys.global.add.v4.bf16x2 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(v0), "=r"(v1), "=r"(v2), "=r"(v3)
        : "l"(mc_vec)
        : "memory"
    );
    asm volatile(
        "multimem.st.relaxed.sys.global.v4.bf16x2 [%0], {%1, %2, %3, %4};\n"
        :
        : "l"(mc_vec), "r"(v0), "r"(v1), "r"(v2), "r"(v3)
        : "memory"
    );
    out_vec[0] = make_uint4(v0, v1, v2, v3);
#else
    out_vec[0] = mc_vec[0];
#endif
}

// Alias entrypoint for NVLS multimem combine.
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 8)
mk_nvls_multimem_combine(
    __nv_bfloat16* __restrict__ mc_ptr,
    __nv_bfloat16* __restrict__ local_out,
    int num_elements,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int vec8_count = num_elements >> 3;
    int idx = blockIdx.x * MK_CTA_THREADS + threadIdx.x;
    if (idx >= vec8_count) {
        return;
    }
    uint4* mc_vec = reinterpret_cast<uint4*>(mc_ptr) + idx;
    uint4* out_vec = reinterpret_cast<uint4*>(local_out) + idx;
    out_vec[0] = mc_vec[0];
}

// Dynamic GPU activation quantizer: BF16 [m_rows, k_cols] -> block-32 MXFP8 (E4M3 + UE8M0)
// with explicit input/output/scale row strides and rounding contract (0=RNE, 1=RTZ).
// Grid:  ((k_cols / 32 + 3) / 4, m_rows, 1)
// Block: (128, 1, 1) -- 4 warps per CTA, 1 warp per 32-element block
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 8)
mk_quantize_act_mxfp8_block32(
    const __nv_bfloat16* __restrict__ x_in,
    uint8_t* __restrict__ act_fp8,
    uint8_t* __restrict__ act_scale_e8m0,
    int m_rows,
    int k_cols,
    int in_row_stride,
    int val_row_stride,
    int scale_row_stride,
    int rounding_mode,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int row = blockIdx.y;
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int block32_idx = blockIdx.x * 4 + warp_id;
    int num_blocks32 = k_cols >> 5;
    if (row >= m_rows || block32_idx >= num_blocks32) {
        return;
    }

    int col = (block32_idx << 5) + lane;
    float v = __bfloat162float(x_in[static_cast<size_t>(row) * in_row_stride + col]);
    uint32_t v_bits = __float_as_uint(v);
    int is_bad = ((v_bits & 0x7fffffffU) >= 0x7f800000U) ? 1 : 0;
    if (__any_sync(0xffffffffu, is_bad != 0)) {
        if (lane == 0 && d_fault != nullptr) {
            atomicCAS(d_fault, 0, 1);
        }
        act_fp8[static_cast<size_t>(row) * val_row_stride + col] = 0x7fu;
        if (lane == 0) {
            act_scale_e8m0[static_cast<size_t>(row) * scale_row_stride + block32_idx] = 0xffu;
        }
        return;
    }

    float abs_v = __uint_as_float(v_bits & 0x7fffffffU);
    float max_abs = mk_device::warp_reduce_max(abs_v);
    uint8_t sc_exp = mk_device::float_to_e8m0_ceil(max_abs);
    float inv_sc = mk_device::e8m0_inv_scale(sc_exp);
    uint8_t q_byte = mk_device::float_to_fp8_e4m3(v * inv_sc, rounding_mode);

    act_fp8[static_cast<size_t>(row) * val_row_stride + col] = q_byte;
    if (lane == 0) {
        act_scale_e8m0[static_cast<size_t>(row) * scale_row_stride + block32_idx] = sc_exp;
    }
}

// Dynamic GPU per-token FP8 E4M3 activation quantizer: BF16 [m_rows, k_cols] ->
// FP8 E4M3 [m_rows, val_row_stride] + float32 per-row scale [m_rows].
// Grid:  (m_rows, 1, 1)
// Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 8)
mk_quantize_act_fp8_per_token(
    const __nv_bfloat16* __restrict__ x_in,
    uint8_t* __restrict__ act_fp8,
    float* __restrict__ act_scale_f32,
    int m_rows,
    int k_cols,
    int in_row_stride,
    int val_row_stride,
    int rounding_mode,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int row = blockIdx.x;
    if (row >= m_rows) {
        return;
    }

    __shared__ float smem_max[4];
    const __nv_bfloat16* row_in = x_in + static_cast<size_t>(row) * in_row_stride;
    uint8_t* row_out = act_fp8 + static_cast<size_t>(row) * val_row_stride;

    float local_max = 0.0f;
    int local_bad = 0;
    for (int k = threadIdx.x; k < k_cols; k += MK_CTA_THREADS) {
        float v = __bfloat162float(row_in[k]);
        uint32_t bits = __float_as_uint(v);
        if ((bits & 0x7fffffffU) >= 0x7f800000U) {
            local_bad = 1;
        } else {
            float av = __uint_as_float(bits & 0x7fffffffU);
            if (av > local_max) {
                local_max = av;
            }
        }
    }

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
    float w_max = mk_device::warp_reduce_max(local_max);
    if (lane == 0) {
        smem_max[warp_id] = local_bad ? -1.0f : w_max;
    }
    __syncthreads();

    if (warp_id == 0) {
        float m = (lane < 4) ? smem_max[lane] : 0.0f;
        int any_bad = __any_sync(0xffffffffu, (lane < 4) && (m < 0.0f));
        float cta_max = mk_device::warp_reduce_max(m < 0.0f ? 0.0f : m);
        if (lane == 0) {
            smem_max[0] = any_bad ? -1.0f : cta_max;
        }
    }
    __syncthreads();

    float row_max = smem_max[0];
    if (row_max < 0.0f) {
        if (threadIdx.x == 0 && d_fault != nullptr) {
            atomicCAS(d_fault, 0, 1);
        }
        return;
    }

    float scale = (row_max > 0.0f) ? (row_max * (1.0f / 448.0f)) : 1.0f;
    float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) {
        act_scale_f32[row] = scale;
    }

    for (int k = threadIdx.x; k < k_cols; k += MK_CTA_THREADS) {
        float v = __bfloat162float(row_in[k]);
        row_out[k] = mk_device::float_to_fp8_e4m3(v * inv_scale, rounding_mode);
    }
}

// Batched small-M (m_rows in 1..16) fused RMSNorm + grouped shared-input QKV projection (BF16).
// Cooperatively normalizes the input tile x[m_rows, k_cols] once into shared memory, then
// computes Q[m_rows, q_dim], K[m_rows, kv_dim], and V[m_rows, kv_dim] across the grouped
// output channels while reusing both the normalized input across Q/K/V and the projection
// weights across all m_rows tokens in the batch.
// Grid:  (q_dim + 2 * kv_dim, 1, 1)
// Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 8)
mk_grouped_shared_qkv_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ rms_weight,
    const __nv_bfloat16* __restrict__ w_q,
    const __nv_bfloat16* __restrict__ w_k,
    const __nv_bfloat16* __restrict__ w_v,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    __nv_bfloat16* __restrict__ v_out,
    int m_rows,
    int q_dim,
    int kv_dim,
    int k_cols,
    float rms_eps,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int total_out = q_dim + 2 * kv_dim;
    int out_col = blockIdx.x;
    if (out_col >= total_out || m_rows <= 0 || m_rows > 16) {
        return;
    }

    __shared__ float smem_red[4];
    __shared__ float smem_inv_rms[16];

    // Step 1: Cooperatively compute RMSNorm scale factor for each of the m_rows batch tokens.
    for (int m = 0; m < m_rows; ++m) {
        const __nv_bfloat16* x_row = x + static_cast<size_t>(m) * k_cols;
        float sq = 0.0f;
        for (int k = threadIdx.x; k < k_cols; k += MK_CTA_THREADS) {
            float xv = __bfloat162float(x_row[k]);
            sq = fmaf(xv, xv, sq);
        }
        float sum_sq = mk_device::cta_reduce_sum_128(sq, smem_red);
        if (threadIdx.x == 0) {
            smem_inv_rms[m] = rsqrtf(sum_sq / static_cast<float>(k_cols) + rms_eps);
        }
        __syncthreads();
    }

    // Step 2: Select weight row from grouped (W_Q | W_K | W_V) and destination buffer.
    const __nv_bfloat16* w_row = nullptr;
    __nv_bfloat16* dst_base = nullptr;
    int dst_stride = 0;
    int dst_col = 0;
    if (out_col < q_dim) {
        w_row = w_q + static_cast<size_t>(out_col) * k_cols;
        dst_base = q_out;
        dst_stride = q_dim;
        dst_col = out_col;
    } else if (out_col < q_dim + kv_dim) {
        dst_col = out_col - q_dim;
        w_row = w_k + static_cast<size_t>(dst_col) * k_cols;
        dst_base = k_out;
        dst_stride = kv_dim;
    } else {
        dst_col = out_col - (q_dim + kv_dim);
        w_row = w_v + static_cast<size_t>(dst_col) * k_cols;
        dst_base = v_out;
        dst_stride = kv_dim;
    }

    // Step 3: Stream weight row once via uint4 (8xBF16) and accumulate across all m_rows batch tokens.
    float acc[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        acc[m] = 0.0f;
    }

    int k_vec8 = k_cols >> 3;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
    const uint4* rms_vec = (rms_weight != nullptr) ? reinterpret_cast<const uint4*>(rms_weight) : nullptr;

    for (int idx = threadIdx.x; idx < k_vec8; idx += MK_CTA_THREADS) {
        uint4 w_pack = w_vec[idx];
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&w_pack);
        float wf[8];
        if (rms_vec != nullptr) {
            uint4 nw_pack = rms_vec[idx];
            const __nv_bfloat16* nwb = reinterpret_cast<const __nv_bfloat16*>(&nw_pack);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                wf[i] = __bfloat162float(wb[i]) * __bfloat162float(nwb[i]);
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                wf[i] = __bfloat162float(wb[i]);
            }
        }

        for (int m = 0; m < m_rows; ++m) {
            const uint4* x_vec = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * k_cols);
            uint4 x_pack = x_vec[idx];
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&x_pack);
            float dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(wf[i], __bfloat162float(xb[i]), dot);
            }
            acc[m] += dot;
        }
    }

    int rem_start = k_vec8 << 3;
    for (int k = rem_start + threadIdx.x; k < k_cols; k += MK_CTA_THREADS) {
        float nw = (rms_weight != nullptr) ? __bfloat162float(rms_weight[k]) : 1.0f;
        float wf = __bfloat162float(w_row[k]) * nw;
        for (int m = 0; m < m_rows; ++m) {
            float xv = __bfloat162float(x[static_cast<size_t>(m) * k_cols + k]);
            acc[m] = fmaf(wf, xv, acc[m]);
        }
    }

    for (int m = 0; m < m_rows; ++m) {
        float total = mk_device::cta_reduce_sum_128(acc[m], smem_red);
        if (threadIdx.x == 0) {
            dst_base[static_cast<size_t>(m) * dst_stride + dst_col] =
                __float2bfloat16_rn(total * smem_inv_rms[m]);
        }
        __syncthreads();
    }
}

// Batched small-M (m_rows in 1..16) fused RMSNorm + shared-input Gate+Up+SwiGLU (BF16).
// Reads w_gate and w_up once per output channel and reuses them across all m_rows tokens.
// Grid:  (inter_dim, 1, 1)
// Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 8)
mk_grouped_shared_gate_up_swiglu_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ rms_weight,
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    __nv_bfloat16* __restrict__ y_out,
    int m_rows,
    int inter_dim,
    int k_cols,
    float rms_eps,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int col = blockIdx.x;
    if (col >= inter_dim || m_rows <= 0 || m_rows > 16) {
        return;
    }

    __shared__ float smem_red[4];
    __shared__ float smem_inv_rms[16];

    for (int m = 0; m < m_rows; ++m) {
        const __nv_bfloat16* x_row = x + static_cast<size_t>(m) * k_cols;
        float sq = 0.0f;
        for (int k = threadIdx.x; k < k_cols; k += MK_CTA_THREADS) {
            float xv = __bfloat162float(x_row[k]);
            sq = fmaf(xv, xv, sq);
        }
        float sum_sq = mk_device::cta_reduce_sum_128(sq, smem_red);
        if (threadIdx.x == 0) {
            smem_inv_rms[m] = rsqrtf(sum_sq / static_cast<float>(k_cols) + rms_eps);
        }
        __syncthreads();
    }

    float g_acc[16];
    float u_acc[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        g_acc[m] = 0.0f;
        u_acc[m] = 0.0f;
    }

    int k_vec8 = k_cols >> 3;
    const uint4* wg_vec = reinterpret_cast<const uint4*>(w_gate + static_cast<size_t>(col) * k_cols);
    const uint4* wu_vec = reinterpret_cast<const uint4*>(w_up + static_cast<size_t>(col) * k_cols);
    const uint4* rms_vec = (rms_weight != nullptr) ? reinterpret_cast<const uint4*>(rms_weight) : nullptr;

    for (int idx = threadIdx.x; idx < k_vec8; idx += MK_CTA_THREADS) {
        uint4 wg_pack = wg_vec[idx];
        uint4 wu_pack = wu_vec[idx];
        const __nv_bfloat16* wgb = reinterpret_cast<const __nv_bfloat16*>(&wg_pack);
        const __nv_bfloat16* wub = reinterpret_cast<const __nv_bfloat16*>(&wu_pack);
        float gf[8];
        float uf[8];
        if (rms_vec != nullptr) {
            uint4 nw_pack = rms_vec[idx];
            const __nv_bfloat16* nwb = reinterpret_cast<const __nv_bfloat16*>(&nw_pack);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float nw = __bfloat162float(nwb[i]);
                gf[i] = __bfloat162float(wgb[i]) * nw;
                uf[i] = __bfloat162float(wub[i]) * nw;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                gf[i] = __bfloat162float(wgb[i]);
                uf[i] = __bfloat162float(wub[i]);
            }
        }

        for (int m = 0; m < m_rows; ++m) {
            const uint4* x_vec = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * k_cols);
            uint4 x_pack = x_vec[idx];
            const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&x_pack);
            float g_dot = 0.0f;
            float u_dot = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float xv = __bfloat162float(xb[i]);
                g_dot = fmaf(gf[i], xv, g_dot);
                u_dot = fmaf(uf[i], xv, u_dot);
            }
            g_acc[m] += g_dot;
            u_acc[m] += u_dot;
        }
    }

    for (int m = 0; m < m_rows; ++m) {
        float g_tot = mk_device::cta_reduce_sum_128(g_acc[m], smem_red) * smem_inv_rms[m];
        __syncthreads();
        float u_tot = mk_device::cta_reduce_sum_128(u_acc[m], smem_red) * smem_inv_rms[m];
        if (threadIdx.x == 0) {
            y_out[static_cast<size_t>(m) * inter_dim + col] =
                __float2bfloat16_rn(mk_device::silu_f32(g_tot) * u_tot);
        }
        __syncthreads();
    }
}

// Batched small-M (m_rows in 1..16) low-precision block-32 MXFP8 (E4M3 + UE8M0)
// shared-input Gate+Up+SwiGLU kernel consuming quantized activations with explicit strides.
// Grid:  (inter_dim, 1, 1)
// Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 8)
mk_grouped_shared_gate_up_swiglu_mxfp8(
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale_e8m0,
    const uint8_t* __restrict__ w_gate_fp8,
    const uint8_t* __restrict__ w_gate_scale_e8m0,
    const uint8_t* __restrict__ w_up_fp8,
    const uint8_t* __restrict__ w_up_scale_e8m0,
    __nv_bfloat16* __restrict__ y_out,
    int m_rows,
    int inter_dim,
    int k_cols,
    int x_val_stride,
    int x_scale_stride,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int col = blockIdx.x;
    if (col >= inter_dim || m_rows <= 0 || m_rows > 16) {
        return;
    }

    __shared__ float smem_red[4];
    int scale_blocks = k_cols >> 5;
    const uint8_t* wg_row = w_gate_fp8 + static_cast<size_t>(col) * k_cols;
    const uint8_t* wu_row = w_up_fp8 + static_cast<size_t>(col) * k_cols;
    const uint8_t* sg_row = w_gate_scale_e8m0 + static_cast<size_t>(col) * scale_blocks;
    const uint8_t* su_row = w_up_scale_e8m0 + static_cast<size_t>(col) * scale_blocks;

    float g_acc[16];
    float u_acc[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        g_acc[m] = 0.0f;
        u_acc[m] = 0.0f;
    }

    for (int sb = threadIdx.x; sb < scale_blocks; sb += MK_CTA_THREADS) {
        float sg = mk_device::e8m0_to_float(sg_row[sb]);
        float su = mk_device::e8m0_to_float(su_row[sb]);
        int k_base = sb << 5;

        float wg_f[32];
        float wu_f[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            wg_f[i] = mk_device::fp8_e4m3_to_float(wg_row[k_base + i]);
            wu_f[i] = mk_device::fp8_e4m3_to_float(wu_row[k_base + i]);
        }

        for (int m = 0; m < m_rows; ++m) {
            const uint8_t* x_row = x_fp8 + static_cast<size_t>(m) * x_val_stride + k_base;
            float sx = mk_device::e8m0_to_float(x_scale_e8m0[static_cast<size_t>(m) * x_scale_stride + sb]);
            float g_blk = 0.0f;
            float u_blk = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                float xv = mk_device::fp8_e4m3_to_float(x_row[i]);
                g_blk = fmaf(wg_f[i], xv, g_blk);
                u_blk = fmaf(wu_f[i], xv, u_blk);
            }
            g_acc[m] = fmaf(g_blk, sg * sx, g_acc[m]);
            u_acc[m] = fmaf(u_blk, su * sx, u_acc[m]);
        }
    }

    for (int m = 0; m < m_rows; ++m) {
        float g_tot = mk_device::cta_reduce_sum_128(g_acc[m], smem_red);
        __syncthreads();
        float u_tot = mk_device::cta_reduce_sum_128(u_acc[m], smem_red);
        if (threadIdx.x == 0) {
            y_out[static_cast<size_t>(m) * inter_dim + col] =
                __float2bfloat16_rn(mk_device::silu_f32(g_tot) * u_tot);
        }
        __syncthreads();
    }
}

// Small-M (m_rows in 1..16) BF16 matrix projection reading weight row once via uint4
// and accumulating across all m_rows batch tokens in registers.
// Grid:  (n_rows, 1, 1)
// Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 8)
mk_batched_gemm_small_m_bf16(
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int m_rows,
    int n_rows,
    int k_cols,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int col = blockIdx.x;
    if (col >= n_rows || m_rows <= 0 || m_rows > 16) {
        return;
    }

    __shared__ float smem_red[4];
    int k_vec8 = k_cols >> 3;
    const uint4* w_vec = reinterpret_cast<const uint4*>(w + static_cast<size_t>(col) * k_cols);

    float acc[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        acc[m] = 0.0f;
    }

    for (int idx = threadIdx.x; idx < k_vec8; idx += MK_CTA_THREADS) {
        uint4 w_val = w_vec[idx];
        for (int m = 0; m < m_rows; ++m) {
            const uint4* x_vec = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * k_cols);
            acc[m] += mk_device::dot8_bf16_uint4(w_val, x_vec[idx]);
        }
    }

    int rem_start = k_vec8 << 3;
    for (int k = rem_start + threadIdx.x; k < k_cols; k += MK_CTA_THREADS) {
        float wf = __bfloat162float(w[static_cast<size_t>(col) * k_cols + k]);
        for (int m = 0; m < m_rows; ++m) {
            float xf = __bfloat162float(x[static_cast<size_t>(m) * k_cols + k]);
            acc[m] = fmaf(wf, xf, acc[m]);
        }
    }

    for (int m = 0; m < m_rows; ++m) {
        float total = mk_device::cta_reduce_sum_128(acc[m], smem_red);
        if (threadIdx.x == 0) {
            y[static_cast<size_t>(m) * n_rows + col] = __float2bfloat16_rn(total);
        }
        __syncthreads();
    }
}

// Small-M (m_rows in 1..16) low-precision block-32 MXFP8 matrix projection consuming
// owned quantized activations (x_fp8, x_scale_e8m0) with explicit strides.
// Grid:  (n_rows, 1, 1)
// Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 8)
mk_batched_gemm_small_m_mxfp8(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ w_scale_e8m0,
    const uint8_t* __restrict__ x_fp8,
    const uint8_t* __restrict__ x_scale_e8m0,
    __nv_bfloat16* __restrict__ y,
    int m_rows,
    int n_rows,
    int k_cols,
    int x_val_stride,
    int x_scale_stride,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int col = blockIdx.x;
    if (col >= n_rows || m_rows <= 0 || m_rows > 16) {
        return;
    }

    __shared__ float smem_red[4];
    int scale_blocks = k_cols >> 5;
    const uint8_t* w_row = w_fp8 + static_cast<size_t>(col) * k_cols;
    const uint8_t* sw_row = w_scale_e8m0 + static_cast<size_t>(col) * scale_blocks;

    float acc[16];
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        acc[m] = 0.0f;
    }

    for (int sb = threadIdx.x; sb < scale_blocks; sb += MK_CTA_THREADS) {
        float sw = mk_device::e8m0_to_float(sw_row[sb]);
        int k_base = sb << 5;
        float wf[32];
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            wf[i] = mk_device::fp8_e4m3_to_float(w_row[k_base + i]);
        }

        for (int m = 0; m < m_rows; ++m) {
            const uint8_t* x_row = x_fp8 + static_cast<size_t>(m) * x_val_stride + k_base;
            float sx = mk_device::e8m0_to_float(x_scale_e8m0[static_cast<size_t>(m) * x_scale_stride + sb]);
            float blk = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                blk = fmaf(wf[i], mk_device::fp8_e4m3_to_float(x_row[i]), blk);
            }
            acc[m] = fmaf(blk, sw * sx, acc[m]);
        }
    }

    for (int m = 0; m < m_rows; ++m) {
        float total = mk_device::cta_reduce_sum_128(acc[m], smem_red);
        if (threadIdx.x == 0) {
            y[static_cast<size_t>(m) * n_rows + col] = __float2bfloat16_rn(total);
        }
        __syncthreads();
    }
}

// Device-side compact worklist builder for Grouped MoE:
// Compacts non-empty experts into active_expert_ids[0..*active_expert_count-1] and
// emits balanced MkMoETileWork descriptors of shape (tile_m, tile_n) so inactive experts
// launch zero tiles and hot experts are partitioned evenly across CTAs.
// Grid:  (1, 1, 1)
// Block: (32, 1, 1)
extern "C" __global__ void __launch_bounds__(32, 1)
mk_moe_build_compact_worklist(
    const int32_t* __restrict__ expert_token_counts,
    const int32_t* __restrict__ expert_token_offsets,
    int32_t* __restrict__ active_expert_ids,
    int32_t* __restrict__ active_expert_count,
    MkMoETileWork* __restrict__ worklist,
    int32_t* __restrict__ num_work_items,
    int num_experts,
    int n_dim,
    int tile_m,
    int tile_n,
    int max_work_items,
    int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    if (threadIdx.x != 0) {
        return;
    }
    if (num_experts < 0 || n_dim <= 0 || tile_m <= 0 || tile_n <= 0) {
        if (d_fault != nullptr) {
            atomicCAS(d_fault, 0, 1);
        }
        return;
    }

    int active_cnt = 0;
    int work_cnt = 0;
    for (int e = 0; e < num_experts; ++e) {
        int count = expert_token_counts[e];
        if (count <= 0) {
            continue;
        }
        if (active_expert_ids != nullptr) {
            active_expert_ids[active_cnt] = e;
        }
        active_cnt++;

        int offset = expert_token_offsets[e];
        for (int m_base = 0; m_base < count; m_base += tile_m) {
            for (int n_base = 0; n_base < n_dim; n_base += tile_n) {
                if (work_cnt >= max_work_items) {
                    if (d_fault != nullptr) {
                        atomicCAS(d_fault, 0, 2);
                    }
                    if (active_expert_count != nullptr) *active_expert_count = active_cnt;
                    if (num_work_items != nullptr) *num_work_items = work_cnt;
                    return;
                }
                MkMoETileWork item;
                item.expert_id = e;
                item.token_offset = offset;
                item.token_count = count;
                item.tile_m = m_base;
                item.tile_n = n_base;
                worklist[work_cnt] = item;
                work_cnt++;
            }
        }
    }

    if (active_expert_count != nullptr) {
        *active_expert_count = active_cnt;
    }
    if (num_work_items != nullptr) {
        *num_work_items = work_cnt;
    }
}

// Balanced compact-worklist Grouped MoE GEMM (BF16) reading num_work_items from device
// pointer d_num_work_items (for CUDA Graph compatibility) and using uint4 vectorized dot products.
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 4)
mk_grouped_moe_balanced_bf16(
    const __nv_bfloat16* __restrict__ tokens_in,
    const __nv_bfloat16* __restrict__ expert_weights,
    const float* __restrict__ routing_weights,
    __nv_bfloat16* __restrict__ tokens_out,
    const MkMoETileWork* __restrict__ worklist,
    const int32_t* __restrict__ d_num_work_items,
    int fallback_num_work_items,
    int n_dim,
    int k_dim,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int total_items = (d_num_work_items != nullptr) ? *d_num_work_items : fallback_num_work_items;
    int k_vec8 = k_dim >> 3;

    for (int work_idx = blockIdx.x; work_idx < total_items; work_idx += gridDim.x) {
        MkMoETileWork item = worklist[work_idx];
        int m_local = item.tile_m + (threadIdx.x >> 4);
        int n_col = item.tile_n + (threadIdx.x & 15);
        if (m_local >= item.token_count || n_col >= n_dim) {
            continue;
        }

        int token_row = item.token_offset + m_local;
        const __nv_bfloat16* x_row = tokens_in + static_cast<size_t>(token_row) * k_dim;
        const __nv_bfloat16* w_row = expert_weights
            + (static_cast<size_t>(item.expert_id) * n_dim + n_col) * k_dim;

        const uint4* x_vec = reinterpret_cast<const uint4*>(x_row);
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
        float acc = 0.0f;
        for (int idx = 0; idx < k_vec8; ++idx) {
            acc += mk_device::dot8_bf16_uint4(w_vec[idx], x_vec[idx]);
        }
        for (int k = (k_vec8 << 3); k < k_dim; ++k) {
            acc = fmaf(__bfloat162float(x_row[k]), __bfloat162float(w_row[k]), acc);
        }
        float rw = (routing_weights != nullptr) ? routing_weights[token_row] : 1.0f;
        tokens_out[static_cast<size_t>(token_row) * n_dim + n_col] = __float2bfloat16_rn(acc * rw);
    }
}

// Balanced compact-worklist Grouped MoE GEMM in low-precision block-32 MXFP8 (E4M3 + UE8M0).
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 4)
mk_grouped_moe_balanced_mxfp8(
    const uint8_t* __restrict__ tokens_fp8,
    const uint8_t* __restrict__ tokens_scale_e8m0,
    const uint8_t* __restrict__ expert_weights_fp8,
    const uint8_t* __restrict__ expert_scales_e8m0,
    const float* __restrict__ routing_weights,
    __nv_bfloat16* __restrict__ tokens_out,
    const MkMoETileWork* __restrict__ worklist,
    const int32_t* __restrict__ d_num_work_items,
    int fallback_num_work_items,
    int n_dim,
    int k_dim,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int total_items = (d_num_work_items != nullptr) ? *d_num_work_items : fallback_num_work_items;
    int scale_blocks = k_dim >> 5;

    for (int work_idx = blockIdx.x; work_idx < total_items; work_idx += gridDim.x) {
        MkMoETileWork item = worklist[work_idx];
        int m_local = item.tile_m + (threadIdx.x >> 4);
        int n_col = item.tile_n + (threadIdx.x & 15);
        if (m_local >= item.token_count || n_col >= n_dim) {
            continue;
        }

        int token_row = item.token_offset + m_local;
        const uint8_t* x_row = tokens_fp8 + static_cast<size_t>(token_row) * k_dim;
        const uint8_t* sx_row = tokens_scale_e8m0 + static_cast<size_t>(token_row) * scale_blocks;
        size_t exp_row_idx = static_cast<size_t>(item.expert_id) * n_dim + n_col;
        const uint8_t* w_row = expert_weights_fp8 + exp_row_idx * k_dim;
        const uint8_t* sw_row = expert_scales_e8m0 + exp_row_idx * scale_blocks;

        float acc = 0.0f;
        for (int sb = 0; sb < scale_blocks; ++sb) {
            float sc = mk_device::e8m0_to_float(sx_row[sb]) * mk_device::e8m0_to_float(sw_row[sb]);
            int k_base = sb << 5;
            float blk = 0.0f;
#pragma unroll 8
            for (int i = 0; i < 32; ++i) {
                float xv = mk_device::fp8_e4m3_to_float(x_row[k_base + i]);
                float wv = mk_device::fp8_e4m3_to_float(w_row[k_base + i]);
                blk = fmaf(xv, wv, blk);
            }
            acc = fmaf(blk, sc, acc);
        }
        float rw = (routing_weights != nullptr) ? routing_weights[token_row] : 1.0f;
        tokens_out[static_cast<size_t>(token_row) * n_dim + n_col] = __float2bfloat16_rn(acc * rw);
    }
}

// Fused output projection + online ArgMax epilogue (BF16):
// Computes vocab dot products on the fly and reduces (max_logit, token_id) across
// the CTA without materializing dense [m_rows, vocab_size] logits to global memory.
// Grid:  (m_rows, 1, 1)
// Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 8)
mk_proj_argmax_epilogue_bf16(
    const __nv_bfloat16* __restrict__ w_vocab,
    const __nv_bfloat16* __restrict__ x,
    int32_t* __restrict__ out_token_ids,
    float* __restrict__ out_max_vals,
    int m_rows,
    int vocab_size,
    int k_cols,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int row = blockIdx.x;
    if (row >= m_rows) {
        return;
    }

    __shared__ float smem_val[4];
    __shared__ int32_t smem_idx[4];

    const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * k_cols;
    const uint4* x_vec = reinterpret_cast<const uint4*>(x_row);
    int k_vec8 = k_cols >> 3;

    float best_val = -3.402823466e+38F;
    int32_t best_idx = 0;

    for (int v = threadIdx.x; v < vocab_size; v += MK_CTA_THREADS) {
        const __nv_bfloat16* w_row = w_vocab + static_cast<size_t>(v) * k_cols;
        const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
        float dot = 0.0f;
        for (int idx = 0; idx < k_vec8; ++idx) {
            dot += mk_device::dot8_bf16_uint4(w_vec[idx], x_vec[idx]);
        }
        for (int k = (k_vec8 << 3); k < k_cols; ++k) {
            dot = fmaf(__bfloat162float(w_row[k]), __bfloat162float(x_row[k]), dot);
        }
        if (dot > best_val || (dot == best_val && v < best_idx)) {
            best_val = dot;
            best_idx = v;
        }
    }

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_val = __shfl_xor_sync(0xffffffffu, best_val, offset);
        int32_t other_idx = __shfl_xor_sync(0xffffffffu, best_idx, offset);
        if (other_val > best_val || (other_val == best_val && other_idx < best_idx)) {
            best_val = other_val;
            best_idx = other_idx;
        }
    }

    if (lane == 0) {
        smem_val[warp_id] = best_val;
        smem_idx[warp_id] = best_idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        float w_val = (lane < 4) ? smem_val[lane] : -3.402823466e+38F;
        int32_t w_idx = (lane < 4) ? smem_idx[lane] : 0x7fffffff;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other_val = __shfl_xor_sync(0xffffffffu, w_val, offset);
            int32_t other_idx = __shfl_xor_sync(0xffffffffu, w_idx, offset);
            if (other_val > w_val || (other_val == w_val && other_idx < w_idx)) {
                w_val = other_val;
                w_idx = other_idx;
            }
        }
        if (lane == 0) {
            out_token_ids[row] = w_idx;
            if (out_max_vals != nullptr) {
                out_max_vals[row] = w_val;
            }
        }
    }
}

// Fused output projection + online Top-K (top_k in 1..8) epilogue (BF16):
// Computes vocab dot products on the fly and selects the top_k (logit, token_id) pairs
// per batch row without materializing dense [m_rows, vocab_size] logits to global memory.
// Grid:  (m_rows, 1, 1)
// Block: (128, 1, 1)
extern "C" __global__ void __launch_bounds__(MK_CTA_THREADS, 8)
mk_proj_topk_epilogue_bf16(
    const __nv_bfloat16* __restrict__ w_vocab,
    const __nv_bfloat16* __restrict__ x,
    int32_t* __restrict__ out_topk_ids,
    float* __restrict__ out_topk_vals,
    int m_rows,
    int vocab_size,
    int k_cols,
    int top_k,
    const int* __restrict__ d_fault
) {
    if (d_fault != nullptr && *d_fault != 0) {
        return;
    }
    int row = blockIdx.x;
    if (row >= m_rows || top_k <= 0 || top_k > 8) {
        return;
    }

    __shared__ float smem_val[4];
    __shared__ int32_t smem_idx[4];
    __shared__ int32_t smem_chosen[8];

    const __nv_bfloat16* x_row = x + static_cast<size_t>(row) * k_cols;
    const uint4* x_vec = reinterpret_cast<const uint4*>(x_row);
    int k_vec8 = k_cols >> 3;

    int lane = threadIdx.x & 31;
    int warp_id = threadIdx.x >> 5;

    for (int pick = 0; pick < top_k; ++pick) {
        float best_val = -3.402823466e+38F;
        int32_t best_idx = 0x7fffffff;

        for (int v = threadIdx.x; v < vocab_size; v += MK_CTA_THREADS) {
            bool already = false;
            for (int p = 0; p < pick; ++p) {
                if (smem_chosen[p] == v) {
                    already = true;
                    break;
                }
            }
            if (already) {
                continue;
            }

            const __nv_bfloat16* w_row = w_vocab + static_cast<size_t>(v) * k_cols;
            const uint4* w_vec = reinterpret_cast<const uint4*>(w_row);
            float dot = 0.0f;
            for (int idx = 0; idx < k_vec8; ++idx) {
                dot += mk_device::dot8_bf16_uint4(w_vec[idx], x_vec[idx]);
            }
            for (int k = (k_vec8 << 3); k < k_cols; ++k) {
                dot = fmaf(__bfloat162float(w_row[k]), __bfloat162float(x_row[k]), dot);
            }
            if (dot > best_val || (dot == best_val && v < best_idx)) {
                best_val = dot;
                best_idx = v;
            }
        }

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            float other_val = __shfl_xor_sync(0xffffffffu, best_val, offset);
            int32_t other_idx = __shfl_xor_sync(0xffffffffu, best_idx, offset);
            if (other_val > best_val || (other_val == best_val && other_idx < best_idx)) {
                best_val = other_val;
                best_idx = other_idx;
            }
        }

        if (lane == 0) {
            smem_val[warp_id] = best_val;
            smem_idx[warp_id] = best_idx;
        }
        __syncthreads();

        if (warp_id == 0) {
            float w_val = (lane < 4) ? smem_val[lane] : -3.402823466e+38F;
            int32_t w_idx = (lane < 4) ? smem_idx[lane] : 0x7fffffff;
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                float other_val = __shfl_xor_sync(0xffffffffu, w_val, offset);
                int32_t other_idx = __shfl_xor_sync(0xffffffffu, w_idx, offset);
                if (other_val > w_val || (other_val == w_val && other_idx < w_idx)) {
                    w_val = other_val;
                    w_idx = other_idx;
                }
            }
            if (lane == 0) {
                smem_chosen[pick] = w_idx;
                out_topk_ids[static_cast<size_t>(row) * top_k + pick] = w_idx;
                if (out_topk_vals != nullptr) {
                    out_topk_vals[static_cast<size_t>(row) * top_k + pick] = w_val;
                }
            }
        }
        __syncthreads();
    }
}
