// Kernels for the NVFP4 KV cache serving path (serve_nvfp4_kv_cuda.go).
//
// Targets Blackwell sm_120a/sm_121a (GB10) warp-level block-scaled Tensor Cores:
//   mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3
//
// NVRTC compiles this file without an include path. Under EG_HOST_EMU, the MMA
// helper dispatches to eg_emu_mma_nvfp4_16864 for host-side verification.
//
// Page layout: 64-token co-located NVFP4 pages indexed [slot, layer, kv_head, page].
// Each page for head_dim in {64, 128} is 72 * head_dim bytes (256-byte aligned):
//   [0,           32*head_dim): K packed E2M1  [64, head_dim/2]
//   [32*head_dim, 36*head_dim): K UE4M3 scales [64, head_dim/16]
//   [36*head_dim, 68*head_dim): V^T packed     [head_dim, 32]
//   [68*head_dim, 72*head_dim): V^T scales     [head_dim, 4]
//
// Numerical recipe matches nvidia/x/nn/kvquant:
//   - Normalized Sylvester Walsh-Hadamard transform H on Q and rotated K.
//   - Four-Over-Six ({6, 4}) block-scale search on K (16-elem blocks along head_dim).
//   - Standard NVFP4 (amax/6) on V^T (16-token blocks along sequence).
//   - Dual-residual query quantization Q = Q^(1) + Q^(2) (stacked in one MMA for group <= 4).
//   - Underflow-aware probability scaling (c = 8 folded into exp2, adaptive kappa = 2
//     when c*max(p_b) <= 21/1024 else 6) fused into transposed in-register online softmax.
//   - Optional BF16 attention-sink buffer (0..sink_tokens-1) and per-slot BF16 recent
//     buffer holding the <64 tokens of an incomplete tail page.
//
// Integrity: no global dequant scratch buffer, no cross-launch skip state, no grid sync.

#ifndef EG_HOST_EMU
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
#else
using std::min;
using std::max;
#endif
typedef unsigned short bf16;

#define NVFP4_WARP 32
#define NVFP4_FULL 0xffffffffu
#define NVFP4_PAGE_TOKENS 64
#define NVFP4_SINK_CAP 16
#define NVFP4_NEG_INF __int_as_float(0xff800000)
#define NVFP4_FLT_MAX 3.402823466e+38f
#define NVFP4_LOG2E 1.4426950408889634074f
#define NVFP4_LN2   0.6931471805599453094f
#define NVFP4_PROB_C_LOG2 3.0f
#define NVFP4_PROB_TAU (21.0f / 1024.0f)

// Planted mutant bits (0 in production; non-zero only in qualification tests).
#define NVFP4_MUT_PER_TENSOR_SCALE 1
#define NVFP4_MUT_DROP_RESIDUAL_Q  2
#define NVFP4_MUT_OFF_BY_ONE_BLOCK 4
#define NVFP4_MUT_DROP_PROB_C      8

__device__ __forceinline__ float nvfp4_bf(bf16 b) {
    return __uint_as_float(((unsigned)b) << 16);
}

__device__ __forceinline__ bf16 nvfp4_tobf(float f) {
    unsigned u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) return (bf16)((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
    u += 0x7fffu + ((u >> 16) & 1u);
    return (bf16)(u >> 16);
}

// rope_turns matches serve.cu's high-precision reduced turns.
__device__ __forceinline__ float nvfp4_rope_turns(float pos, float inv_freq) {
    const float inv_2pi_hi = 0.159154937f;
    const float inv_2pi_lo = 6.42063824e-09f;
    const float f_hi = __fmul_rn(inv_freq, inv_2pi_hi);
    const float f_lo = fmaf(inv_freq, inv_2pi_lo, fmaf(inv_freq, inv_2pi_hi, -f_hi));
    const float t_hi = __fmul_rn(pos, f_hi);
    const float t_lo = fmaf(pos, f_lo, fmaf(pos, f_hi, -t_hi));
    return __fadd_rn(t_hi - rintf(t_hi), t_lo);
}

__device__ __forceinline__ void nvfp4_sincos_2pi(float turns, float* s, float* c) {
#if !defined(EG_HOST_EMU) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
    asm("sin.approx.2pi.ftz.f32 %0, %1;" : "=f"(*s) : "f"(turns));
    asm("cos.approx.2pi.ftz.f32 %0, %1;" : "=f"(*c) : "f"(turns));
#elif !defined(EG_HOST_EMU)
    sincospif(2.0f * turns, s, c);
#else
    const float a = turns * 6.2831853071795864769f;
    *s = sinf(a);
    *c = cosf(a);
#endif
}

// Exact E2M1 nibble decode matching kvquant.DecodeE2M1 without any local array.
__device__ __forceinline__ float nvfp4_decode_e2m1(uint32_t code) {
    const uint32_t mag = code & 7u;
    float v = (mag == 0u) ? 0.0f :
              (mag == 1u) ? 0.5f :
              (mag == 2u) ? 1.0f :
              (mag == 3u) ? 1.5f :
              (mag == 4u) ? 2.0f :
              (mag == 5u) ? 3.0f :
              (mag == 6u) ? 4.0f : 6.0f;
    return (code & 8u) ? -v : v;
}

// Exact unsigned E4M3FN decode matching kvquant.DecodeE4M3Scale (codes 0..126).
__device__ __forceinline__ float nvfp4_decode_e4m3(uint8_t code) {
    const uint32_t mag = (uint32_t)(code & 0x7fu);
    const uint32_t exp = mag >> 3;
    const uint32_t mant = mag & 7u;
    if (exp == 0u) {
        return (float)mant * (1.0f / 512.0f);
    }
    return __uint_as_float(((exp + 120u) << 23) | (mant << 20));
}

// Exact non-negative E4M3FN scale encoder matching kvquant.EncodeE4M3Scale.
__device__ __forceinline__ uint8_t nvfp4_encode_e4m3_scale(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 448.0f) return 0x7eu;
#if !defined(EG_HOST_EMU) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    unsigned short packed;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(packed) : "f"(0.0f), "f"(x));
    return (uint8_t)(packed & 0x7fu);
#else
    unsigned int b = __float_as_uint(x) & 0x7fffffffu;
    unsigned int exp = b >> 23, mant = b & 0x7fffffu;
    if (exp >= 121u) {
        unsigned int code = ((exp - 120u) << 3) | (mant >> 20);
        unsigned int rem = mant & 0xfffffu;
        if (rem > 0x80000u || (rem == 0x80000u && (code & 1u))) code++;
        return (uint8_t)code;
    }
    unsigned int shift = 141u - exp;
    if (shift >= 25u) return 0u;
    unsigned int full = mant | 0x800000u;
    unsigned int m = full >> shift;
    unsigned int rem = full & ((1u << shift) - 1u);
    unsigned int half = 1u << (shift - 1u);
    if (rem > half || (rem == half && (m & 1u))) m++;
    return (uint8_t)m;
#endif
}

// Exact RNE E2M1 scalar encoder matching kvquant.EncodeE2M1.
__device__ __forceinline__ uint32_t nvfp4_encode_e2m1_sw(float x) {
    if (!(x == x)) return 0u;
    const uint32_t sign = (__float_as_uint(x) >> 28) & 8u;
    const float a = fabsf(x);
    uint32_t mag;
    if (a <= 0.25f) mag = 0u;
    else if (a < 0.75f) mag = 1u;
    else if (a <= 1.25f) mag = 2u;
    else if (a < 1.75f) mag = 3u;
    else if (a <= 2.5f) mag = 4u;
    else if (a < 3.5f) mag = 5u;
    else if (a <= 5.0f) mag = 6u;
    else mag = 7u;
    return sign | mag;
}

// Packs two float32 values into E2M1 nibbles (lo in bits 0..3, hi in bits 4..7).
__device__ __forceinline__ uint32_t nvfp4_encode_e2m1x2(float lo, float hi) {
#if !defined(EG_HOST_EMU) && (defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH__ >= 1000))
    uint32_t r;
    asm("{\n.reg .b8 q;\ncvt.rn.satfinite.e2m1x2.f32 q, %1, %2;\ncvt.u32.u8 %0, q;\n}"
        : "=r"(r) : "f"(hi), "f"(lo));
    return r;
#else
    return nvfp4_encode_e2m1_sw(lo) | (nvfp4_encode_e2m1_sw(hi) << 4);
#endif
}

__device__ __forceinline__ uint32_t nvfp4_encode_e2m1_one(float x) {
    return nvfp4_encode_e2m1x2(x, 0.0f) & 0xfu;
}

// Blackwell sm_120a/sm_121a warp-level block-scaled NVFP4 MMA (m16n8k64, scale_vec::4X).
__device__ __forceinline__ void nvfp4_mma_16864(
    float d[4],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
#if defined(EG_HOST_EMU)
    const uint32_t a[4] = {a0, a1, a2, a3};
    const uint32_t b[2] = {b0, b1};
    eg_emu_mma_nvfp4_16864(d, a, b, sfa, sfb);
#elif defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && __CUDA_ARCH__ >= 1200 && __CUDA_ARCH__ < 1300)
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    // Software fallback for non-sm_120 compiles; runtime refuses < sm_120.
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    float out[4];
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        const int row = g + 8 * (i >> 1);
        const int col = 2 * t + (i & 1);
        const uint32_t rsf = __shfl_sync(NVFP4_FULL, sfa, (row & 7) * 4 + (row >> 3));
        const uint32_t csf = __shfl_sync(NVFP4_FULL, sfb, col * 4);
        float acc = d[i];
        for (int blk = 0; blk < 4; blk++) {
            float sa = nvfp4_decode_e4m3((uint8_t)((rsf >> (8 * blk)) & 0xffu));
            float sb = nvfp4_decode_e4m3((uint8_t)((csf >> (8 * blk)) & 0xffu));
            float bsum = 0.0f;
            for (int kk = 0; kk < 16; kk++) {
                int k = blk * 16 + kk;
                int areg = (row >> 3) + 2 * (k >> 5);
                uint32_t aw = (areg == 0) ? a0 : (areg == 1) ? a1 : (areg == 2) ? a2 : a3;
                uint32_t av = __shfl_sync(NVFP4_FULL, aw, (row & 7) * 4 + ((k & 31) >> 3));
                uint32_t bv = __shfl_sync(NVFP4_FULL, (k < 32) ? b0 : b1, col * 4 + ((k & 31) >> 3));
                int sh = 4 * (k & 7);
                bsum += nvfp4_decode_e2m1(av >> sh) * nvfp4_decode_e2m1(bv >> sh);
            }
            acc += bsum * (sa * sb);
        }
        out[i] = acc;
    }
    d[0] = out[0]; d[1] = out[1]; d[2] = out[2]; d[3] = out[3];
#endif
}

__device__ __forceinline__ float nvfp4_halfwarp_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(NVFP4_FULL, v, 1));
    v = fmaxf(v, __shfl_xor_sync(NVFP4_FULL, v, 2));
    v = fmaxf(v, __shfl_xor_sync(NVFP4_FULL, v, 4));
    v = fmaxf(v, __shfl_xor_sync(NVFP4_FULL, v, 8));
    return v;
}

__device__ __forceinline__ double nvfp4_halfwarp_sum_f64(double v) {
    v += __shfl_xor_sync(NVFP4_FULL, v, 1);
    v += __shfl_xor_sync(NVFP4_FULL, v, 2);
    v += __shfl_xor_sync(NVFP4_FULL, v, 4);
    v += __shfl_xor_sync(NVFP4_FULL, v, 8);
    return v;
}

// Normalized 64-point Sylvester Walsh-Hadamard transform in one warp.
// Lane i holds v0 = x[i], v1 = x[i + 32]. Bit-exact with kvquant.Hadamard.
__device__ __forceinline__ void nvfp4_hadamard_64(float& v0, float& v1, int lane) {
    #pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        float o0 = __shfl_xor_sync(NVFP4_FULL, v0, stride);
        float o1 = __shfl_xor_sync(NVFP4_FULL, v1, stride);
        if ((lane & stride) == 0) {
            v0 = __fadd_rn(v0, o0);
            v1 = __fadd_rn(v1, o1);
        } else {
            v0 = __fsub_rn(o0, v0);
            v1 = __fsub_rn(o1, v1);
        }
    }
    float t0 = __fadd_rn(v0, v1);
    float t1 = __fsub_rn(v0, v1);
    v0 = __fmul_rn(t0, 0.125f);
    v1 = __fmul_rn(t1, 0.125f);
}

// Normalized 128-point Sylvester Walsh-Hadamard transform in one warp.
// Lane i holds v0 = x[i], v1 = x[i+32], v2 = x[i+64], v3 = x[i+96].
__device__ __forceinline__ void nvfp4_hadamard_128(float& v0, float& v1, float& v2, float& v3, int lane) {
    #pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        float o0 = __shfl_xor_sync(NVFP4_FULL, v0, stride);
        float o1 = __shfl_xor_sync(NVFP4_FULL, v1, stride);
        float o2 = __shfl_xor_sync(NVFP4_FULL, v2, stride);
        float o3 = __shfl_xor_sync(NVFP4_FULL, v3, stride);
        if ((lane & stride) == 0) {
            v0 = __fadd_rn(v0, o0); v1 = __fadd_rn(v1, o1);
            v2 = __fadd_rn(v2, o2); v3 = __fadd_rn(v3, o3);
        } else {
            v0 = __fsub_rn(o0, v0); v1 = __fsub_rn(o1, v1);
            v2 = __fsub_rn(o2, v2); v3 = __fsub_rn(o3, v3);
        }
    }
    // stride = 32: (v0, v1) and (v2, v3)
    {
        float a0 = __fadd_rn(v0, v1), b0 = __fsub_rn(v0, v1);
        float a1 = __fadd_rn(v2, v3), b1 = __fsub_rn(v2, v3);
        v0 = a0; v1 = b0; v2 = a1; v3 = b1;
    }
    // stride = 64: (v0, v2) and (v1, v3)
    const float inv_sqrt128 = __uint_as_float(0x3db504f3u); // float32(1/sqrt(128))
    {
        float a0 = __fadd_rn(v0, v2), b0 = __fsub_rn(v0, v2);
        float a1 = __fadd_rn(v1, v3), b1 = __fsub_rn(v1, v3);
        v0 = __fmul_rn(a0, inv_sqrt128);
        v1 = __fmul_rn(a1, inv_sqrt128);
        v2 = __fmul_rn(b0, inv_sqrt128);
        v3 = __fmul_rn(b1, inv_sqrt128);
    }
}

// Quantizes a 16-element half-warp block with standard NVFP4 (amax/6) or
// Four-Over-Six ({6, 4}) scale search. If override_amax >= 0 (per-tensor mutant),
// uses override_amax with divisor 6 instead of the block's own max.
__device__ __forceinline__ void nvfp4_quantize_16_halfwarp(
    float val, bool search46, float override_amax,
    uint32_t& out_nib, uint8_t& out_scale, float& out_dequant)
{
    float amax = (override_amax >= 0.0f) ? override_amax : nvfp4_halfwarp_max(fabsf(val));
    if (amax == 0.0f) {
        out_nib = 0u;
        out_scale = 0u;
        out_dequant = 0.0f;
        return;
    }
    uint8_t s6 = nvfp4_encode_e4m3_scale(__fdiv_rn(amax, 6.0f));
    float sv6 = nvfp4_decode_e4m3(s6);
    uint32_t n6 = 0u;
    float dq6 = 0.0f;
    if (sv6 > 0.0f) {
        float inv6 = __fdiv_rn(1.0f, sv6);
        n6 = nvfp4_encode_e2m1_one(__fmul_rn(val, inv6));
        dq6 = nvfp4_decode_e2m1(n6) * sv6;
    }
    if (!search46 || override_amax >= 0.0f) {
        out_nib = n6;
        out_scale = s6;
        out_dequant = dq6;
        return;
    }
    double d6 = (double)dq6 - (double)val;
    double sse6 = nvfp4_halfwarp_sum_f64(d6 * d6);

    uint8_t s4 = nvfp4_encode_e4m3_scale(__fmul_rn(amax, 0.25f));
    float sv4 = nvfp4_decode_e4m3(s4);
    uint32_t n4 = 0u;
    float dq4 = 0.0f;
    if (sv4 > 0.0f) {
        float inv4 = __fdiv_rn(1.0f, sv4);
        n4 = nvfp4_encode_e2m1_one(__fmul_rn(val, inv4));
        dq4 = nvfp4_decode_e2m1(n4) * sv4;
    }
    double d4 = (double)dq4 - (double)val;
    double sse4 = nvfp4_halfwarp_sum_f64(d4 * d4);

    if (sse4 < sse6) {
        out_nib = n4;
        out_scale = s4;
        out_dequant = dq4;
    } else {
        out_nib = n6;
        out_scale = s6;
        out_dequant = dq6;
    }
}

// Packs a warp's 64 quantized nibbles (lo = 0..31, hi = 32..63) + block scales
// into the mma.sync.m16n8k64 B-operand registers for a target column target_col (0..7).
__device__ __forceinline__ void nvfp4_pack_q_col(
    uint32_t n_lo, uint8_t s_lo, uint32_t n_hi, uint8_t s_hi,
    int lane, int target_col,
    uint32_t& qb0, uint32_t& qb1, uint32_t& qsfb)
{
    const int sub8 = lane & 7;
    uint32_t w_lo = n_lo << (4 * sub8);
    uint32_t w_hi = n_hi << (4 * sub8);
    w_lo |= __shfl_xor_sync(NVFP4_FULL, w_lo, 1);
    w_lo |= __shfl_xor_sync(NVFP4_FULL, w_lo, 2);
    w_lo |= __shfl_xor_sync(NVFP4_FULL, w_lo, 4);
    w_hi |= __shfl_xor_sync(NVFP4_FULL, w_hi, 1);
    w_hi |= __shfl_xor_sync(NVFP4_FULL, w_hi, 2);
    w_hi |= __shfl_xor_sync(NVFP4_FULL, w_hi, 4);

    const int g = lane >> 2, t = lane & 3;
    uint32_t col_b0 = __shfl_sync(NVFP4_FULL, w_lo, 8 * t);
    uint32_t col_b1 = __shfl_sync(NVFP4_FULL, w_hi, 8 * t);
    uint32_t s0 = __shfl_sync(NVFP4_FULL, (uint32_t)s_lo, 0);
    uint32_t s1 = __shfl_sync(NVFP4_FULL, (uint32_t)s_lo, 16);
    uint32_t s2 = __shfl_sync(NVFP4_FULL, (uint32_t)s_hi, 0);
    uint32_t s3 = __shfl_sync(NVFP4_FULL, (uint32_t)s_hi, 16);
    uint32_t col_sf = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    if (g == target_col) {
        qb0 = col_b0;
        qb1 = col_b1;
        qsfb = col_sf;
    }
}

// ServeNVFP4RoPEStore rotates Q and K in place in qkv, applies FP8 activation/
// weight scales to Q/K/V if w_scale is non-null, stores BF16 sink K/V when
// pos[r] < sink_tokens, and quantizes Hadamard-rotated K directly into the
// NVFP4 page cache (Four-Over-Six per 16-element block).
// Grid: rows. Block: 256 (8 warps).
extern "C" __global__ void __launch_bounds__(256) ServeNVFP4RoPEStore(
    float* __restrict__ qkv,
    const float* __restrict__ inv_freq,
    const int* __restrict__ slots,
    const int* __restrict__ pos,
    const float* __restrict__ x_scale,
    const float* __restrict__ w_scale,
    uint8_t* __restrict__ nvfp4_pages,
    bf16* __restrict__ kv_sink,
    int q_heads, int kv_heads, int head_dim, int max_pages,
    int layer, int layers, int sink_tokens, int mutant_mask)
{
    const int r = blockIdx.x;
    const int slot = slots[r];
    if (slot < 0) return;

    const int p = pos[r];
    const int half = head_dim >> 1;
    const int kv_dim = kv_heads * head_dim;
    float* row = qkv + (long long)r * (q_heads + 2 * kv_heads) * head_dim;
    const float sx = x_scale ? x_scale[r] : 1.0f;

    // 1. Rotate Q heads in place.
    const int q_pairs = q_heads * half;
    for (int idx = threadIdx.x; idx < q_pairs; idx += blockDim.x) {
        const int h = idx / half;
        const int i = idx % half;
        float s, c;
        nvfp4_sincos_2pi(nvfp4_rope_turns((float)p, inv_freq[i]), &s, &c);
        float* v = row + h * head_dim;
        float a = v[i], b = v[i + half];
        if (w_scale) {
            a *= sx * w_scale[h * head_dim + i];
            b *= sx * w_scale[h * head_dim + i + half];
        }
        v[i] = a * c - b * s;
        v[i + half] = b * c + a * s;
    }

    // 2. Scale V in place (if FP8 weights) and write BF16 sink V if p < sink_tokens.
    float* vrow = row + (q_heads + kv_heads) * head_dim;
    const float* vw = w_scale ? w_scale + (q_heads + kv_heads) * head_dim : nullptr;
    if (vw || p < sink_tokens) {
        for (int idx = threadIdx.x; idx < kv_dim; idx += blockDim.x) {
            float vt = vrow[idx];
            if (vw) {
                vt *= sx * vw[idx];
                vrow[idx] = vt;
            }
            if (p < sink_tokens) {
                const int kh = idx / head_dim;
                const int d = idx % head_dim;
                const long long sink_base = ((((long long)slot * layers + layer) * kv_heads + kh) * 2 + 1) * NVFP4_SINK_CAP * head_dim;
                kv_sink[sink_base + p * head_dim + d] = nvfp4_tobf(vt);
            }
        }
    }

    // 3. Per-warp K rotation, sink K store, Walsh-Hadamard H, and Four-Over-Six NVFP4 K store.
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int pg = p >> 6;
    const int tok = p & 63;
    const long long page_stride = 72LL * head_dim;

    for (int kh = wid; kh < kv_heads; kh += 8) {
        float* krow = row + (q_heads + kh) * head_dim;
        const float* kw = w_scale ? w_scale + (q_heads + kh) * head_dim : nullptr;
        const long long page_off = ((((long long)slot * layers + layer) * kv_heads + kh) * max_pages + pg) * page_stride;
        uint8_t* k_data = nvfp4_pages + page_off + (long long)tok * (head_dim >> 1);
        uint8_t* k_scales = nvfp4_pages + page_off + 32LL * head_dim + (long long)tok * (head_dim >> 4);
        const long long sink_k_base = ((((long long)slot * layers + layer) * kv_heads + kh) * 2) * NVFP4_SINK_CAP * head_dim;

        if (head_dim == 64) {
            float s, c;
            nvfp4_sincos_2pi(nvfp4_rope_turns((float)p, inv_freq[lane]), &s, &c);
            float a = krow[lane], b = krow[lane + 32];
            if (kw) {
                a *= sx * kw[lane];
                b *= sx * kw[lane + 32];
            }
            float ra = a * c - b * s;
            float rb = b * c + a * s;
            krow[lane] = ra;
            krow[lane + 32] = rb;
            if (p < sink_tokens) {
                kv_sink[sink_k_base + p * 64 + lane] = nvfp4_tobf(ra);
                kv_sink[sink_k_base + p * 64 + lane + 32] = nvfp4_tobf(rb);
            }
            nvfp4_hadamard_64(ra, rb, lane);

            float ov = -1.0f;
            if (mutant_mask & NVFP4_MUT_PER_TENSOR_SCALE) {
                float m = fmaxf(fabsf(ra), fabsf(rb));
                m = nvfp4_halfwarp_max(m);
                m = fmaxf(m, __shfl_xor_sync(NVFP4_FULL, m, 16));
                ov = m;
            }
            uint32_t n0, n1;
            uint8_t sc0, sc1;
            float dq0, dq1;
            nvfp4_quantize_16_halfwarp(ra, true, ov, n0, sc0, dq0);
            nvfp4_quantize_16_halfwarp(rb, true, ov, n1, sc1, dq1);
            uint32_t n0_odd = __shfl_xor_sync(NVFP4_FULL, n0, 1);
            uint32_t n1_odd = __shfl_xor_sync(NVFP4_FULL, n1, 1);
            if ((lane & 1) == 0) {
                k_data[lane >> 1] = (uint8_t)(n0 | (n0_odd << 4));
                k_data[16 + (lane >> 1)] = (uint8_t)(n1 | (n1_odd << 4));
            }
            if ((lane & 15) == 0) {
                k_scales[lane >> 4] = sc0;
                k_scales[2 + (lane >> 4)] = sc1;
            }
        } else {
            // head_dim == 128
            float s0, c0, s1, c1;
            nvfp4_sincos_2pi(nvfp4_rope_turns((float)p, inv_freq[lane]), &s0, &c0);
            nvfp4_sincos_2pi(nvfp4_rope_turns((float)p, inv_freq[lane + 32]), &s1, &c1);
            float a0 = krow[lane], b0 = krow[lane + 64];
            float a1 = krow[lane + 32], b1 = krow[lane + 96];
            if (kw) {
                a0 *= sx * kw[lane];      b0 *= sx * kw[lane + 64];
                a1 *= sx * kw[lane + 32]; b1 *= sx * kw[lane + 96];
            }
            float r0 = a0 * c0 - b0 * s0, r2 = b0 * c0 + a0 * s0;
            float r1 = a1 * c1 - b1 * s1, r3 = b1 * c1 + a1 * s1;
            krow[lane] = r0;      krow[lane + 32] = r1;
            krow[lane + 64] = r2; krow[lane + 96] = r3;
            if (p < sink_tokens) {
                kv_sink[sink_k_base + p * 128 + lane] = nvfp4_tobf(r0);
                kv_sink[sink_k_base + p * 128 + lane + 32] = nvfp4_tobf(r1);
                kv_sink[sink_k_base + p * 128 + lane + 64] = nvfp4_tobf(r2);
                kv_sink[sink_k_base + p * 128 + lane + 96] = nvfp4_tobf(r3);
            }
            nvfp4_hadamard_128(r0, r1, r2, r3, lane);

            float ov = -1.0f;
            if (mutant_mask & NVFP4_MUT_PER_TENSOR_SCALE) {
                float m = fmaxf(fmaxf(fabsf(r0), fabsf(r1)), fmaxf(fabsf(r2), fabsf(r3)));
                m = nvfp4_halfwarp_max(m);
                m = fmaxf(m, __shfl_xor_sync(NVFP4_FULL, m, 16));
                ov = m;
            }
            uint32_t n0, n1, n2, n3;
            uint8_t sc0, sc1, sc2, sc3;
            float dq;
            nvfp4_quantize_16_halfwarp(r0, true, ov, n0, sc0, dq);
            nvfp4_quantize_16_halfwarp(r1, true, ov, n1, sc1, dq);
            nvfp4_quantize_16_halfwarp(r2, true, ov, n2, sc2, dq);
            nvfp4_quantize_16_halfwarp(r3, true, ov, n3, sc3, dq);
            uint32_t n0o = __shfl_xor_sync(NVFP4_FULL, n0, 1);
            uint32_t n1o = __shfl_xor_sync(NVFP4_FULL, n1, 1);
            uint32_t n2o = __shfl_xor_sync(NVFP4_FULL, n2, 1);
            uint32_t n3o = __shfl_xor_sync(NVFP4_FULL, n3, 1);
            if ((lane & 1) == 0) {
                k_data[lane >> 1] = (uint8_t)(n0 | (n0o << 4));
                k_data[16 + (lane >> 1)] = (uint8_t)(n1 | (n1o << 4));
                k_data[32 + (lane >> 1)] = (uint8_t)(n2 | (n2o << 4));
                k_data[48 + (lane >> 1)] = (uint8_t)(n3 | (n3o << 4));
            }
            if ((lane & 15) == 0) {
                k_scales[lane >> 4] = sc0;
                k_scales[2 + (lane >> 4)] = sc1;
                k_scales[4 + (lane >> 4)] = sc2;
                k_scales[6 + (lane >> 4)] = sc3;
            }
        }
    }
}

// ServeNVFP4CommitV promotes completed 64-token pages' V into NVFP4 V^T
// (channel-wise along 16-token blocks) and stores incomplete tail tokens'
// rotated K and V into the slot's BF16 recent buffer.
// One block owns one (slot, kv_head), eliminating races across prefill/decode rows.
// Grid: (num_slots, kv_heads). Block: 64 (2 warps, one thread per page token).
extern "C" __global__ void __launch_bounds__(64, 1) ServeNVFP4CommitV(
    const float* __restrict__ qkv,
    const int* __restrict__ slots,
    const int* __restrict__ pos,
    int* __restrict__ slot_max_pos,
    uint8_t* __restrict__ nvfp4_pages,
    bf16* __restrict__ kv_recent,
    int num_rows, int q_heads, int kv_heads, int head_dim, int max_pages,
    int layer, int layers, int recent_tokens, int mutant_mask)
{
    const int slot = blockIdx.x;
    const int kh = blockIdx.y;
    const int tid = threadIdx.x;

    __shared__ int s_lo[2], s_hi[2];
    __shared__ int page_row[NVFP4_PAGE_TOKENS];
    __shared__ float s_gmax[2];

    int lo_p = 0x7fffffff;
    int hi_p = -1;
    for (int r = tid; r < num_rows; r += 64) {
        if (slots[r] == slot) {
            int p = pos[r];
            if (p < lo_p) lo_p = p;
            if (p > hi_p) hi_p = p;
        }
    }
    // Warp reduce lo_p and hi_p.
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        int ol = __shfl_xor_sync(NVFP4_FULL, lo_p, o);
        int oh = __shfl_xor_sync(NVFP4_FULL, hi_p, o);
        if (ol < lo_p) lo_p = ol;
        if (oh > hi_p) hi_p = oh;
    }
    if ((tid & 31) == 0) {
        s_lo[tid >> 5] = lo_p;
        s_hi[tid >> 5] = hi_p;
    }
    __syncthreads();
    lo_p = min(s_lo[0], s_lo[1]);
    hi_p = max(s_hi[0], s_hi[1]);
    if (kh == 0 && tid == 0) {
        slot_max_pos[slot] = hi_p;
    }
    if (hi_p < 0) return;

    const long long qkv_stride = (long long)(q_heads + 2 * kv_heads) * head_dim;
    const long long k_head_off = (long long)(q_heads + kh) * head_dim;
    const long long v_head_off = (long long)(q_heads + kv_heads + kh) * head_dim;
    const long long rec_base = (((long long)slot * layers + layer) * kv_heads + kh) * 2LL * NVFP4_PAGE_TOKENS * head_dim;
    bf16* k_rec = kv_recent + rec_base;
    bf16* v_rec = kv_recent + rec_base + (long long)NVFP4_PAGE_TOKENS * head_dim;
    const long long page_stride = 72LL * head_dim;
    const long long slot_head_base = (((long long)slot * layers + layer) * kv_heads + kh) * max_pages;

    const int pg_min = lo_p >> 6;
    const int pg_max = hi_p >> 6;

    for (int pg = pg_min; pg <= pg_max; pg++) {
        page_row[tid] = -1;
        __syncthreads();
        for (int r = tid; r < num_rows; r += 64) {
            if (slots[r] == slot && (pos[r] >> 6) == pg) {
                page_row[pos[r] & 63] = r;
            }
        }
        __syncthreads();

        const bool complete = (page_row[63] >= 0);
        if (!complete) {
            // Save newly written tokens of incomplete tail page to staging buffer.
            for (int tok = 0; tok < NVFP4_PAGE_TOKENS; tok++) {
                int src_r = page_row[tok];
                if (src_r < 0) continue;
                const float* kr = qkv + (long long)src_r * qkv_stride + k_head_off;
                const float* vr = qkv + (long long)src_r * qkv_stride + v_head_off;
                k_rec[tok * head_dim + tid] = nvfp4_tobf(kr[tid]);
                v_rec[tok * head_dim + tid] = nvfp4_tobf(vr[tid]);
                if (head_dim == 128) {
                    k_rec[tok * 128 + tid + 64] = nvfp4_tobf(kr[tid + 64]);
                    v_rec[tok * 128 + tid + 64] = nvfp4_tobf(vr[tid + 64]);
                }
            }
            __syncthreads();
        }
        if (complete || recent_tokens == 0) {
            // Complete 64-token page (or pure NVFP4 mode with recent_tokens == 0):
            // quantize V^T along 16-token blocks.
            const int valid_end = complete ? NVFP4_PAGE_TOKENS : ((hi_p & 63) + 1);
            const int src_r = page_row[tid];
            const float* src_v = (src_r >= 0) ? (qkv + (long long)src_r * qkv_stride + v_head_off) : nullptr;
            const bf16* rec_v = v_rec + tid * head_dim;
            const long long page_off = (slot_head_base + pg) * page_stride;
            uint8_t* v_data = nvfp4_pages + page_off + 36LL * head_dim;
            uint8_t* v_scales = nvfp4_pages + page_off + 68LL * head_dim;

            float global_ov = -1.0f;
            if (mutant_mask & NVFP4_MUT_PER_TENSOR_SCALE) {
                float lm = 0.0f;
                for (int d = 0; d < head_dim; d++) {
                    float vv = (tid >= valid_end) ? 0.0f : (src_v ? src_v[d] : nvfp4_bf(rec_v[d]));
                    lm = fmaxf(lm, fabsf(vv));
                }
                lm = nvfp4_halfwarp_max(lm);
                lm = fmaxf(lm, __shfl_xor_sync(NVFP4_FULL, lm, 16));
                if ((tid & 31) == 0) s_gmax[tid >> 5] = lm;
                __syncthreads();
                global_ov = fmaxf(s_gmax[0], s_gmax[1]);
            }

            for (int d = 0; d < head_dim; d++) {
                float vv = (tid >= valid_end) ? 0.0f : (src_v ? src_v[d] : nvfp4_bf(rec_v[d]));
                uint32_t nib;
                uint8_t sc;
                float dq;
                nvfp4_quantize_16_halfwarp(vv, false, global_ov, nib, sc, dq);
                uint32_t nib_odd = __shfl_xor_sync(NVFP4_FULL, nib, 1);
                if ((tid & 1) == 0) {
                    v_data[d * 32 + (tid >> 1)] = (uint8_t)(nib | (nib_odd << 4));
                }
                if ((tid & 15) == 0) {
                    v_scales[d * 4 + (tid >> 4)] = sc;
                }
            }
            __syncthreads();
        }
    }
}

// Fused warp-per-page NVFP4 decode attention with block-scaled mma.sync.
// G in {4, 8}, HD in {64, 128}. Block: 128 (4 warps).
// Grid: (kv_heads, entries of rows, splits).
template <int G, int HD>
__device__ __forceinline__ void serve_nvfp4_decode_attention(
    const float* __restrict__ qkv,
    const uint8_t* __restrict__ nvfp4_pages,
    const bf16* __restrict__ kv_recent,
    const bf16* __restrict__ kv_sink,
    const int* __restrict__ rows,
    const int* __restrict__ slots,
    const int* __restrict__ pos,
    const int* __restrict__ slot_max_pos,
    bf16* __restrict__ out,
    float* __restrict__ partial,
    int q_heads, int kv_heads, int max_pages,
    int layer, int layers, float scale, int sink_tokens, int recent_tokens, int mutant_mask)
{
    __shared__ float s_m[5][G];
    __shared__ float s_l[5][G];
    __shared__ float s_o[5][G][HD];

    const int kh = blockIdx.x;
    const int r = rows[blockIdx.y];
    if (r < 0) return;

    const int split = blockIdx.z;
    const int splits = gridDim.z;
    const int slot = slots[r];
    const int group = q_heads / kv_heads;
    const int len = pos[r] + 1;
    const int max_p = slot_max_pos[slot];
    const int pg_promoted = (recent_tokens == 0) ? ((max_p >> 6) + 1) : ((max_p + 1) >> 6);
    const int nvfp4_end = min(len, pg_promoted << 6);
    const int total_pages = (nvfp4_end > sink_tokens) ? ((nvfp4_end + 63) >> 6) : 0;
    const int pages_per_split = (total_pages + splits - 1) / splits;
    const int pg_lo = split * pages_per_split;
    const int pg_hi = min(total_pages, pg_lo + pages_per_split);

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const float gamma = scale * NVFP4_LOG2E;
    const float prob_log2c = (mutant_mask & NVFP4_MUT_DROP_PROB_C) ? 0.0f : NVFP4_PROB_C_LOG2;
    const float prob_tau = (mutant_mask & NVFP4_MUT_DROP_PROB_C) ? -1.0f : NVFP4_PROB_TAU;
    const float inv_c = (mutant_mask & NVFP4_MUT_DROP_PROB_C) ? 1.0f : 0.125f;
    const bool drop_q2 = (mutant_mask & NVFP4_MUT_DROP_RESIDUAL_Q) != 0;

    // 1. Dual-residual query quantization in registers (once per block before KV loop).
    const float* q_base = qkv + (long long)r * (q_heads + 2 * kv_heads) * HD + (long long)kh * group * HD;
    constexpr int K64 = HD / 64;
    uint32_t qb1_0[K64], qb1_1[K64], qsfb1[K64];
    uint32_t qb2_0[K64], qb2_1[K64], qsfb2[K64];
    #pragma unroll
    for (int k = 0; k < K64; k++) {
        qb1_0[k] = 0u; qb1_1[k] = 0u; qsfb1[k] = 0u;
        qb2_0[k] = 0u; qb2_1[k] = 0u; qsfb2[k] = 0u;
    }

    if (pg_lo + wid < pg_hi) {
        for (int h = 0; h < group; h++) {
            const float* qh = q_base + h * HD;
            if (HD == 64) {
                float v0 = qh[lane], v1 = qh[lane + 32];
                nvfp4_hadamard_64(v0, v1, lane);
                uint32_t n1_0, n1_1, n2_0, n2_1;
                uint8_t s1_0, s1_1, s2_0, s2_1;
                float dq0, dq1, dq_unused;
                nvfp4_quantize_16_halfwarp(v0, false, -1.0f, n1_0, s1_0, dq0);
                nvfp4_quantize_16_halfwarp(v1, false, -1.0f, n1_1, s1_1, dq1);
                nvfp4_quantize_16_halfwarp(v0 - dq0, false, -1.0f, n2_0, s2_0, dq_unused);
                nvfp4_quantize_16_halfwarp(v1 - dq1, false, -1.0f, n2_1, s2_1, dq_unused);
                if (G == 4) {
                    nvfp4_pack_q_col(n1_0, s1_0, n1_1, s1_1, lane, h, qb1_0[0], qb1_1[0], qsfb1[0]);
                    if (!drop_q2) {
                        nvfp4_pack_q_col(n2_0, s2_0, n2_1, s2_1, lane, h + 4, qb1_0[0], qb1_1[0], qsfb1[0]);
                    }
                } else {
                    nvfp4_pack_q_col(n1_0, s1_0, n1_1, s1_1, lane, h, qb1_0[0], qb1_1[0], qsfb1[0]);
                    if (!drop_q2) {
                        nvfp4_pack_q_col(n2_0, s2_0, n2_1, s2_1, lane, h, qb2_0[0], qb2_1[0], qsfb2[0]);
                    }
                }
            } else {
                float v0 = qh[lane], v1 = qh[lane + 32], v2 = qh[lane + 64], v3 = qh[lane + 96];
                nvfp4_hadamard_128(v0, v1, v2, v3, lane);
                uint32_t n1_0, n1_1, n1_2, n1_3, n2_0, n2_1, n2_2, n2_3;
                uint8_t s1_0, s1_1, s1_2, s1_3, s2_0, s2_1, s2_2, s2_3;
                float dq0, dq1, dq2, dq3, dqu;
                nvfp4_quantize_16_halfwarp(v0, false, -1.0f, n1_0, s1_0, dq0);
                nvfp4_quantize_16_halfwarp(v1, false, -1.0f, n1_1, s1_1, dq1);
                nvfp4_quantize_16_halfwarp(v2, false, -1.0f, n1_2, s1_2, dq2);
                nvfp4_quantize_16_halfwarp(v3, false, -1.0f, n1_3, s1_3, dq3);
                nvfp4_quantize_16_halfwarp(v0 - dq0, false, -1.0f, n2_0, s2_0, dqu);
                nvfp4_quantize_16_halfwarp(v1 - dq1, false, -1.0f, n2_1, s2_1, dqu);
                nvfp4_quantize_16_halfwarp(v2 - dq2, false, -1.0f, n2_2, s2_2, dqu);
                nvfp4_quantize_16_halfwarp(v3 - dq3, false, -1.0f, n2_3, s2_3, dqu);
                if (G == 4) {
                    nvfp4_pack_q_col(n1_0, s1_0, n1_1, s1_1, lane, h, qb1_0[0], qb1_1[0], qsfb1[0]);
                    nvfp4_pack_q_col(n1_2, s1_2, n1_3, s1_3, lane, h, qb1_0[1], qb1_1[1], qsfb1[1]);
                    if (!drop_q2) {
                        nvfp4_pack_q_col(n2_0, s2_0, n2_1, s2_1, lane, h + 4, qb1_0[0], qb1_1[0], qsfb1[0]);
                        nvfp4_pack_q_col(n2_2, s2_2, n2_3, s2_3, lane, h + 4, qb1_0[1], qb1_1[1], qsfb1[1]);
                    }
                } else {
                    nvfp4_pack_q_col(n1_0, s1_0, n1_1, s1_1, lane, h, qb1_0[0], qb1_1[0], qsfb1[0]);
                    nvfp4_pack_q_col(n1_2, s1_2, n1_3, s1_3, lane, h, qb1_0[1], qb1_1[1], qsfb1[1]);
                    if (!drop_q2) {
                        nvfp4_pack_q_col(n2_0, s2_0, n2_1, s2_1, lane, h, qb2_0[0], qb2_1[0], qsfb2[0]);
                        nvfp4_pack_q_col(n2_2, s2_2, n2_3, s2_3, lane, h, qb2_0[1], qb2_1[1], qsfb2[1]);
                    }
                }
            }
        }
    }

    // 2. Warp-per-page NVFP4 streaming loop (zero __syncthreads__ in hot loop).
    float m0 = NVFP4_NEG_INF, m1 = NVFP4_NEG_INF;
    float l0 = 0.0f, l1 = 0.0f;
    float o[HD / 16][4];
    #pragma unroll
    for (int ch = 0; ch < HD / 16; ch++) {
        o[ch][0] = 0.0f; o[ch][1] = 0.0f; o[ch][2] = 0.0f; o[ch][3] = 0.0f;
    }

    const long long page_stride = 72LL * HD;
    const long long head_page_base = (((long long)slot * layers + layer) * kv_heads + kh) * max_pages;

    for (int pg = pg_lo + wid; pg < pg_hi; pg += 4) {
        int read_pg = pg;
        if (mutant_mask & NVFP4_MUT_OFF_BY_ONE_BLOCK) {
            read_pg = (pg + 1 < pg_hi) ? (pg + 1) : (pg_hi - 1);
        }
        const uint8_t* page_ptr = nvfp4_pages + (head_page_base + read_pg) * page_stride;
        const uint8_t* k_data = page_ptr;
        const uint8_t* k_scales = page_ptr + 32 * HD;
        const uint8_t* v_data = page_ptr + 36 * HD;
        const uint8_t* v_scales = page_ptr + 68 * HD;

        float s[4][4];
        float bmax0[4], bmax1[4];
        float tmax0 = NVFP4_NEG_INF, tmax1 = NVFP4_NEG_INF;

        #pragma unroll
        for (int sub = 0; sub < 4; sub++) {
            s[sub][0] = 0.0f; s[sub][1] = 0.0f; s[sub][2] = 0.0f; s[sub][3] = 0.0f;
            const int src_sub = (mutant_mask & NVFP4_MUT_OFF_BY_ONE_BLOCK) ? ((sub < 3) ? (sub + 1) : 3) : sub;
            const int row0 = src_sub * 16 + g;
            const int row1 = row0 + 8;
            #pragma unroll
            for (int k = 0; k < K64; k++) {
                const uint32_t a0 = *(const uint32_t*)(k_data + row0 * (HD / 2) + k * 32 + t * 4);
                const uint32_t a1 = *(const uint32_t*)(k_data + row1 * (HD / 2) + k * 32 + t * 4);
                const uint32_t a2 = *(const uint32_t*)(k_data + row0 * (HD / 2) + k * 32 + 16 + t * 4);
                const uint32_t a3 = *(const uint32_t*)(k_data + row1 * (HD / 2) + k * 32 + 16 + t * 4);
                const uint32_t sfa = *(const uint32_t*)(k_scales + ((lane & 1) ? row1 : row0) * (HD / 16) + k * 4);
                nvfp4_mma_16864(s[sub], a0, a1, a2, a3, qb1_0[k], qb1_1[k], sfa, qsfb1[k]);
                if (G == 8 && !drop_q2) {
                    nvfp4_mma_16864(s[sub], a0, a1, a2, a3, qb2_0[k], qb2_1[k], sfa, qsfb2[k]);
                }
            }
            if (G == 4) {
                s[sub][0] += __shfl_xor_sync(NVFP4_FULL, s[sub][0], 2);
                s[sub][1] += __shfl_xor_sync(NVFP4_FULL, s[sub][1], 2);
                s[sub][2] += __shfl_xor_sync(NVFP4_FULL, s[sub][2], 2);
                s[sub][3] += __shfl_xor_sync(NVFP4_FULL, s[sub][3], 2);
            }
            const int p0 = pg * 64 + row0;
            const int p1 = pg * 64 + row1;
            const bool ok0 = (p0 >= sink_tokens) && (p0 < nvfp4_end);
            const bool ok1 = (p1 >= sink_tokens) && (p1 < nvfp4_end);
            s[sub][0] = ok0 ? (s[sub][0] * gamma) : NVFP4_NEG_INF;
            s[sub][1] = ok0 ? (s[sub][1] * gamma) : NVFP4_NEG_INF;
            s[sub][2] = ok1 ? (s[sub][2] * gamma) : NVFP4_NEG_INF;
            s[sub][3] = ok1 ? (s[sub][3] * gamma) : NVFP4_NEG_INF;

            float v0 = fmaxf(s[sub][0], s[sub][2]);
            float v1 = fmaxf(s[sub][1], s[sub][3]);
            v0 = fmaxf(v0, __shfl_xor_sync(NVFP4_FULL, v0, 4));
            v0 = fmaxf(v0, __shfl_xor_sync(NVFP4_FULL, v0, 8));
            v0 = fmaxf(v0, __shfl_xor_sync(NVFP4_FULL, v0, 16));
            v1 = fmaxf(v1, __shfl_xor_sync(NVFP4_FULL, v1, 4));
            v1 = fmaxf(v1, __shfl_xor_sync(NVFP4_FULL, v1, 8));
            v1 = fmaxf(v1, __shfl_xor_sync(NVFP4_FULL, v1, 16));
            bmax0[sub] = v0;
            bmax1[sub] = v1;
            tmax0 = fmaxf(tmax0, v0);
            tmax1 = fmaxf(tmax1, v1);
        }

        // Update online softmax state and rescale accumulators.
        const float m0_new = fmaxf(m0, tmax0);
        const float m1_new = fmaxf(m1, tmax1);
        const float a0_sc = (m0 == NVFP4_NEG_INF || m0_new == NVFP4_NEG_INF) ? 0.0f : exp2f(m0 - m0_new);
        const float a1_sc = (m1 == NVFP4_NEG_INF || m1_new == NVFP4_NEG_INF) ? 0.0f : exp2f(m1 - m1_new);
        l0 *= a0_sc;
        l1 *= a1_sc;
        #pragma unroll
        for (int ch = 0; ch < HD / 16; ch++) {
            o[ch][0] *= a0_sc; o[ch][2] *= a0_sc;
            o[ch][1] *= a1_sc; o[ch][3] *= a1_sc;
        }
        m0 = m0_new;
        m1 = m1_new;

        // Underflow-aware P quantization and register-only transpose into P^T B-fragment.
        uint32_t pw0_0 = 0u, pw0_1 = 0u, pw0_2 = 0u, pw0_3 = 0u;
        uint32_t pw0_4 = 0u, pw0_5 = 0u, pw0_6 = 0u, pw0_7 = 0u;
        uint32_t pw1_0 = 0u, pw1_1 = 0u, pw1_2 = 0u, pw1_3 = 0u;
        uint32_t pw1_4 = 0u, pw1_5 = 0u, pw1_6 = 0u, pw1_7 = 0u;
        uint32_t psf0 = 0u, psf1 = 0u;

        #pragma unroll
        for (int sub = 0; sub < 4; sub++) {
            // Head col0 (2*t)
            uint8_t sc0 = 0u;
            float inv0 = 0.0f;
            if (bmax0[sub] != NVFP4_NEG_INF && m0 != NVFP4_NEG_INF) {
                float cpmax = exp2f(bmax0[sub] - m0 + prob_log2c);
                float kappa = (cpmax <= prob_tau) ? 2.0f : 6.0f;
                sc0 = nvfp4_encode_e4m3_scale(__fdiv_rn(cpmax, kappa));
                float sv = nvfp4_decode_e4m3(sc0);
                inv0 = (sv > 0.0f) ? __fdiv_rn(1.0f, sv) : 0.0f;
            }
            psf0 |= ((uint32_t)sc0) << (8 * sub);
            float p0_lo = (s[sub][0] == NVFP4_NEG_INF || m0 == NVFP4_NEG_INF) ? 0.0f : exp2f(s[sub][0] - m0 + prob_log2c);
            float p0_hi = (s[sub][2] == NVFP4_NEG_INF || m0 == NVFP4_NEG_INF) ? 0.0f : exp2f(s[sub][2] - m0 + prob_log2c);
            float sum0 = p0_lo + p0_hi;
            sum0 += __shfl_xor_sync(NVFP4_FULL, sum0, 4);
            sum0 += __shfl_xor_sync(NVFP4_FULL, sum0, 8);
            sum0 += __shfl_xor_sync(NVFP4_FULL, sum0, 16);
            l0 += sum0;
            uint32_t q0_pair = (inv0 > 0.0f) ? nvfp4_encode_e2m1x2(__fmul_rn(p0_lo, inv0), __fmul_rn(p0_hi, inv0)) : 0u;
            uint32_t w0_lo = (q0_pair & 0xfu) << (4 * g);
            uint32_t w0_hi = ((q0_pair >> 4) & 0xfu) << (4 * g);
            w0_lo |= __shfl_xor_sync(NVFP4_FULL, w0_lo, 4);
            w0_lo |= __shfl_xor_sync(NVFP4_FULL, w0_lo, 8);
            w0_lo |= __shfl_xor_sync(NVFP4_FULL, w0_lo, 16);
            w0_hi |= __shfl_xor_sync(NVFP4_FULL, w0_hi, 4);
            w0_hi |= __shfl_xor_sync(NVFP4_FULL, w0_hi, 8);
            w0_hi |= __shfl_xor_sync(NVFP4_FULL, w0_hi, 16);
            if (sub == 0) { pw0_0 = w0_lo; pw0_1 = w0_hi; }
            else if (sub == 1) { pw0_2 = w0_lo; pw0_3 = w0_hi; }
            else if (sub == 2) { pw0_4 = w0_lo; pw0_5 = w0_hi; }
            else { pw0_6 = w0_lo; pw0_7 = w0_hi; }

            // Head col1 (2*t + 1)
            uint8_t sc1 = 0u;
            float inv1 = 0.0f;
            if (bmax1[sub] != NVFP4_NEG_INF && m1 != NVFP4_NEG_INF) {
                float cpmax = exp2f(bmax1[sub] - m1 + prob_log2c);
                float kappa = (cpmax <= prob_tau) ? 2.0f : 6.0f;
                sc1 = nvfp4_encode_e4m3_scale(__fdiv_rn(cpmax, kappa));
                float sv = nvfp4_decode_e4m3(sc1);
                inv1 = (sv > 0.0f) ? __fdiv_rn(1.0f, sv) : 0.0f;
            }
            psf1 |= ((uint32_t)sc1) << (8 * sub);
            float p1_lo = (s[sub][1] == NVFP4_NEG_INF || m1 == NVFP4_NEG_INF) ? 0.0f : exp2f(s[sub][1] - m1 + prob_log2c);
            float p1_hi = (s[sub][3] == NVFP4_NEG_INF || m1 == NVFP4_NEG_INF) ? 0.0f : exp2f(s[sub][3] - m1 + prob_log2c);
            float sum1 = p1_lo + p1_hi;
            sum1 += __shfl_xor_sync(NVFP4_FULL, sum1, 4);
            sum1 += __shfl_xor_sync(NVFP4_FULL, sum1, 8);
            sum1 += __shfl_xor_sync(NVFP4_FULL, sum1, 16);
            l1 += sum1;
            uint32_t q1_pair = (inv1 > 0.0f) ? nvfp4_encode_e2m1x2(__fmul_rn(p1_lo, inv1), __fmul_rn(p1_hi, inv1)) : 0u;
            uint32_t w1_lo = (q1_pair & 0xfu) << (4 * g);
            uint32_t w1_hi = ((q1_pair >> 4) & 0xfu) << (4 * g);
            w1_lo |= __shfl_xor_sync(NVFP4_FULL, w1_lo, 4);
            w1_lo |= __shfl_xor_sync(NVFP4_FULL, w1_lo, 8);
            w1_lo |= __shfl_xor_sync(NVFP4_FULL, w1_lo, 16);
            w1_hi |= __shfl_xor_sync(NVFP4_FULL, w1_hi, 4);
            w1_hi |= __shfl_xor_sync(NVFP4_FULL, w1_hi, 8);
            w1_hi |= __shfl_xor_sync(NVFP4_FULL, w1_hi, 16);
            if (sub == 0) { pw1_0 = w1_lo; pw1_1 = w1_hi; }
            else if (sub == 1) { pw1_2 = w1_lo; pw1_3 = w1_hi; }
            else if (sub == 2) { pw1_4 = w1_lo; pw1_5 = w1_hi; }
            else { pw1_6 = w1_lo; pw1_7 = w1_hi; }
        }

        // Route P^T into B-fragment registers for O^T += V^T @ P^T (3 shuffles, 0 smem).
        const int k_grp = g & 3;
        const uint32_t s0_lo = (k_grp == 0) ? pw0_0 : (k_grp == 1) ? pw0_1 : (k_grp == 2) ? pw0_2 : pw0_3;
        const uint32_t s0_hi = (k_grp == 0) ? pw0_4 : (k_grp == 1) ? pw0_5 : (k_grp == 2) ? pw0_6 : pw0_7;
        const uint32_t s1_lo = (k_grp == 0) ? pw1_0 : (k_grp == 1) ? pw1_1 : (k_grp == 2) ? pw1_2 : pw1_3;
        const uint32_t s1_hi = (k_grp == 0) ? pw1_4 : (k_grp == 1) ? pw1_5 : (k_grp == 2) ? pw1_6 : pw1_7;
        const uint32_t send_lo = (g < 4) ? s0_lo : s1_lo;
        const uint32_t send_hi = (g < 4) ? s0_hi : s1_hi;
        const uint32_t send_sf = (g < 4) ? psf0 : psf1;

        const int src_lane = (((g & 1) << 2) | t) * 4 + (g >> 1);
        const int sf_lane = ((g & 1) << 4) + (g >> 1);
        uint32_t pb0 = __shfl_sync(NVFP4_FULL, send_lo, src_lane);
        uint32_t pb1 = __shfl_sync(NVFP4_FULL, send_hi, src_lane);
        uint32_t psfb = __shfl_sync(NVFP4_FULL, send_sf, sf_lane);
        if (g >= group) {
            pb0 = 0u; pb1 = 0u; psfb = 0u;
        }

        // O^T += V^T @ P^T via block-scaled mma.sync.m16n8k64.
        #pragma unroll
        for (int ch = 0; ch < HD / 16; ch++) {
            const int row0 = ch * 16 + g;
            const int row1 = row0 + 8;
            const uint32_t a0 = *(const uint32_t*)(v_data + row0 * 32 + t * 4);
            const uint32_t a1 = *(const uint32_t*)(v_data + row1 * 32 + t * 4);
            const uint32_t a2 = *(const uint32_t*)(v_data + row0 * 32 + 16 + t * 4);
            const uint32_t a3 = *(const uint32_t*)(v_data + row1 * 32 + 16 + t * 4);
            const uint32_t sfa = *(const uint32_t*)(v_scales + ((lane & 1) ? row1 : row0) * 4);
            nvfp4_mma_16864(o[ch], a0, a1, a2, a3, pb0, pb1, sfa, psfb);
        }
    }

    // 3. Remove constant factor c = 8 (exact IEEE exponent decrement) and stage warp state.
    l0 *= inv_c;
    l1 *= inv_c;
    #pragma unroll
    for (int ch = 0; ch < HD / 16; ch++) {
        o[ch][0] *= inv_c; o[ch][1] *= inv_c;
        o[ch][2] *= inv_c; o[ch][3] *= inv_c;
    }

    if (2 * t < G) {
        if (g == 0) {
            s_m[wid][2 * t] = m0;
            s_l[wid][2 * t] = l0;
            if (2 * t + 1 < G) {
                s_m[wid][2 * t + 1] = m1;
                s_l[wid][2 * t + 1] = l1;
            }
        }
        #pragma unroll
        for (int ch = 0; ch < HD / 16; ch++) {
            s_o[wid][2 * t][ch * 16 + g] = o[ch][0];
            s_o[wid][2 * t][ch * 16 + g + 8] = o[ch][2];
            if (2 * t + 1 < G) {
                s_o[wid][2 * t + 1][ch * 16 + g] = o[ch][1];
                s_o[wid][2 * t + 1][ch * 16 + g + 8] = o[ch][3];
            }
        }
    }

    // 4. Disjoint BF16 attention sink (split 0) and recent tail (last split) into slot 4.
    const int sink_cnt = (split == 0) ? min(len, sink_tokens) : 0;
    const int rec_start = max(sink_tokens, nvfp4_end);
    const int rec_cnt = (split == splits - 1 && len > rec_start) ? (len - rec_start) : 0;
    const int bf_total = sink_cnt + rec_cnt;

    if (bf_total == 0) {
        if (threadIdx.x < G) {
            s_m[4][threadIdx.x] = NVFP4_NEG_INF;
            s_l[4][threadIdx.x] = 0.0f;
        }
    } else {
        const long long sink_base = (((long long)slot * layers + layer) * kv_heads + kh) * 2LL * NVFP4_SINK_CAP * HD;
        const bf16* k_sink_ptr = kv_sink + sink_base;
        const bf16* v_sink_ptr = kv_sink + sink_base + (long long)NVFP4_SINK_CAP * HD;
        const long long rec_base = (((long long)slot * layers + layer) * kv_heads + kh) * 2LL * NVFP4_PAGE_TOKENS * HD;
        const bf16* k_rec_ptr = kv_recent + rec_base;
        const bf16* v_rec_ptr = kv_recent + rec_base + (long long)NVFP4_PAGE_TOKENS * HD;

        for (int h = wid; h < G; h += 4) {
            if (h >= group) {
                if (lane == 0) { s_m[4][h] = NVFP4_NEG_INF; s_l[4][h] = 0.0f; }
                continue;
            }
            const float* qh = q_base + h * HD;
            float q0 = qh[lane] * gamma;
            float q1 = qh[lane + 32] * gamma;
            float q2 = (HD == 128) ? (qh[lane + 64] * gamma) : 0.0f;
            float q3 = (HD == 128) ? (qh[lane + 96] * gamma) : 0.0f;
            float bm = NVFP4_NEG_INF, bl = 0.0f;
            float bo0 = 0.0f, bo1 = 0.0f, bo2 = 0.0f, bo3 = 0.0f;

            for (int idx = 0; idx < bf_total; idx++) {
                const bf16* kp;
                const bf16* vp;
                if (idx < sink_cnt) {
                    kp = k_sink_ptr + idx * HD;
                    vp = v_sink_ptr + idx * HD;
                } else {
                    const int tok = (rec_start + (idx - sink_cnt)) & 63;
                    kp = k_rec_ptr + tok * HD;
                    vp = v_rec_ptr + tok * HD;
                }
                float dot = q0 * nvfp4_bf(kp[lane]) + q1 * nvfp4_bf(kp[lane + 32]);
                if (HD == 128) {
                    dot += q2 * nvfp4_bf(kp[lane + 64]) + q3 * nvfp4_bf(kp[lane + 96]);
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(NVFP4_FULL, dot, off);
                }
                const float mn = fmaxf(bm, dot);
                const float c = (bm == NVFP4_NEG_INF) ? 0.0f : exp2f(bm - mn);
                const float e = exp2f(dot - mn);
                bl = bl * c + e;
                bm = mn;
                bo0 = bo0 * c + e * nvfp4_bf(vp[lane]);
                bo1 = bo1 * c + e * nvfp4_bf(vp[lane + 32]);
                if (HD == 128) {
                    bo2 = bo2 * c + e * nvfp4_bf(vp[lane + 64]);
                    bo3 = bo3 * c + e * nvfp4_bf(vp[lane + 96]);
                }
            }
            if (lane == 0) {
                s_m[4][h] = bm;
                s_l[4][h] = bl;
            }
            s_o[4][h][lane] = bo0;
            s_o[4][h][lane + 32] = bo1;
            if (HD == 128) {
                s_o[4][h][lane + 64] = bo2;
                s_o[4][h][lane + 96] = bo3;
            }
        }
    }

    __syncthreads();

    // 5. Merge the 5 slots (4 NVFP4 warps + BF16 slot 4) -> out or partial.
    if (splits == 1) {
        bf16* dst = out + (long long)r * q_heads * HD + (long long)kh * group * HD;
        for (int idx = threadIdx.x; idx < group * HD; idx += 128) {
            const int h = idx / HD;
            const int d = idx % HD;
            float mg = NVFP4_NEG_INF;
            #pragma unroll
            for (int i = 0; i < 5; i++) {
                if (s_l[i][h] > 0.0f) mg = fmaxf(mg, s_m[i][h]);
            }
            float a = 0.0f, sum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 5; i++) {
                if (s_l[i][h] > 0.0f) {
                    float w = exp2f(s_m[i][h] - mg);
                    a += s_o[i][h][d] * w;
                    sum += s_l[i][h] * w;
                }
            }
            dst[idx] = nvfp4_tobf(sum > 0.0f ? (a / sum) : 0.0f);
        }
        return;
    }

    // Multi-split: one shared base-2 shift across the group, converted to ln for ServeAttentionCombine.
    float shift = NVFP4_NEG_INF;
    #pragma unroll
    for (int i = 0; i < 5; i++) {
        for (int h = 0; h < group; h++) {
            if (s_l[i][h] > 0.0f) shift = fmaxf(shift, s_m[i][h]);
        }
    }
    float* pp = partial + ((long long)(blockIdx.y * kv_heads + kh) * splits + split) * (group * HD + group + 1);
    for (int idx = threadIdx.x; idx < group * HD; idx += 128) {
        const int h = idx / HD;
        const int d = idx % HD;
        float a = 0.0f, sum = 0.0f;
        if (shift != NVFP4_NEG_INF) {
            #pragma unroll
            for (int i = 0; i < 5; i++) {
                if (s_l[i][h] > 0.0f) {
                    float w = exp2f(s_m[i][h] - shift);
                    a += s_o[i][h][d] * w;
                    sum += s_l[i][h] * w;
                }
            }
        }
        pp[idx] = a;
        if (d == 0) pp[group * HD + h] = sum;
    }
    if (threadIdx.x == 0) {
        pp[group * HD + group] = (shift == NVFP4_NEG_INF) ? -NVFP4_FLT_MAX : (shift * NVFP4_LN2);
    }
}

extern "C" __global__ void __launch_bounds__(128) ServeNVFP4DecodeAttention4_64(
    const float* __restrict__ qkv, const uint8_t* __restrict__ nvfp4_pages,
    const bf16* __restrict__ kv_recent, const bf16* __restrict__ kv_sink,
    const int* __restrict__ rows, const int* __restrict__ slots,
    const int* __restrict__ pos, const int* __restrict__ slot_max_pos,
    bf16* __restrict__ out, float* __restrict__ partial,
    int q_heads, int kv_heads, int max_pages,
    int layer, int layers, float scale, int sink_tokens, int recent_tokens, int mutant_mask)
{
    serve_nvfp4_decode_attention<4, 64>(qkv, nvfp4_pages, kv_recent, kv_sink, rows, slots, pos, slot_max_pos,
        out, partial, q_heads, kv_heads, max_pages, layer, layers, scale, sink_tokens, recent_tokens, mutant_mask);
}

extern "C" __global__ void __launch_bounds__(128) ServeNVFP4DecodeAttention8_64(
    const float* __restrict__ qkv, const uint8_t* __restrict__ nvfp4_pages,
    const bf16* __restrict__ kv_recent, const bf16* __restrict__ kv_sink,
    const int* __restrict__ rows, const int* __restrict__ slots,
    const int* __restrict__ pos, const int* __restrict__ slot_max_pos,
    bf16* __restrict__ out, float* __restrict__ partial,
    int q_heads, int kv_heads, int max_pages,
    int layer, int layers, float scale, int sink_tokens, int recent_tokens, int mutant_mask)
{
    serve_nvfp4_decode_attention<8, 64>(qkv, nvfp4_pages, kv_recent, kv_sink, rows, slots, pos, slot_max_pos,
        out, partial, q_heads, kv_heads, max_pages, layer, layers, scale, sink_tokens, recent_tokens, mutant_mask);
}

extern "C" __global__ void __launch_bounds__(128) ServeNVFP4DecodeAttention4_128(
    const float* __restrict__ qkv, const uint8_t* __restrict__ nvfp4_pages,
    const bf16* __restrict__ kv_recent, const bf16* __restrict__ kv_sink,
    const int* __restrict__ rows, const int* __restrict__ slots,
    const int* __restrict__ pos, const int* __restrict__ slot_max_pos,
    bf16* __restrict__ out, float* __restrict__ partial,
    int q_heads, int kv_heads, int max_pages,
    int layer, int layers, float scale, int sink_tokens, int recent_tokens, int mutant_mask)
{
    serve_nvfp4_decode_attention<4, 128>(qkv, nvfp4_pages, kv_recent, kv_sink, rows, slots, pos, slot_max_pos,
        out, partial, q_heads, kv_heads, max_pages, layer, layers, scale, sink_tokens, recent_tokens, mutant_mask);
}

extern "C" __global__ void __launch_bounds__(128) ServeNVFP4DecodeAttention8_128(
    const float* __restrict__ qkv, const uint8_t* __restrict__ nvfp4_pages,
    const bf16* __restrict__ kv_recent, const bf16* __restrict__ kv_sink,
    const int* __restrict__ rows, const int* __restrict__ slots,
    const int* __restrict__ pos, const int* __restrict__ slot_max_pos,
    bf16* __restrict__ out, float* __restrict__ partial,
    int q_heads, int kv_heads, int max_pages,
    int layer, int layers, float scale, int sink_tokens, int recent_tokens, int mutant_mask)
{
    serve_nvfp4_decode_attention<8, 128>(qkv, nvfp4_pages, kv_recent, kv_sink, rows, slots, pos, slot_max_pos,
        out, partial, q_heads, kv_heads, max_pages, layer, layers, scale, sink_tokens, recent_tokens, mutant_mask);
}

// Tiled NVFP4 prefill attention for head_dim=64, group*PT=64 (PT=16, group=4).
// 4 warps x 16 queries share every 64-token NVFP4 page streamed into 4608 B smem.
// Uses block-scaled mma.sync.m16n8k64 for both S = Q @ K^T (dual-residual Q) and O += P @ V.
// Grid: (kv_heads, at least ntiles[0]). Block: 128.
extern "C" __global__ void __launch_bounds__(128) ServeNVFP4PrefillAttention64(
    const float* __restrict__ qkv,
    const uint8_t* __restrict__ nvfp4_pages,
    const bf16* __restrict__ kv_recent,
    const bf16* __restrict__ kv_sink,
    const int* __restrict__ slots,
    const int* __restrict__ pos,
    const int* __restrict__ slot_max_pos,
    const int* __restrict__ tiles,
    const int* __restrict__ ntiles,
    bf16* __restrict__ out,
    int q_heads, int kv_heads, int max_pages,
    int layer, int layers, float scale, int sink_tokens, int recent_tokens, int mutant_mask)
{
    // 4608 bytes (288 x 16B): reused for Q staging (4 warps * 1152 B) before KV page streaming.
    __shared__ uint4 s_page_u4[288];
    uint8_t* s_page = reinterpret_cast<uint8_t*>(s_page_u4);

    const int kh = blockIdx.x;
    const int tidx = ntiles[0] - 1 - blockIdx.y;
    if (tidx < 0) return;

    const int first = tiles[tidx] & 0xffff;
    const int len = tiles[tidx] >> 16;
    const int group = q_heads / kv_heads;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int p0 = pos[first];
    const int last = p0 + len - 1;
    const int slot = slots[first];
    const int pg_promoted = (recent_tokens == 0) ? ((slot_max_pos[slot] >> 6) + 1) : ((slot_max_pos[slot] + 1) >> 6);
    const int nvfp4_end = pg_promoted << 6;

    const int qa = warp * 16 + g;
    const int qb = qa + 8;
    const int ra = min(qa / group, len - 1);
    const int rb = min(qb / group, len - 1);
    const int pa = p0 + ra;
    const int pb = p0 + rb;
    const int hi = p0 + min((warp * 16 + 15) / group, len - 1);

    const float gamma = scale * NVFP4_LOG2E;
    const float prob_log2c = (mutant_mask & NVFP4_MUT_DROP_PROB_C) ? 0.0f : NVFP4_PROB_C_LOG2;
    const float prob_tau = (mutant_mask & NVFP4_MUT_DROP_PROB_C) ? -1.0f : NVFP4_PROB_TAU;
    const float inv_c = (mutant_mask & NVFP4_MUT_DROP_PROB_C) ? 1.0f : 0.125f;
    const bool drop_q2 = (mutant_mask & NVFP4_MUT_DROP_RESIDUAL_Q) != 0;

    const long long qkv_stride = (long long)(q_heads + 2 * kv_heads) * 64;

    // 1. Stage warp's 16 dual-residual quantized queries through s_page (1152 B/warp).
    uint8_t* wq = s_page + warp * 1152;
    uint8_t* wq1_data = wq;          // [16, 32] = 512 B
    uint8_t* wq1_sc   = wq + 512;    // [16,  4] =  64 B
    uint8_t* wq2_data = wq + 576;    // [16, 32] = 512 B
    uint8_t* wq2_sc   = wq + 1088;   // [16,  4] =  64 B

    for (int qi = 0; qi < 16; qi++) {
        const int q_global = warp * 16 + qi;
        const int rr = min(q_global / group, len - 1);
        const int hh = q_global % group;
        const float* qp = qkv + (long long)(first + rr) * qkv_stride + (long long)(kh * group + hh) * 64;
        float v0 = qp[lane], v1 = qp[lane + 32];
        nvfp4_hadamard_64(v0, v1, lane);
        uint32_t n1_0, n1_1, n2_0, n2_1;
        uint8_t s1_0, s1_1, s2_0, s2_1;
        float dq0, dq1, dqu;
        nvfp4_quantize_16_halfwarp(v0, false, -1.0f, n1_0, s1_0, dq0);
        nvfp4_quantize_16_halfwarp(v1, false, -1.0f, n1_1, s1_1, dq1);
        nvfp4_quantize_16_halfwarp(v0 - dq0, false, -1.0f, n2_0, s2_0, dqu);
        nvfp4_quantize_16_halfwarp(v1 - dq1, false, -1.0f, n2_1, s2_1, dqu);
        uint32_t n1_0o = __shfl_xor_sync(NVFP4_FULL, n1_0, 1);
        uint32_t n1_1o = __shfl_xor_sync(NVFP4_FULL, n1_1, 1);
        uint32_t n2_0o = __shfl_xor_sync(NVFP4_FULL, n2_0, 1);
        uint32_t n2_1o = __shfl_xor_sync(NVFP4_FULL, n2_1, 1);
        if ((lane & 1) == 0) {
            wq1_data[qi * 32 + (lane >> 1)] = (uint8_t)(n1_0 | (n1_0o << 4));
            wq1_data[qi * 32 + 16 + (lane >> 1)] = (uint8_t)(n1_1 | (n1_1o << 4));
            wq2_data[qi * 32 + (lane >> 1)] = (uint8_t)(n2_0 | (n2_0o << 4));
            wq2_data[qi * 32 + 16 + (lane >> 1)] = (uint8_t)(n2_1 | (n2_1o << 4));
        }
        if ((lane & 15) == 0) {
            wq1_sc[qi * 4 + (lane >> 4)] = s1_0;
            wq1_sc[qi * 4 + 2 + (lane >> 4)] = s1_1;
            wq2_sc[qi * 4 + (lane >> 4)] = s2_0;
            wq2_sc[qi * 4 + 2 + (lane >> 4)] = s2_1;
        }
    }
    __syncwarp();

    // Load Q^(1) and Q^(2) A-fragments into registers.
    const uint32_t qa1_0 = *(const uint32_t*)(wq1_data + g * 32 + t * 4);
    const uint32_t qa1_1 = *(const uint32_t*)(wq1_data + (g + 8) * 32 + t * 4);
    const uint32_t qa1_2 = *(const uint32_t*)(wq1_data + g * 32 + 16 + t * 4);
    const uint32_t qa1_3 = *(const uint32_t*)(wq1_data + (g + 8) * 32 + 16 + t * 4);
    const uint32_t qsfa1 = *(const uint32_t*)(wq1_sc + ((lane & 1) ? (g + 8) : g) * 4);

    const uint32_t qa2_0 = drop_q2 ? 0u : *(const uint32_t*)(wq2_data + g * 32 + t * 4);
    const uint32_t qa2_1 = drop_q2 ? 0u : *(const uint32_t*)(wq2_data + (g + 8) * 32 + t * 4);
    const uint32_t qa2_2 = drop_q2 ? 0u : *(const uint32_t*)(wq2_data + g * 32 + 16 + t * 4);
    const uint32_t qa2_3 = drop_q2 ? 0u : *(const uint32_t*)(wq2_data + (g + 8) * 32 + 16 + t * 4);
    const uint32_t qsfa2 = drop_q2 ? 0u : *(const uint32_t*)(wq2_sc + ((lane & 1) ? (g + 8) : g) * 4);
    __syncthreads();

    float o[8][4];
    #pragma unroll
    for (int n = 0; n < 8; n++) {
        o[n][0] = 0.0f; o[n][1] = 0.0f; o[n][2] = 0.0f; o[n][3] = 0.0f;
    }
    float ma = NVFP4_NEG_INF, mb = NVFP4_NEG_INF;
    float la = 0.0f, lb = 0.0f;

    const long long page_stride = 72LL * 64;
    const long long head_page_base = (((long long)slot * layers + layer) * kv_heads + kh) * max_pages;
    const int num_pages = min(pg_promoted, (last >> 6) + 1);

    // 2. Stream NVFP4 pages into s_page (4608 B = 288 uint4).
    for (int pg = 0; pg < num_pages; pg++) {
        if ((pg + 1) * 64 <= sink_tokens) continue;
        int read_pg = pg;
        if (mutant_mask & NVFP4_MUT_OFF_BY_ONE_BLOCK) {
            read_pg = (pg + 1 < num_pages) ? (pg + 1) : (num_pages - 1);
        }
        const uint4* src4 = reinterpret_cast<const uint4*>(nvfp4_pages + (head_page_base + read_pg) * page_stride);
        uint4* dst4 = reinterpret_cast<uint4*>(s_page);
        for (int i = threadIdx.x; i < 288; i += 128) {
            dst4[i] = src4[i];
        }
        __syncthreads();

        if (pg * 64 <= hi) {
            const uint8_t* sk_data = s_page;
            const uint8_t* sk_sc   = s_page + 2048;
            const uint8_t* sv_data = s_page + 2304;
            const uint8_t* sv_sc   = s_page + 4352;

            float s[8][4];
            float tmax_a = NVFP4_NEG_INF, tmax_b = NVFP4_NEG_INF;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                s[j][0] = 0.0f; s[j][1] = 0.0f; s[j][2] = 0.0f; s[j][3] = 0.0f;
                const int src_j = (mutant_mask & NVFP4_MUT_OFF_BY_ONE_BLOCK) ? ((j < 7) ? (j + 1) : 7) : j;
                const int k_row = src_j * 8 + g;
                const uint32_t kb0 = *(const uint32_t*)(sk_data + k_row * 32 + t * 4);
                const uint32_t kb1 = *(const uint32_t*)(sk_data + k_row * 32 + 16 + t * 4);
                const uint32_t ksfb = *(const uint32_t*)(sk_sc + k_row * 4);
                nvfp4_mma_16864(s[j], qa1_0, qa1_1, qa1_2, qa1_3, kb0, kb1, qsfa1, ksfb);
                if (!drop_q2) {
                    nvfp4_mma_16864(s[j], qa2_0, qa2_1, qa2_2, qa2_3, kb0, kb1, qsfa2, ksfb);
                }
                const int kp = pg * 64 + j * 8 + 2 * t;
                const bool oka0 = (kp >= sink_tokens) && (kp <= pa);
                const bool oka1 = (kp + 1 >= sink_tokens) && (kp + 1 <= pa);
                const bool okb0 = (kp >= sink_tokens) && (kp <= pb);
                const bool okb1 = (kp + 1 >= sink_tokens) && (kp + 1 <= pb);
                s[j][0] = oka0 ? (s[j][0] * gamma) : NVFP4_NEG_INF;
                s[j][1] = oka1 ? (s[j][1] * gamma) : NVFP4_NEG_INF;
                s[j][2] = okb0 ? (s[j][2] * gamma) : NVFP4_NEG_INF;
                s[j][3] = okb1 ? (s[j][3] * gamma) : NVFP4_NEG_INF;
                tmax_a = fmaxf(tmax_a, fmaxf(s[j][0], s[j][1]));
                tmax_b = fmaxf(tmax_b, fmaxf(s[j][2], s[j][3]));
            }
            tmax_a = fmaxf(tmax_a, __shfl_xor_sync(NVFP4_FULL, tmax_a, 1));
            tmax_a = fmaxf(tmax_a, __shfl_xor_sync(NVFP4_FULL, tmax_a, 2));
            tmax_b = fmaxf(tmax_b, __shfl_xor_sync(NVFP4_FULL, tmax_b, 1));
            tmax_b = fmaxf(tmax_b, __shfl_xor_sync(NVFP4_FULL, tmax_b, 2));

            const float ma_new = fmaxf(ma, tmax_a);
            const float mb_new = fmaxf(mb, tmax_b);
            const float ca = (ma == NVFP4_NEG_INF || ma_new == NVFP4_NEG_INF) ? 0.0f : exp2f(ma - ma_new);
            const float cb = (mb == NVFP4_NEG_INF || mb_new == NVFP4_NEG_INF) ? 0.0f : exp2f(mb - mb_new);
            la *= ca; lb *= cb;
            #pragma unroll
            for (int n = 0; n < 8; n++) {
                o[n][0] *= ca; o[n][1] *= ca;
                o[n][2] *= cb; o[n][3] *= cb;
            }
            ma = ma_new; mb = mb_new;

            // Underflow-aware P quantization into A-operand registers pa[0..3], psfa.
            uint32_t pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u;
            uint32_t psfa_a = 0u, psfa_b = 0u;
            #pragma unroll
            for (int blk = 0; blk < 4; blk++) {
                const int j0 = 2 * blk;
                const int j1 = j0 + 1;
                float bma = fmaxf(fmaxf(s[j0][0], s[j0][1]), fmaxf(s[j1][0], s[j1][1]));
                bma = fmaxf(bma, __shfl_xor_sync(NVFP4_FULL, bma, 1));
                bma = fmaxf(bma, __shfl_xor_sync(NVFP4_FULL, bma, 2));
                float bmb = fmaxf(fmaxf(s[j0][2], s[j0][3]), fmaxf(s[j1][2], s[j1][3]));
                bmb = fmaxf(bmb, __shfl_xor_sync(NVFP4_FULL, bmb, 1));
                bmb = fmaxf(bmb, __shfl_xor_sync(NVFP4_FULL, bmb, 2));

                uint8_t sca = 0u, scb = 0u;
                float inva = 0.0f, invb = 0.0f;
                if (bma != NVFP4_NEG_INF && ma != NVFP4_NEG_INF) {
                    float cp = exp2f(bma - ma + prob_log2c);
                    float kappa = (cp <= prob_tau) ? 2.0f : 6.0f;
                    sca = nvfp4_encode_e4m3_scale(__fdiv_rn(cp, kappa));
                    float sv = nvfp4_decode_e4m3(sca);
                    inva = (sv > 0.0f) ? __fdiv_rn(1.0f, sv) : 0.0f;
                }
                if (bmb != NVFP4_NEG_INF && mb != NVFP4_NEG_INF) {
                    float cp = exp2f(bmb - mb + prob_log2c);
                    float kappa = (cp <= prob_tau) ? 2.0f : 6.0f;
                    scb = nvfp4_encode_e4m3_scale(__fdiv_rn(cp, kappa));
                    float sv = nvfp4_decode_e4m3(scb);
                    invb = (sv > 0.0f) ? __fdiv_rn(1.0f, sv) : 0.0f;
                }
                psfa_a |= ((uint32_t)sca) << (8 * blk);
                psfa_b |= ((uint32_t)scb) << (8 * blk);

                float ea0 = (s[j0][0] == NVFP4_NEG_INF || ma == NVFP4_NEG_INF) ? 0.0f : exp2f(s[j0][0] - ma + prob_log2c);
                float ea1 = (s[j0][1] == NVFP4_NEG_INF || ma == NVFP4_NEG_INF) ? 0.0f : exp2f(s[j0][1] - ma + prob_log2c);
                float ea2 = (s[j1][0] == NVFP4_NEG_INF || ma == NVFP4_NEG_INF) ? 0.0f : exp2f(s[j1][0] - ma + prob_log2c);
                float ea3 = (s[j1][1] == NVFP4_NEG_INF || ma == NVFP4_NEG_INF) ? 0.0f : exp2f(s[j1][1] - ma + prob_log2c);
                la += ea0 + ea1 + ea2 + ea3;

                float eb0 = (s[j0][2] == NVFP4_NEG_INF || mb == NVFP4_NEG_INF) ? 0.0f : exp2f(s[j0][2] - mb + prob_log2c);
                float eb1 = (s[j0][3] == NVFP4_NEG_INF || mb == NVFP4_NEG_INF) ? 0.0f : exp2f(s[j0][3] - mb + prob_log2c);
                float eb2 = (s[j1][2] == NVFP4_NEG_INF || mb == NVFP4_NEG_INF) ? 0.0f : exp2f(s[j1][2] - mb + prob_log2c);
                float eb3 = (s[j1][3] == NVFP4_NEG_INF || mb == NVFP4_NEG_INF) ? 0.0f : exp2f(s[j1][3] - mb + prob_log2c);
                lb += eb0 + eb1 + eb2 + eb3;

                uint32_t ba0 = (inva > 0.0f) ? nvfp4_encode_e2m1x2(__fmul_rn(ea0, inva), __fmul_rn(ea1, inva)) : 0u;
                uint32_t ba1 = (inva > 0.0f) ? nvfp4_encode_e2m1x2(__fmul_rn(ea2, inva), __fmul_rn(ea3, inva)) : 0u;
                uint32_t bb0 = (invb > 0.0f) ? nvfp4_encode_e2m1x2(__fmul_rn(eb0, invb), __fmul_rn(eb1, invb)) : 0u;
                uint32_t bb1 = (invb > 0.0f) ? nvfp4_encode_e2m1x2(__fmul_rn(eb2, invb), __fmul_rn(eb3, invb)) : 0u;

                uint32_t wa0 = ba0 << (8 * t);
                uint32_t wa1 = ba1 << (8 * t);
                uint32_t wb0 = bb0 << (8 * t);
                uint32_t wb1 = bb1 << (8 * t);
                wa0 |= __shfl_xor_sync(NVFP4_FULL, wa0, 1); wa0 |= __shfl_xor_sync(NVFP4_FULL, wa0, 2);
                wa1 |= __shfl_xor_sync(NVFP4_FULL, wa1, 1); wa1 |= __shfl_xor_sync(NVFP4_FULL, wa1, 2);
                wb0 |= __shfl_xor_sync(NVFP4_FULL, wb0, 1); wb0 |= __shfl_xor_sync(NVFP4_FULL, wb0, 2);
                wb1 |= __shfl_xor_sync(NVFP4_FULL, wb1, 1); wb1 |= __shfl_xor_sync(NVFP4_FULL, wb1, 2);

                if (blk == 0) {
                    if (t == 0) { pa0 = wa0; pa1 = wb0; }
                    if (t == 1) { pa0 = wa1; pa1 = wb1; }
                } else if (blk == 1) {
                    if (t == 2) { pa0 = wa0; pa1 = wb0; }
                    if (t == 3) { pa0 = wa1; pa1 = wb1; }
                } else if (blk == 2) {
                    if (t == 0) { pa2 = wa0; pa3 = wb0; }
                    if (t == 1) { pa2 = wa1; pa3 = wb1; }
                } else {
                    if (t == 2) { pa2 = wa0; pa3 = wb0; }
                    if (t == 3) { pa2 = wa1; pa3 = wb1; }
                }
            }
            const uint32_t psfa = (lane & 1) ? psfa_b : psfa_a;

            #pragma unroll
            for (int n = 0; n < 8; n++) {
                const int ch = n * 8 + g;
                const uint32_t vb0 = *(const uint32_t*)(sv_data + ch * 32 + t * 4);
                const uint32_t vb1 = *(const uint32_t*)(sv_data + ch * 32 + 16 + t * 4);
                const uint32_t vsfb = *(const uint32_t*)(sv_sc + ch * 4);
                nvfp4_mma_16864(o[n], pa0, pa1, pa2, pa3, vb0, vb1, psfa, vsfb);
            }
        }
        __syncthreads();
    }

    // Reduce partial sums across t=0..3 and remove constant factor c = 8.
    la += __shfl_xor_sync(NVFP4_FULL, la, 1);
    la += __shfl_xor_sync(NVFP4_FULL, la, 2);
    lb += __shfl_xor_sync(NVFP4_FULL, lb, 1);
    lb += __shfl_xor_sync(NVFP4_FULL, lb, 2);
    la *= inv_c;
    lb *= inv_c;
    #pragma unroll
    for (int n = 0; n < 8; n++) {
        o[n][0] *= inv_c; o[n][1] *= inv_c;
        o[n][2] *= inv_c; o[n][3] *= inv_c;
    }

    // 3. Disjoint BF16 sink [0, min(p+1, sink_tokens)) and recent tail [max(sink_tokens, nvfp4_end), p+1).
    const int sink_hi = min(last + 1, sink_tokens);
    const int rec_lo = max(sink_tokens, nvfp4_end);
    const int rec_hi = last + 1;
    if (sink_hi > 0 || rec_hi > rec_lo) {
        const float* qpa = qkv + (long long)(first + ra) * qkv_stride + (long long)(kh * group + qa % group) * 64 + 2 * t;
        const float* qpb = qkv + (long long)(first + rb) * qkv_stride + (long long)(kh * group + qb % group) * 64 + 2 * t;
        float qr_a[8][2], qr_b[8][2];
        #pragma unroll
        for (int n = 0; n < 8; n++) {
            qr_a[n][0] = qpa[n * 8] * gamma;
            qr_a[n][1] = qpa[n * 8 + 1] * gamma;
            qr_b[n][0] = qpb[n * 8] * gamma;
            qr_b[n][1] = qpb[n * 8 + 1] * gamma;
        }
        const long long sink_base = (((long long)slot * layers + layer) * kv_heads + kh) * 2LL * NVFP4_SINK_CAP * 64;
        const bf16* k_sink_ptr = kv_sink + sink_base;
        const bf16* v_sink_ptr = kv_sink + sink_base + (long long)NVFP4_SINK_CAP * 64;
        const long long rec_base = (((long long)slot * layers + layer) * kv_heads + kh) * 2LL * NVFP4_PAGE_TOKENS * 64;
        const bf16* k_rec_ptr = kv_recent + rec_base;
        const bf16* v_rec_ptr = kv_recent + rec_base + (long long)NVFP4_PAGE_TOKENS * 64;

        for (int p_bf = 0; p_bf < sink_hi; p_bf++) {
            const bf16* kp = k_sink_ptr + p_bf * 64 + 2 * t;
            const bf16* vp = v_sink_ptr + p_bf * 64 + 2 * t;
            float da = 0.0f, db = 0.0f;
            #pragma unroll
            for (int n = 0; n < 8; n++) {
                float k0 = nvfp4_bf(kp[n * 8]), k1 = nvfp4_bf(kp[n * 8 + 1]);
                da += qr_a[n][0] * k0 + qr_a[n][1] * k1;
                db += qr_b[n][0] * k0 + qr_b[n][1] * k1;
            }
            da += __shfl_xor_sync(NVFP4_FULL, da, 1); da += __shfl_xor_sync(NVFP4_FULL, da, 2);
            db += __shfl_xor_sync(NVFP4_FULL, db, 1); db += __shfl_xor_sync(NVFP4_FULL, db, 2);
            if (p_bf <= pa) {
                float mn = fmaxf(ma, da);
                float c = (ma == NVFP4_NEG_INF) ? 0.0f : exp2f(ma - mn);
                float e = exp2f(da - mn);
                la = la * c + e; ma = mn;
                #pragma unroll
                for (int n = 0; n < 8; n++) {
                    o[n][0] = o[n][0] * c + e * nvfp4_bf(vp[n * 8]);
                    o[n][1] = o[n][1] * c + e * nvfp4_bf(vp[n * 8 + 1]);
                }
            }
            if (p_bf <= pb) {
                float mn = fmaxf(mb, db);
                float c = (mb == NVFP4_NEG_INF) ? 0.0f : exp2f(mb - mn);
                float e = exp2f(db - mn);
                lb = lb * c + e; mb = mn;
                #pragma unroll
                for (int n = 0; n < 8; n++) {
                    o[n][2] = o[n][2] * c + e * nvfp4_bf(vp[n * 8]);
                    o[n][3] = o[n][3] * c + e * nvfp4_bf(vp[n * 8 + 1]);
                }
            }
        }
        for (int p_bf = rec_lo; p_bf < rec_hi; p_bf++) {
            const int tok = p_bf & 63;
            const bf16* kp = k_rec_ptr + tok * 64 + 2 * t;
            const bf16* vp = v_rec_ptr + tok * 64 + 2 * t;
            float da = 0.0f, db = 0.0f;
            #pragma unroll
            for (int n = 0; n < 8; n++) {
                float k0 = nvfp4_bf(kp[n * 8]), k1 = nvfp4_bf(kp[n * 8 + 1]);
                da += qr_a[n][0] * k0 + qr_a[n][1] * k1;
                db += qr_b[n][0] * k0 + qr_b[n][1] * k1;
            }
            da += __shfl_xor_sync(NVFP4_FULL, da, 1); da += __shfl_xor_sync(NVFP4_FULL, da, 2);
            db += __shfl_xor_sync(NVFP4_FULL, db, 1); db += __shfl_xor_sync(NVFP4_FULL, db, 2);
            if (p_bf <= pa) {
                float mn = fmaxf(ma, da);
                float c = (ma == NVFP4_NEG_INF) ? 0.0f : exp2f(ma - mn);
                float e = exp2f(da - mn);
                la = la * c + e; ma = mn;
                #pragma unroll
                for (int n = 0; n < 8; n++) {
                    o[n][0] = o[n][0] * c + e * nvfp4_bf(vp[n * 8]);
                    o[n][1] = o[n][1] * c + e * nvfp4_bf(vp[n * 8 + 1]);
                }
            }
            if (p_bf <= pb) {
                float mn = fmaxf(mb, db);
                float c = (mb == NVFP4_NEG_INF) ? 0.0f : exp2f(mb - mn);
                float e = exp2f(db - mn);
                lb = lb * c + e; mb = mn;
                #pragma unroll
                for (int n = 0; n < 8; n++) {
                    o[n][2] = o[n][2] * c + e * nvfp4_bf(vp[n * 8]);
                    o[n][3] = o[n][3] * c + e * nvfp4_bf(vp[n * 8 + 1]);
                }
            }
        }
    }

    // 4. Write normalized BF16 outputs.
    const float ia = (la > 0.0f) ? (1.0f / la) : 0.0f;
    const float ib = (lb > 0.0f) ? (1.0f / lb) : 0.0f;
    bf16* oa = out + (long long)(first + ra) * q_heads * 64 + (long long)(kh * group + qa % group) * 64 + 2 * t;
    bf16* ob = out + (long long)(first + rb) * q_heads * 64 + (long long)(kh * group + qb % group) * 64 + 2 * t;
    #pragma unroll
    for (int n = 0; n < 8; n++) {
        if (qa / group < len) {
            oa[8 * n] = nvfp4_tobf(o[n][0] * ia);
            oa[8 * n + 1] = nvfp4_tobf(o[n][1] * ia);
        }
        if (qb / group < len) {
            ob[8 * n] = nvfp4_tobf(o[n][2] * ib);
            ob[8 * n + 1] = nvfp4_tobf(o[n][3] * ib);
        }
    }
}
