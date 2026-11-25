package qwen35

// KernelSourceCUDA contains the self-contained sm_121a CUDA C++ kernels for
// Qwen3.5 / Qwen3.8 hybrid Gated DeltaNet + full-attention inference with
// native block-scaled FP8, per-tensor FP8, NVFP4, and BF16 weights.
//
// B=1 decode uses bandwidth-optimal streaming GEMV kernels; B=2..8 decode uses
// warp Tensor-Core mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32; prefill
// fuses block-scaled FP8 dequantization with BF16 MMA, uses cuBLASLt GEMM
// for other weights, and fuses multi-token Gated DeltaNet and causal attention.
const KernelSourceCUDA = `
#ifdef __CUDACC_RTC__
typedef unsigned char uint8_t;
typedef unsigned short uint16_t;
typedef unsigned int uint32_t;
typedef unsigned long long uint64_t;
typedef int int32_t;
typedef long long int64_t;
#else
#include <stdint.h>
#endif

// ---------- Low-level conversion & streaming load helpers ----------

__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float(static_cast<uint32_t>(h) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    uint32_t bits = __float_as_uint(f);
    uint32_t round_bit = 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<uint16_t>((bits + round_bit) >> 16);
}

__device__ __forceinline__ uint16_t f32_to_f16(float f) {
    // Clamp to F16 finite range before rounding to prevent Inf on outliers.
    f = fminf(fmaxf(f, -65504.0f), 65504.0f);
    uint16_t h;
    asm("cvt.rn.f16.f32 %0, %1;" : "=h"(h) : "f"(f));
    return h;
}

__device__ __forceinline__ uint32_t f32x2_to_f16x2(float lo, float hi) {
    uint32_t packed;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
    return packed;
}

__device__ __forceinline__ uint32_t fp8x2_to_f16x2(uint16_t packed) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2_raw;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_raw) : "h"(packed));
    return h2_raw;
#else
    auto dec = [](uint8_t b) -> float {
        uint32_t sign = (b >> 7) & 1u;
        int exp = (b >> 3) & 0x0F;
        int mant = b & 0x07;
        float val = (exp == 0) ? ldexpf((float)mant * 0.125f, -6)
                               : ldexpf(1.0f + (float)mant * 0.125f, exp - 7);
        return sign ? -val : val;
    };
    return f32x2_to_f16x2(dec((uint8_t)(packed & 0xFFu)), dec((uint8_t)(packed >> 8)));
#endif
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t packed) {
    uint32_t h2_raw = fp8x2_to_f16x2(packed);
    uint16_t h0 = static_cast<uint16_t>(h2_raw & 0xFFFFu);
    uint16_t h1 = static_cast<uint16_t>(h2_raw >> 16);
    float2 out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out.x) : "h"(h0));
    asm("cvt.f32.f16 %0, %1;" : "=f"(out.y) : "h"(h1));
    return out;
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

__device__ __forceinline__ float fp4_e2m1_decode_x2(uint32_t nib) {
    // Packed 2x E2M1 magnitude table: {0, 1, 2, 3, 4, 6, 8, 12} in 4-bit nibbles.
    // Returns 2.0f * E2M1(nib) in registers with 0 gmem loads and 0 branches;
    // the 0.5f factor is folded into scale2 * 0.5f outside the inner loop.
    uint32_t mag2 = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
    float v = __uint2float_rn(mag2);
    uint32_t bits = __float_as_uint(v) | ((nib & 8u) << 28);
    return __uint_as_float(bits);
}

__device__ __forceinline__ uint32_t fp4x2_to_f16x2_x2(uint8_t byte_val) {
    float v0 = fp4_e2m1_decode_x2(byte_val);
    float v1 = fp4_e2m1_decode_x2(byte_val >> 4);
    return f32x2_to_f16x2(v0, v1);
}

__device__ __forceinline__ void mma_m16n8k16_f32_f16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k16_f32_bf16(
    float &d0, float &d1, float &d2, float &d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

__device__ __forceinline__ float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float softplus_f32(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

// ---------- Activation format conversion helpers ----------

// Converts X[batch, cols] (F32) -> X_f16[8, cols] (F16), zero-padding b >= batch.
extern "C" __global__ void qwen35_f32_to_f16_pad8(
    const float* __restrict__ in,
    uint16_t* __restrict__ out,
    int cols,
    int batch)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = 8 * cols;
    if (idx >= total) return;
    int b = idx / cols;
    if (b < batch) {
        out[idx] = f32_to_f16(in[idx]);
    } else {
        out[idx] = 0;
    }
}

extern "C" __global__ void qwen35_f32_to_bf16(
    const float* __restrict__ in,
    uint16_t* __restrict__ out,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) out[idx] = f32_to_bf16(in[idx]);
}

// ---------- On-the-fly weight dequantization to BF16 (for cublaslt prefill) ----------

extern "C" __global__ void qwen35_dequant_fp8_block_to_bf16(
    const uint8_t* __restrict__ W,
    const float* __restrict__ scales,
    uint16_t* __restrict__ out,
    int rows,
    int cols,
    int scale_cols)
{
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pairs = (rows * cols) >> 1;
    if (pair_idx >= total_pairs) return;
    int elem = pair_idx << 1;
    int r = elem / cols;
    int c = elem - r * cols;
    float sc = scales[(r >> 7) * scale_cols + (c >> 7)];
    uint16_t raw = *reinterpret_cast<const uint16_t*>(W + elem);
    float2 f = fp8x2_to_f32x2(raw);
    out[elem]     = f32_to_bf16(f.x * sc);
    out[elem + 1] = f32_to_bf16(f.y * sc);
}

__device__ __forceinline__ uint32_t scaled_fp8_pair_to_bf16(uint16_t raw, float scale) {
    float2 f = fp8x2_to_f32x2(raw);
    uint32_t lo = f32_to_bf16(f.x * scale);
    uint32_t hi = f32_to_bf16(f.y * scale);
    return lo | (hi << 16);
}

extern "C" __global__ void qwen35_dequant_fp8_block_to_bf16_vector(
    const uint8_t* __restrict__ W, const float* __restrict__ scales,
    uint16_t* __restrict__ out, int cols, int scale_cols)
{
    int row = blockIdx.y;
    int col = (blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (col >= cols) return;
    size_t offset = (size_t)row * cols + col;
    uint4 q = ld_cs_u4(reinterpret_cast<const uint4*>(W + offset));
    float scale = scales[(row >> 7) * scale_cols + (col >> 7)];
    uint4* dst = reinterpret_cast<uint4*>(out + offset);
    dst[0] = make_uint4(
        scaled_fp8_pair_to_bf16((uint16_t)q.x, scale),
        scaled_fp8_pair_to_bf16((uint16_t)(q.x >> 16), scale),
        scaled_fp8_pair_to_bf16((uint16_t)q.y, scale),
        scaled_fp8_pair_to_bf16((uint16_t)(q.y >> 16), scale));
    dst[1] = make_uint4(
        scaled_fp8_pair_to_bf16((uint16_t)q.z, scale),
        scaled_fp8_pair_to_bf16((uint16_t)(q.z >> 16), scale),
        scaled_fp8_pair_to_bf16((uint16_t)q.w, scale),
        scaled_fp8_pair_to_bf16((uint16_t)(q.w >> 16), scale));
}

// Build a 256-entry BF16 table for each 128x128 block scale, then
// stream the weight tile without repeating the conversions per element.
extern "C" __global__ void qwen35_dequant_fp8_block_to_bf16_table(
    const uint8_t* __restrict__ W, const float* __restrict__ scales,
    uint16_t* __restrict__ out, int rows, int cols, int scale_cols)
{
    __shared__ uint32_t values[256];
    int lane = threadIdx.x;
    int byte = lane * 2;
    float scale = scales[blockIdx.y * scale_cols + blockIdx.x];
    float2 f = fp8x2_to_f32x2((uint16_t)(byte | ((byte + 1) << 8)));
    values[byte] = f32_to_bf16(f.x * scale);
    values[byte + 1] = f32_to_bf16(f.y * scale);
    __syncthreads();

    int row = blockIdx.y * 128 + lane / 8;
    int col = blockIdx.x * 128 + (lane % 8) * 16;
    #pragma unroll 1
    for (int i = 0; i < 8 && row < rows; ++i, row += 16) {
        size_t offset = (size_t)row * cols + col;
        uint4 q = ld_cs_u4(reinterpret_cast<const uint4*>(W + offset));
        uint4* dst = reinterpret_cast<uint4*>(out + offset);
        uint32_t raw[4] = {q.x, q.y, q.z, q.w};
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            uint32_t packed[4];
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                uint32_t a = raw[j * 2 + k];
                packed[k * 2] = values[a & 255u] | (values[(a >> 8) & 255u] << 16);
                packed[k * 2 + 1] = values[(a >> 16) & 255u] | (values[a >> 24] << 16);
            }
            dst[j] = make_uint4(packed[0], packed[1], packed[2], packed[3]);
        }
    }
}

// Produce a 16-weight-row by 32-token tile. Four warps share the
// dequantized weights, so the BF16 intermediate never leaves the block.
extern "C" __global__ void qwen35_prefill_fp8_block(
    const uint8_t* __restrict__ W, const float* __restrict__ scales,
    const uint16_t* __restrict__ X, float* __restrict__ Y,
    int rows, int cols, int scale_cols, int tokens)
{
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int group = lane >> 2;
    int tid = lane & 3;
    int row_base = blockIdx.x * 16;
    int token_base = blockIdx.y * 32 + warp * 8;
    int load_row = threadIdx.x >> 3;
    int load_pair = (threadIdx.x & 7) * 4;
    int row = row_base + load_row;
    // Four extra words per row distribute the MMA loads across shared banks.
    __shared__ uint32_t tile[16][36];

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int kb = 0; kb < cols; kb += 64) {
        uint2 raw = make_uint2(0, 0);
        float scale = 1.0f;
        if (row < rows) {
            raw = *reinterpret_cast<const uint2*>(W + (size_t)row * cols + kb + 2 * load_pair);
            scale = scales[(row >> 7) * scale_cols + (kb >> 7)];
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t word = j < 2 ? raw.x : raw.y;
            tile[load_row][load_pair + j] =
                scaled_fp8_pair_to_bf16((uint16_t)(word >> ((j & 1) * 16)), scale);
        }
        __syncthreads();

        if (token_base < tokens) {
            int token = token_base + group;
            #pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                int pair = kt * 8 + tid;
                uint32_t a0 = tile[group][pair];
                uint32_t a1 = tile[group + 8][pair];
                uint32_t a2 = tile[group][pair + 4];
                uint32_t a3 = tile[group + 8][pair + 4];
                uint32_t b0 = 0, b1 = 0;
                if (token < tokens) {
                    const uint32_t* x = reinterpret_cast<const uint32_t*>(X + (size_t)token * cols + kb);
                    b0 = x[pair];
                    b1 = x[pair + 4];
                }
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    int r0 = row_base + group;
    int r1 = r0 + 8;
    int t0 = token_base + 2 * tid;
    int t1 = t0 + 1;
    if (r0 < rows) {
        if (t0 < tokens) Y[(size_t)t0 * rows + r0] = d0;
        if (t1 < tokens) Y[(size_t)t1 * rows + r0] = d1;
    }
    if (r1 < rows) {
        if (t0 < tokens) Y[(size_t)t0 * rows + r1] = d2;
        if (t1 < tokens) Y[(size_t)t1 * rows + r1] = d3;
    }
}

extern "C" __global__ void qwen35_dequant_fp8_tensor_to_bf16(
    const uint8_t* __restrict__ W,
    float scale,
    uint16_t* __restrict__ out,
    int total_elems)
{
    int pair_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_pairs = total_elems >> 1;
    if (pair_idx >= total_pairs) return;
    int elem = pair_idx << 1;
    uint16_t raw = *reinterpret_cast<const uint16_t*>(W + elem);
    float2 f = fp8x2_to_f32x2(raw);
    out[elem]     = f32_to_bf16(f.x * scale);
    out[elem + 1] = f32_to_bf16(f.y * scale);
}

extern "C" __global__ void qwen35_dequant_nvfp4_to_bf16(
    const uint8_t* __restrict__ W,
    const uint8_t* __restrict__ scales,
    float scale2,
    uint16_t* __restrict__ out,
    int rows,
    int cols)
{
    int byte_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_bytes = (rows * cols) >> 1;
    if (byte_idx >= total_bytes) return;
    int elem = byte_idx << 1;
    int r = elem / cols;
    int c = elem - r * cols;
    int scale_cols = cols >> 4;
    float2 sc = fp8x2_to_f32x2((uint16_t)scales[r * scale_cols + (c >> 4)]);
    float s = sc.x * (scale2 * 0.5f);
    uint8_t b = W[byte_idx];
    out[elem]     = f32_to_bf16(fp4_e2m1_decode_x2(b) * s);
    out[elem + 1] = f32_to_bf16(fp4_e2m1_decode_x2(b >> 4) * s);
}

// ---------- Embedding gather ----------

extern "C" __global__ void qwen35_embed_gather(
    const uint16_t* __restrict__ embed,
    const int* __restrict__ token_ids,
    float* __restrict__ out,
    int hidden,
    int batch)
{
    int b = blockIdx.y;
    if (b >= batch) return;
    int tok = token_ids[b];
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < hidden) {
        out[(size_t)b * hidden + idx] = bf16_to_f32(embed[(size_t)tok * hidden + idx]);
    }
}

// ---------- Gemma-style RMSNorm: x / sqrt(mean(x^2)+eps) * (1 + w) ----------

extern "C" __global__ void qwen35_rmsnorm_gemma(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ out,
    int hidden,
    float eps)
{
    int b = blockIdx.x;
    const float* xb = x + (size_t)b * hidden;
    float* ob = out + (size_t)b * hidden;

    float ss = 0.0f;
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        float v = xb[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    __shared__ float smem[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float val = (lane < (blockDim.x >> 5)) ? smem[lane] : 0.0f;
        val = warp_sum(val);
        if (lane == 0) smem[0] = rsqrtf(val / (float)hidden + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < hidden; i += blockDim.x) {
        ob[i] = xb[i] * inv * (1.0f + w[i]);
    }
}

extern "C" __global__ void qwen35_residual_add(
    float* __restrict__ x,
    const float* __restrict__ y,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) x[idx] += y[idx];
}

extern "C" __global__ void qwen35_swiglu_mul(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = silu_f32(gate[idx]) * up[idx];
    }
}

// ---------- B=1 Streaming GEMV Kernels (100% DRAM BW) ----------

extern "C" __global__ void qwen35_gemv_fp8_block_b1(
    const uint8_t* __restrict__ W, const float* __restrict__ scales,
    const float* __restrict__ X, float* __restrict__ Y,
    int rows, int cols, int scale_cols)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const float* s_row = scales + (size_t)(row >> 7) * scale_cols;
    const uint8_t* w_row = W + (size_t)row * cols;

    float acc = 0.0f;
    int cols16 = cols & ~15;
    for (int base = lane * 16; base < cols16; base += 512) {
        uint4 wv = ld_cs_u4(reinterpret_cast<const uint4*>(w_row + base));
        float sc = s_row[base >> 7];
        float p = 0.0f;
        uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float2 f0 = fp8x2_to_f32x2((uint16_t)(words[u] & 0xFFFFu));
            float2 f1 = fp8x2_to_f32x2((uint16_t)(words[u] >> 16));
            float4 xv = *reinterpret_cast<const float4*>(X + base + u * 4);
            p = fmaf(f0.x, xv.x, p);
            p = fmaf(f0.y, xv.y, p);
            p = fmaf(f1.x, xv.z, p);
            p = fmaf(f1.y, xv.w, p);
        }
        acc = fmaf(p, sc, acc);
    }
    for (int c = cols16 + lane; c < cols; c += 32) {
        float sc = s_row[c >> 7];
        float2 f = fp8x2_to_f32x2((uint16_t)w_row[c]);
        acc = fmaf(f.x * sc, X[c], acc);
    }
    float sum = warp_sum(acc);
    if (lane == 0) Y[row] = sum;
}

extern "C" __global__ void qwen35_gemv_fp8_tensor_b1(
    const uint8_t* __restrict__ W, float weight_scale,
    const float* __restrict__ X, float* __restrict__ Y,
    int rows, int cols)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const uint8_t* w_row = W + (size_t)row * cols;
    float acc = 0.0f;
    int cols16 = cols & ~15;
    for (int base = lane * 16; base < cols16; base += 512) {
        uint4 wv = ld_cs_u4(reinterpret_cast<const uint4*>(w_row + base));
        uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            float2 f0 = fp8x2_to_f32x2((uint16_t)(words[u] & 0xFFFFu));
            float2 f1 = fp8x2_to_f32x2((uint16_t)(words[u] >> 16));
            float4 xv = *reinterpret_cast<const float4*>(X + base + u * 4);
            acc = fmaf(f0.x, xv.x, acc);
            acc = fmaf(f0.y, xv.y, acc);
            acc = fmaf(f1.x, xv.z, acc);
            acc = fmaf(f1.y, xv.w, acc);
        }
    }
    for (int c = cols16 + lane; c < cols; c += 32) {
        float2 f = fp8x2_to_f32x2((uint16_t)w_row[c]);
        acc = fmaf(f.x, X[c], acc);
    }
    float sum = warp_sum(acc) * weight_scale;
    if (lane == 0) Y[row] = sum;
}

extern "C" __global__ void qwen35_gemv_nvfp4_b1(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ scales,
    float scale2, const float* __restrict__ X, float* __restrict__ Y,
    int rows, int cols)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const uint8_t* w_row = W + (size_t)row * (cols >> 1);
    const uint8_t* s_row = scales + (size_t)row * (cols >> 4);

    float acc = 0.0f;
    int cols32 = cols & ~31;
    for (int base = lane * 32; base < cols32; base += 1024) {
        uint4 wv = ld_cs_u4(reinterpret_cast<const uint4*>(w_row + (base >> 1)));
        int g0 = base >> 4;
        float2 sc = fp8x2_to_f32x2((uint16_t)s_row[g0] | ((uint16_t)s_row[g0 + 1] << 8));

        float p0 = 0.0f;
        uint32_t g0_words[2] = {wv.x, wv.y};
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t word = g0_words[u];
            int c0 = base + u * 8;
            float4 xa = *reinterpret_cast<const float4*>(X + c0);
            float4 xb = *reinterpret_cast<const float4*>(X + c0 + 4);
            p0 = fmaf(fp4_e2m1_decode_x2(word),       xa.x, p0);
            p0 = fmaf(fp4_e2m1_decode_x2(word >> 4),  xa.y, p0);
            p0 = fmaf(fp4_e2m1_decode_x2(word >> 8),  xa.z, p0);
            p0 = fmaf(fp4_e2m1_decode_x2(word >> 12), xa.w, p0);
            p0 = fmaf(fp4_e2m1_decode_x2(word >> 16), xb.x, p0);
            p0 = fmaf(fp4_e2m1_decode_x2(word >> 20), xb.y, p0);
            p0 = fmaf(fp4_e2m1_decode_x2(word >> 24), xb.z, p0);
            p0 = fmaf(fp4_e2m1_decode_x2(word >> 28), xb.w, p0);
        }
        acc = fmaf(p0, sc.x, acc);

        float p1 = 0.0f;
        uint32_t g1_words[2] = {wv.z, wv.w};
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            uint32_t word = g1_words[u];
            int c0 = base + 16 + u * 8;
            float4 xa = *reinterpret_cast<const float4*>(X + c0);
            float4 xb = *reinterpret_cast<const float4*>(X + c0 + 4);
            p1 = fmaf(fp4_e2m1_decode_x2(word),       xa.x, p1);
            p1 = fmaf(fp4_e2m1_decode_x2(word >> 4),  xa.y, p1);
            p1 = fmaf(fp4_e2m1_decode_x2(word >> 8),  xa.z, p1);
            p1 = fmaf(fp4_e2m1_decode_x2(word >> 12), xa.w, p1);
            p1 = fmaf(fp4_e2m1_decode_x2(word >> 16), xb.x, p1);
            p1 = fmaf(fp4_e2m1_decode_x2(word >> 20), xb.y, p1);
            p1 = fmaf(fp4_e2m1_decode_x2(word >> 24), xb.z, p1);
            p1 = fmaf(fp4_e2m1_decode_x2(word >> 28), xb.w, p1);
        }
        acc = fmaf(p1, sc.y, acc);
    }
    for (int c = cols32 + lane * 2; c < cols; c += 64) {
        uint8_t byte_val = w_row[c >> 1];
        float2 sc = fp8x2_to_f32x2((uint16_t)s_row[c >> 4]);
        acc = fmaf(fp4_e2m1_decode_x2(byte_val) * sc.x, X[c], acc);
        if (c + 1 < cols) acc = fmaf(fp4_e2m1_decode_x2(byte_val >> 4) * sc.x, X[c + 1], acc);
    }
    float sum = warp_sum(acc) * (scale2 * 0.5f);
    if (lane == 0) Y[row] = sum;
}

extern "C" __global__ void qwen35_gemv_bf16_b1(
    const uint16_t* __restrict__ W,
    const float* __restrict__ X, float* __restrict__ Y,
    int rows, int cols)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * 4 + warp;
    if (row >= rows) return;

    const uint16_t* w_row = W + (size_t)row * cols;
    float acc = 0.0f;
    int cols8 = cols & ~7;
    for (int base = lane * 8; base < cols8; base += 256) {
        uint4 wv = ld_cs_u4(reinterpret_cast<const uint4*>(w_row + base));
        float4 xa = *reinterpret_cast<const float4*>(X + base);
        float4 xb = *reinterpret_cast<const float4*>(X + base + 4);
        acc = fmaf(__uint_as_float((wv.x & 0xFFFFu) << 16), xa.x, acc);
        acc = fmaf(__uint_as_float(wv.x & 0xFFFF0000u),     xa.y, acc);
        acc = fmaf(__uint_as_float((wv.y & 0xFFFFu) << 16), xa.z, acc);
        acc = fmaf(__uint_as_float(wv.y & 0xFFFF0000u),     xa.w, acc);
        acc = fmaf(__uint_as_float((wv.z & 0xFFFFu) << 16), xb.x, acc);
        acc = fmaf(__uint_as_float(wv.z & 0xFFFF0000u),     xb.y, acc);
        acc = fmaf(__uint_as_float((wv.w & 0xFFFFu) << 16), xb.z, acc);
        acc = fmaf(__uint_as_float(wv.w & 0xFFFF0000u),     xb.w, acc);
    }
    for (int c = cols8 + lane; c < cols; c += 32) {
        acc = fmaf(bf16_to_f32(w_row[c]), X[c], acc);
    }
    float sum = warp_sum(acc);
    if (lane == 0) Y[row] = sum;
}

// ---------- B=2..8 Tensor-Core MMA (m16n8k16) Batched GEMV Kernels ----------
// 2 warps/block (64 threads) = 32 output rows/block (16 rows/warp x 8 batch cols).
// Each 16x128 weight tile is staged into per-warp shared memory via 100%
// coalesced ld.global.cs.v4.u32 loads (0 wasted DRAM sector bytes), synced
// with __syncwarp(), then consumed by warp m16n8k16 Tensor-Core MMAs.

extern "C" __global__ void qwen35_gemv_fp8_block_b8(
    const uint8_t* __restrict__ W, const float* __restrict__ scales,
    const uint16_t* __restrict__ X_f16, float* __restrict__ Y,
    int rows, int cols, int scale_cols, int batch)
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
        }
        __syncwarp();
        d0 = fmaf(blk0, sc, d0);
        d1 = fmaf(blk1, sc, d1);
        d2 = fmaf(blk2, sc, d2);
        d3 = fmaf(blk3, sc, d3);
    }

    int r0 = row_base + group_id;
    int r1 = r0 + 8;
    int b0_idx = tid << 1;
    int b1_idx = b0_idx + 1;
    if (r0 < rows) {
        if (b0_idx < batch) Y[(size_t)b0_idx * rows + r0] = d0;
        if (b1_idx < batch) Y[(size_t)b1_idx * rows + r0] = d1;
    }
    if (r1 < rows) {
        if (b0_idx < batch) Y[(size_t)b0_idx * rows + r1] = d2;
        if (b1_idx < batch) Y[(size_t)b1_idx * rows + r1] = d3;
    }
}

extern "C" __global__ void qwen35_gemv_fp8_tensor_b8(
    const uint8_t* __restrict__ W, float weight_scale,
    const uint16_t* __restrict__ X_f16, float* __restrict__ Y,
    int rows, int cols, int batch)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;

    int row_base = (blockIdx.x * 2 + warp) * 16;
    if (row_base >= rows) return;

    __shared__ uint4 smem_w[2][16][8]; // 4 KB
    uint8_t* sw = reinterpret_cast<uint8_t*>(smem_w[warp]);

    int lr = lane >> 3;
    int lc = (lane & 7) << 4;
    const uint16_t* x_row = X_f16 + (size_t)group_id * cols;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int k_blk = 0; k_blk < cols; k_blk += 128) {
        #pragma unroll
        for (int r_off = 0; r_off < 16; r_off += 4) {
            int gr = row_base + r_off + lr;
            uint4 v = (gr < rows) ? ld_cs_u4(reinterpret_cast<const uint4*>(W + (size_t)gr * cols + k_blk + lc))
                                  : make_uint4(0u, 0u, 0u, 0u);
            smem_w[warp][r_off + lr][lane & 7] = v;
        }
        __syncwarp();

        const uint8_t* sw0 = sw + group_id * 128;
        const uint8_t* sw1 = sw + (group_id + 8) * 128;
        #pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            int k_local = (kt << 4) + (tid << 1);
            int c0 = k_blk + k_local;
            uint32_t a0 = fp8x2_to_f16x2(*reinterpret_cast<const uint16_t*>(sw0 + k_local));
            uint32_t a1 = fp8x2_to_f16x2(*reinterpret_cast<const uint16_t*>(sw1 + k_local));
            uint32_t a2 = fp8x2_to_f16x2(*reinterpret_cast<const uint16_t*>(sw0 + k_local + 8));
            uint32_t a3 = fp8x2_to_f16x2(*reinterpret_cast<const uint16_t*>(sw1 + k_local + 8));
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_row + c0);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_row + c0 + 8);
            mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
        __syncwarp();
    }

    int r0 = row_base + group_id;
    int r1 = r0 + 8;
    int b0_idx = tid << 1;
    int b1_idx = b0_idx + 1;
    if (r0 < rows) {
        if (b0_idx < batch) Y[(size_t)b0_idx * rows + r0] = d0 * weight_scale;
        if (b1_idx < batch) Y[(size_t)b1_idx * rows + r0] = d1 * weight_scale;
    }
    if (r1 < rows) {
        if (b0_idx < batch) Y[(size_t)b0_idx * rows + r1] = d2 * weight_scale;
        if (b1_idx < batch) Y[(size_t)b1_idx * rows + r1] = d3 * weight_scale;
    }
}

// Widen both E2M1 nibbles, retaining the doubled-weight convention used
// by the other NVFP4 decode path. Doubling is exact for every E2M1 value.
__device__ __forceinline__ uint32_t nvfp4_b8_weight(uint8_t byte_val) {
#if defined(__CUDA_ARCH_FEAT_SM100_ALL) || defined(__CUDA_ARCH_FEAT_SM103_ALL) || defined(__CUDA_ARCH_FEAT_SM110_ALL) || defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) || (defined(__CUDA_ARCH_FAMILY_SPECIFIC__) && (__CUDA_ARCH__ >= 1000))
    uint32_t out;
    asm("{\n.reg .b8 q;\n"
        "cvt.u8.u32 q, %1;\n"
        "cvt.rn.f16x2.e2m1x2 %0, q;\n"
        "mul.rn.f16x2 %0, %0, %2;\n}"
        : "=r"(out) : "r"((uint32_t)byte_val), "r"(0x40004000u));
    return out;
#else
    return fp4x2_to_f16x2_x2(byte_val);
#endif
}

extern "C" __global__ void qwen35_gemv_nvfp4_b8(
    const uint8_t* __restrict__ W, const uint8_t* __restrict__ scales,
    float scale2, const uint16_t* __restrict__ X_f16, float* __restrict__ Y,
    int rows, int cols, int batch)
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;

    int row_base = (blockIdx.x * 2 + warp) * 16;
    if (row_base >= rows) return;

    // The 80-byte stride separates the eight MMA lane groups across banks.
    constexpr int row_vectors = 5;
    constexpr int row_bytes = row_vectors * sizeof(uint4);
    __shared__ uint4 smem_w[2][16][row_vectors];
    __shared__ uint8_t smem_s[2][16][8]; // 2 warps * 16 rows * 8B  = 256 B
    uint8_t* sw = reinterpret_cast<uint8_t*>(smem_w[warp]);

    int packed_cols = cols >> 1;
    int scale_cols = cols >> 4;
    int lr = lane >> 2;        // 0..7 (8 rows per step)
    int lc = (lane & 3) << 4;  // 0,16,32,48 (64 contiguous packed bytes/row)
    const uint16_t* x_row = X_f16 + (size_t)group_id * cols;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int g_blk = 0; g_blk < scale_cols; g_blk += 8) {
        int packed_blk = g_blk << 3; // * 8 bytes per group of 16

        // 100% coalesced load of 16x64 packed NVFP4 bytes (only 2 ld_cs_u4/lane!).
        #pragma unroll
        for (int r_off = 0; r_off < 16; r_off += 8) {
            int gr = row_base + r_off + lr;
            uint4 v = (gr < rows) ? ld_cs_u4(reinterpret_cast<const uint4*>(W + (size_t)gr * packed_cols + packed_blk + lc))
                                  : make_uint4(0u, 0u, 0u, 0u);
            smem_w[warp][r_off + lr][lane & 3] = v;
        }
        // Coalesced load of 16x8 F8_E4M3 group scales (16 lanes x 8B each).
        if (lane < 16) {
            int gr = row_base + lane;
            uint2 sv = (gr < rows) ? *reinterpret_cast<const uint2*>(scales + (size_t)gr * scale_cols + g_blk)
                                   : make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(smem_s[warp][lane]) = sv;
        }
        __syncwarp();

        const uint8_t* sw0 = sw + group_id * row_bytes;
        const uint8_t* sw1 = sw + (group_id + 8) * row_bytes;
        int k_blk = g_blk << 4;
        #pragma unroll
        for (int gt = 0; gt < 8; ++gt) {
            uint16_t s_pair = (uint16_t)smem_s[warp][group_id][gt] | ((uint16_t)smem_s[warp][group_id + 8][gt] << 8);
            float2 sc = fp8x2_to_f32x2(s_pair);

            int p_local = (gt << 3) + tid;
            uint32_t a0 = nvfp4_b8_weight(sw0[p_local]);
            uint32_t a1 = nvfp4_b8_weight(sw1[p_local]);
            uint32_t a2 = nvfp4_b8_weight(sw0[p_local + 4]);
            uint32_t a3 = nvfp4_b8_weight(sw1[p_local + 4]);

            int c0 = k_blk + (gt << 4) + (tid << 1);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_row + c0);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_row + c0 + 8);

            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            mma_m16n8k16_f32_f16(g0, g1, g2, g3, a0, a1, a2, a3, b0, b1);
            d0 = fmaf(g0, sc.x, d0);
            d1 = fmaf(g1, sc.x, d1);
            d2 = fmaf(g2, sc.y, d2);
            d3 = fmaf(g3, sc.y, d3);
        }
        __syncwarp();
    }

    float final_scale = scale2 * 0.5f;
    int r0 = row_base + group_id;
    int r1 = r0 + 8;
    int b0_idx = tid << 1;
    int b1_idx = b0_idx + 1;
    if (r0 < rows) {
        if (b0_idx < batch) Y[(size_t)b0_idx * rows + r0] = d0 * final_scale;
        if (b1_idx < batch) Y[(size_t)b1_idx * rows + r0] = d1 * final_scale;
    }
    if (r1 < rows) {
        if (b0_idx < batch) Y[(size_t)b0_idx * rows + r1] = d2 * final_scale;
        if (b1_idx < batch) Y[(size_t)b1_idx * rows + r1] = d3 * final_scale;
    }
}

template<bool NativeBF16>
__device__ __forceinline__ void gemv_bf16_b8(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ X, float* __restrict__ Y,
    int rows, int cols, int batch, uint4 (&smem_w)[2][16][8])
{
    int warp = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int group_id = lane >> 2;
    int tid = lane & 3;

    int row_base = (blockIdx.x * 2 + warp) * 16;
    if (row_base >= rows) return;

    uint16_t* sw = reinterpret_cast<uint16_t*>(smem_w[warp]);

    int lr = lane >> 3;
    int lc = (lane & 7) << 3; // 0,8,...,56 BF16 elements (16B each)
    // Unused MMA columns can read row zero when X has no padding.
    int x_idx = NativeBF16 && group_id >= batch ? 0 : group_id;
    const uint16_t* x_row = X + (size_t)x_idx * cols;

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int k_blk = 0; k_blk < cols; k_blk += 64) {
        #pragma unroll
        for (int r_off = 0; r_off < 16; r_off += 4) {
            int gr = row_base + r_off + lr;
            uint4 v = (gr < rows) ? ld_cs_u4(reinterpret_cast<const uint4*>(W + (size_t)gr * cols + k_blk + lc))
                                  : make_uint4(0u, 0u, 0u, 0u);
            smem_w[warp][r_off + lr][lane & 7] = v;
        }
        __syncwarp();

        const uint16_t* sw0 = sw + group_id * 64;
        const uint16_t* sw1 = sw + (group_id + 8) * 64;
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            int k_local = (kt << 4) + (tid << 1);
            int c0 = k_blk + k_local;
            uint32_t raw0 = *reinterpret_cast<const uint32_t*>(sw0 + k_local);
            uint32_t raw1 = *reinterpret_cast<const uint32_t*>(sw1 + k_local);
            uint32_t raw2 = *reinterpret_cast<const uint32_t*>(sw0 + k_local + 8);
            uint32_t raw3 = *reinterpret_cast<const uint32_t*>(sw1 + k_local + 8);
            uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_row + c0);
            uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_row + c0 + 8);
            if (NativeBF16) {
                mma_m16n8k16_f32_bf16(d0, d1, d2, d3, raw0, raw1, raw2, raw3, b0, b1);
            } else {
                uint32_t a0 = f32x2_to_f16x2(__uint_as_float((raw0 & 0xFFFFu) << 16), __uint_as_float(raw0 & 0xFFFF0000u));
                uint32_t a1 = f32x2_to_f16x2(__uint_as_float((raw1 & 0xFFFFu) << 16), __uint_as_float(raw1 & 0xFFFF0000u));
                uint32_t a2 = f32x2_to_f16x2(__uint_as_float((raw2 & 0xFFFFu) << 16), __uint_as_float(raw2 & 0xFFFF0000u));
                uint32_t a3 = f32x2_to_f16x2(__uint_as_float((raw3 & 0xFFFFu) << 16), __uint_as_float(raw3 & 0xFFFF0000u));
                mma_m16n8k16_f32_f16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncwarp();
    }

    int r0 = row_base + group_id;
    int r1 = r0 + 8;
    int b0_idx = tid << 1;
    int b1_idx = b0_idx + 1;
    if (r0 < rows) {
        if (b0_idx < batch) Y[(size_t)b0_idx * rows + r0] = d0;
        if (b1_idx < batch) Y[(size_t)b1_idx * rows + r0] = d1;
    }
    if (r1 < rows) {
        if (b0_idx < batch) Y[(size_t)b0_idx * rows + r1] = d2;
        if (b1_idx < batch) Y[(size_t)b1_idx * rows + r1] = d3;
    }
}

extern "C" __global__ void qwen35_gemv_bf16_b8(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ X_bf16, float* __restrict__ Y,
    int rows, int cols, int batch)
{
    __shared__ uint4 smem_w[2][16][8];
    gemv_bf16_b8<true>(W, X_bf16, Y, rows, cols, batch, smem_w);
}

extern "C" __global__ void qwen35_gemv_bf16_f16_b8(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ X_f16, float* __restrict__ Y,
    int rows, int cols, int batch)
{
    __shared__ uint4 smem_w[2][16][8];
    gemv_bf16_b8<false>(W, X_f16, Y, rows, cols, batch, smem_w);
}

// Small projections need more blocks than a 32-row MMA tile gives them.
// Use one block per output row, with one warp per batch entry. Keep the
// F16 operands used by the batched MMA path and reduce each dot in FP32.
__device__ __forceinline__ float2 bf16_pair_as_f16_f32(uint32_t w)
{
    uint32_t w16 = f32x2_to_f16x2(
        __uint_as_float(w << 16), __uint_as_float(w & 0xFFFF0000u));
    float2 out;
    asm("cvt.f32.f16 %0, %1;" : "=f"(out.x) : "h"((uint16_t)w16));
    asm("cvt.f32.f16 %0, %1;" : "=f"(out.y) : "h"((uint16_t)(w16 >> 16)));
    return out;
}

template <bool Pair>
__device__ __forceinline__ void gemv_bf16_f16_small(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ W2,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y, float* __restrict__ Y2,
    int rows, int cols)
{
    int row = blockIdx.x;
    int batch = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    size_t weight_offset = (size_t)row * cols;
    const uint16_t* x_row = X + (size_t)batch * cols;
    float acc0 = 0.0f, acc1 = 0.0f;
    float acc2 = 0.0f, acc3 = 0.0f;
    for (int c = lane * 2; c < cols; c += 64) {
        uint32_t x = *reinterpret_cast<const uint32_t*>(x_row + c);
        float x0, x1;
        asm("cvt.f32.f16 %0, %1;" : "=f"(x0) : "h"((uint16_t)x));
        asm("cvt.f32.f16 %0, %1;" : "=f"(x1) : "h"((uint16_t)(x >> 16)));
        float2 w = bf16_pair_as_f16_f32(
            *reinterpret_cast<const uint32_t*>(W + weight_offset + c));
        acc0 = fmaf(w.x, x0, acc0);
        acc1 = fmaf(w.y, x1, acc1);
        if (Pair) {
            float2 w2 = bf16_pair_as_f16_f32(
                *reinterpret_cast<const uint32_t*>(W2 + weight_offset + c));
            acc2 = fmaf(w2.x, x0, acc2);
            acc3 = fmaf(w2.y, x1, acc3);
        }
    }
    size_t out = (size_t)batch * rows + row;
    float sum = warp_sum(acc0 + acc1);
    if (lane == 0) Y[out] = sum;
    if (Pair) {
        float sum2 = warp_sum(acc2 + acc3);
        if (lane == 0) Y2[out] = sum2;
    }
}

extern "C" __global__ void qwen35_gemv_bf16_f16_small(
    const uint16_t* __restrict__ W,
    const uint16_t* __restrict__ X, float* __restrict__ Y,
    int rows, int cols)
{
    gemv_bf16_f16_small<false>(W, nullptr, X, Y, nullptr, rows, cols);
}

extern "C" __global__ void qwen35_gemv_bf16_f16_small_pair(
    const uint16_t* __restrict__ W, const uint16_t* __restrict__ W2,
    const uint16_t* __restrict__ X,
    float* __restrict__ Y, float* __restrict__ Y2,
    int rows, int cols)
{
    gemv_bf16_f16_small<true>(W, W2, X, Y, Y2, rows, cols);
}

// ---------- Fused Gated DeltaNet: decode (1 token/slot) + prefill (M tokens/slot) ----------

extern "C" __global__ void qwen35_gdn_conv1d_silu(
    float* __restrict__ qkv,
    float* __restrict__ conv_state,
    const float* __restrict__ conv_w,
    const int* __restrict__ slot_ids,
    int num_lin_layers,
    int lin_layer_idx,
    int conv_dim,
    int batch)
{
    int b = blockIdx.y;
    if (b >= batch) return;
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    int slot = slot_ids[b];
    size_t st_base = (((size_t)slot * num_lin_layers + lin_layer_idx) * conv_dim + c) * 3;
    float s0 = conv_state[st_base + 0];
    float s1 = conv_state[st_base + 1];
    float s2 = conv_state[st_base + 2];
    float x  = qkv[(size_t)b * conv_dim + c];

    const float* w = conv_w + (size_t)c * 4;
    float acc = w[0] * s0 + w[1] * s1 + w[2] * s2 + w[3] * x;

    conv_state[st_base + 0] = s1;
    conv_state[st_base + 1] = s2;
    conv_state[st_base + 2] = x;

    qkv[(size_t)b * conv_dim + c] = silu_f32(acc);
}

extern "C" __global__ void qwen35_gdn_conv1d_silu_prefill(
    float* __restrict__ qkv,           // [M, conv_dim], updated in-place
    float* __restrict__ conv_state,    // [max_slots, num_lin_layers, conv_dim, 3]
    const float* __restrict__ conv_w,  // [conv_dim, 4]
    int slot,
    int num_lin_layers,
    int lin_layer_idx,
    int conv_dim,
    int M)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;

    size_t st_base = (((size_t)slot * num_lin_layers + lin_layer_idx) * conv_dim + c) * 3;
    float s0 = conv_state[st_base + 0];
    float s1 = conv_state[st_base + 1];
    float s2 = conv_state[st_base + 2];

    const float* w = conv_w + (size_t)c * 4;
    float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];

    for (int t = 0; t < M; ++t) {
        size_t off = (size_t)t * conv_dim + c;
        float x = qkv[off];
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        s0 = s1;
        s1 = s2;
        s2 = x;
        qkv[off] = silu_f32(acc);
    }

    conv_state[st_base + 0] = s0;
    conv_state[st_base + 1] = s1;
    conv_state[st_base + 2] = s2;
}

// Update one value channel. Both passes visit the key channels in order.
#ifdef QWEN35_GDN_STATE_BF16
typedef uint32_t gdn_state_t;
static constexpr int gdn_state_words = 64 * 128;

__device__ __forceinline__ float gdn_recurrence_step(
    gdn_state_t* S, const float* k, const float* q,
    int j, float v, float decay, float beta)
{
    // Pack two adjacent key channels per word, with the value channel as
    // the contiguous axis. A warp loads and stores a coalesced 128B row.
    float kv_mem = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 64; ++i) {
        uint32_t pair = S[i * 128 + j];
        float lo = bf16_to_f32(static_cast<uint16_t>(pair));
        float hi = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
        kv_mem = fmaf(lo * decay, k[2*i], kv_mem);
        kv_mem = fmaf(hi * decay, k[2*i + 1], kv_mem);
    }
    float delta = (v - kv_mem) * beta;

    float out = 0.0f;
    #pragma unroll 4
    for (int i = 0; i < 64; ++i) {
        uint32_t pair = S[i * 128 + j];
        float lo = bf16_to_f32(static_cast<uint16_t>(pair));
        float hi = bf16_to_f32(static_cast<uint16_t>(pair >> 16));
        lo = fmaf(k[2*i], delta, lo * decay);
        hi = fmaf(k[2*i + 1], delta, hi * decay);
        // The output uses the FP32 update. Round only the saved state.
        out = fmaf(lo, q[2*i], out);
        out = fmaf(hi, q[2*i + 1], out);
        uint32_t packed;
        asm("cvt.rn.bf16x2.f32 %0, %1, %2;" : "=r"(packed) : "f"(hi), "f"(lo));
        S[i * 128 + j] = packed;
    }
    return out;
}
#else
typedef float gdn_state_t;
static constexpr int gdn_state_words = 128 * 128;

__device__ __forceinline__ float gdn_recurrence_step(
    gdn_state_t* S, const float* k, const float* q,
    int j, float v, float decay, float beta)
{
    float kv_mem = 0.0f;
    for (int i = 0; i < 128; ++i) {
        kv_mem = fmaf(S[i * 128 + j] * decay, k[i], kv_mem);
    }
    float delta = (v - kv_mem) * beta;

    float out = 0.0f;
    for (int i = 0; i < 128; ++i) {
        float next = fmaf(k[i], delta, S[i * 128 + j] * decay);
        S[i * 128 + j] = next;
        out = fmaf(next, q[i], out);
    }
    return out;
}
#endif

extern "C" __global__ void qwen35_gdn_recurrence_norm(
    const float* __restrict__ qkv,
    const float* __restrict__ z,
    const float* __restrict__ a_in,
    const float* __restrict__ b_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ norm_w,
    gdn_state_t* __restrict__ ssm_state,
    float* __restrict__ out,
    const int* __restrict__ slot_ids,
    int num_lin_layers,
    int lin_layer_idx,
    int num_k_heads,
    int num_v_heads,
    float rms_eps)
{
    int vh = blockIdx.x;
    int b  = blockIdx.y;
    int j  = threadIdx.x;

    int v_per_k = num_v_heads / num_k_heads;
    int kh = vh / v_per_k;
    int key_dim = num_k_heads * 128;
    int val_dim = num_v_heads * 128;
    int conv_dim = 2 * key_dim + val_dim;

    const float* qkv_b = qkv + (size_t)b * conv_dim;
    float qj = qkv_b[kh * 128 + j];
    float kj = qkv_b[key_dim + kh * 128 + j];
    float vj = qkv_b[2 * key_dim + vh * 128 + j];

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];
    // Keep the q scale valid while other warps publish k partial sums.
    __shared__ float s_q_scale;

    int lane = j & 31;
    int warp = j >> 5;

    float q_ss = warp_sum(qj * qj);
    if (lane == 0) s_red[warp] = q_ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_q_scale = rsqrtf(tot + 1e-6f) * 0.08838834764831845f;
    }
    __syncthreads();
    s_q[j] = qj * s_q_scale;

    float k_ss = warp_sum(kj * kj);
    if (lane == 0) s_red[warp] = k_ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot + 1e-6f);
    }
    __syncthreads();
    s_k[j] = kj * s_red[0];
    __syncthreads();

    float a_val = a_in[(size_t)b * num_v_heads + vh];
    float b_val = b_in[(size_t)b * num_v_heads + vh];
    float g = -expf(A_log[vh]) * softplus_f32(a_val + dt_bias[vh]);
    float decay = expf(g);
    float beta = sigmoid_f32(b_val);

    int slot = slot_ids[b];
    size_t head = ((size_t)slot * num_lin_layers + lin_layer_idx) * num_v_heads + vh;
    gdn_state_t* S = ssm_state + head * gdn_state_words;
    float out_j = gdn_recurrence_step(S, s_k, s_q, j, vj, decay, beta);

    float o_ss = warp_sum(out_j * out_j);
    if (lane == 0) s_red[warp] = o_ss;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 4) ? s_red[lane] : 0.0f;
        tot = warp_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + rms_eps);
    }
    __syncthreads();

    float zj = z[(size_t)b * val_dim + vh * 128 + j];
    out[(size_t)b * val_dim + vh * 128 + j] = out_j * s_red[0] * norm_w[j] * silu_f32(zj);
}

// Multi-token prefill recurrence for one slot: Grid (num_v_heads), Block (128).
extern "C" __global__ void qwen35_gdn_recurrence_norm_prefill(
    const float* __restrict__ qkv,      // [M, conv_dim]
    const float* __restrict__ z,        // [M, val_dim]
    const float* __restrict__ a_in,     // [M, num_v_heads]
    const float* __restrict__ b_in,     // [M, num_v_heads]
    const float* __restrict__ A_log,    // [num_v_heads]
    const float* __restrict__ dt_bias,  // [num_v_heads]
    const float* __restrict__ norm_w,   // [128]
    gdn_state_t* __restrict__ ssm_state, // [max_slots, num_lin_layers, num_v_heads, gdn_state_words]
    float* __restrict__ out,            // [M, val_dim]
    int slot,
    int num_lin_layers,
    int lin_layer_idx,
    int num_k_heads,
    int num_v_heads,
    float rms_eps,
    int M)
{
    int vh = blockIdx.x;
    int j  = threadIdx.x;

    int v_per_k = num_v_heads / num_k_heads;
    int kh = vh / v_per_k;
    int key_dim = num_k_heads * 128;
    int val_dim = num_v_heads * 128;
    int conv_dim = 2 * key_dim + val_dim;

    __shared__ float s_q[128];
    __shared__ float s_k[128];
    __shared__ float s_red[4];
    // Keep the q scale valid while other warps publish k partial sums.
    __shared__ float s_q_scale;

    int lane = j & 31;
    int warp = j >> 5;
    float neg_exp_A = -expf(A_log[vh]);
    float dt_b = dt_bias[vh];
    float nw = norm_w[j];

    size_t head = ((size_t)slot * num_lin_layers + lin_layer_idx) * num_v_heads + vh;
    gdn_state_t* S = ssm_state + head * gdn_state_words;

    for (int t = 0; t < M; ++t) {
        const float* qkv_t = qkv + (size_t)t * conv_dim;
        float qj = qkv_t[kh * 128 + j];
        float kj = qkv_t[key_dim + kh * 128 + j];
        float vj = qkv_t[2 * key_dim + vh * 128 + j];

        float q_ss = warp_sum(qj * qj);
        if (lane == 0) s_red[warp] = q_ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) s_q_scale = rsqrtf(tot + 1e-6f) * 0.08838834764831845f;
        }
        __syncthreads();
        s_q[j] = qj * s_q_scale;

        float k_ss = warp_sum(kj * kj);
        if (lane == 0) s_red[warp] = k_ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot + 1e-6f);
        }
        __syncthreads();
        s_k[j] = kj * s_red[0];
        __syncthreads();

        float a_val = a_in[(size_t)t * num_v_heads + vh];
        float b_val = b_in[(size_t)t * num_v_heads + vh];
        float decay = expf(neg_exp_A * softplus_f32(a_val + dt_b));
        float beta = sigmoid_f32(b_val);

        float out_j = gdn_recurrence_step(S, s_k, s_q, j, vj, decay, beta);

        float o_ss = warp_sum(out_j * out_j);
        if (lane == 0) s_red[warp] = o_ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + rms_eps);
        }
        __syncthreads();

        float zj = z[(size_t)t * val_dim + vh * 128 + j];
        out[(size_t)t * val_dim + vh * 128 + j] = out_j * s_red[0] * nw * silu_f32(zj);
        __syncthreads();
    }
}

// ---------- Full Attention: Decode + Batched Causal Prefill ----------

extern "C" __global__ void qwen35_attn_qk_norm_rope_kv(
    const float* __restrict__ q_proj_out,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    const int* __restrict__ slot_ids,
    const int* __restrict__ pos_ids,
    int num_q_heads,
    int num_kv_heads,
    int num_full_layers,
    int full_layer_idx,
    int max_seq,
    int rotary_dim,
    float rope_theta,
    float rms_eps)
{
    int blk = blockIdx.x;
    int b   = blockIdx.y;
    int d   = threadIdx.x;

    __shared__ float s_vec[256];
    __shared__ float s_red[8];

    int lane = d & 31;
    int warp = d >> 5;
    int pos  = pos_ids[b];
    int half_rot = rotary_dim >> 1;

    if (blk < num_q_heads) {
        int h = blk;
        size_t src_off = ((size_t)b * num_q_heads + h) * 512;
        float qv = q_proj_out[src_off + d];
        float gv = q_proj_out[src_off + 256 + d];
        gate_out[((size_t)b * num_q_heads + h) * 256 + d] = gv;

        float ss = warp_sum(qv * qv);
        if (lane == 0) s_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + rms_eps);
        }
        __syncthreads();
        s_vec[d] = qv * s_red[0] * (1.0f + q_norm_w[d]);
        __syncthreads();

        float res = s_vec[d];
        if (d < rotary_dim) {
            int p = (d < half_rot) ? d : (d - half_rot);
            float inv_freq = powf(rope_theta, -float(2 * p) / float(rotary_dim));
            float ang = float(pos) * inv_freq;
            float cs, sn;
            __sincosf(ang, &sn, &cs);
            res = (d < half_rot) ? (s_vec[d] * cs - s_vec[d + half_rot] * sn)
                                 : (s_vec[d] * cs + s_vec[d - half_rot] * sn);
        }
        q_out[((size_t)b * num_q_heads + h) * 256 + d] = res;
    } else {
        int kvh = blk - num_q_heads;
        float kv = k_in[((size_t)b * num_kv_heads + kvh) * 256 + d];
        float vv = v_in[((size_t)b * num_kv_heads + kvh) * 256 + d];

        float ss = warp_sum(kv * kv);
        if (lane == 0) s_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + rms_eps);
        }
        __syncthreads();
        s_vec[d] = kv * s_red[0] * (1.0f + k_norm_w[d]);
        __syncthreads();

        float res = s_vec[d];
        if (d < rotary_dim) {
            int p = (d < half_rot) ? d : (d - half_rot);
            float inv_freq = powf(rope_theta, -float(2 * p) / float(rotary_dim));
            float ang = float(pos) * inv_freq;
            float cs, sn;
            __sincosf(ang, &sn, &cs);
            res = (d < half_rot) ? (s_vec[d] * cs - s_vec[d + half_rot] * sn)
                                 : (s_vec[d] * cs + s_vec[d - half_rot] * sn);
        }
        int slot = slot_ids[b];
        size_t dst_off = (((((size_t)slot * num_full_layers + full_layer_idx) * max_seq + pos) * num_kv_heads + kvh) * 256) + d;
        k_cache[dst_off] = f32_to_bf16(res);
        v_cache[dst_off] = f32_to_bf16(vv);
    }
}

extern "C" __global__ void qwen35_attn_qk_norm_rope_kv_prefill(
    const float* __restrict__ q_proj_out,
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,
    float* __restrict__ gate_out,
    uint16_t* __restrict__ k_cache,
    uint16_t* __restrict__ v_cache,
    int slot,
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int num_full_layers,
    int full_layer_idx,
    int max_seq,
    int rotary_dim,
    float rope_theta,
    float rms_eps)
{
    int blk = blockIdx.x;
    int t   = blockIdx.y;
    int d   = threadIdx.x;

    __shared__ float s_vec[256];
    __shared__ float s_red[8];

    int lane = d & 31;
    int warp = d >> 5;
    int pos  = start_pos + t;
    int half_rot = rotary_dim >> 1;

    if (blk < num_q_heads) {
        int h = blk;
        size_t src_off = ((size_t)t * num_q_heads + h) * 512;
        float qv = q_proj_out[src_off + d];
        float gv = q_proj_out[src_off + 256 + d];
        gate_out[((size_t)t * num_q_heads + h) * 256 + d] = gv;

        float ss = warp_sum(qv * qv);
        if (lane == 0) s_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + rms_eps);
        }
        __syncthreads();
        s_vec[d] = qv * s_red[0] * (1.0f + q_norm_w[d]);
        __syncthreads();

        float res = s_vec[d];
        if (d < rotary_dim) {
            int p = (d < half_rot) ? d : (d - half_rot);
            float inv_freq = powf(rope_theta, -float(2 * p) / float(rotary_dim));
            float ang = float(pos) * inv_freq;
            float cs, sn;
            __sincosf(ang, &sn, &cs);
            res = (d < half_rot) ? (s_vec[d] * cs - s_vec[d + half_rot] * sn)
                                 : (s_vec[d] * cs + s_vec[d - half_rot] * sn);
        }
        q_out[((size_t)t * num_q_heads + h) * 256 + d] = res;
    } else {
        int kvh = blk - num_q_heads;
        float kv = k_in[((size_t)t * num_kv_heads + kvh) * 256 + d];
        float vv = v_in[((size_t)t * num_kv_heads + kvh) * 256 + d];

        float ss = warp_sum(kv * kv);
        if (lane == 0) s_red[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 256.0f) + rms_eps);
        }
        __syncthreads();
        s_vec[d] = kv * s_red[0] * (1.0f + k_norm_w[d]);
        __syncthreads();

        float res = s_vec[d];
        if (d < rotary_dim) {
            int p = (d < half_rot) ? d : (d - half_rot);
            float inv_freq = powf(rope_theta, -float(2 * p) / float(rotary_dim));
            float ang = float(pos) * inv_freq;
            float cs, sn;
            __sincosf(ang, &sn, &cs);
            res = (d < half_rot) ? (s_vec[d] * cs - s_vec[d + half_rot] * sn)
                                 : (s_vec[d] * cs + s_vec[d - half_rot] * sn);
        }
        size_t dst_off = (((((size_t)slot * num_full_layers + full_layer_idx) * max_seq + pos) * num_kv_heads + kvh) * 256) + d;
        k_cache[dst_off] = f32_to_bf16(res);
        v_cache[dst_off] = f32_to_bf16(vv);
    }
}

extern "C" __global__ void qwen35_attn_decode_gated(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ attn_out,
    const int* __restrict__ slot_ids,
    const int* __restrict__ pos_ids,
    int num_q_heads,
    int num_kv_heads,
    int num_full_layers,
    int full_layer_idx,
    int max_seq)
{
    int h = blockIdx.x;
    int b = blockIdx.y;
    int d = threadIdx.x;

    int q_per_kv = num_q_heads / num_kv_heads;
    int kvh = h / q_per_kv;
    int slot = slot_ids[b];
    int pos  = pos_ids[b];

    float qd = q_in[((size_t)b * num_q_heads + h) * 256 + d] * 0.0625f;

    size_t layer_base = (((size_t)slot * num_full_layers + full_layer_idx) * max_seq) * num_kv_heads * 256;
    size_t kv_stride  = (size_t)num_kv_heads * 256;
    size_t head_off   = (size_t)kvh * 256 + d;

    __shared__ float s_red[8];
    // The next position may overwrite partials before other warps read
    // this result. Its first block barrier protects the separate score.
    __shared__ float s_score;
    int lane = d & 31;
    int warp = d >> 5;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int t = 0; t <= pos; ++t) {
        size_t off = layer_base + (size_t)t * kv_stride + head_off;
        float kd = bf16_to_f32(k_cache[off]);
        float vd = bf16_to_f32(v_cache[off]);

        float dot = warp_sum(qd * kd);
        if (lane == 0) s_red[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) s_score = tot;
        }
        __syncthreads();
        float score = s_score;

        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * vd;
        m = m_new;
    }

    float gd = gate_in[((size_t)b * num_q_heads + h) * 256 + d];
    attn_out[((size_t)b * num_q_heads + h) * 256 + d] = (acc / l) * sigmoid_f32(gd);
}

extern "C" __global__ void qwen35_attn_causal_prefill_gated(
    const float* __restrict__ q_in,
    const float* __restrict__ gate_in,
    const uint16_t* __restrict__ k_cache,
    const uint16_t* __restrict__ v_cache,
    float* __restrict__ attn_out,
    int slot,
    int start_pos,
    int num_q_heads,
    int num_kv_heads,
    int num_full_layers,
    int full_layer_idx,
    int max_seq)
{
    int h = blockIdx.x;
    int q_idx = blockIdx.y;
    int d = threadIdx.x;

    int q_per_kv = num_q_heads / num_kv_heads;
    int kvh = h / q_per_kv;
    int pos = start_pos + q_idx;

    float qd = q_in[((size_t)q_idx * num_q_heads + h) * 256 + d] * 0.0625f;

    size_t layer_base = (((size_t)slot * num_full_layers + full_layer_idx) * max_seq) * num_kv_heads * 256;
    size_t kv_stride  = (size_t)num_kv_heads * 256;
    size_t head_off   = (size_t)kvh * 256 + d;

    __shared__ float s_red[8];
    // The next position may overwrite partials before other warps read
    // this result. Its first block barrier protects the separate score.
    __shared__ float s_score;
    int lane = d & 31;
    int warp = d >> 5;

    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;

    for (int t = 0; t <= pos; ++t) {
        size_t off = layer_base + (size_t)t * kv_stride + head_off;
        float kd = bf16_to_f32(k_cache[off]);
        float vd = bf16_to_f32(v_cache[off]);

        float dot = warp_sum(qd * kd);
        if (lane == 0) s_red[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 8) ? s_red[lane] : 0.0f;
            tot = warp_sum(tot);
            if (lane == 0) s_score = tot;
        }
        __syncthreads();
        float score = s_score;

        float m_new = fmaxf(m, score);
        float alpha = expf(m - m_new);
        float p = expf(score - m_new);
        l = l * alpha + p;
        acc = acc * alpha + p * vd;
        m = m_new;
    }

    float gd = gate_in[((size_t)q_idx * num_q_heads + h) * 256 + d];
    attn_out[((size_t)q_idx * num_q_heads + h) * 256 + d] = (acc / l) * sigmoid_f32(gd);
}

// ---------- Batched Argmax ----------

extern "C" __global__ void qwen35_argmax(
    const float* __restrict__ logits,
    int* __restrict__ out_ids,
    int vocab_size)
{
    int b = blockIdx.x;
    const float* row = logits + (size_t)b * vocab_size;

    float best_val = -1e38f;
    int best_idx = 0;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = row[i];
        if (v > best_val) {
            best_val = v;
            best_idx = i;
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_val, off);
        int oi = __shfl_down_sync(0xFFFFFFFFu, best_idx, off);
        if (ov > best_val || (ov == best_val && oi < best_idx)) {
            best_val = ov;
            best_idx = oi;
        }
    }

    __shared__ float smem_v[8];
    __shared__ int smem_i[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    if (lane == 0) {
        smem_v[warp] = best_val;
        smem_i[warp] = best_idx;
    }
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? smem_v[lane] : -1e38f;
        int idx = (lane < 8) ? smem_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFu, v, off);
            int oi = __shfl_down_sync(0xFFu, idx, off);
            if (ov > v || (ov == v && oi < idx)) {
                v = ov;
                idx = oi;
            }
        }
        if (lane == 0) out_ids[b] = idx;
    }
}
`
