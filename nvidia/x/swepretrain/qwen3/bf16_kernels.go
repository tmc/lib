package qwen3

// bf16KernelNames lists every NVRTC kernel entry point compiled by [BF16Trainer].
var bf16KernelNames = []string{
	"qwen3_f32_to_bf16",
	"qwen3_bf16_embed_fwd",
	"qwen3_bf16_embed_bwd",
	"qwen3_bf16_rmsnorm_fwd",
	"qwen3_bf16_res_rmsnorm_fwd",
	"qwen3_bf16_res_rmsnorm_dual_fwd",
	"qwen3_bf16_rmsnorm_bwd",
	"qwen3_bf16_rmsnorm_bwd_dual",
	"qwen3_bf16_qk_norm_rope_fwd",
	"qwen3_bf16_qk_norm_rope_bwd",
	"qwen3_bf16_swiglu_fwd",
	"qwen3_bf16_swiglu_bwd",
	"qwen3_bf16_ce_chunk_fwd_bwd",
	"qwen3_bf16_cce_fwd_lse_dh",
	"qwen3_bf16_cce_bwd_dw",
	"qwen3_bf16_attn_varlen_fwd_fallback",
	"qwen3_bf16_attn_varlen_bwd_d",
	"qwen3_bf16_attn_varlen_bwd_dq_fallback",
	"qwen3_bf16_attn_varlen_bwd_dkv_fallback",
	"qwen3_fa2_bf16_hd64_fwd",
	"qwen3_fa2_bf16_hd64_bwd_dq",
	"qwen3_fa2_bf16_hd64_bwd_dkv",
	"qwen3_fa2_bf16_hd64_bwd_fused_v2",
	"qwen3_bf16_sum_sq_f32",
	"qwen3_bf16_scale_f32",
	"qwen3_bf16_scale_inv_norm_f32",
	"qwen3_bf16_muon_nesterov_f32",
	"qwen3_bf16_transpose_f32",
	"qwen3_bf16_lincomb_f32",
	"qwen3_bf16_norm_preserving_step_f32",
	"qwen3_bf16_norm_preserving_step_dev_f32",
	"qwen3_bf16_renorm_dev_f32",
	"qwen3_bf16_adamh_dir_f32",
	"qwen3_bf16_adam_step_f32",
	"qwen3_bf16_row_bits_f32",
	"qwen3_bf16_max_abs_diff_f32",
	"qwen3_bf16_cce_fwd_bits",
	"qwen3_bf16_max_abs_diff_u16",
}

// bf16KernelSource contains the BF16 elementwise, fused norm+RoPE, SwiGLU,
// vectorized chunked CE, and FP32 optimizer CUDA C++ kernels for [BF16Trainer].
// Compiled together with [bf16FlashAttnKernelSource] via NVRTC with zero
// external header dependencies.
const bf16KernelSource = `
extern "C" {

__device__ __forceinline__ unsigned short f32_to_bf16(float x) {
    unsigned short out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(x));
    return out;
}

__device__ __forceinline__ unsigned int f32x2_to_bf16x2(float lo, float hi) {
    unsigned int out;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(out) : "f"(lo), "f"(hi));
    return out;
}

__device__ __forceinline__ float bf16_to_f32(unsigned short h) {
    return __uint_as_float(((unsigned int)h) << 16);
}

__device__ __forceinline__ float fast_exp2f(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

#define QWEN3_LOG2E 1.4426950408889634074f
#define QWEN3_LN2   0.6931471805599453094f

__device__ __forceinline__ float warp_reduce_sum(float val) {
    val += __shfl_xor_sync(0xffffffffu, val, 16);
    val += __shfl_xor_sync(0xffffffffu, val, 8);
    val += __shfl_xor_sync(0xffffffffu, val, 4);
    val += __shfl_xor_sync(0xffffffffu, val, 2);
    val += __shfl_xor_sync(0xffffffffu, val, 1);
    return val;
}

__device__ __forceinline__ float warp_reduce_max(float val) {
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 16));
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 8));
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 4));
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 2));
    val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, 1));
    return val;
}

__global__ void qwen3_f32_to_bf16(
    unsigned short* __restrict__ dst,
    const float* __restrict__ src,
    int n)
{
    int idx2 = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (idx2 + 1 < n) {
        unsigned int packed = f32x2_to_bf16x2(src[idx2], src[idx2 + 1]);
        ((unsigned int*)dst)[idx2 >> 1] = packed;
    } else if (idx2 < n) {
        dst[idx2] = f32_to_bf16(src[idx2]);
    }
}

__global__ void qwen3_bf16_embed_fwd(
    unsigned short* __restrict__ out,
    const unsigned short* __restrict__ table,
    const int* __restrict__ ids,
    int N, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * D;
    if (idx >= total) return;
    int tok = idx / D;
    int col = idx % D;
    int id = ids[tok];
    out[idx] = table[(size_t)id * D + col];
}

__global__ void qwen3_bf16_embed_bwd(
    float* __restrict__ dtable,
    const unsigned short* __restrict__ dx,
    const int* __restrict__ ids,
    int N, int D)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = N * D;
    if (idx >= total) return;
    int tok = idx / D;
    int col = idx % D;
    int id = ids[tok];
    atomicAdd(&dtable[(size_t)id * D + col], bf16_to_f32(dx[idx]));
}

// RMSNorm forward: BF16 in -> BF16 out, FP32 weights and reduction.
// Fast register-cached path for cols == 512 (blockDim=128, 4 bf16/thread).
// Grid: (rows), Block: 128 (cols==512) or 256.
__global__ void qwen3_bf16_rmsnorm_fwd(
    unsigned short* __restrict__ out,
    float* __restrict__ rstd,
    const unsigned short* __restrict__ x,
    const float* __restrict__ w,
    int rows, int cols, float eps)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const unsigned short* xr = x + (size_t)r * cols;
    unsigned short* orow = out + (size_t)r * cols;
    __shared__ float wsum[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    if (cols == 512 && blockDim.x == 128) {
        uint2 pk = ((const uint2*)xr)[threadIdx.x];
        unsigned short* sp = (unsigned short*)&pk;
        float x0 = bf16_to_f32(sp[0]);
        float x1 = bf16_to_f32(sp[1]);
        float x2 = bf16_to_f32(sp[2]);
        float x3 = bf16_to_f32(sp[3]);
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        ss = warp_reduce_sum(ss);
        if (lane == 0) wsum[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 4) ? wsum[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) wsum[0] = rsqrtf(v * (1.0f / 512.0f) + eps);
        }
        __syncthreads();
        float rs = wsum[0];
        if (threadIdx.x == 0) rstd[r] = rs;
        float4 wv = ((const float4*)w)[threadIdx.x];
        uint2 out_pk;
        out_pk.x = f32x2_to_bf16x2(x0 * rs * wv.x, x1 * rs * wv.y);
        out_pk.y = f32x2_to_bf16x2(x2 * rs * wv.z, x3 * rs * wv.w);
        ((uint2*)orow)[threadIdx.x] = out_pk;
        return;
    }

    float ss = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = bf16_to_f32(xr[c]);
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) wsum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? wsum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) wsum[0] = rsqrtf(v / (float)cols + eps);
    }
    __syncthreads();
    float rs = wsum[0];
    if (threadIdx.x == 0) rstd[r] = rs;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = bf16_to_f32(xr[c]) * rs * w[c];
        orow[c] = f32_to_bf16(v);
    }
}

// Fused residual add + RMSNorm forward: out = res + rms_norm(x, w, eps).
// Grid: (rows), Block: 128 (cols==512) or 256.
__global__ void qwen3_bf16_res_rmsnorm_fwd(
    unsigned short* __restrict__ out,
    float* __restrict__ rstd,
    const unsigned short* __restrict__ res,
    const unsigned short* __restrict__ x,
    const float* __restrict__ w,
    int rows, int cols, float eps)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const unsigned short* xr = x + (size_t)r * cols;
    const unsigned short* rr = res + (size_t)r * cols;
    unsigned short* orow = out + (size_t)r * cols;
    __shared__ float wsum[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    if (cols == 512 && blockDim.x == 128) {
        uint2 pk = ((const uint2*)xr)[threadIdx.x];
        uint2 rpk = ((const uint2*)rr)[threadIdx.x];
        unsigned short* sp = (unsigned short*)&pk;
        unsigned short* rsp = (unsigned short*)&rpk;
        float x0 = bf16_to_f32(sp[0]);
        float x1 = bf16_to_f32(sp[1]);
        float x2 = bf16_to_f32(sp[2]);
        float x3 = bf16_to_f32(sp[3]);
        float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
        ss = warp_reduce_sum(ss);
        if (lane == 0) wsum[warp] = ss;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 4) ? wsum[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) wsum[0] = rsqrtf(v * (1.0f / 512.0f) + eps);
        }
        __syncthreads();
        float rs = wsum[0];
        if (threadIdx.x == 0) rstd[r] = rs;
        float4 wv = ((const float4*)w)[threadIdx.x];
        float n0 = bf16_to_f32(f32_to_bf16(x0 * rs * wv.x));
        float n1 = bf16_to_f32(f32_to_bf16(x1 * rs * wv.y));
        float n2 = bf16_to_f32(f32_to_bf16(x2 * rs * wv.z));
        float n3 = bf16_to_f32(f32_to_bf16(x3 * rs * wv.w));
        uint2 out_pk;
        out_pk.x = f32x2_to_bf16x2(bf16_to_f32(rsp[0]) + n0, bf16_to_f32(rsp[1]) + n1);
        out_pk.y = f32x2_to_bf16x2(bf16_to_f32(rsp[2]) + n2, bf16_to_f32(rsp[3]) + n3);
        ((uint2*)orow)[threadIdx.x] = out_pk;
        return;
    }

    float ss = 0.0f;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        float v = bf16_to_f32(xr[c]);
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) wsum[warp] = ss;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < (blockDim.x >> 5)) ? wsum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) wsum[0] = rsqrtf(v / (float)cols + eps);
    }
    __syncthreads();
    float rs = wsum[0];
    if (threadIdx.x == 0) rstd[r] = rs;
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        // Match Python: x + rms_norm(a, w).to(bf16)
        float normv = bf16_to_f32(f32_to_bf16(bf16_to_f32(xr[c]) * rs * w[c]));
        orow[c] = f32_to_bf16(bf16_to_f32(rr[c]) + normv);
    }
}

// Fused residual-add + RMSNorm + immediately-following RMSNorm (D == 512, block == 128).
// Computes out1 = res + bf16(rmsnorm(x, w1)) and out2 = bf16(rmsnorm(out1, w2)) in registers
// without re-reading out1 from DRAM. Bit-exact with calling res_rmsnorm_fwd + rmsnorm_fwd.
__global__ void qwen3_bf16_res_rmsnorm_dual_fwd(
    unsigned short* __restrict__ out1,
    float* __restrict__ rstd1,
    unsigned short* __restrict__ out2,
    float* __restrict__ rstd2,
    const unsigned short* __restrict__ res,
    const unsigned short* __restrict__ x,
    const float* __restrict__ w1,
    const float* __restrict__ w2,
    int rows, float eps)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const unsigned short* xr = x + (size_t)r * 512;
    const unsigned short* rr = res + (size_t)r * 512;
    unsigned short* o1r = out1 + (size_t)r * 512;
    unsigned short* o2r = out2 + (size_t)r * 512;
    __shared__ float wsum[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    uint2 pk = ((const uint2*)xr)[threadIdx.x];
    uint2 rpk = ((const uint2*)rr)[threadIdx.x];
    unsigned short* sp = (unsigned short*)&pk;
    unsigned short* rsp = (unsigned short*)&rpk;
    float x0 = bf16_to_f32(sp[0]);
    float x1 = bf16_to_f32(sp[1]);
    float x2 = bf16_to_f32(sp[2]);
    float x3 = bf16_to_f32(sp[3]);
    float ss1 = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    ss1 = warp_reduce_sum(ss1);
    if (lane == 0) wsum[warp] = ss1;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? wsum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) wsum[0] = rsqrtf(v * (1.0f / 512.0f) + eps);
    }
    __syncthreads();
    float rs1 = wsum[0];
    if (threadIdx.x == 0) rstd1[r] = rs1;

    float4 w1v = ((const float4*)w1)[threadIdx.x];
    float n0 = bf16_to_f32(f32_to_bf16(x0 * rs1 * w1v.x));
    float n1 = bf16_to_f32(f32_to_bf16(x1 * rs1 * w1v.y));
    float n2 = bf16_to_f32(f32_to_bf16(x2 * rs1 * w1v.z));
    float n3 = bf16_to_f32(f32_to_bf16(x3 * rs1 * w1v.w));
    uint2 out1_pk;
    out1_pk.x = f32x2_to_bf16x2(bf16_to_f32(rsp[0]) + n0, bf16_to_f32(rsp[1]) + n1);
    out1_pk.y = f32x2_to_bf16x2(bf16_to_f32(rsp[2]) + n2, bf16_to_f32(rsp[3]) + n3);
    ((uint2*)o1r)[threadIdx.x] = out1_pk;

    // Second RMSNorm directly on BF16-rounded out1 in registers (zero DRAM re-read).
    unsigned short* ysp = (unsigned short*)&out1_pk;
    float y0 = bf16_to_f32(ysp[0]);
    float y1 = bf16_to_f32(ysp[1]);
    float y2 = bf16_to_f32(ysp[2]);
    float y3 = bf16_to_f32(ysp[3]);
    float ss2 = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
    ss2 = warp_reduce_sum(ss2);
    if (lane == 0) wsum[warp] = ss2;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 4) ? wsum[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) wsum[0] = rsqrtf(v * (1.0f / 512.0f) + eps);
    }
    __syncthreads();
    float rs2 = wsum[0];
    if (threadIdx.x == 0) rstd2[r] = rs2;

    float4 w2v = ((const float4*)w2)[threadIdx.x];
    uint2 out2_pk;
    out2_pk.x = f32x2_to_bf16x2(y0 * rs2 * w2v.x, y1 * rs2 * w2v.y);
    out2_pk.y = f32x2_to_bf16x2(y2 * rs2 * w2v.z, y3 * rs2 * w2v.w);
    ((uint2*)o2r)[threadIdx.x] = out2_pk;
}

// Low-contention grid-strided RMSNorm backward.
// Fast register-cached path for cols == 512 (blockDim=128, 4 bf16/thread, dw in registers).
// Grid: min(rows, 256), Block: 128 (cols==512) or 256. Supports cols <= 2048.
__global__ void qwen3_bf16_rmsnorm_bwd(
    unsigned short* __restrict__ dx,
    float* __restrict__ dw,
    const unsigned short* __restrict__ dy,
    const unsigned short* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ rstd,
    const unsigned short* __restrict__ res_in,
    int add_res,
    int rows, int cols)
{
    __shared__ float wsum[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    if (cols == 512 && blockDim.x == 128) {
        float4 wv = ((const float4*)w)[threadIdx.x];
        float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
        for (int r = blockIdx.x; r < rows; r += gridDim.x) {
            const unsigned short* xr = x + (size_t)r * 512;
            const unsigned short* dyr = dy + (size_t)r * 512;
            unsigned short* dxr = dx + (size_t)r * 512;
            float rs = rstd[r];

            uint2 xpk = ((const uint2*)xr)[threadIdx.x];
            uint2 dypk = ((const uint2*)dyr)[threadIdx.x];
            unsigned short* xsp = (unsigned short*)&xpk;
            unsigned short* dysp = (unsigned short*)&dypk;
            float x0 = bf16_to_f32(xsp[0]), x1 = bf16_to_f32(xsp[1]);
            float x2 = bf16_to_f32(xsp[2]), x3 = bf16_to_f32(xsp[3]);
            float dy0 = bf16_to_f32(dysp[0]), dy1 = bf16_to_f32(dysp[1]);
            float dy2 = bf16_to_f32(dysp[2]), dy3 = bf16_to_f32(dysp[3]);

            float dot = dy0 * wv.x * x0 + dy1 * wv.y * x1 + dy2 * wv.z * x2 + dy3 * wv.w * x3;
            dot = warp_reduce_sum(dot);
            if (lane == 0) wsum[warp] = dot;
            __syncthreads();
            if (warp == 0) {
                float v = (lane < 4) ? wsum[lane] : 0.0f;
                v = warp_reduce_sum(v);
                if (lane == 0) wsum[0] = v * rs * rs * (1.0f / 512.0f);
            }
            __syncthreads();
            float coeff = wsum[0];

            dw0 += dy0 * x0 * rs;
            dw1 += dy1 * x1 * rs;
            dw2 += dy2 * x2 * rs;
            dw3 += dy3 * x3 * rs;

            float dx0 = rs * (dy0 * wv.x - x0 * coeff);
            float dx1 = rs * (dy1 * wv.y - x1 * coeff);
            float dx2 = rs * (dy2 * wv.z - x2 * coeff);
            float dx3 = rs * (dy3 * wv.w - x3 * coeff);
            if (add_res) {
                uint2 rpk = ((const uint2*)(res_in + (size_t)r * 512))[threadIdx.x];
                unsigned short* rsp = (unsigned short*)&rpk;
                dx0 += bf16_to_f32(rsp[0]);
                dx1 += bf16_to_f32(rsp[1]);
                dx2 += bf16_to_f32(rsp[2]);
                dx3 += bf16_to_f32(rsp[3]);
            }
            uint2 out_pk;
            out_pk.x = f32x2_to_bf16x2(dx0, dx1);
            out_pk.y = f32x2_to_bf16x2(dx2, dx3);
            ((uint2*)dxr)[threadIdx.x] = out_pk;
            __syncthreads();
        }
        int base = threadIdx.x * 4;
        atomicAdd(&dw[base], dw0);
        atomicAdd(&dw[base + 1], dw1);
        atomicAdd(&dw[base + 2], dw2);
        atomicAdd(&dw[base + 3], dw3);
        return;
    }

    __shared__ float dw_s[2048];
    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        dw_s[c] = 0.0f;
    }
    __syncthreads();

    int nwarps = blockDim.x >> 5;

    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        const unsigned short* xr = x + (size_t)r * cols;
        const unsigned short* dyr = dy + (size_t)r * cols;
        unsigned short* dxr = dx + (size_t)r * cols;
        const unsigned short* resr = add_res ? (res_in + (size_t)r * cols) : 0;
        float rs = rstd[r];

        float dot = 0.0f;
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            dot += bf16_to_f32(dyr[c]) * w[c] * bf16_to_f32(xr[c]);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) wsum[warp] = dot;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < nwarps) ? wsum[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) wsum[0] = v * rs * rs / (float)cols;
        }
        __syncthreads();
        float coeff = wsum[0];
        for (int c = threadIdx.x; c < cols; c += blockDim.x) {
            float xv = bf16_to_f32(xr[c]);
            float dyv = bf16_to_f32(dyr[c]);
            dw_s[c] += dyv * xv * rs;
            float dxv = rs * (dyv * w[c] - xv * coeff);
            if (add_res) {
                dxv += bf16_to_f32(resr[c]);
            }
            dxr[c] = f32_to_bf16(dxv);
        }
        __syncthreads();
    }

    for (int c = threadIdx.x; c < cols; c += blockDim.x) {
        atomicAdd(&dw[c], dw_s[c]);
    }
}

// Fused back-to-back RMSNorm backward (D == 512, block == 128, grid == min(rows, 256)).
// Computes dx1 = bf16(rmsnorm_bwd(dy1, x1, w1, rstd1) + (add_res ? res_in : 0)) and
// dx2 = bf16(rmsnorm_bwd(dx1, x2, w2, rstd2)) in registers without re-reading dx1 from DRAM.
__global__ void qwen3_bf16_rmsnorm_bwd_dual(
    unsigned short* __restrict__ dx1_out,
    float* __restrict__ dw1,
    unsigned short* __restrict__ dx2_out,
    float* __restrict__ dw2,
    const unsigned short* __restrict__ dy1,
    const unsigned short* __restrict__ x1,
    const float* __restrict__ w1,
    const float* __restrict__ rstd1,
    const unsigned short* __restrict__ res_in,
    int add_res,
    const unsigned short* __restrict__ x2,
    const float* __restrict__ w2,
    const float* __restrict__ rstd2,
    int rows)
{
    __shared__ float wsum[8];
    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;

    float4 w1v = ((const float4*)w1)[threadIdx.x];
    float4 w2v = ((const float4*)w2)[threadIdx.x];
    float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;
    float acc2_0 = 0.0f, acc2_1 = 0.0f, acc2_2 = 0.0f, acc2_3 = 0.0f;

    for (int r = blockIdx.x; r < rows; r += gridDim.x) {
        const unsigned short* x1r = x1 + (size_t)r * 512;
        const unsigned short* dy1r = dy1 + (size_t)r * 512;
        float rs1 = rstd1[r];

        uint2 x1pk = ((const uint2*)x1r)[threadIdx.x];
        uint2 dy1pk = ((const uint2*)dy1r)[threadIdx.x];
        unsigned short* x1sp = (unsigned short*)&x1pk;
        unsigned short* dy1sp = (unsigned short*)&dy1pk;
        float vx0 = bf16_to_f32(x1sp[0]), vx1 = bf16_to_f32(x1sp[1]);
        float vx2 = bf16_to_f32(x1sp[2]), vx3 = bf16_to_f32(x1sp[3]);
        float vd0 = bf16_to_f32(dy1sp[0]), vd1 = bf16_to_f32(dy1sp[1]);
        float vd2 = bf16_to_f32(dy1sp[2]), vd3 = bf16_to_f32(dy1sp[3]);

        float dot1 = vd0 * w1v.x * vx0 + vd1 * w1v.y * vx1 + vd2 * w1v.z * vx2 + vd3 * w1v.w * vx3;
        dot1 = warp_reduce_sum(dot1);
        if (lane == 0) wsum[warp] = dot1;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 4) ? wsum[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) wsum[0] = v * rs1 * rs1 * (1.0f / 512.0f);
        }
        __syncthreads();
        float coeff1 = wsum[0];

        acc1_0 += vd0 * vx0 * rs1;
        acc1_1 += vd1 * vx1 * rs1;
        acc1_2 += vd2 * vx2 * rs1;
        acc1_3 += vd3 * vx3 * rs1;

        float dx0 = rs1 * (vd0 * w1v.x - vx0 * coeff1);
        float dx1 = rs1 * (vd1 * w1v.y - vx1 * coeff1);
        float dx2 = rs1 * (vd2 * w1v.z - vx2 * coeff1);
        float dx3 = rs1 * (vd3 * w1v.w - vx3 * coeff1);
        if (add_res) {
            uint2 rpk = ((const uint2*)(res_in + (size_t)r * 512))[threadIdx.x];
            unsigned short* rsp = (unsigned short*)&rpk;
            dx0 += bf16_to_f32(rsp[0]);
            dx1 += bf16_to_f32(rsp[1]);
            dx2 += bf16_to_f32(rsp[2]);
            dx3 += bf16_to_f32(rsp[3]);
        }
        uint2 dx1_pk;
        dx1_pk.x = f32x2_to_bf16x2(dx0, dx1);
        dx1_pk.y = f32x2_to_bf16x2(dx2, dx3);
        ((uint2*)(dx1_out + (size_t)r * 512))[threadIdx.x] = dx1_pk;

        // Second RMSNorm backward directly on BF16-rounded dx1 in registers.
        unsigned short* d2sp = (unsigned short*)&dx1_pk;
        float g0 = bf16_to_f32(d2sp[0]), g1 = bf16_to_f32(d2sp[1]);
        float g2 = bf16_to_f32(d2sp[2]), g3 = bf16_to_f32(d2sp[3]);
        uint2 x2pk = ((const uint2*)(x2 + (size_t)r * 512))[threadIdx.x];
        unsigned short* x2sp = (unsigned short*)&x2pk;
        float u0 = bf16_to_f32(x2sp[0]), u1 = bf16_to_f32(x2sp[1]);
        float u2 = bf16_to_f32(x2sp[2]), u3 = bf16_to_f32(x2sp[3]);
        float rs2 = rstd2[r];

        float dot2 = g0 * w2v.x * u0 + g1 * w2v.y * u1 + g2 * w2v.z * u2 + g3 * w2v.w * u3;
        dot2 = warp_reduce_sum(dot2);
        __syncthreads();
        if (lane == 0) wsum[warp] = dot2;
        __syncthreads();
        if (warp == 0) {
            float v = (lane < 4) ? wsum[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0) wsum[0] = v * rs2 * rs2 * (1.0f / 512.0f);
        }
        __syncthreads();
        float coeff2 = wsum[0];

        acc2_0 += g0 * u0 * rs2;
        acc2_1 += g1 * u1 * rs2;
        acc2_2 += g2 * u2 * rs2;
        acc2_3 += g3 * u3 * rs2;

        uint2 dx2_pk;
        dx2_pk.x = f32x2_to_bf16x2(rs2 * (g0 * w2v.x - u0 * coeff2), rs2 * (g1 * w2v.y - u1 * coeff2));
        dx2_pk.y = f32x2_to_bf16x2(rs2 * (g2 * w2v.z - u2 * coeff2), rs2 * (g3 * w2v.w - u3 * coeff2));
        ((uint2*)(dx2_out + (size_t)r * 512))[threadIdx.x] = dx2_pk;
        __syncthreads();
    }

    int base = threadIdx.x * 4;
    atomicAdd(&dw1[base], acc1_0);
    atomicAdd(&dw1[base + 1], acc1_1);
    atomicAdd(&dw1[base + 2], acc1_2);
    atomicAdd(&dw1[base + 3], acc1_3);
    atomicAdd(&dw2[base], acc2_0);
    atomicAdd(&dw2[base + 1], acc2_1);
    atomicAdd(&dw2[base + 2], acc2_2);
    atomicAdd(&dw2[base + 3], acc2_3);
}

// Fused per-head RMSNorm + rotate-half RoPE forward.
// Each warp (32 threads) processes one (tok, head) of length hd (supports hd <= 256, even).
// Grid: ((N * H + 7) / 8), Block: 256 (8 warps per block).
__global__ void qwen3_bf16_qk_norm_rope_fwd(
    unsigned short* __restrict__ out,
    float* __restrict__ rstd,
    const unsigned short* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int N, int T, int H, int hd, float eps, float sign, int disable_norm)
{
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int lane = threadIdx.x & 31;
    int total_rows = N * H;
    if (warp_global >= total_rows) return;

    int tok = warp_global / H;
    int pos = tok % T;
    int half = hd >> 1;

    const unsigned short* xr = x + (size_t)warp_global * hd;
    unsigned short* orow = out + (size_t)warp_global * hd;
    const float* crow = cos_tbl + (size_t)pos * hd;
    const float* srow = sin_tbl + (size_t)pos * hd;

    if (hd == 64) {
        float x0 = bf16_to_f32(xr[lane]);
        float x1 = bf16_to_f32(xr[32 + lane]);
        float rs = 1.0f;
        if (!disable_norm) {
            float ss = warp_reduce_sum(x0 * x0 + x1 * x1);
            rs = rsqrtf(ss * (1.0f / 64.0f) + eps);
            if (lane == 0) rstd[warp_global] = rs;
            x0 = bf16_to_f32(f32_to_bf16(x0 * rs * w[lane]));
            x1 = bf16_to_f32(f32_to_bf16(x1 * rs * w[32 + lane]));
        } else if (lane == 0) {
            rstd[warp_global] = 1.0f;
        }
        float c = crow[lane];
        float s = sign * srow[lane];
        orow[lane] = f32_to_bf16(x0 * c - x1 * s);
        orow[32 + lane] = f32_to_bf16(x1 * c + x0 * s);
        return;
    }

    float rs = 1.0f;
    if (!disable_norm) {
        float ss = 0.0f;
        for (int c = lane; c < hd; c += 32) {
            float v = bf16_to_f32(xr[c]);
            ss += v * v;
        }
        ss = warp_reduce_sum(ss);
        rs = rsqrtf(ss / (float)hd + eps);
        if (lane == 0) rstd[warp_global] = rs;
    } else if (lane == 0) {
        rstd[warp_global] = 1.0f;
    }

    for (int j = lane; j < half; j += 32) {
        float x0 = bf16_to_f32(xr[j]);
        float x1 = bf16_to_f32(xr[half + j]);
        if (!disable_norm) {
            // Match Python BF16 rounding between rms_norm and apply_rope.
            x0 = bf16_to_f32(f32_to_bf16(x0 * rs * w[j]));
            x1 = bf16_to_f32(f32_to_bf16(x1 * rs * w[half + j]));
        }
        float c = crow[j];
        float s = sign * srow[j];
        orow[j] = f32_to_bf16(x0 * c - x1 * s);
        orow[half + j] = f32_to_bf16(x1 * c + x0 * s);
    }
}

// Fused inverse RoPE + per-head RMSNorm backward (grid-strided for low-contention dw).
// Grid: min((N*H + 7)/8, 256), Block: 256 (8 warps). Supports hd <= 256.
__global__ void qwen3_bf16_qk_norm_rope_bwd(
    unsigned short* __restrict__ dx,
    float* __restrict__ dw,
    const unsigned short* __restrict__ dy_rot,
    const unsigned short* __restrict__ x_raw,
    const float* __restrict__ w,
    const float* __restrict__ rstd,
    const float* __restrict__ cos_tbl,
    const float* __restrict__ sin_tbl,
    int N, int T, int H, int hd, float bwd_sign, int disable_norm)
{
    __shared__ float dw_s[256];
    for (int c = threadIdx.x; c < hd; c += blockDim.x) {
        dw_s[c] = 0.0f;
    }
    __syncthreads();

    int lane = threadIdx.x & 31;
    int warp_in_block = threadIdx.x >> 5;
    int total_rows = N * H;
    int half = hd >> 1;
    int total_warps = gridDim.x * 8;
    int start_warp = blockIdx.x * 8 + warp_in_block;

    if (hd == 64) {
        float w0 = w[lane];
        float w1 = w[32 + lane];
        float dw0 = 0.0f, dw1 = 0.0f;
        for (int row = start_warp; row < total_rows; row += total_warps) {
            int tok = row / H;
            int pos = tok % T;
            const unsigned short* dyr = dy_rot + (size_t)row * 64;
            const unsigned short* xr = x_raw + (size_t)row * 64;
            unsigned short* dxr = dx + (size_t)row * 64;
            const float* crow = cos_tbl + (size_t)pos * 64;
            const float* srow = sin_tbl + (size_t)pos * 64;

            float y0 = bf16_to_f32(dyr[lane]);
            float y1 = bf16_to_f32(dyr[32 + lane]);
            float c = crow[lane];
            float s = bwd_sign * srow[lane];
            float dn0 = y0 * c - y1 * s;
            float dn1 = y1 * c + y0 * s;
            if (disable_norm) {
                dxr[lane] = f32_to_bf16(dn0);
                dxr[32 + lane] = f32_to_bf16(dn1);
                continue;
            }
            float rs = rstd[row];
            float x0 = bf16_to_f32(xr[lane]);
            float x1 = bf16_to_f32(xr[32 + lane]);
            float dot = warp_reduce_sum(dn0 * w0 * x0 + dn1 * w1 * x1);
            float coeff = dot * rs * rs * (1.0f / 64.0f);
            dw0 += dn0 * x0 * rs;
            dw1 += dn1 * x1 * rs;
            dxr[lane] = f32_to_bf16(rs * (dn0 * w0 - x0 * coeff));
            dxr[32 + lane] = f32_to_bf16(rs * (dn1 * w1 - x1 * coeff));
        }
        if (!disable_norm) {
            atomicAdd(&dw_s[lane], dw0);
            atomicAdd(&dw_s[32 + lane], dw1);
            __syncthreads();
            if (threadIdx.x < 64) {
                atomicAdd(&dw[threadIdx.x], dw_s[threadIdx.x]);
            }
        }
        return;
    }

    for (int row = start_warp; row < total_rows; row += total_warps) {
        int tok = row / H;
        int pos = tok % T;
        const unsigned short* dyr = dy_rot + (size_t)row * hd;
        const unsigned short* xr = x_raw + (size_t)row * hd;
        unsigned short* dxr = dx + (size_t)row * hd;
        const float* crow = cos_tbl + (size_t)pos * hd;
        const float* srow = sin_tbl + (size_t)pos * hd;

        if (disable_norm) {
            for (int j = lane; j < half; j += 32) {
                float y0 = bf16_to_f32(dyr[j]);
                float y1 = bf16_to_f32(dyr[half + j]);
                float c = crow[j];
                float s = bwd_sign * srow[j];
                dxr[j] = f32_to_bf16(y0 * c - y1 * s);
                dxr[half + j] = f32_to_bf16(y1 * c + y0 * s);
            }
            continue;
        }

        float rs = rstd[row];
        float dot = 0.0f;
        for (int j = lane; j < half; j += 32) {
            float y0 = bf16_to_f32(dyr[j]);
            float y1 = bf16_to_f32(dyr[half + j]);
            float c = crow[j];
            float s = bwd_sign * srow[j];
            float dn0 = y0 * c - y1 * s;
            float dn1 = y1 * c + y0 * s;
            float x0 = bf16_to_f32(xr[j]);
            float x1 = bf16_to_f32(xr[half + j]);
            dot += dn0 * w[j] * x0 + dn1 * w[half + j] * x1;
        }
        dot = warp_reduce_sum(dot);
        float coeff = dot * rs * rs / (float)hd;

        for (int j = lane; j < half; j += 32) {
            float y0 = bf16_to_f32(dyr[j]);
            float y1 = bf16_to_f32(dyr[half + j]);
            float c = crow[j];
            float s = bwd_sign * srow[j];
            float dn0 = y0 * c - y1 * s;
            float dn1 = y1 * c + y0 * s;
            float x0 = bf16_to_f32(xr[j]);
            float x1 = bf16_to_f32(xr[half + j]);
            atomicAdd(&dw_s[j], dn0 * x0 * rs);
            atomicAdd(&dw_s[half + j], dn1 * x1 * rs);
            dxr[j] = f32_to_bf16(rs * (dn0 * w[j] - x0 * coeff));
            dxr[half + j] = f32_to_bf16(rs * (dn1 * w[half + j] - x1 * coeff));
        }
    }

    __syncthreads();
    if (!disable_norm) {
        for (int c = threadIdx.x; c < hd; c += blockDim.x) {
            atomicAdd(&dw[c], dw_s[c]);
        }
    }
}

__global__ void qwen3_bf16_swiglu_fwd(
    unsigned short* __restrict__ act,
    const unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ up,
    int n)
{
    int idx8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx8 + 7 < n) {
        uint4 gv = ((const uint4*)gate)[idx8 >> 3];
        uint4 uv = ((const uint4*)up)[idx8 >> 3];
        unsigned short* gp = (unsigned short*)&gv;
        unsigned short* up_p = (unsigned short*)&uv;
        uint4 av;
        unsigned short* ap = (unsigned short*)&av;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float g = bf16_to_f32(gp[k]);
            float u = bf16_to_f32(up_p[k]);
            float sig = 1.0f / (1.0f + fast_exp2f(-g * QWEN3_LOG2E));
            ap[k] = f32_to_bf16(g * sig * u);
        }
        ((uint4*)act)[idx8 >> 3] = av;
    } else {
        for (int i = idx8; i < n; ++i) {
            float g = bf16_to_f32(gate[i]);
            float u = bf16_to_f32(up[i]);
            float sig = 1.0f / (1.0f + fast_exp2f(-g * QWEN3_LOG2E));
            act[i] = f32_to_bf16(g * sig * u);
        }
    }
}

__global__ void qwen3_bf16_swiglu_bwd(
    unsigned short* __restrict__ dgate,
    unsigned short* __restrict__ dup,
    const unsigned short* __restrict__ dact,
    const unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ up,
    int n)
{
    int idx8 = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (idx8 + 7 < n) {
        uint4 dav = ((const uint4*)dact)[idx8 >> 3];
        uint4 gv = ((const uint4*)gate)[idx8 >> 3];
        uint4 uv = ((const uint4*)up)[idx8 >> 3];
        unsigned short* dap = (unsigned short*)&dav;
        unsigned short* gp = (unsigned short*)&gv;
        unsigned short* up_p = (unsigned short*)&uv;
        uint4 dgv, duv;
        unsigned short* dgp = (unsigned short*)&dgv;
        unsigned short* dup_p = (unsigned short*)&duv;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float g = bf16_to_f32(gp[k]);
            float u = bf16_to_f32(up_p[k]);
            float da = bf16_to_f32(dap[k]);
            float sig = 1.0f / (1.0f + fast_exp2f(-g * QWEN3_LOG2E));
            float silu = g * sig;
            float dsilu = sig * (1.0f + g * (1.0f - sig));
            dup_p[k] = f32_to_bf16(da * silu);
            dgp[k] = f32_to_bf16(da * u * dsilu);
        }
        ((uint4*)dgate)[idx8 >> 3] = dgv;
        ((uint4*)dup)[idx8 >> 3] = duv;
    } else {
        for (int i = idx8; i < n; ++i) {
            float g = bf16_to_f32(gate[i]);
            float u = bf16_to_f32(up[i]);
            float da = bf16_to_f32(dact[i]);
            float sig = 1.0f / (1.0f + fast_exp2f(-g * QWEN3_LOG2E));
            float silu = g * sig;
            float dsilu = sig * (1.0f + g * (1.0f - sig));
            dup[i] = f32_to_bf16(da * silu);
            dgate[i] = f32_to_bf16(da * u * dsilu);
        }
    }
}

// Vectorized 2-pass online-softmax chunked cross-entropy forward + backward.
// Uses single-instruction ex2.approx.ftz.f32 in log2 space for peak SFU throughput.
// Grid: (rows), Block: 256 (8 warps).
__global__ void qwen3_bf16_ce_chunk_fwd_bwd(
    unsigned short* dlogits,
    double* __restrict__ loss_sum,
    const unsigned short* logits,
    const int* __restrict__ tgt,
    const float* __restrict__ w_mask,
    int rows, int V, float inv_n)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const unsigned short* row = logits + (size_t)r * V;
    unsigned short* drow = dlogits + (size_t)r * V;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    __shared__ float wm[8];
    __shared__ float wl[8];

    // Pass 1: online softmax in log2 space.
    float mx = -1e30f;
    float sum_exp = 0.0f;
    if ((V & 7) == 0) {
        const uint4* row8 = (const uint4*)row;
        int V8 = V >> 3;
        for (int v = threadIdx.x; v < V8; v += blockDim.x) {
            uint4 pk = row8[v];
            unsigned short* sp = (unsigned short*)&pk;
            float vals[8];
            float local_m = -1e30f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                vals[k] = bf16_to_f32(sp[k]) * QWEN3_LOG2E;
                local_m = fmaxf(local_m, vals[k]);
            }
            if (local_m > mx) {
                sum_exp *= fast_exp2f(mx - local_m);
                mx = local_m;
            }
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                sum_exp += fast_exp2f(vals[k] - mx);
            }
        }
    } else {
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            float val = bf16_to_f32(row[v]) * QWEN3_LOG2E;
            float m_new = fmaxf(mx, val);
            sum_exp = sum_exp * fast_exp2f(mx - m_new) + fast_exp2f(val - m_new);
            mx = m_new;
        }
    }

    // Merge (mx, sum_exp) across warp.
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, mx, offset);
        float ol = __shfl_xor_sync(0xffffffffu, sum_exp, offset);
        float m_new = fmaxf(mx, om);
        sum_exp = sum_exp * fast_exp2f(mx - m_new) + ol * fast_exp2f(om - m_new);
        mx = m_new;
    }
    if (lane == 0) {
        wm[warp] = mx;
        wl[warp] = sum_exp;
    }
    __syncthreads();
    if (warp == 0) {
        float m = (lane < 8) ? wm[lane] : -1e30f;
        float l = (lane < 8) ? wl[lane] : 0.0f;
        #pragma unroll
        for (int offset = 4; offset > 0; offset >>= 1) {
            float om = __shfl_xor_sync(0xffffffffu, m, offset);
            float ol = __shfl_xor_sync(0xffffffffu, l, offset);
            float m_new = fmaxf(m, om);
            l = l * fast_exp2f(m - m_new) + ol * fast_exp2f(om - m_new);
            m = m_new;
        }
        if (lane == 0) wm[0] = m + log2f(l);
    }
    __syncthreads();
    float lse_log2 = wm[0];

    int ti = tgt[r];
    float wi = w_mask[r];
    if (threadIdx.x == 0) {
        double lse_nat = (double)lse_log2 * (double)QWEN3_LN2;
        atomicAdd(loss_sum, (lse_nat - (double)bf16_to_f32(row[ti])) * (double)wi);
    }

    // Pass 2: write BF16 dlogits.
    float scale = wi * inv_n;
    if ((V & 7) == 0) {
        const uint4* row8 = (const uint4*)row;
        uint4* drow8 = (uint4*)drow;
        int V8 = V >> 3;
        for (int v = threadIdx.x; v < V8; v += blockDim.x) {
            uint4 pk = row8[v];
            unsigned short* sp = (unsigned short*)&pk;
            int base = v << 3;
            uint4 out;
            unsigned int* op = (unsigned int*)&out;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int j0 = base + 2 * k;
                int j1 = j0 + 1;
                float p0 = fast_exp2f(bf16_to_f32(sp[2 * k]) * QWEN3_LOG2E - lse_log2) - (j0 == ti ? 1.0f : 0.0f);
                float p1 = fast_exp2f(bf16_to_f32(sp[2 * k + 1]) * QWEN3_LOG2E - lse_log2) - (j1 == ti ? 1.0f : 0.0f);
                op[k] = f32x2_to_bf16x2(p0 * scale, p1 * scale);
            }
            drow8[v] = out;
        }
    } else {
        for (int v = threadIdx.x; v < V; v += blockDim.x) {
            float p = fast_exp2f(bf16_to_f32(row[v]) * QWEN3_LOG2E - lse_log2);
            if (v == ti) p -= 1.0f;
            drow[v] = f32_to_bf16(p * scale);
        }
    }
}

// --- FP32 optimizer kernels (exact match to Python MuonH/AdamH/Adam) ---

__global__ void qwen3_bf16_sum_sq_f32(
    double* __restrict__ acc,
    const float* __restrict__ x,
    int n)
{
    __shared__ double smem[256];
    double s = 0.0;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        double v = (double)x[i];
        s += v * v;
    }
    smem[threadIdx.x] = s;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st) smem[threadIdx.x] += smem[threadIdx.x + st];
        __syncthreads();
    }
    if (threadIdx.x == 0) atomicAdd(acc, smem[0]);
}

__global__ void qwen3_bf16_scale_f32(float* __restrict__ x, int n, float scale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] *= scale;
}

__global__ void qwen3_bf16_scale_inv_norm_f32(
    float* __restrict__ x,
    const double* __restrict__ sum_sq,
    int n, float eps)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float gn = sqrtf((float)(*sum_sq));
        x[i] *= 1.0f / (gn + eps);
    }
}

__global__ void qwen3_bf16_muon_nesterov_f32(
    float* __restrict__ buf,
    float* __restrict__ upd,
    const float* __restrict__ g,
    int n, float momentum)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float b = momentum * buf[i] + g[i];
    buf[i] = b;
    upd[i] = g[i] + momentum * b;
}

__global__ void qwen3_bf16_transpose_f32(
    float* __restrict__ dst,
    const float* __restrict__ src,
    int rows, int cols)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    int r = idx / cols;
    int c = idx % cols;
    dst[(size_t)c * rows + r] = src[idx];
}

__global__ void qwen3_bf16_lincomb_f32(
    float* __restrict__ dst,
    const float* __restrict__ a, float alpha,
    const float* __restrict__ b, float beta,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = alpha * a[i] + beta * b[i];
}

__global__ void qwen3_bf16_norm_preserving_step_f32(
    float* __restrict__ newp,
    const float* __restrict__ p,
    const float* __restrict__ u,
    int n, float scale)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) newp[i] = p[i] - scale * u[i];
}

__global__ void qwen3_bf16_norm_preserving_step_dev_f32(
    float* __restrict__ p,
    const float* __restrict__ u,
    const double* __restrict__ p_sq,
    const double* __restrict__ u_sq,
    int n, float lr)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float pn = sqrtf((float)(*p_sq));
        float un = sqrtf((float)(*u_sq));
        if (un < 1e-10f) un = 1e-10f;
        float scale = lr * pn / un;
        p[i] = p[i] - scale * u[i];
    }
}

__global__ void qwen3_bf16_renorm_dev_f32(
    float* __restrict__ p,
    const double* __restrict__ p_orig_sq,
    const double* __restrict__ p_new_sq,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float pn = sqrtf((float)(*p_orig_sq));
        float npn = sqrtf((float)(*p_new_sq));
        if (npn < 1e-10f) npn = 1e-10f;
        p[i] *= pn / npn;
    }
}

__global__ void qwen3_bf16_adamh_dir_f32(
    float* __restrict__ mu,
    float* __restrict__ nu,
    float* __restrict__ u,
    const float* __restrict__ g,
    int n, float b1, float b2, float bc1, float bc2, float eps)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    float m = mu[i] + (1.0f - b1) * (gi - mu[i]);
    float v = b2 * nu[i] + (1.0f - b2) * gi * gi;
    mu[i] = m;
    nu[i] = v;
    u[i] = (m / bc1) / (sqrtf(v / bc2) + eps);
}

__global__ void qwen3_bf16_adam_step_f32(
    float* __restrict__ p,
    float* __restrict__ m,
    float* __restrict__ v,
    const float* __restrict__ g,
    int n, float lr, float b1, float b2, float bc1, float bc2, float eps)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    float mi = b1 * m[i] + (1.0f - b1) * gi;
    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    p[i] -= lr * (mi / bc1) / (sqrtf(vi / bc2) + eps);
}

// Per-row cross-entropy in bits from FP32 logits: (lse - logits[r, targets[r]]) / ln(2).
// Grid: (rows), Block: 256.
__global__ void qwen3_bf16_row_bits_f32(
    double* __restrict__ bits_out,
    int* __restrict__ nonfinite_flag,
    const float* __restrict__ logits,
    const int* __restrict__ targets,
    int rows, int V)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* row = logits + (size_t)r * V;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    __shared__ float wbuf[8];

    float mx = -1e30f;
    int bad = 0;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float val = row[v];
        if (isnan(val) || isinf(val)) bad = 1;
        mx = fmaxf(mx, val);
    }
    if (bad) atomicExch(nonfinite_flag, 1);
    mx = warp_reduce_max(mx);
    if (lane == 0) wbuf[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? wbuf[lane] : -1e30f;
        v = warp_reduce_max(v);
        if (lane == 0) wbuf[0] = v;
    }
    __syncthreads();
    mx = wbuf[0];

    float sum_exp = 0.0f;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        sum_exp += expf(row[v] - mx);
    }
    sum_exp = warp_reduce_sum(sum_exp);
    if (lane == 0) wbuf[warp] = sum_exp;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? wbuf[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0) {
            double lse = (double)mx + log((double)v);
            double tl = (double)row[targets[r]];
            bits_out[r] = (lse - tl) * 1.4426950408889634074;
        }
    }
}

__global__ void qwen3_bf16_max_abs_diff_f32(
    unsigned int* __restrict__ max_bits_out,
    const float* __restrict__ a,
    const float* __restrict__ b,
    int n)
{
    __shared__ float smem[256];
    float mx = 0.0f;
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
        float d = fabsf(a[i] - b[i]);
        if (isnan(d)) d = 1e38f;
        if (d > mx) mx = d;
    }
    smem[threadIdx.x] = mx;
    __syncthreads();
    for (int st = blockDim.x >> 1; st > 0; st >>= 1) {
        if (threadIdx.x < st && smem[threadIdx.x + st] > smem[threadIdx.x]) {
            smem[threadIdx.x] = smem[threadIdx.x + st];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicMax(max_bits_out, __float_as_uint(smem[0]));
    }
}

} // extern "C"
`
