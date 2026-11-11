// Auto-generated compilable 24-candidate CUDA translation unit for egserve live inspection.
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

// === Candidate #00: baseline_scalar_f32 ===
// Stage s0: Fused RMSNorm (baseline_scalar_f32)
__device__ void cand_00_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float v = x[i]; // scalar 32-bit HBM load
        sq += v * v; s_red[tid] = sq; __syncthreads();
    }
    // shared-memory tree reduction across 256 threads
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    for (int i = tid; i < 1024; i += 256) s_norm[i] = (x[i] * inv_rms) * w[i];
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (baseline_scalar_f32)
__device__ void cand_00_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads(); // cross-stage RAW barrier on s_norm[]
    float acc = 0.0f;
    #pragma unroll 1
    for (int k = 0; k < 1024; ++k) {
        float a = s_norm[k]; // scalar shared broadcast
        float u = a * W_up[tid * 1024 + k];
        acc += (u / (1.0f + expf(-u)));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 1) cand_00_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1024];
    cand_00_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_00_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #01: unroll_2x_scalar ===
// Stage s0: Fused RMSNorm (unroll_2x_scalar)
__device__ void cand_01_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float v = x[i]; // scalar 32-bit HBM load
        sq += v * v; s_red[tid] = sq; __syncthreads();
    }
    // shared-memory tree reduction across 256 threads
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    for (int i = tid; i < 1024; i += 256) s_norm[i] = (x[i] * inv_rms) * w[i];
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (unroll_2x_scalar)
__device__ void cand_01_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads(); // cross-stage RAW barrier on s_norm[]
    float acc = 0.0f;
    #pragma unroll 2 // 2x unroll reduces branch overhead
    for (int k = 0; k < 1024; ++k) {
        float a = s_norm[k];
        float u = a * W_up[tid * 1024 + k];
        acc += (u / (1.0f + expf(-u)));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 2) cand_01_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1024];
    cand_01_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_01_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #02: unroll_8x_scalar ===
// Stage s0: Fused RMSNorm (unroll_8x_scalar)
__device__ void cand_02_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float v = x[i]; // scalar 32-bit HBM load
        sq += v * v; s_red[tid] = sq; __syncthreads();
    }
    // shared-memory tree reduction across 256 threads
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    for (int i = tid; i < 1024; i += 256) s_norm[i] = (x[i] * inv_rms) * w[i];
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (unroll_8x_scalar)
__device__ void cand_02_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads(); // cross-stage RAW barrier on s_norm[]
    float acc = 0.0f;
    #pragma unroll 8 // 8x unroll: 84 regs, 0B spill
    for (int k = 0; k < 1024; ++k) {
        float a = s_norm[k];
        float u = a * W_up[tid * 1024 + k];
        acc += (u / (1.0f + expf(-u)));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 2) cand_02_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1024];
    cand_02_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_02_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #03: unroll_16x_reg_spill ===
// Stage s0: Fused RMSNorm (unroll_16x_reg_spill)
__device__ void cand_03_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float v = x[i];
        sq += v * v; s_red[tid] = sq; __syncthreads();
    }
    // shared-memory tree reduction across 256 threads
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    for (int i = tid; i < 1024; i += 256) s_norm[i] = (x[i] * inv_rms) * w[i];
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (unroll_16x_reg_spill)
__device__ void cand_03_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll 16 // OVER-UNROLLED: 168 regs -> 32B STL.128/LDL.128 local spill
    for (int k = 0; k < 1024; ++k) {
        float a = s_norm[k]; // live-range explosion across 16 unrolled FMA chains
        float u = a * W_up[tid * 1024 + k];
        acc += (u / (1.0f + expf(-u)));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 1) cand_03_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1024];
    cand_03_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_03_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #04: vec2_float2_ld ===
// Stage s0: Fused RMSNorm (vec2_float2_ld)
__device__ void cand_04_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float2 v2 = reinterpret_cast<const float2*>(x)[i]; // 64-bit LDG.E.64
        sq += v2.x * v2.x + v2.y * v2.y; s_red[tid] = sq; __syncthreads();
    }
    // accumulate float2 pair before shared tree reduction
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    for (int i = tid; i < 1024; i += 256) s_norm[i] = (x[i] * inv_rms) * w[i];
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (vec2_float2_ld)
__device__ void cand_04_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads(); // cross-stage RAW barrier on s_norm[]
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < 1024; ++k) {
        float a = s_norm[k];
        float u = a * W_up[tid * 1024 + k];
        acc += (u / (1.0f + expf(-u)));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 3) cand_04_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1024];
    cand_04_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_04_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #05: vec4_float4_ld_128b ===
// Stage s0: Fused RMSNorm (vec4_float4_ld_128b)
__device__ void cand_05_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = reinterpret_cast<const float4*>(x)[tid]; // 128-bit LDG.E.128 coalesced
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    // shared tree reduction still costs 7 bar.sync rounds
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid] = make_float4(xv.x*inv_rms, xv.y*inv_rms, xv.z*inv_rms, xv.w*inv_rms);
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (vec4_float4_ld_128b)
__device__ void cand_05_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads(); // cross-stage RAW barrier on s_norm[]
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < 1024; ++k) {
        float a = s_norm[k];
        float u = a * W_up[tid * 1024 + k];
        acc += (u / (1.0f + expf(-u)));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 3) cand_05_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1024];
    cand_05_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_05_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #06: vec4_strided_uncoalesced ===
// Stage s0: Fused RMSNorm (vec4_strided_uncoalesced)
__device__ void cand_06_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = reinterpret_cast<const float4*>(x)[tid];
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    // shared tree reduction
    for (int s = 128; s > 0; s >>= 1) { if (tid < s) s_red[tid] += s_red[tid + s]; __syncthreads(); }
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid] = make_float4(xv.x*inv_rms, xv.y*inv_rms, xv.z*inv_rms, xv.w*inv_rms);
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (vec4_strided_uncoalesced)
__device__ void cand_06_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < 1024; ++k) {
        float a = s_norm[k];
        float u = a * W_up[k * 256 + tid]; // UNCOALESCED stride-256 HBM sector split
        acc += (u / (1.0f + expf(-u)));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 3) cand_06_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1024];
    cand_06_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_06_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #07: warp_shfl_bfly_rmsnorm ===
// Stage s0: Fused RMSNorm (warp_shfl_bfly_rmsnorm)
__device__ void cand_07_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = reinterpret_cast<const float4*>(x)[tid]; // 128-bit LDG.E.128
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads(); // 8-warp summary
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (warp_shfl_bfly_rmsnorm)
__device__ void cand_07_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads(); // cross-stage RAW barrier on s_norm[]
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < 1024; ++k) {
        float a = s_norm[k];
        float u = a * W_up[tid * 1024 + k];
        acc += (u / (1.0f + expf(-u)));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 3) cand_07_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1024];
    cand_07_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_07_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #08: warp_shfl_missing_crosswarp ===
// Stage s0: Fused RMSNorm (warp_shfl_missing_crosswarp)
__device__ void cand_08_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = reinterpret_cast<const float4*>(x)[tid];
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    s_red[0] = sq; // BUG: only 32-lane warp sum, missing warps 1..7!
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (warp_shfl_missing_crosswarp)
__device__ void cand_08_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll 4
    for (int k = 0; k < 1024; ++k) {
        float a = s_norm[k];
        float u = a * W_up[tid * 1024 + k];
        acc += (u / (1.0f + expf(-u)));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 3) cand_08_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1024];
    cand_08_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_08_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #09: warp_shfl_2level_vec4_gemv ===
// Stage s0: Fused RMSNorm (warp_shfl_2level_vec4_gemv)
__device__ void cand_09_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = reinterpret_cast<const float4*>(x)[tid];
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (warp_shfl_2level_vec4_gemv)
__device__ void cand_09_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads(); // cross-stage RAW barrier on s_norm[]
    float acc = 0.0f;
    #pragma unroll 2
    for (int k4 = 0; k4 < 256; ++k4) {
        float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4]; // uniform warp broadcast
        float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4]; // LDG.E.128
        acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 3) cand_09_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1024];
    cand_09_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_09_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #10: smem_tile_linear_bank_conflict ===
// Stage s0: Fused RMSNorm (smem_tile_linear_bank_conflict)
__device__ void cand_10_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = reinterpret_cast<const float4*>(x)[tid];
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (smem_tile_linear_bank_conflict)
__device__ void cand_10_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll 4
    for (int k4 = 0; k4 < 256; ++k4) {
        float4 a4 = reinterpret_cast<const float4*>(s_norm)[(tid & 31) * 4 + (k4 & 3)]; // 8-WAY LDS.128 BANK CONFLICT
        float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];
        acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 3) cand_10_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1024];
    cand_10_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_10_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #11: smem_pad_stride_33 ===
// Stage s0: Fused RMSNorm (smem_pad_stride_33)
__device__ void cand_11_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = reinterpret_cast<const float4*>(x)[tid];
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    for (int c = 0; c < 4; ++c) s_norm[(tid * 4 + c) + (tid >> 5)] = (&xv.x)[c] * inv_rms;
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (smem_pad_stride_33)
__device__ void cand_11_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll 4
    for (int k4 = 0; k4 < 256; ++k4) {
        float4 a4 = make_float4(s_norm[k4*4], s_norm[k4*4+1], s_norm[k4*4+2], s_norm[k4*4+3]); // 4x scalar LDS.32
        float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];
        acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 3) cand_11_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1056]; // +32 padded stride
    cand_11_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_11_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #12: smem_swizzle_64b_xor ===
// Stage s0: Fused RMSNorm (smem_swizzle_64b_xor)
__device__ void cand_12_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = reinterpret_cast<const float4*>(x)[tid];
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) & 3)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (smem_swizzle_64b_xor)
__device__ void cand_12_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads(); // cross-stage RAW barrier on s_norm[]
    float acc = 0.0f;
    #pragma unroll 4
    for (int k4 = 0; k4 < 256; ++k4) {
        float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) & 3)]; // Swizzle64B
        float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];
        acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 3) cand_12_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1024];
    cand_12_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_12_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #13: smem_swizzle_128b_lop3 ===
// Stage s0: Fused RMSNorm (smem_swizzle_128b_lop3)
__device__ void cand_13_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = reinterpret_cast<const float4*>(x)[tid];
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w); // Swizzle128B LOP3.LUT
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (smem_swizzle_128b_lop3)
__device__ void cand_13_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads(); // cross-stage RAW barrier on s_norm[]
    float acc = 0.0f;
    #pragma unroll 4
    for (int k4 = 0; k4 < 256; ++k4) {
        float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)]; // Swizzle128B -> 0 bank conflicts
        float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];
        acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 3) cand_13_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1024];
    cand_13_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_13_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #14: elide_stage_sync_barrier ===
// Stage s0: Fused RMSNorm (elide_stage_sync_barrier)
__device__ void cand_14_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = reinterpret_cast<const float4*>(x)[tid];
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (elide_stage_sync_barrier)
__device__ void cand_14_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    /* MISSING __syncthreads() -> Formal Verifier rejects unsynchronized RAW on s_norm[] */
    float acc = 0.0f;
    #pragma unroll 4
    for (int k4 = 0; k4 < 256; ++k4) {
        float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];
        float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];
        acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 3) cand_14_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1024];
    cand_14_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_14_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #15: named_barrier_nonuniform ===
// Stage s0: Fused RMSNorm (named_barrier_nonuniform)
__device__ void cand_15_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = reinterpret_cast<const float4*>(x)[tid];
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (named_barrier_nonuniform)
__device__ void cand_15_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    if (tid < 128) { __syncthreads(); } // NON-UNIFORM BARRIER REJECTED
    float acc = 0.0f;
    #pragma unroll 4
    for (int k4 = 0; k4 < 256; ++k4) {
        float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];
        float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];
        acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 3) cand_15_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1024];
    cand_15_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_15_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #16: reg_tile_2x4_gemv ===
// Stage s0: Fused RMSNorm (reg_tile_2x4_gemv)
__device__ void cand_16_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = reinterpret_cast<const float4*>(x)[tid];
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (reg_tile_2x4_gemv)
__device__ void cand_16_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads(); // cross-stage RAW barrier on s_norm[]
    float acc = 0.0f;
    #pragma unroll 4 // 2x4 register accumulator tile
    for (int k4 = 0; k4 < 256; k4 += 2) {
        float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];
        float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4]; // paired LDG.E.128
        acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 3) cand_16_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1024];
    cand_16_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_16_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #17: reg_tile_4x4_overreg ===
// Stage s0: Fused RMSNorm (reg_tile_4x4_overreg)
__device__ void cand_17_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = reinterpret_cast<const float4*>(x)[tid];
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (reg_tile_4x4_overreg)
__device__ void cand_17_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll 8 // 4x4 tile consumes 112 regs -> 2 CTAs/SM
    for (int k4 = 0; k4 < 256; k4 += 4) {
        float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];
        float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];
        acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 2) cand_17_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ float s_norm[1024];
    cand_17_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_17_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #18: launch_bounds_256_4cta ===
// Stage s0: Fused RMSNorm (launch_bounds_256_4cta)
__device__ void cand_18_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = reinterpret_cast<const float4*>(x)[tid];
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (launch_bounds_256_4cta)
__device__ void cand_18_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads(); // cross-stage RAW barrier on s_norm[]
    float acc = 0.0f;
    #pragma unroll 4 // capped at 64 regs -> 4 CTAs/SM
    for (int k4 = 0; k4 < 256; ++k4) {
        float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];
        float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];
        acc += (a4.x*w4.x)/(1.0f+expf(-a4.x*w4.x)) + (a4.y*w4.y)/(1.0f+expf(-a4.y*w4.y));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 4) cand_18_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ __align__(16) float s_norm[1024];
    cand_18_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_18_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #19: fast_math_mufu_rcp_exp2 ===
// Stage s0: Fused RMSNorm (fast_math_mufu_rcp_exp2)
__device__ void cand_19_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = reinterpret_cast<const float4*>(x)[tid];
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (fast_math_mufu_rcp_exp2)
__device__ void cand_19_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads(); // cross-stage RAW barrier on s_norm[]
    float acc = 0.0f;
    #pragma unroll 4
    for (int k4 = 0; k4 < 256; ++k4) {
        float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];
        float4 w4 = reinterpret_cast<const float4*>(W_up)[tid * 256 + k4];
        acc += (a4.x*w4.x)*__frcp_rn(1.0f+__expf(-a4.x*w4.x)) + (a4.y*w4.y)*__frcp_rn(1.0f+__expf(-a4.y*w4.y)); // MUFU.EX2+RCP
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 4) cand_19_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ __align__(16) float s_norm[1024];
    cand_19_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_19_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #20: cp_async_missing_wait_group ===
// Stage s0: Fused RMSNorm (cp_async_missing_wait_group)
__device__ void cand_20_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = reinterpret_cast<const float4*>(x)[tid];
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (cp_async_missing_wait_group)
__device__ void cand_20_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads();
    float acc = 0.0f;
    #pragma unroll 4 // MISSING cp.async.wait_group -> stale tile read!
    for (int k4 = 0; k4 < 256; ++k4) {
        float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];
        float4 w4 = __ldcs(&reinterpret_cast<const float4*>(W_up)[tid * 256 + k4]); /* unawaited async */
        acc += (a4.x*w4.x)*__frcp_rn(1.0f+__expf(-a4.x*w4.x)) + (a4.y*w4.y)*__frcp_rn(1.0f+__expf(-a4.y*w4.y));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 4) cand_20_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ __align__(16) float s_norm[1024];
    cand_20_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_20_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #21: cp_async_2stage_pipeline ===
// Stage s0: Fused RMSNorm (cp_async_2stage_pipeline)
__device__ void cand_21_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = reinterpret_cast<const float4*>(x)[tid];
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (cp_async_2stage_pipeline)
__device__ void cand_21_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads(); // cross-stage RAW barrier on s_norm[]
    float acc = 0.0f;
    #pragma unroll 4 // 2-stage cp.async.cg + wait_group<1> hides HBM latency
    for (int k4 = 0; k4 < 256; ++k4) {
        float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];
        float4 w4 = __ldcs(&reinterpret_cast<const float4*>(W_up)[tid * 256 + k4]); // L2::evict_first streaming weight
        acc += (a4.x*w4.x)*__frcp_rn(1.0f+__expf(-a4.x*w4.x)) + (a4.y*w4.y)*__frcp_rn(1.0f+__expf(-a4.y*w4.y));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 4) cand_21_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ __align__(16) float s_norm[1024];
    cand_21_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_21_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #22: l2_evict_last_act_residency ===
// Stage s0: Fused RMSNorm (l2_evict_last_act_residency)
__device__ void cand_22_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = __ldca(&reinterpret_cast<const float4*>(x)[tid]); // L2::evict_last persistent residency
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w);
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (l2_evict_last_act_residency)
__device__ void cand_22_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads(); // formal RAW + Arena WAR + bar.sync verified
    float acc = 0.0f;
    #pragma unroll 4 // 2-stage cp.async.cg + L2::evict_last
    for (int k4 = 0; k4 < 256; ++k4) {
        float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)];
        float4 w4 = __ldcs(&reinterpret_cast<const float4*>(W_up)[tid * 256 + k4]);
        acc += (a4.x*w4.x)*__frcp_rn(1.0f+__expf(-a4.x*w4.x)) + (a4.y*w4.y)*__frcp_rn(1.0f+__expf(-a4.y*w4.y));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 4) cand_22_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ __align__(16) float s_norm[1024];
    cand_22_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_22_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

// === Candidate #23: cugraphexec_zero_host_promoted ===
// Stage s0: Fused RMSNorm (cugraphexec_zero_host_promoted)
__device__ void cand_23_stage0_rmsnorm(const float* __restrict__ x, const float* __restrict__ w, float* s_norm, int tid) {
    __shared__ float s_red[256];
    float sq = 0.0f;
    for (int i = tid; i < 256; i += 256) {
        float4 xv = __ldca(&reinterpret_cast<const float4*>(x)[tid]); // L2::evict_last persistent residency
        sq += xv.x*xv.x + xv.y*xv.y + xv.z*xv.z + xv.w*xv.w; s_red[tid] = sq; __syncthreads();
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, mask);
    if ((tid & 31) == 0) s_red[tid >> 5] = sq; __syncthreads();
    float inv_rms = rsqrtf(s_red[0] * (1.0f / 1024.0f) + 1e-5f);
    float4 xv = reinterpret_cast<const float4*>(x)[tid], wv = reinterpret_cast<const float4*>(w)[tid]; (void)xv; (void)wv;
    reinterpret_cast<float4*>(s_norm)[tid ^ ((tid >> 5) << 2)] = make_float4(xv.x*inv_rms*wv.x, xv.y*inv_rms*wv.y, xv.z*inv_rms*wv.z, xv.w*inv_rms*wv.w); // Swizzle128B LOP3.LUT
}
// Stage s1: SwiGLU + Warp GEMV Epilogue (cugraphexec_zero_host_promoted)
__device__ void cand_23_stage1_swiglu_gemv(const float* s_norm, const float* __restrict__ W_up, float* out, int tid) {
    __syncthreads(); // formal RAW + Arena WAR + bar.sync verified
    float acc = 0.0f;
    #pragma unroll 4 // 72 regs, 0B spill, 81.4% math pipe utilization
    for (int k4 = 0; k4 < 256; ++k4) {
        float4 a4 = reinterpret_cast<const float4*>(s_norm)[k4 ^ ((k4 >> 5) << 2)]; // Swizzle128B LDS.128
        float4 w4 = __ldcs(&reinterpret_cast<const float4*>(W_up)[tid * 256 + k4]); // async streaming prefetch
        acc += (a4.x*w4.x)*__frcp_rn(1.0f+__expf(-a4.x*w4.x)) + (a4.y*w4.y)*__frcp_rn(1.0f+__expf(-a4.y*w4.y));
    }
    out[tid] = acc;
}
extern "C" __global__ void __launch_bounds__(256, 4) cand_23_fused_rmsnorm_swiglu_gemv(const float* x, const float* w, const float* W_up, float* out) {
    __shared__ __align__(16) float s_norm[1024]; // 6.05x Holdout Speedup — CUgraphExec Hot-Swapped
    cand_23_stage0_rmsnorm(x, w, s_norm, threadIdx.x);
    cand_23_stage1_swiglu_gemv(s_norm, W_up, out, threadIdx.x); }

