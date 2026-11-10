//go:build !darwin && !tpu

package main

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

const (
	serveMegaMaxRows      = 4
	serveMegaThreads      = 256
	serveMegaMinCTAsPerSM = 3
	serveMegaProfSlots    = 11
)

// Indices into ServePersistentDecodeMegakernel's optional prof_ns array (CTA 0
// thread 0 %globaltimer nanosecond accumulators when prof_ns != nullptr).
const (
	serveMegaProfGridBarrier = iota
	serveMegaProfEmbed
	serveMegaProfInNorm
	serveMegaProfQKV
	serveMegaProfRoPEKV
	serveMegaProfGQAAttn
	serveMegaProfOProj
	serveMegaProfPostNorm
	serveMegaProfGateUpSwiGLU
	serveMegaProfDownProj
	serveMegaProfFinalNorm
)

// serveMegakernelSource is the NVRTC CUDA C++ source for the persistent
// cooperative decode megakernel used by serveStep when LLAMA_SERVE_MEGAKERNEL=1
// for M <= 4 decode steps.
//
// All NumHiddenLayers transformer decoder layers (`Embed -> [RMSNorm -> QKV ->
// RoPE + KV Store -> GQA Causal Decode Attention -> O Proj + Residual -> Post
// RMSNorm -> GateUp + SwiGLU -> Down Proj + Residual] x Layers -> Final
// RMSNorm`) execute inside a single persistent cooperative grid launch.
//
// Linear projections load each 128-bit `uint4` (8 x BF16) weight vector from
// DRAM once and apply it across all `M` (`1..4`) active rows in registers.
// Inter-stage grid barriers use a single 64-bit monotonic epoch-tagged ready
// counter (`(uint64_t(epoch) << 32) | count`) that self-advances its epoch on
// every barrier arrival, requiring zero host `cudaMemsetAsync` between decode
// steps or CUDA graph replays.
const serveMegakernelSource = `
#define MEGA_WARP 32
#define MEGA_FULL 0xffffffffu

typedef unsigned short mega_bf16;

struct ServeMegaLayerDesc {
    const mega_bf16* in_norm;
    const mega_bf16* post_norm;
    const mega_bf16* w_qkv;
    const mega_bf16* w_o;
    const mega_bf16* w_gate_up;
    const mega_bf16* w_down;
};

__device__ __forceinline__ bool mega_aligned16(const void* p) {
    return (((unsigned long long)p) & 15ULL) == 0ULL;
}

__device__ __forceinline__ unsigned long long mega_globaltimer() {
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
}

__device__ __forceinline__ float mega_bf(mega_bf16 b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ float mega_bf_lo(unsigned int pair) {
    return __uint_as_float(pair << 16);
}

__device__ __forceinline__ float mega_bf_hi(unsigned int pair) {
    return __uint_as_float(pair & 0xffff0000u);
}

__device__ __forceinline__ mega_bf16 mega_tobf(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return (mega_bf16)((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return (mega_bf16)(u >> 16);
}

__device__ __forceinline__ unsigned int mega_pack_bf2(float a, float b) {
    return ((unsigned int)mega_tobf(a)) | (((unsigned int)mega_tobf(b)) << 16);
}

__device__ __forceinline__ float mega_dot8_bf16(uint4 xv, uint4 wv) {
    float acc = 0.0f;
    acc = fmaf(mega_bf_lo(xv.x), mega_bf_lo(wv.x), acc);
    acc = fmaf(mega_bf_hi(xv.x), mega_bf_hi(wv.x), acc);
    acc = fmaf(mega_bf_lo(xv.y), mega_bf_lo(wv.y), acc);
    acc = fmaf(mega_bf_hi(xv.y), mega_bf_hi(wv.y), acc);
    acc = fmaf(mega_bf_lo(xv.z), mega_bf_lo(wv.z), acc);
    acc = fmaf(mega_bf_hi(xv.z), mega_bf_hi(wv.z), acc);
    acc = fmaf(mega_bf_lo(xv.w), mega_bf_lo(wv.w), acc);
    acc = fmaf(mega_bf_hi(xv.w), mega_bf_hi(wv.w), acc);
    return acc;
}

__device__ __forceinline__ float mega_warp_sum(float v) {
    #pragma unroll
    for (int o = MEGA_WARP / 2; o > 0; o >>= 1) {
        v += __shfl_xor_sync(MEGA_FULL, v, o);
    }
    return v;
}

__device__ __forceinline__ float mega_block_sum(float v, float* red) {
    int lane = threadIdx.x % MEGA_WARP;
    int wid = threadIdx.x / MEGA_WARP;
    int nw = blockDim.x / MEGA_WARP;
    v = mega_warp_sum(v);
    __syncthreads();
    if (lane == 0) {
        red[wid] = v;
    }
    __syncthreads();
    v = (lane < nw) ? red[lane] : 0.0f;
    return mega_warp_sum(v);
}

__device__ __forceinline__ void serve_mega_rmsnorm_row(
    const float* __restrict__ xr,
    const mega_bf16* __restrict__ w_norm,
    mega_bf16* __restrict__ nr,
    float* s_red,
    int h,
    float eps
) {
    if (((h & 7) == 0) && mega_aligned16(xr) && mega_aligned16(w_norm) && mega_aligned16(nr)) {
        const int vec8 = h >> 3;
        const float4* xr4 = reinterpret_cast<const float4*>(xr);
        const uint4* wn4 = reinterpret_cast<const uint4*>(w_norm);
        uint4* nr4 = reinterpret_cast<uint4*>(nr);
        float ss = 0.0f;
        for (int v = threadIdx.x; v < vec8; v += blockDim.x) {
            float4 f0 = xr4[v * 2 + 0];
            float4 f1 = xr4[v * 2 + 1];
            ss = fmaf(f0.x, f0.x, ss);
            ss = fmaf(f0.y, f0.y, ss);
            ss = fmaf(f0.z, f0.z, ss);
            ss = fmaf(f0.w, f0.w, ss);
            ss = fmaf(f1.x, f1.x, ss);
            ss = fmaf(f1.y, f1.y, ss);
            ss = fmaf(f1.z, f1.z, ss);
            ss = fmaf(f1.w, f1.w, ss);
        }
        float scale = rsqrtf(mega_block_sum(ss, s_red) / (float)h + eps);
        for (int v = threadIdx.x; v < vec8; v += blockDim.x) {
            float4 f0 = xr4[v * 2 + 0];
            float4 f1 = xr4[v * 2 + 1];
            uint4 wv = wn4[v];
            uint4 out;
            out.x = mega_pack_bf2(f0.x * scale * mega_bf_lo(wv.x), f0.y * scale * mega_bf_hi(wv.x));
            out.y = mega_pack_bf2(f0.z * scale * mega_bf_lo(wv.y), f0.w * scale * mega_bf_hi(wv.y));
            out.z = mega_pack_bf2(f1.x * scale * mega_bf_lo(wv.z), f1.y * scale * mega_bf_hi(wv.z));
            out.w = mega_pack_bf2(f1.z * scale * mega_bf_lo(wv.w), f1.w * scale * mega_bf_hi(wv.w));
            nr4[v] = out;
        }
        __syncthreads();
    } else {
        float ss = 0.0f;
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            float v = xr[c];
            ss += v * v;
        }
        float scale = rsqrtf(mega_block_sum(ss, s_red) / (float)h + eps);
        for (int c = threadIdx.x; c < h; c += blockDim.x) {
            nr[c] = mega_tobf(xr[c] * scale * mega_bf(w_norm[c]));
        }
        __syncthreads();
    }
}

// Epoch-tagged 64-bit monotonic grid barrier with optional CTA-0 %globaltimer
// stage/barrier accounting when prof_ns != nullptr.
__device__ __forceinline__ void serve_mega_grid_sync(
    unsigned long long* ready_epoch,
    int omit_sync,
    unsigned long long* prof_ns,
    int stage_slot,
    unsigned long long* t_cursor
) {
    __syncthreads();
    const bool do_prof = (prof_ns != nullptr && blockIdx.x == 0u && threadIdx.x == 0u);
    unsigned long long t_sync0 = 0ULL;
    if (do_prof) {
        t_sync0 = mega_globaltimer();
        prof_ns[stage_slot] += (t_sync0 - *t_cursor);
    }
    if (omit_sync == 0 && gridDim.x > 1u) {
        if (threadIdx.x == 0u) {
            __threadfence();
            unsigned long long prev = atomicAdd(ready_epoch, 1ULL);
            unsigned int cur_epoch = (unsigned int)(prev >> 32);
            unsigned int next_epoch = cur_epoch + 1u;
            unsigned int count = (unsigned int)(prev & 0xffffffffULL) + 1u;
            if (count == (unsigned int)gridDim.x) {
                unsigned long long next_val = ((unsigned long long)next_epoch << 32);
                atomicExch(ready_epoch, next_val);
                __threadfence();
            } else {
                volatile unsigned long long* vready = (volatile unsigned long long*)ready_epoch;
                while ((unsigned int)(*vready >> 32) == cur_epoch) {
                    __nanosleep(32);
                }
                __threadfence();
            }
        }
        __syncthreads();
    }
    if (do_prof) {
        unsigned long long t_sync1 = mega_globaltimer();
        prof_ns[0] += (t_sync1 - t_sync0);
        *t_cursor = t_sync1;
    }
}

// Register-blocked multi-row BF16 linear projection: loads each weight row once
// via 128-bit uint4 (8 x BF16) loads and accumulates all M rows in registers.
template <int M, bool ADD_RESIDUAL>
__device__ __forceinline__ void serve_mega_linear_rows(
    const mega_bf16* __restrict__ x_bf16,
    const mega_bf16* __restrict__ w_bf16,
    float* __restrict__ out_f32,
    int in_dim,
    int out_dim,
    int global_warp,
    int total_warps,
    int lane,
    int omit_residual
) {
    const bool vec8 = ((in_dim & 7) == 0) && mega_aligned16(x_bf16) && mega_aligned16(w_bf16);
    if (vec8) {
        const int vec_len = in_dim >> 3;
        const int x_stride4 = in_dim >> 3;
        const uint4* x4_base = reinterpret_cast<const uint4*>(x_bf16);
        for (int o = global_warp; o < out_dim; o += total_warps) {
            const uint4* wr4 = reinterpret_cast<const uint4*>(w_bf16 + (long long)o * in_dim);
            float acc[M];
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                acc[r] = 0.0f;
            }
            for (int v = lane; v < vec_len; v += MEGA_WARP) {
                uint4 wv = wr4[v];
                #pragma unroll
                for (int r = 0; r < M; ++r) {
                    uint4 xv = x4_base[(long long)r * x_stride4 + v];
                    acc[r] += mega_dot8_bf16(xv, wv);
                }
            }
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                float sum = mega_warp_sum(acc[r]);
                if (lane == 0) {
                    long long idx = (long long)r * out_dim + o;
                    if (ADD_RESIDUAL && omit_residual == 0) {
                        out_f32[idx] += sum;
                    } else {
                        out_f32[idx] = sum;
                    }
                }
            }
        }
    } else {
        for (int o = global_warp; o < out_dim; o += total_warps) {
            const mega_bf16* wr = w_bf16 + (long long)o * in_dim;
            float acc[M];
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                acc[r] = 0.0f;
            }
            for (int c = lane; c < in_dim; c += MEGA_WARP) {
                float wv = mega_bf(wr[c]);
                #pragma unroll
                for (int r = 0; r < M; ++r) {
                    acc[r] = fmaf(mega_bf(x_bf16[(long long)r * in_dim + c]), wv, acc[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                float sum = mega_warp_sum(acc[r]);
                if (lane == 0) {
                    long long idx = (long long)r * out_dim + o;
                    if (ADD_RESIDUAL && omit_residual == 0) {
                        out_f32[idx] += sum;
                    } else {
                        out_f32[idx] = sum;
                    }
                }
            }
        }
    }
}

// Register-blocked multi-row fused Gate+Up projection + SwiGLU epilogue: loads
// gate and up uint4 weight tiles once and shares the M activation uint4 loads
// across both gate and up in registers.
template <int M>
__device__ __forceinline__ void serve_mega_gate_up_swiglu_rows(
    const mega_bf16* __restrict__ norm_x_bf16,
    const mega_bf16* __restrict__ w_gate_up,
    mega_bf16* __restrict__ act_bf16,
    int h,
    int inter,
    int global_warp,
    int total_warps,
    int lane
) {
    const bool vec8 = ((h & 7) == 0) && mega_aligned16(norm_x_bf16) && mega_aligned16(w_gate_up);
    if (vec8) {
        const int vec_len = h >> 3;
        const uint4* x4_base = reinterpret_cast<const uint4*>(norm_x_bf16);
        for (int i = global_warp; i < inter; i += total_warps) {
            const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate_up + (long long)i * h);
            const uint4* wu4 = reinterpret_cast<const uint4*>(w_gate_up + (long long)(inter + i) * h);
            float gate[M];
            float up[M];
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                gate[r] = 0.0f;
                up[r] = 0.0f;
            }
            for (int v = lane; v < vec_len; v += MEGA_WARP) {
                uint4 wgv = wg4[v];
                uint4 wuv = wu4[v];
                #pragma unroll
                for (int r = 0; r < M; ++r) {
                    uint4 xv = x4_base[(long long)r * vec_len + v];
                    gate[r] += mega_dot8_bf16(xv, wgv);
                    up[r] += mega_dot8_bf16(xv, wuv);
                }
            }
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                float gr = mega_warp_sum(gate[r]);
                float ur = mega_warp_sum(up[r]);
                if (lane == 0) {
                    float silu = gr / (1.0f + __expf(-gr));
                    act_bf16[(long long)r * inter + i] = mega_tobf(silu * ur);
                }
            }
        }
    } else {
        for (int i = global_warp; i < inter; i += total_warps) {
            const mega_bf16* wg = w_gate_up + (long long)i * h;
            const mega_bf16* wu = w_gate_up + (long long)(inter + i) * h;
            float gate[M];
            float up[M];
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                gate[r] = 0.0f;
                up[r] = 0.0f;
            }
            for (int c = lane; c < h; c += MEGA_WARP) {
                float wgv = mega_bf(wg[c]);
                float wuv = mega_bf(wu[c]);
                #pragma unroll
                for (int r = 0; r < M; ++r) {
                    float xv = mega_bf(norm_x_bf16[(long long)r * h + c]);
                    gate[r] = fmaf(xv, wgv, gate[r]);
                    up[r] = fmaf(xv, wuv, up[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                float gr = mega_warp_sum(gate[r]);
                float ur = mega_warp_sum(up[r]);
                if (lane == 0) {
                    float silu = gr / (1.0f + __expf(-gr));
                    act_bf16[(long long)r * inter + i] = mega_tobf(silu * ur);
                }
            }
        }
    }
}

template <int M>
__device__ __forceinline__ void serve_mega_run_layers(
    const mega_bf16* __restrict__ embed,
    const int* __restrict__ tokens,
    const int* __restrict__ slots,
    const int* __restrict__ pos,
    const int* __restrict__ out_idx,
    const ServeMegaLayerDesc* __restrict__ layer_descs,
    const mega_bf16* __restrict__ final_norm,
    const float* __restrict__ inv_freq,
    mega_bf16* __restrict__ k_cache,
    mega_bf16* __restrict__ v_cache,
    float* __restrict__ x_buf,
    float* __restrict__ qkv_buf,
    mega_bf16* __restrict__ attn_bf16,
    mega_bf16* __restrict__ act_bf16,
    mega_bf16* __restrict__ norm_x_bf16,
    unsigned long long* __restrict__ ready_epoch,
    unsigned long long* __restrict__ prof_ns,
    float* s_red,
    float* s_m,
    float* s_l,
    float (*s_acc)[128],
    int mo,
    int h,
    int inter,
    int q_heads,
    int kv_heads,
    int head_dim,
    int max_seq,
    int layers,
    float eps,
    float attn_scale,
    int omit_sync,
    int omit_residual
) {
    const int warps_per_cta = blockDim.x / MEGA_WARP;
    const int total_warps = gridDim.x * warps_per_cta;
    const int wid = threadIdx.x / MEGA_WARP;
    const int lane = threadIdx.x % MEGA_WARP;
    const int global_warp = blockIdx.x * warps_per_cta + wid;
    const int q_dim = q_heads * head_dim;
    const int kv_dim = kv_heads * head_dim;
    const int qkv_dim = q_dim + 2 * kv_dim;
    const int group = q_heads / kv_heads;
    const int half = head_dim / 2;

    unsigned long long t_cursor = 0ULL;
    if (prof_ns != nullptr && blockIdx.x == 0u && threadIdx.x == 0u) {
        t_cursor = mega_globaltimer();
    }

    // 1. Embedding lookup into x_buf [M, h].
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < M * h; idx += gridDim.x * blockDim.x) {
        int r = idx / h;
        int c = idx % h;
        int tok = tokens[r];
        x_buf[idx] = mega_bf(embed[(long long)tok * h + c]);
    }
    serve_mega_grid_sync(ready_epoch, omit_sync, prof_ns, 1, &t_cursor);

    // 2. Persistent cooperative loop over all transformer decoder layers.
    for (int layer = 0; layer < layers; ++layer) {
        const ServeMegaLayerDesc desc = layer_descs[layer];

        // Stage 2a: Input RMSNorm (x_buf -> norm_x_bf16).
        for (int r = blockIdx.x; r < M; r += gridDim.x) {
            serve_mega_rmsnorm_row(x_buf + (long long)r * h, desc.in_norm, norm_x_bf16 + (long long)r * h, s_red, h, eps);
        }
        serve_mega_grid_sync(ready_epoch, omit_sync, prof_ns, 2, &t_cursor);

        // Stage 2b: Register-blocked QKV linear projection (norm_x_bf16 x w_qkv -> qkv_buf).
        serve_mega_linear_rows<M, false>(norm_x_bf16, desc.w_qkv, qkv_buf, h, qkv_dim, global_warp, total_warps, lane, 0);
        serve_mega_grid_sync(ready_epoch, omit_sync, prof_ns, 3, &t_cursor);

        // Stage 2c: Half-split RoPE + KV Cache Store into k_cache / v_cache.
        for (int r = blockIdx.x; r < M; r += gridDim.x) {
            int slot = slots[r];
            if (slot >= 0) {
                int p = pos[r];
                float* row = qkv_buf + (long long)r * qkv_dim;
                long long base = (((long long)slot * layers + layer) * max_seq + p) * kv_dim;
                int pairs = (q_heads + kv_heads) * half;
                for (int t = threadIdx.x; t < pairs; t += blockDim.x) {
                    int head = t / half;
                    int i = t % half;
                    float s_val, c_val;
                    sincosf((float)p * inv_freq[i], &s_val, &c_val);
                    float* v = row + head * head_dim;
                    float a = v[i];
                    float b = v[i + half];
                    float ra = a * c_val - b * s_val;
                    float rb = b * c_val + a * s_val;
                    if (head < q_heads) {
                        v[i] = ra;
                        v[i + half] = rb;
                    } else {
                        int kh = head - q_heads;
                        k_cache[base + kh * head_dim + i] = mega_tobf(ra);
                        k_cache[base + kh * head_dim + i + half] = mega_tobf(rb);
                    }
                }
                const float* vrow = row + (q_heads + kv_heads) * head_dim;
                for (int t = threadIdx.x; t < kv_dim; t += blockDim.x) {
                    v_cache[base + t] = mega_tobf(vrow[t]);
                }
            }
        }
        serve_mega_grid_sync(ready_epoch, omit_sync, prof_ns, 4, &t_cursor);

        // Stage 2d: Grouped-Query Causal Decode Attention with online softmax -> attn_bf16.
        for (int item = blockIdx.x; item < M * q_heads; item += gridDim.x) {
            int r = item / q_heads;
            int qh = item % q_heads;
            int slot = slots[r];
            mega_bf16* out_head = attn_bf16 + (long long)(r * q_heads + qh) * head_dim;
            if (slot < 0) {
                for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                    out_head[d] = 0u;
                }
            } else {
                int p = pos[r];
                int kh = qh / group;
                const float* q_head = qkv_buf + (long long)r * qkv_dim + qh * head_dim;
                long long kv_base = ((long long)slot * layers + layer) * max_seq * kv_dim + kh * head_dim;

                float q_reg[4];
                float acc_reg[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int d = lane + k * MEGA_WARP;
                    q_reg[k] = (d < head_dim) ? (q_head[d] * attn_scale) : 0.0f;
                    acc_reg[k] = 0.0f;
                }
                float m_w = -3.402823466e+38f;
                float l_w = 0.0f;

                for (int t = wid; t <= p; t += warps_per_cta) {
                    const mega_bf16* kt = k_cache + kv_base + (long long)t * kv_dim;
                    const mega_bf16* vt = v_cache + kv_base + (long long)t * kv_dim;
                    float dot = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int d = lane + k * MEGA_WARP;
                        if (d < head_dim) {
                            dot += q_reg[k] * mega_bf(kt[d]);
                        }
                    }
                    dot = mega_warp_sum(dot);
                    float mn = fmaxf(m_w, dot);
                    float c_scale = __expf(m_w - mn);
                    float e_val = __expf(dot - mn);
                    l_w = l_w * c_scale + e_val;
                    m_w = mn;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int d = lane + k * MEGA_WARP;
                        if (d < head_dim) {
                            acc_reg[k] = acc_reg[k] * c_scale + e_val * mega_bf(vt[d]);
                        }
                    }
                }

                if (lane == 0) {
                    s_m[wid] = m_w;
                    s_l[wid] = l_w;
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int d = lane + k * MEGA_WARP;
                    if (d < head_dim) {
                        s_acc[wid][d] = acc_reg[k];
                    }
                }
                __syncthreads();

                for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                    float mg = s_m[0];
                    for (int w = 1; w < warps_per_cta; ++w) {
                        mg = fmaxf(mg, s_m[w]);
                    }
                    float a_sum = 0.0f;
                    float l_sum = 0.0f;
                    for (int w = 0; w < warps_per_cta; ++w) {
                        if (s_l[w] > 0.0f) {
                            float c_scale = __expf(s_m[w] - mg);
                            a_sum += s_acc[w][d] * c_scale;
                            l_sum += s_l[w] * c_scale;
                        }
                    }
                    out_head[d] = mega_tobf(l_sum > 0.0f ? (a_sum / l_sum) : 0.0f);
                }
            }
            __syncthreads();
        }
        serve_mega_grid_sync(ready_epoch, omit_sync, prof_ns, 5, &t_cursor);

        // Stage 2e: Register-blocked Output projection + residual into x_buf.
        serve_mega_linear_rows<M, true>(attn_bf16, desc.w_o, x_buf, q_dim, h, global_warp, total_warps, lane, omit_residual);
        serve_mega_grid_sync(ready_epoch, omit_sync, prof_ns, 6, &t_cursor);

        // Stage 2f: Post-attention RMSNorm (x_buf -> norm_x_bf16).
        for (int r = blockIdx.x; r < M; r += gridDim.x) {
            serve_mega_rmsnorm_row(x_buf + (long long)r * h, desc.post_norm, norm_x_bf16 + (long long)r * h, s_red, h, eps);
        }
        serve_mega_grid_sync(ready_epoch, omit_sync, prof_ns, 7, &t_cursor);

        // Stage 2g: Register-blocked fused Gate+Up projection + SwiGLU -> act_bf16.
        serve_mega_gate_up_swiglu_rows<M>(norm_x_bf16, desc.w_gate_up, act_bf16, h, inter, global_warp, total_warps, lane);
        serve_mega_grid_sync(ready_epoch, omit_sync, prof_ns, 8, &t_cursor);

        // Stage 2h: Register-blocked Down projection + residual into x_buf.
        serve_mega_linear_rows<M, true>(act_bf16, desc.w_down, x_buf, inter, h, global_warp, total_warps, lane, omit_residual);
        serve_mega_grid_sync(ready_epoch, omit_sync, prof_ns, 9, &t_cursor);
    }

    // 3. Final RMSNorm for output rows (x_buf[out_idx[r]] -> norm_x_bf16[r]).
    if (mo > 0) {
        for (int r = blockIdx.x; r < mo; r += gridDim.x) {
            int src_r = out_idx ? out_idx[r] : r;
            serve_mega_rmsnorm_row(x_buf + (long long)src_r * h, final_norm, norm_x_bf16 + (long long)r * h, s_red, h, eps);
        }
    }
    if (prof_ns != nullptr && blockIdx.x == 0u && threadIdx.x == 0u) {
        prof_ns[10] += (mega_globaltimer() - t_cursor);
    }
}

extern "C" __global__ void __launch_bounds__(256, 3) ServePersistentDecodeMegakernel(
    const mega_bf16* __restrict__ embed,
    const int* __restrict__ tokens,
    const int* __restrict__ slots,
    const int* __restrict__ pos,
    const int* __restrict__ out_idx,
    const ServeMegaLayerDesc* __restrict__ layer_descs,
    const mega_bf16* __restrict__ final_norm,
    const float* __restrict__ inv_freq,
    mega_bf16* __restrict__ k_cache,
    mega_bf16* __restrict__ v_cache,
    float* __restrict__ x_buf,
    float* __restrict__ qkv_buf,
    mega_bf16* __restrict__ attn_bf16,
    mega_bf16* __restrict__ act_bf16,
    mega_bf16* __restrict__ norm_x_bf16,
    unsigned long long* __restrict__ ready_epoch,
    unsigned long long* __restrict__ prof_ns,
    int m,
    int mo,
    int h,
    int inter,
    int q_heads,
    int kv_heads,
    int head_dim,
    int max_seq,
    int layers,
    float eps,
    float attn_scale,
    int omit_sync,
    int omit_residual
) {
    __shared__ float s_red[8];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][128];

    switch (m) {
    case 1:
        serve_mega_run_layers<1>(embed, tokens, slots, pos, out_idx, layer_descs, final_norm, inv_freq,
            k_cache, v_cache, x_buf, qkv_buf, attn_bf16, act_bf16, norm_x_bf16, ready_epoch, prof_ns,
            s_red, s_m, s_l, s_acc, mo, h, inter, q_heads, kv_heads, head_dim, max_seq, layers, eps, attn_scale, omit_sync, omit_residual);
        break;
    case 2:
        serve_mega_run_layers<2>(embed, tokens, slots, pos, out_idx, layer_descs, final_norm, inv_freq,
            k_cache, v_cache, x_buf, qkv_buf, attn_bf16, act_bf16, norm_x_bf16, ready_epoch, prof_ns,
            s_red, s_m, s_l, s_acc, mo, h, inter, q_heads, kv_heads, head_dim, max_seq, layers, eps, attn_scale, omit_sync, omit_residual);
        break;
    case 3:
        serve_mega_run_layers<3>(embed, tokens, slots, pos, out_idx, layer_descs, final_norm, inv_freq,
            k_cache, v_cache, x_buf, qkv_buf, attn_bf16, act_bf16, norm_x_bf16, ready_epoch, prof_ns,
            s_red, s_m, s_l, s_acc, mo, h, inter, q_heads, kv_heads, head_dim, max_seq, layers, eps, attn_scale, omit_sync, omit_residual);
        break;
    default:
        serve_mega_run_layers<4>(embed, tokens, slots, pos, out_idx, layer_descs, final_norm, inv_freq,
            k_cache, v_cache, x_buf, qkv_buf, attn_bf16, act_bf16, norm_x_bf16, ready_epoch, prof_ns,
            s_red, s_m, s_l, s_acc, mo, h, inter, q_heads, kv_heads, head_dim, max_seq, layers, eps, attn_scale, omit_sync, omit_residual);
        break;
    }
}
`

// serveMegakernel holds the compiled persistent cooperative decode megakernel
// and device-resident staging buffers for M <= 4 decode steps in serveStep.
type serveMegakernel struct {
	mod          *cuda.Module
	fn           *cuda.Kernel
	grid         cudamega.CooperativeGrid
	arena        *cudamem.Arena
	layerDescs   cudamem.Slice[uint64]
	readyEpoch   cudamem.Slice[uint64]
	profBuf      cudamem.Slice[uint64]
	enableProf   bool
	omitSync     int32
	omitResidual int32
}

func newServeMegakernel(s *serveStep) (_ *serveMegakernel, resultErr error) {
	compiled, err := nvrtcx.Compile(serveMegakernelSource,
		nvrtcx.WithName("serve_megakernel.cu"),
		nvrtcx.WithDeviceArch(s.dev),
	)
	if err != nil {
		return nil, fmt.Errorf("compile serve megakernel: %w", err)
	}
	mod, err := loadCUDAProgram(s.dev, compiled)
	if err != nil {
		return nil, fmt.Errorf("load serve megakernel: %w", err)
	}
	fn, err := mod.Function("ServePersistentDecodeMegakernel")
	if err != nil {
		_ = mod.Close()
		return nil, fmt.Errorf("bind ServePersistentDecodeMegakernel: %w", err)
	}

	smCount, err := s.dev.Attribute(driver.DevAttrMultiprocessorCount)
	if err != nil || smCount <= 0 {
		smCount = 1
	}
	var maxActiveRaw int32
	err = s.dev.WithContext(func() error {
		var occErr error
		maxActiveRaw, occErr = fn.Raw().MaxActiveBlocksPerMultiprocessor(serveMegaThreads, 0)
		return occErr
	})
	maxActive := int(maxActiveRaw)
	if err != nil || maxActive <= 0 {
		maxActive = 1
	}
	requestedCTAs := maxActive * smCount
	if requestedCTAs <= 0 {
		requestedCTAs = 1
	}
	grid, err := cudamega.PrepareCooperativeGrid(uint32(requestedCTAs), serveMegaThreads, 0, maxActive, smCount)
	if err != nil {
		_ = mod.Close()
		return nil, fmt.Errorf("prepare cooperative grid: %w", err)
	}

	a := cudamem.NewTrackedArena(s.dev, nil)
	m := &serveMegakernel{
		mod:   mod,
		fn:    fn,
		grid:  grid,
		arena: a,
	}
	defer func() {
		if resultErr != nil {
			_ = m.close()
		}
	}()

	numLayers := len(s.layers)
	m.layerDescs = cudamem.AllocIn[uint64](a, "serve-mega-layer-descs", numLayers*6)
	m.readyEpoch = cudamem.AllocIn[uint64](a, "serve-mega-ready-epoch", 1)
	m.profBuf = cudamem.AllocIn[uint64](a, "serve-mega-prof-ns", serveMegaProfSlots)
	if err := a.Err(); err != nil {
		return nil, fmt.Errorf("allocate megakernel buffers: %w", err)
	}

	hostDescs := make([]uint64, numLayers*6)
	for i, l := range s.layers {
		base := i * 6
		hostDescs[base+0] = uint64(l.inNorm)
		hostDescs[base+1] = uint64(l.postNorm)
		hostDescs[base+2] = uint64(l.qkv)
		hostDescs[base+3] = uint64(l.o)
		hostDescs[base+4] = uint64(l.gateUp)
		hostDescs[base+5] = uint64(l.down)
	}
	if err := m.layerDescs.CopyFromHost(hostDescs); err != nil {
		return nil, fmt.Errorf("upload megakernel layer descriptors: %w", err)
	}
	if err := m.readyEpoch.CopyFromHost([]uint64{0}); err != nil {
		return nil, fmt.Errorf("init megakernel ready epoch: %w", err)
	}
	if err := m.profBuf.CopyFromHost(make([]uint64, serveMegaProfSlots)); err != nil {
		return nil, fmt.Errorf("init megakernel prof buffer: %w", err)
	}
	return m, nil
}

func (m *serveMegakernel) gridCTAs(rows int) uint32 {
	if rows <= 1 && m.grid.MultiProcessorCount > 0 && uint32(m.grid.MultiProcessorCount) < m.grid.CTAs {
		return uint32(m.grid.MultiProcessorCount)
	}
	return m.grid.CTAs
}

func (m *serveMegakernel) ops(s *serveStep, sh serveShape) []serveOp {
	rows, mo := sh.rows, sh.outputs
	cfg := &s.cfg
	R := s.maxRows
	io := func(i int) cudamem.Slice[int32] { return s.io.Slice(i*R, (i+1)*R) }
	tokens, slots, pos, outIdx, outTokens := io(ioTokens), io(ioSlots), io(ioPos), io(ioOutputs), io(ioOut)
	k := func(fn *cuda.Kernel) *cudalaunch.Launcher { return cudalaunch.OwnedKernel(fn).On(s.stream) }
	h, inter, hd := cfg.HiddenSize, cfg.IntermediateSize, cfg.HeadDim()
	qH, kvH := cfg.NumAttentionHeads, cfg.NumKeyValueHeads
	layers, maxSeq := int32(cfg.NumHiddenLayers), int32(cfg.MaxSeqLen)
	scale := float32(1 / math.Sqrt(float64(hd)))

	var profPtr driver.DevicePtr
	if m.enableProf {
		profPtr = m.profBuf.Ptr()
	}
	ctas := m.gridCTAs(rows)

	ops := []serveOp{
		{
			name: "megakernel-decode",
			run: func() error {
				return k(m.fn).
					Grid(ctas, 1, 1).
					Block(uint32(m.grid.ThreadsPerCTA), 1, 1).
					Launch(
						s.embed,
						tokens,
						slots,
						pos,
						outIdx,
						m.layerDescs,
						s.norm,
						s.invFreq,
						s.kCache,
						s.vCache,
						s.x,
						s.qkv,
						s.attn,
						s.act,
						s.normX,
						m.readyEpoch,
						profPtr,
						int32(rows),
						int32(mo),
						int32(h),
						int32(inter),
						int32(qH),
						int32(kvH),
						int32(hd),
						maxSeq,
						layers,
						cfg.RmsNormEps,
						scale,
						m.omitSync,
						m.omitResidual,
					)
			},
		},
	}
	if mo == 0 {
		return ops
	}
	vocab := cfg.VocabSize
	headGEMMIdx := len(s.layers) * 4
	ops = append(ops,
		serveOp{"lm-head", func() error {
			return s.gemmAt(headGEMMIdx, s.headP[mo], s.normX.Ptr(), s.lmHead, s.logits.Ptr())
		}},
		serveOp{"argmax", func() error {
			return k(s.k.Argmax).Grid(uint32(mo), 1, 1).Block(1024, 1, 1).Launch(s.logits, driver.DevicePtr(0), outTokens, int32(vocab))
		}},
	)
	if sh.sampled {
		ops = append(ops, s.sampleOps(mo, outTokens)...)
	}
	return ops
}

func (m *serveMegakernel) close() error {
	if m == nil {
		return nil
	}
	var err error
	if m.arena != nil {
		err = m.arena.Free()
		m.arena = nil
	}
	if m.mod != nil {
		if cerr := m.mod.Close(); cerr != nil && err == nil {
			err = cerr
		}
		m.mod = nil
	}
	return err
}
