//go:build !tpu

package main

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// serveMegaMaxRows is the most rows one megakernel step runs: the c=16
// decode bucket. The kernel has one instantiation per row count up to it.
// Lane 32 timed rows 1 to 4 on an L4; rows 5 to 16 are checked against
// one-row launches under host emulation only and have not been timed or
// run on a GPU, which is one more reason the megakernel stays opt-in
// behind LLAMA_SERVE_MEGAKERNEL=1.
const serveMegaMaxRows = 16

// A serveMegaAbortError reports that the serve megakernel stopped with
// a nonzero abort word. For a barrier timeout it also says where: the
// stage slot and number of the barrier, how many of the grid's CTAs had
// arrived at it, and which had not, each with the last barrier it
// reached, 0 for a CTA that was not yet resident.
type serveMegaAbortError struct {
	Cause   uint32
	Stage   uint32
	Barrier uint32
	Arrived int
	Grid    int
	Missing [][2]uint32 // CTA, last barrier reached
}

func (e *serveMegaAbortError) Error() string {
	msg := fmt.Sprintf("megakernel decode stopped with abort cause %d", e.Cause)
	if e.Barrier == 0 {
		return msg
	}
	msg += fmt.Sprintf(" at barrier %d (stage slot %d); %d of %d CTAs arrived", e.Barrier, e.Stage, e.Arrived, e.Grid)
	for i, c := range e.Missing {
		if i == 8 {
			msg += fmt.Sprintf(" and %d more", len(e.Missing)-i)
			break
		}
		sep := ", "
		if i == 0 {
			sep = "; missing CTA "
		}
		msg += fmt.Sprintf("%s%d at barrier %d", sep, c[0], c[1])
	}
	return msg
}

// serveMegaAbort returns the error for the abort record w of a launch of
// grid CTAs, or nil if its abort word is zero.
func serveMegaAbort(w []uint32, grid int) error {
	if w[0] == 0 {
		return nil
	}
	e := &serveMegaAbortError{Cause: w[0], Stage: w[1], Barrier: w[2], Arrived: int(w[3]), Grid: grid}
	if e.Barrier != 0 {
		for i := 0; i < grid && serveMegaAbortCTA0+i < len(w); i++ {
			if r := w[serveMegaAbortCTA0+i]; r < e.Barrier {
				e.Missing = append(e.Missing, [2]uint32{uint32(i), r})
			}
		}
	}
	return e
}

// serveMegaAbortCTA0 is the word of the abort record that holds CTA 0's
// barrier count.
const serveMegaAbortCTA0 = 4

// serveMegakernelSource is the NVRTC CUDA C++ source for the persistent
// cooperative decode megakernel used by serveStep when LLAMA_SERVE_MEGAKERNEL=1
// for M <= serveMegaMaxRows decode steps.
//
// All NumHiddenLayers transformer decoder layers (`Embed -> [RMSNorm -> QKV ->
// RoPE + KV Store -> GQA Causal Decode Attention -> O Proj + Residual -> Post
// RMSNorm -> GateUp + SwiGLU -> Down Proj + Residual] x Layers -> Final
// RMSNorm`) execute inside a single persistent cooperative grid launch.
//
// Linear projections load each 128-bit `uint4` (8 x BF16) weight vector from
// DRAM once and apply it across all `M` (`1..16`) active rows in registers.
// Inter-stage grid barriers use a single 64-bit monotonic epoch-tagged ready
// counter (`(uint64_t(epoch) << 32) | count`) that self-advances its epoch on
// every barrier arrival, requiring zero host `cudaMemsetAsync` between decode
// steps or CUDA graph replays.
//
// Every barrier wait is bounded: it checks the abort word on each poll and
// gives up after sync_budget_ns of %globaltimer with MEGA_ABORT_DEADLINE
// (stepdesc.AbortDeadline), and every CTA stops at its next barrier once
// the word is nonzero. A cause the host stores before the launch stops the
// grid before any work, and a row count outside 1..serveMegaMaxRows stops
// it with stepdesc.AbortBadLaunch.
//
// The abort word heads a record the host reads after a stop. Until a cause
// is raised, each CTA stores the number of the grid barrier it reaches in
// this launch, counting from 1, into word MEGA_ABORT_CTA0 + its index; the
// CTA whose wait raises MEGA_ABORT_DEADLINE stores the barrier's stage slot
// into word 1, its number into word 2, and how many CTAs had arrived at it
// into word 3. The host zeroes the per-CTA words after each step.
var serveMegakernelSource = fmt.Sprintf("#define MEGA_ABORT_DEADLINE %du\n#define MEGA_ABORT_BAD_LAUNCH %du\n#define MEGA_ABORT_CTA0 %du\n",
	mega.AbortDeadline, mega.AbortBadLaunch, serveMegaAbortCTA0) + serveMegakernelBody

// serveMegakernelSourceFor returns the megakernel CUDA C++ source for either
// BF16 weights (fp8 == false) or FP8 E4M3FN weights (fp8 == true).
func serveMegakernelSourceFor(fp8 bool) string {
	if fp8 {
		return "#define SERVE_MEGA_FP8 1\n" + serveMegakernelSource
	}
	return serveMegakernelSource
}

const serveMegakernelBody = `
#define MEGA_WARP 32
#define MEGA_FULL 0xffffffffu

typedef unsigned short mega_bf16;
typedef unsigned char mega_fp8;

#ifdef SERVE_MEGA_FP8
struct ServeMegaLayerDesc {
    const mega_bf16* in_norm;
    const mega_bf16* post_norm;
    const mega_bf16* q_norm;
    const mega_bf16* k_norm;
    const mega_bf16* qkv_bias;
    const mega_fp8* w_qkv;
    const mega_fp8* w_o;
    const mega_fp8* w_gate_up;
    const mega_fp8* w_down;
    const float* s_qkv;
    const float* s_o;
    const float* s_gate_up;
    const float* s_down;
    float in_min_w;
    float post_min_w;
};
#else
struct ServeMegaLayerDesc {
    const mega_bf16* in_norm;
    const mega_bf16* post_norm;
    const mega_bf16* q_norm;
    const mega_bf16* k_norm;
    const mega_bf16* qkv_bias;
    const mega_bf16* w_qkv;
    const mega_bf16* w_o;
    const mega_bf16* w_gate_up;
    const mega_bf16* w_down;
};
#endif

__device__ __forceinline__ bool mega_aligned16(const void* p) {
    return (((unsigned long long)p) & 15ULL) == 0ULL;
}

__device__ __forceinline__ unsigned long long mega_globaltimer() {
#if defined(CUDAHOSTEMU)
    return (unsigned long long)std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
#else
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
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

#ifdef SERVE_MEGA_FP8
__device__ __forceinline__ float mega_fp8_to_f32(mega_fp8 b) {
    unsigned int sign = ((unsigned int)(b & 0x80u)) << 24;
    unsigned int exp = (b >> 3) & 0xfu;
    unsigned int mant = b & 0x7u;
    if (exp == 0u) {
        if (mant == 0u) return __uint_as_float(sign);
        float v = (float)mant * 0.001953125f;
        return sign ? -v : v;
    }
    if (exp == 15u && mant == 7u) {
        return __uint_as_float(sign | 0x7fc00000u);
    }
    return __uint_as_float(sign | ((exp + 120u) << 23) | (mant << 20));
}

__device__ __forceinline__ void mega_fp8x2_to_f32(unsigned short u16, float& a, float& b) {
#if !defined(CUDAHOSTEMU) && (__CUDA_ARCH__ >= 890)
    unsigned int h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(u16));
    asm("cvt.f32.f16 %0, %1;" : "=f"(a) : "h"((unsigned short)(h2 & 0xffffu)));
    asm("cvt.f32.f16 %0, %1;" : "=f"(b) : "h"((unsigned short)(h2 >> 16)));
#else
    a = mega_fp8_to_f32((mega_fp8)(u16 & 0xffu));
    b = mega_fp8_to_f32((mega_fp8)(u16 >> 8));
#endif
}

__device__ __forceinline__ void mega_fp8x4_to_f32(unsigned int u32, float& a, float& b, float& c, float& d) {
    mega_fp8x2_to_f32((unsigned short)(u32 & 0xffffu), a, b);
    mega_fp8x2_to_f32((unsigned short)(u32 >> 16), c, d);
}

__device__ __forceinline__ float mega_fma8_bf16_f32(
    uint4 xv,
    float w0, float w1, float w2, float w3,
    float w4, float w5, float w6, float w7,
    float acc
) {
    acc = fmaf(mega_bf_lo(xv.x), w0, acc);
    acc = fmaf(mega_bf_hi(xv.x), w1, acc);
    acc = fmaf(mega_bf_lo(xv.y), w2, acc);
    acc = fmaf(mega_bf_hi(xv.y), w3, acc);
    acc = fmaf(mega_bf_lo(xv.z), w4, acc);
    acc = fmaf(mega_bf_hi(xv.z), w5, acc);
    acc = fmaf(mega_bf_lo(xv.w), w6, acc);
    acc = fmaf(mega_bf_hi(xv.w), w7, acc);
    return acc;
}
#endif

__device__ __forceinline__ float mega_smooth_x(float w, float min_w) {
    return min_w > 0.0f ? (w / fmaxf(fabsf(w), min_w)) : w;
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
    float eps,
    float min_w = 0.0f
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
            out.x = mega_pack_bf2(f0.x * scale * mega_smooth_x(mega_bf_lo(wv.x), min_w), f0.y * scale * mega_smooth_x(mega_bf_hi(wv.x), min_w));
            out.y = mega_pack_bf2(f0.z * scale * mega_smooth_x(mega_bf_lo(wv.y), min_w), f0.w * scale * mega_smooth_x(mega_bf_hi(wv.y), min_w));
            out.z = mega_pack_bf2(f1.x * scale * mega_smooth_x(mega_bf_lo(wv.z), min_w), f1.y * scale * mega_smooth_x(mega_bf_hi(wv.z), min_w));
            out.w = mega_pack_bf2(f1.z * scale * mega_smooth_x(mega_bf_lo(wv.w), min_w), f1.w * scale * mega_smooth_x(mega_bf_hi(wv.w), min_w));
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
            nr[c] = mega_tobf(xr[c] * scale * mega_smooth_x(mega_bf(w_norm[c]), min_w));
        }
        __syncthreads();
    }
}

#if defined(CUDAHOSTEMU)
#define SERVE_MEGA_NOINLINE __attribute__((noinline))
#else
#define SERVE_MEGA_NOINLINE __noinline__
#endif
__device__ SERVE_MEGA_NOINLINE void serve_mega_record_stop(unsigned int* abort_code, unsigned long long* ready_epoch, int stage_slot, unsigned int bar, unsigned int cur_epoch) {
    if (atomicCAS(abort_code, 0u, MEGA_ABORT_DEADLINE) == 0u) {
        volatile unsigned int* vabort = (volatile unsigned int*)abort_code;
        const unsigned long long now = *(volatile unsigned long long*)ready_epoch;
        vabort[1] = (unsigned int)stage_slot;
        vabort[2] = bar;
        vabort[3] = (unsigned int)(now >> 32) == cur_epoch ? (unsigned int)now : 0u;
    }
}

// Epoch-tagged 64-bit monotonic grid barrier with optional CTA-0 %globaltimer
// stage/barrier accounting when prof_ns != nullptr.
//
// It returns true, in every thread of the CTA, when the grid must stop: the
// abort word is nonzero because the host stored a cause into it or because
// some CTA's barrier wait outlived sync_budget_ns of %globaltimer and stored
// MEGA_ABORT_DEADLINE. After a stop the ready counter is mid-epoch and the
// host must reset it before the next launch.
//
// The abort word is in mapped host memory, so every read or write of it is
// slow. On the uncontended fast path, CTAs other than CTA 0 neither read
// nor write mapped host memory; CTA 0 writes its arrival count every 8
// barriers (starting at barrier 1) as a heartbeat and polls the abort word
// once every 8 barriers. While spinning on a barrier, every waiting CTA
// checks %globaltimer against sync_budget_ns on every poll and checks the
// abort word every 64th poll; on either stop condition it writes its
// arrival count into MEGA_ABORT_CTA0 + blockIdx.x before returning, and
// the first CTA to time out records the stop out of line.
__device__ __forceinline__ bool serve_mega_grid_sync(
    unsigned long long* ready_epoch,
    unsigned int* abort_code,
    unsigned long long sync_budget_ns,
    unsigned int* s_stop,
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
    volatile unsigned int* vabort = (volatile unsigned int*)abort_code;
    unsigned int held = 0u, stop = 0u;
    const bool synced = omit_sync == 0 && gridDim.x > 1u;
    if (synced) {
        if (threadIdx.x == 0u) {
            const unsigned int bar = s_stop[1] + 1u;
            s_stop[1] = bar;
            if (blockIdx.x == 0u && (bar & 7u) == 1u) {
                vabort[MEGA_ABORT_CTA0] = bar;
            }
            __threadfence();
            unsigned long long prev = atomicAdd(ready_epoch, 1ULL);
            if (blockIdx.x == 0u && (bar & 7u) == 0u) {
                held = *vabort;
            }
            unsigned int cur_epoch = (unsigned int)(prev >> 32);
            unsigned int next_epoch = cur_epoch + 1u;
            unsigned int count = (unsigned int)(prev & 0xffffffffULL) + 1u;
            if (count == (unsigned int)gridDim.x) {
                unsigned long long next_val = ((unsigned long long)next_epoch << 32);
                atomicExch(ready_epoch, next_val);
            } else {
                volatile unsigned long long* vready = (volatile unsigned long long*)ready_epoch;
                const unsigned long long t_wait0 = mega_globaltimer();
                for (unsigned int spins = 1u; (unsigned int)(*vready >> 32) == cur_epoch; ++spins) {
                    if ((spins & 63u) == 0u) {
                        if ((stop = *vabort) != 0u) {
                            vabort[MEGA_ABORT_CTA0 + blockIdx.x] = bar;
                            break;
                        }
                        if (mega_globaltimer() - t_wait0 > sync_budget_ns) {
                            vabort[MEGA_ABORT_CTA0 + blockIdx.x] = bar;
                            serve_mega_record_stop(abort_code, ready_epoch, stage_slot, bar, cur_epoch);
                            stop = *vabort;
                            break;
                        }
                    }
                    __nanosleep(8);
                }
                __threadfence();
            }
        }
    } else if (threadIdx.x == 0u) {
        const unsigned int bar = s_stop[1] + 1u;
        s_stop[1] = bar;
        if ((bar & 7u) == 0u) {
            held = *vabort;
        }
    }
    if (threadIdx.x == 0u) {
        s_stop[0] = stop != 0u ? stop : held;
    }
    __syncthreads();
    if (do_prof) {
        unsigned long long t_sync1 = mega_globaltimer();
        prof_ns[0] += (t_sync1 - t_sync0);
        *t_cursor = t_sync1;
    }
    return s_stop[0] != 0u;
}

#ifdef SERVE_MEGA_FP8
// Register-blocked multi-row FP8 (e4m3fn) linear projection: loads each weight
// row once via 128-bit uint4 (16 x FP8) loads, dequantizes to FP32 in registers,
// accumulates all M rows in FP32, and multiplies by per-row w_scale[o].
template <int M, bool ADD_RESIDUAL>
__device__ __forceinline__ void serve_mega_linear_rows(
    const mega_bf16* __restrict__ x_bf16,
    const mega_fp8* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    float* __restrict__ out_f32,
    int in_dim,
    int out_dim,
    int global_warp,
    int total_warps,
    int lane,
    int omit_residual
) {
    const bool vec16 = ((in_dim & 15) == 0) && mega_aligned16(x_bf16) && mega_aligned16(w_fp8);
    if (vec16) {
        const int vec_len = in_dim >> 4;
        const int x_stride4 = in_dim >> 3;
        const uint4* x4_base = reinterpret_cast<const uint4*>(x_bf16);
        for (int o = global_warp; o < out_dim; o += total_warps) {
            const uint4* wr4 = reinterpret_cast<const uint4*>(w_fp8 + (long long)o * in_dim);
            float acc[M];
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                acc[r] = 0.0f;
            }
            for (int v = lane; v < vec_len; v += MEGA_WARP) {
                uint4 wv = __ldcs(wr4 + v);
                float w0, w1, w2, w3, w4, w5, w6, w7;
                mega_fp8x4_to_f32(wv.x, w0, w1, w2, w3);
                mega_fp8x4_to_f32(wv.y, w4, w5, w6, w7);
                #pragma unroll
                for (int r = 0; r < M; ++r) {
                    uint4 xv = x4_base[(long long)r * x_stride4 + (v << 1)];
                    acc[r] = mega_fma8_bf16_f32(xv, w0, w1, w2, w3, w4, w5, w6, w7, acc[r]);
                }
                mega_fp8x4_to_f32(wv.z, w0, w1, w2, w3);
                mega_fp8x4_to_f32(wv.w, w4, w5, w6, w7);
                #pragma unroll
                for (int r = 0; r < M; ++r) {
                    uint4 xv = x4_base[(long long)r * x_stride4 + (v << 1) + 1];
                    acc[r] = mega_fma8_bf16_f32(xv, w0, w1, w2, w3, w4, w5, w6, w7, acc[r]);
                }
            }
            float ws = (lane == 0) ? w_scale[o] : 0.0f;
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                float sum = mega_warp_sum(acc[r]);
                if (lane == 0) {
                    sum *= ws;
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
            const mega_fp8* wr = w_fp8 + (long long)o * in_dim;
            float acc[M];
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                acc[r] = 0.0f;
            }
            for (int c = lane; c < in_dim; c += MEGA_WARP) {
                float wv = mega_fp8_to_f32(wr[c]);
                #pragma unroll
                for (int r = 0; r < M; ++r) {
                    acc[r] = fmaf(mega_bf(x_bf16[(long long)r * in_dim + c]), wv, acc[r]);
                }
            }
            float ws = (lane == 0) ? w_scale[o] : 0.0f;
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                float sum = mega_warp_sum(acc[r]);
                if (lane == 0) {
                    sum *= ws;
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

// Register-blocked multi-row fused FP8 Gate+Up projection + SwiGLU epilogue.
template <int M>
__device__ __forceinline__ void serve_mega_gate_up_swiglu_rows(
    const mega_bf16* __restrict__ norm_x_bf16,
    const mega_fp8* __restrict__ w_gate_up,
    const float* __restrict__ s_gate_up,
    mega_bf16* __restrict__ act_bf16,
    int h,
    int inter,
    int global_warp,
    int total_warps,
    int lane
) {
    const bool vec16 = ((h & 15) == 0) && mega_aligned16(norm_x_bf16) && mega_aligned16(w_gate_up);
    if (vec16) {
        const int vec_len = h >> 4;
        const int x_stride4 = h >> 3;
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
                uint4 wgv = __ldcs(wg4 + v);
                uint4 wuv = __ldcs(wu4 + v);
                float g0, g1, g2, g3, g4, g5, g6, g7;
                float u0, u1, u2, u3, u4, u5, u6, u7;
                mega_fp8x4_to_f32(wgv.x, g0, g1, g2, g3);
                mega_fp8x4_to_f32(wgv.y, g4, g5, g6, g7);
                mega_fp8x4_to_f32(wuv.x, u0, u1, u2, u3);
                mega_fp8x4_to_f32(wuv.y, u4, u5, u6, u7);
                #pragma unroll
                for (int r = 0; r < M; ++r) {
                    uint4 xv = x4_base[(long long)r * x_stride4 + (v << 1)];
                    gate[r] = mega_fma8_bf16_f32(xv, g0, g1, g2, g3, g4, g5, g6, g7, gate[r]);
                    up[r] = mega_fma8_bf16_f32(xv, u0, u1, u2, u3, u4, u5, u6, u7, up[r]);
                }
                mega_fp8x4_to_f32(wgv.z, g0, g1, g2, g3);
                mega_fp8x4_to_f32(wgv.w, g4, g5, g6, g7);
                mega_fp8x4_to_f32(wuv.z, u0, u1, u2, u3);
                mega_fp8x4_to_f32(wuv.w, u4, u5, u6, u7);
                #pragma unroll
                for (int r = 0; r < M; ++r) {
                    uint4 xv = x4_base[(long long)r * x_stride4 + (v << 1) + 1];
                    gate[r] = mega_fma8_bf16_f32(xv, g0, g1, g2, g3, g4, g5, g6, g7, gate[r]);
                    up[r] = mega_fma8_bf16_f32(xv, u0, u1, u2, u3, u4, u5, u6, u7, up[r]);
                }
            }
            float sg = (lane == 0) ? s_gate_up[i] : 0.0f;
            float su = (lane == 0) ? s_gate_up[inter + i] : 0.0f;
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                float gr = mega_warp_sum(gate[r]);
                float ur = mega_warp_sum(up[r]);
                if (lane == 0) {
                    gr *= sg;
                    ur *= su;
                    float silu = gr / (1.0f + __expf(-gr));
                    act_bf16[(long long)r * inter + i] = mega_tobf(silu * ur);
                }
            }
        }
    } else {
        for (int i = global_warp; i < inter; i += total_warps) {
            const mega_fp8* wg = w_gate_up + (long long)i * h;
            const mega_fp8* wu = w_gate_up + (long long)(inter + i) * h;
            float gate[M];
            float up[M];
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                gate[r] = 0.0f;
                up[r] = 0.0f;
            }
            for (int c = lane; c < h; c += MEGA_WARP) {
                float wgv = mega_fp8_to_f32(wg[c]);
                float wuv = mega_fp8_to_f32(wu[c]);
                #pragma unroll
                for (int r = 0; r < M; ++r) {
                    float xv = mega_bf(norm_x_bf16[(long long)r * h + c]);
                    gate[r] = fmaf(xv, wgv, gate[r]);
                    up[r] = fmaf(xv, wuv, up[r]);
                }
            }
            float sg = (lane == 0) ? s_gate_up[i] : 0.0f;
            float su = (lane == 0) ? s_gate_up[inter + i] : 0.0f;
            #pragma unroll
            for (int r = 0; r < M; ++r) {
                float gr = mega_warp_sum(gate[r]);
                float ur = mega_warp_sum(up[r]);
                if (lane == 0) {
                    gr *= sg;
                    ur *= su;
                    float silu = gr / (1.0f + __expf(-gr));
                    act_bf16[(long long)r * inter + i] = mega_tobf(silu * ur);
                }
            }
        }
    }
}
#else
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
            // Each weight is read once per step and the step streams
            // far more weight than L2 holds, so load weights evict-first
            // (__ldcs) and leave L2 to the activations and KV cache.
            for (int v = lane; v < vec_len; v += MEGA_WARP) {
                uint4 wv = __ldcs(wr4 + v);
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
                uint4 wgv = __ldcs(wg4 + v);
                uint4 wuv = __ldcs(wu4 + v);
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
#endif

// mega_argmax_key orders (logit, index) pairs so that the largest key has
// the largest logit and, among equal logits, the smallest index: the rule
// ServeArgmax applies. A zero key is below every real one.
__device__ __forceinline__ unsigned long long mega_argmax_key(float v, int i) {
    unsigned u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (unsigned long long)(0xffffffffu - (unsigned)i);
}

#ifdef SERVE_MEGA_FP8
template <int M>
__device__ __forceinline__ void serve_mega_head_argmax(
    const mega_bf16* __restrict__ x_bf16,
    const mega_fp8* __restrict__ w_fp8,
    const float* __restrict__ head_scale,
    unsigned long long* __restrict__ best,
    int h,
    int vocab,
    int mo,
    int global_warp,
    int total_warps,
    int lane
) {
    unsigned long long key[M];
    #pragma unroll
    for (int r = 0; r < M; ++r) {
        key[r] = 0ull;
    }
    const bool vec16 = ((h & 15) == 0) && mega_aligned16(x_bf16) && mega_aligned16(w_fp8);
    for (int o = global_warp; o < vocab; o += total_warps) {
        float acc[M];
        #pragma unroll
        for (int r = 0; r < M; ++r) {
            acc[r] = 0.0f;
        }
        if (vec16) {
            const int vec_len = h >> 4;
            const int x_stride4 = h >> 3;
            const uint4* x4 = reinterpret_cast<const uint4*>(x_bf16);
            const uint4* w4 = reinterpret_cast<const uint4*>(w_fp8 + (long long)o * h);
            for (int v = lane; v < vec_len; v += MEGA_WARP) {
                uint4 wv = __ldcs(w4 + v);
                float w0, w1, w2, w3, w4f, w5, w6, w7;
                mega_fp8x4_to_f32(wv.x, w0, w1, w2, w3);
                mega_fp8x4_to_f32(wv.y, w4f, w5, w6, w7);
                #pragma unroll
                for (int r = 0; r < M; ++r) {
                    uint4 xv = x4[(long long)r * x_stride4 + (v << 1)];
                    acc[r] = mega_fma8_bf16_f32(xv, w0, w1, w2, w3, w4f, w5, w6, w7, acc[r]);
                }
                mega_fp8x4_to_f32(wv.z, w0, w1, w2, w3);
                mega_fp8x4_to_f32(wv.w, w4f, w5, w6, w7);
                #pragma unroll
                for (int r = 0; r < M; ++r) {
                    uint4 xv = x4[(long long)r * x_stride4 + (v << 1) + 1];
                    acc[r] = mega_fma8_bf16_f32(xv, w0, w1, w2, w3, w4f, w5, w6, w7, acc[r]);
                }
            }
        } else {
            const mega_fp8* wr = w_fp8 + (long long)o * h;
            for (int c = lane; c < h; c += MEGA_WARP) {
                float wv = mega_fp8_to_f32(wr[c]);
                #pragma unroll
                for (int r = 0; r < M; ++r) {
                    acc[r] = fmaf(mega_bf(x_bf16[(long long)r * h + c]), wv, acc[r]);
                }
            }
        }
        float ws = (lane == 0 && head_scale != nullptr) ? head_scale[o] : 1.0f;
        #pragma unroll
        for (int r = 0; r < M; ++r) {
            float logit = mega_warp_sum(acc[r]);
            if (lane == 0) {
                unsigned long long k = mega_argmax_key(logit * ws, o);
                key[r] = k > key[r] ? k : key[r];
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < M; ++r) {
            if (r < mo && key[r] != 0ull) {
                atomicMax(best + r, key[r]);
            }
        }
    }
}
#else
// In-kernel LM head and greedy argmax: each warp takes vocabulary rows,
// loads each weight vector once for all M rows as serve_mega_linear_rows
// does, and keeps its best key per row; lane 0 then folds them into
// best[r] with atomicMax. best must be zero beforehand and the caller
// needs a grid barrier before reading it.
template <int M>
__device__ __forceinline__ void serve_mega_head_argmax(
    const mega_bf16* __restrict__ x_bf16,
    const mega_bf16* __restrict__ w_bf16,
    unsigned long long* __restrict__ best,
    int h,
    int vocab,
    int mo,
    int global_warp,
    int total_warps,
    int lane
) {
    unsigned long long key[M];
    #pragma unroll
    for (int r = 0; r < M; ++r) {
        key[r] = 0ull;
    }
    const bool vec8 = ((h & 7) == 0) && mega_aligned16(x_bf16) && mega_aligned16(w_bf16);
    for (int o = global_warp; o < vocab; o += total_warps) {
        float acc[M];
        #pragma unroll
        for (int r = 0; r < M; ++r) {
            acc[r] = 0.0f;
        }
        if (vec8) {
            const int vec_len = h >> 3;
            const uint4* x4 = reinterpret_cast<const uint4*>(x_bf16);
            const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + (long long)o * h);
            for (int v = lane; v < vec_len; v += MEGA_WARP) {
                uint4 wv = __ldcs(w4 + v);
                #pragma unroll
                for (int r = 0; r < M; ++r) {
                    acc[r] += mega_dot8_bf16(x4[(long long)r * vec_len + v], wv);
                }
            }
        } else {
            const mega_bf16* wr = w_bf16 + (long long)o * h;
            for (int c = lane; c < h; c += MEGA_WARP) {
                float wv = mega_bf(wr[c]);
                #pragma unroll
                for (int r = 0; r < M; ++r) {
                    acc[r] = fmaf(mega_bf(x_bf16[(long long)r * h + c]), wv, acc[r]);
                }
            }
        }
        #pragma unroll
        for (int r = 0; r < M; ++r) {
            unsigned long long k = mega_argmax_key(mega_warp_sum(acc[r]), o);
            key[r] = k > key[r] ? k : key[r];
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < M; ++r) {
            if (r < mo && key[r] != 0ull) {
                atomicMax(best + r, key[r]);
            }
        }
    }
}
#endif

__device__ __forceinline__ void serve_mega_rope_kv(
    float* __restrict__ row,
    const float* __restrict__ inv_freq,
    const mega_bf16* __restrict__ q_norm,
    const mega_bf16* __restrict__ k_norm,
    const mega_bf16* __restrict__ qkv_bias,
    float eps,
    mega_bf16* __restrict__ k_cache_row,
    mega_bf16* __restrict__ v_cache_row,
    int p,
    int q_heads,
    int kv_heads,
    int head_dim
) {
    const int half = head_dim / 2;
    const int kv_dim = kv_heads * head_dim;
    if (q_norm != nullptr && k_norm != nullptr) {
        const int wid = threadIdx.x / MEGA_WARP;
        const int lane = threadIdx.x % MEGA_WARP;
        const int nw = blockDim.x / MEGA_WARP;
        for (int head = wid; head < q_heads + kv_heads; head += nw) {
            float* v = row + head * head_dim;
            const mega_bf16* nw_ptr = (head < q_heads) ? q_norm : k_norm;
            const mega_bf16* hb = qkv_bias != nullptr ? qkv_bias + head * head_dim : nullptr;
            float ss = 0.0f;
            for (int d = lane; d < head_dim; d += MEGA_WARP) {
                float x = v[d];
                if (hb != nullptr) {
                    x += mega_bf(hb[d]);
                }
                ss += x * x;
            }
            float rms = rsqrtf(mega_warp_sum(ss) / (float)head_dim + eps);
            for (int i = lane; i < half; i += MEGA_WARP) {
                float s_val, c_val;
                sincosf((float)p * inv_freq[i], &s_val, &c_val);
                float a = v[i];
                float b = v[i + half];
                if (hb != nullptr) {
                    a += mega_bf(hb[i]);
                    b += mega_bf(hb[i + half]);
                }
                a *= rms * mega_bf(nw_ptr[i]);
                b *= rms * mega_bf(nw_ptr[i + half]);
                float ra = a * c_val - b * s_val;
                float rb = b * c_val + a * s_val;
                if (head < q_heads) {
                    v[i] = ra;
                    v[i + half] = rb;
                } else {
                    int kh = head - q_heads;
                    k_cache_row[kh * head_dim + i] = mega_tobf(ra);
                    k_cache_row[kh * head_dim + i + half] = mega_tobf(rb);
                }
            }
        }
    } else {
        int pairs = (q_heads + kv_heads) * half;
        for (int t = threadIdx.x; t < pairs; t += blockDim.x) {
            int head = t / half;
            int i = t % half;
            float s_val, c_val;
            sincosf((float)p * inv_freq[i], &s_val, &c_val);
            float* v = row + head * head_dim;
            float a = v[i];
            float b = v[i + half];
            if (qkv_bias != nullptr) {
                const mega_bf16* hb = qkv_bias + head * head_dim;
                a += mega_bf(hb[i]);
                b += mega_bf(hb[i + half]);
            }
            float ra = a * c_val - b * s_val;
            float rb = b * c_val + a * s_val;
            if (head < q_heads) {
                v[i] = ra;
                v[i + half] = rb;
            } else {
                int kh = head - q_heads;
                k_cache_row[kh * head_dim + i] = mega_tobf(ra);
                k_cache_row[kh * head_dim + i + half] = mega_tobf(rb);
            }
        }
    }
    const float* vrow = row + (q_heads + kv_heads) * head_dim;
    const mega_bf16* vbias = qkv_bias != nullptr ? qkv_bias + (q_heads + kv_heads) * head_dim : nullptr;
    for (int t = threadIdx.x; t < kv_dim; t += blockDim.x) {
        float vv = vrow[t];
        if (vbias != nullptr) {
            vv += mega_bf(vbias[t]);
        }
        v_cache_row[t] = mega_tobf(vv);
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
    unsigned int* abort_code,
    unsigned long long sync_budget_ns,
    unsigned int* s_stop,
#ifdef SERVE_MEGA_FP8
    const mega_fp8* __restrict__ lm_head,
    const float* __restrict__ head_scale,
#else
    const mega_bf16* __restrict__ lm_head,
#endif
    int vocab,
    unsigned long long* __restrict__ head_best,
    int* __restrict__ out_tokens,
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
    int omit_residual,
    const mega_bf16* __restrict__ k_pool,
    const mega_bf16* __restrict__ v_pool,
    const int* __restrict__ block_table,
    int max_blocks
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

    unsigned long long t_cursor = 0ULL;
    if (prof_ns != nullptr && blockIdx.x == 0u && threadIdx.x == 0u) {
        t_cursor = mega_globaltimer();
    }

    // The head's best keys are zeroed before the first barrier, which
    // orders the zeroing before any CTA's atomicMax.
    if (lm_head != nullptr && blockIdx.x == 0u && threadIdx.x < (unsigned)M) {
        head_best[threadIdx.x] = 0ull;
    }

    // 1. Embedding lookup into x_buf [M, h].
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < M * h; idx += gridDim.x * blockDim.x) {
        int r = idx / h;
        int c = idx % h;
        int tok = tokens[r];
        x_buf[idx] = mega_bf(embed[(long long)tok * h + c]);
    }
    if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 1, &t_cursor)) return;

    // 2. Persistent cooperative loop over all transformer decoder layers.
    for (int layer = 0; layer < layers; ++layer) {
        const ServeMegaLayerDesc desc = layer_descs[layer];

        // Stage 2a: Input RMSNorm (x_buf -> norm_x_bf16).
        for (int r = blockIdx.x; r < M; r += gridDim.x) {
#ifdef SERVE_MEGA_FP8
            serve_mega_rmsnorm_row(x_buf + (long long)r * h, desc.in_norm, norm_x_bf16 + (long long)r * h, s_red, h, eps, desc.in_min_w);
#else
            serve_mega_rmsnorm_row(x_buf + (long long)r * h, desc.in_norm, norm_x_bf16 + (long long)r * h, s_red, h, eps);
#endif
        }
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 2, &t_cursor)) return;

        // Stage 2b: Register-blocked QKV linear projection (norm_x_bf16 x w_qkv -> qkv_buf).
#ifdef SERVE_MEGA_FP8
        serve_mega_linear_rows<M, false>(norm_x_bf16, desc.w_qkv, desc.s_qkv, qkv_buf, h, qkv_dim, global_warp, total_warps, lane, 0);
#else
        serve_mega_linear_rows<M, false>(norm_x_bf16, desc.w_qkv, qkv_buf, h, qkv_dim, global_warp, total_warps, lane, 0);
#endif
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 3, &t_cursor)) return;

        // Stage 2c: Optional per-head QK RMSNorm + half-split RoPE + KV Cache Store.
        for (int r = blockIdx.x; r < M; r += gridDim.x) {
            int slot = slots[r];
            if (slot >= 0) {
                int p = pos[r];
                float* row = qkv_buf + (long long)r * qkv_dim;
                long long base = (((long long)slot * layers + layer) * max_seq + p) * kv_dim;
                serve_mega_rope_kv(row, inv_freq, desc.q_norm, desc.k_norm, desc.qkv_bias, eps, k_cache + base, v_cache + base, p, q_heads, kv_heads, head_dim);
            }
        }
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 4, &t_cursor)) return;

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
                const int* slot_bt = (block_table != nullptr && k_pool != nullptr && max_blocks > 0)
                    ? (block_table + (long long)slot * max_blocks)
                    : nullptr;

                const bool kv_vec8 = ((head_dim & 7) == 0) && head_dim > 0 && head_dim <= 128 &&
                    mega_aligned16(k_cache) && mega_aligned16(v_cache) &&
                    (slot_bt == nullptr || (mega_aligned16(k_pool) && mega_aligned16(v_pool)));
                float m_w = -3.402823466e+38f;
                float l_w = 0.0f;

                if (kv_vec8) {
                    const int vec8 = head_dim >> 3;
                    float q_reg[8];
                    float acc_reg[8];
                    if (lane < vec8) {
                        const int d0 = lane << 3;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            q_reg[j] = q_head[d0 + j] * attn_scale;
                            acc_reg[j] = 0.0f;
                        }
                    }

                    for (int t = wid; t <= p; t += warps_per_cta) {
                        const mega_bf16* kt = k_cache + kv_base + (long long)t * kv_dim;
                        const mega_bf16* vt = v_cache + kv_base + (long long)t * kv_dim;
                        if (slot_bt != nullptr) {
                            int pool_blk = slot_bt[t >> 4];
                            if (pool_blk >= 0) {
                                long long poff = (((long long)pool_blk * layers + layer) * 16 + (t & 15)) * kv_dim + kh * head_dim;
                                kt = k_pool + poff;
                                vt = v_pool + poff;
                            }
                        }
                        float dot = 0.0f;
                        if (lane < vec8) {
                            uint4 ku = reinterpret_cast<const uint4*>(kt)[lane];
                            dot += q_reg[0] * mega_bf_lo(ku.x);
                            dot += q_reg[1] * mega_bf_hi(ku.x);
                            dot += q_reg[2] * mega_bf_lo(ku.y);
                            dot += q_reg[3] * mega_bf_hi(ku.y);
                            dot += q_reg[4] * mega_bf_lo(ku.z);
                            dot += q_reg[5] * mega_bf_hi(ku.z);
                            dot += q_reg[6] * mega_bf_lo(ku.w);
                            dot += q_reg[7] * mega_bf_hi(ku.w);
                        }
                        dot = mega_warp_sum(dot);
                        float mn = fmaxf(m_w, dot);
                        float c_scale = __expf(m_w - mn);
                        float e_val = __expf(dot - mn);
                        l_w = l_w * c_scale + e_val;
                        m_w = mn;
                        if (lane < vec8) {
                            uint4 vu = reinterpret_cast<const uint4*>(vt)[lane];
                            acc_reg[0] = acc_reg[0] * c_scale + e_val * mega_bf_lo(vu.x);
                            acc_reg[1] = acc_reg[1] * c_scale + e_val * mega_bf_hi(vu.x);
                            acc_reg[2] = acc_reg[2] * c_scale + e_val * mega_bf_lo(vu.y);
                            acc_reg[3] = acc_reg[3] * c_scale + e_val * mega_bf_hi(vu.y);
                            acc_reg[4] = acc_reg[4] * c_scale + e_val * mega_bf_lo(vu.z);
                            acc_reg[5] = acc_reg[5] * c_scale + e_val * mega_bf_hi(vu.z);
                            acc_reg[6] = acc_reg[6] * c_scale + e_val * mega_bf_lo(vu.w);
                            acc_reg[7] = acc_reg[7] * c_scale + e_val * mega_bf_hi(vu.w);
                        }
                    }

                    if (lane == 0) {
                        s_m[wid] = m_w;
                        s_l[wid] = l_w;
                    }
                    if (lane < vec8) {
                        const int d0 = lane << 3;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            s_acc[wid][d0 + j] = acc_reg[j];
                        }
                    }
                } else {
                    float q_reg[4];
                    float acc_reg[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int d = lane + k * MEGA_WARP;
                        q_reg[k] = (d < head_dim) ? (q_head[d] * attn_scale) : 0.0f;
                        acc_reg[k] = 0.0f;
                    }

                    for (int t = wid; t <= p; t += warps_per_cta) {
                        const mega_bf16* kt = k_cache + kv_base + (long long)t * kv_dim;
                        const mega_bf16* vt = v_cache + kv_base + (long long)t * kv_dim;
                        if (slot_bt != nullptr) {
                            int pool_blk = slot_bt[t >> 4];
                            if (pool_blk >= 0) {
                                long long poff = (((long long)pool_blk * layers + layer) * 16 + (t & 15)) * kv_dim + kh * head_dim;
                                kt = k_pool + poff;
                                vt = v_pool + poff;
                            }
                        }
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
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 5, &t_cursor)) return;

        // Stage 2e: Register-blocked Output projection + residual into x_buf.
#ifdef SERVE_MEGA_FP8
        serve_mega_linear_rows<M, true>(attn_bf16, desc.w_o, desc.s_o, x_buf, q_dim, h, global_warp, total_warps, lane, omit_residual);
#else
        serve_mega_linear_rows<M, true>(attn_bf16, desc.w_o, x_buf, q_dim, h, global_warp, total_warps, lane, omit_residual);
#endif
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 6, &t_cursor)) return;

        // Stage 2f: Post-attention RMSNorm (x_buf -> norm_x_bf16).
        for (int r = blockIdx.x; r < M; r += gridDim.x) {
#ifdef SERVE_MEGA_FP8
            serve_mega_rmsnorm_row(x_buf + (long long)r * h, desc.post_norm, norm_x_bf16 + (long long)r * h, s_red, h, eps, desc.post_min_w);
#else
            serve_mega_rmsnorm_row(x_buf + (long long)r * h, desc.post_norm, norm_x_bf16 + (long long)r * h, s_red, h, eps);
#endif
        }
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 7, &t_cursor)) return;

        // Stage 2g: Register-blocked fused Gate+Up projection + SwiGLU -> act_bf16.
#ifdef SERVE_MEGA_FP8
        serve_mega_gate_up_swiglu_rows<M>(norm_x_bf16, desc.w_gate_up, desc.s_gate_up, act_bf16, h, inter, global_warp, total_warps, lane);
#else
        serve_mega_gate_up_swiglu_rows<M>(norm_x_bf16, desc.w_gate_up, act_bf16, h, inter, global_warp, total_warps, lane);
#endif
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 8, &t_cursor)) return;

        // Stage 2h: Register-blocked Down projection + residual into x_buf.
#ifdef SERVE_MEGA_FP8
        serve_mega_linear_rows<M, true>(act_bf16, desc.w_down, desc.s_down, x_buf, inter, h, global_warp, total_warps, lane, omit_residual);
#else
        serve_mega_linear_rows<M, true>(act_bf16, desc.w_down, x_buf, inter, h, global_warp, total_warps, lane, omit_residual);
#endif
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 9, &t_cursor)) return;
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

    // 4. With lm_head set, the LM head and greedy argmax run here instead
    // of in a separate GEMM and ServeArgmax launch: two more barriers, one
    // before the head reads every row's final norm and one before CTA 0
    // reads the folded keys.
    if (lm_head == nullptr || mo <= 0) {
        return;
    }
    if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, nullptr, 0, &t_cursor)) return;
#ifdef SERVE_MEGA_FP8
    serve_mega_head_argmax<M>(norm_x_bf16, lm_head, head_scale, head_best, h, vocab, mo, global_warp, total_warps, lane);
#else
    serve_mega_head_argmax<M>(norm_x_bf16, lm_head, head_best, h, vocab, mo, global_warp, total_warps, lane);
#endif
    if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, nullptr, 0, &t_cursor)) return;
    if (blockIdx.x == 0u && threadIdx.x < (unsigned)mo) {
        const unsigned long long k = head_best[threadIdx.x];
        out_tokens[threadIdx.x] = k == 0ull ? 0 : (int)(0xffffffffu - (unsigned)k);
    }
}

// The bound allows one CTA per SM, so the grid is one CTA per SM at
// every row count. On GB10 a grid of three per SM spent more time in its
// barriers than it gained from the extra warps.
extern "C" __global__ void __launch_bounds__(256, 1) ServePersistentDecodeMegakernel(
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
    unsigned int* abort_code,
    unsigned long long sync_budget_ns,
#ifdef SERVE_MEGA_FP8
    const mega_fp8* __restrict__ lm_head,
    const float* __restrict__ head_scale,
#else
    const mega_bf16* __restrict__ lm_head,
#endif
    int vocab,
    unsigned long long* __restrict__ head_best,
    int* __restrict__ out_tokens,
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
    int omit_residual,
    const mega_bf16* __restrict__ k_pool,
    const mega_bf16* __restrict__ v_pool,
    const int* __restrict__ block_table,
    int max_blocks
) {
    __shared__ float s_red[8];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][128];
    // s_stop[0] is the CTA's copy of the abort word, s_stop[1] the number
    // of grid barriers it has reached in this launch.
    __shared__ unsigned int s_stop[2];

    // A cause stored before the launch stops the grid before any work.
    if (threadIdx.x == 0u) {
        s_stop[0] = *(volatile unsigned int*)abort_code;
        s_stop[1] = 0u;
    }
    __syncthreads();
    if (s_stop[0] != 0u) {
        return;
    }

    // One instantiation per row count, so a step of m rows never runs as a
    // larger padded M or as several smaller ones. An m outside them is a
    // launch the host should not have made.
    //
    // Instruction cache, measured on GB10 on 2026-11-12: one case's code
    // is 106 KB at m=1, 142 KB at m=4 and 211 KB at m=8 (line info, an
    // upper bound), against the ~128 KB cached per group of 12 SMs. About
    // 30% of it is the scalar fallback of the linear, gate/up and head
    // loops, which no Llama shape runs, and at m=4 19% is the 12 inlined
    // grid barriers. Moving the fallbacks out of line (m=4 101 KB, m=8
    // 140 KB) timed within the A/A floor at m=1, 2, 4 and 8. Moving the
    // barrier out of line too (m=4 74 KB, m=8 103 KB) was within the
    // floor at m=1, 2 and 4 and 1.3% to 2.3% slower at m=8, with 207
    // registers in place of 178. Both runs, of 30 and 32 ABBA reps, kept
    // tokens and final norms bit-equal. The A/A floor, between two copies
    // of this source in one process, was 0.4% to 1.1%. One kernel per m
    // was not tried: the switch already runs only one case's code.
#ifdef SERVE_MEGA_FP8
#define SERVE_MEGA_CASE(N) \
    case N: \
        serve_mega_run_layers<N>(embed, tokens, slots, pos, out_idx, layer_descs, final_norm, inv_freq, \
            k_cache, v_cache, x_buf, qkv_buf, attn_bf16, act_bf16, norm_x_bf16, ready_epoch, prof_ns, abort_code, sync_budget_ns, s_stop, lm_head, head_scale, vocab, head_best, out_tokens, \
            s_red, s_m, s_l, s_acc, mo, h, inter, q_heads, kv_heads, head_dim, max_seq, layers, eps, attn_scale, omit_sync, omit_residual, \
            k_pool, v_pool, block_table, max_blocks); \
        break;
#else
#define SERVE_MEGA_CASE(N) \
    case N: \
        serve_mega_run_layers<N>(embed, tokens, slots, pos, out_idx, layer_descs, final_norm, inv_freq, \
            k_cache, v_cache, x_buf, qkv_buf, attn_bf16, act_bf16, norm_x_bf16, ready_epoch, prof_ns, abort_code, sync_budget_ns, s_stop, lm_head, vocab, head_best, out_tokens, \
            s_red, s_m, s_l, s_acc, mo, h, inter, q_heads, kv_heads, head_dim, max_seq, layers, eps, attn_scale, omit_sync, omit_residual, \
            k_pool, v_pool, block_table, max_blocks); \
        break;
#endif
    switch (m) {
    SERVE_MEGA_CASE(1) SERVE_MEGA_CASE(2) SERVE_MEGA_CASE(3) SERVE_MEGA_CASE(4)
    SERVE_MEGA_CASE(5) SERVE_MEGA_CASE(6) SERVE_MEGA_CASE(7) SERVE_MEGA_CASE(8)
    SERVE_MEGA_CASE(9) SERVE_MEGA_CASE(10) SERVE_MEGA_CASE(11) SERVE_MEGA_CASE(12)
    SERVE_MEGA_CASE(13) SERVE_MEGA_CASE(14) SERVE_MEGA_CASE(15) SERVE_MEGA_CASE(16)
    default:
        if (threadIdx.x == 0u) {
            atomicCAS(abort_code, 0u, MEGA_ABORT_BAD_LAUNCH);
        }
        break;
    }
#undef SERVE_MEGA_CASE
}

#ifdef SERVE_MEGA_FP8
// Bandwidth-optimal M=8 FP8 (e4m3fn) linear projection for 512-thread CTAs
// (<=128 regs, zero spills): loads 16 x FP8 weights per 128-bit __ldcs,
// dequantizes to FP32 in registers, accumulates all 8 rows in FP32, and
// scales by per-row w_scale[o]. Uses 2-output-row register blocking when
// out_dim >= 3 * total_warps to halve activation L1 traffic & unpacks.
template <bool ADD_RESIDUAL>
__device__ __forceinline__ void serve_mega_linear_rows_m8_bw(
    const mega_bf16* __restrict__ x_bf16,
    const mega_fp8* __restrict__ w_fp8,
    const float* __restrict__ w_scale,
    float* __restrict__ out_f32,
    int in_dim,
    int out_dim,
    int global_warp,
    int total_warps,
    int lane,
    int omit_residual
) {
    const bool vec16 = ((in_dim & 15) == 0) && mega_aligned16(x_bf16) && mega_aligned16(w_fp8);
    if (!vec16) {
        serve_mega_linear_rows<8, ADD_RESIDUAL>(x_bf16, w_fp8, w_scale, out_f32, in_dim, out_dim, global_warp, total_warps, lane, omit_residual);
        return;
    }
    const int vec_len = in_dim >> 4;
    const int x_stride4 = in_dim >> 3;
    const uint4* x4_base = reinterpret_cast<const uint4*>(x_bf16);
    if (out_dim >= 3 * total_warps) {
        const int pairs = out_dim >> 1;
        for (int p = global_warp; p < pairs; p += total_warps) {
            const int o0 = p << 1;
            const uint4* wr4_0 = reinterpret_cast<const uint4*>(w_fp8 + (long long)o0 * in_dim);
            const uint4* wr4_1 = wr4_0 + vec_len;
            float acc0[8];
            float acc1[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                acc0[r] = 0.0f;
                acc1[r] = 0.0f;
            }
            for (int v = lane; v < vec_len; v += MEGA_WARP) {
                uint4 wv0 = __ldcs(wr4_0 + v);
                uint4 wv1 = __ldcs(wr4_1 + v);
                float w0_0, w0_1, w0_2, w0_3, w0_4, w0_5, w0_6, w0_7;
                float w1_0, w1_1, w1_2, w1_3, w1_4, w1_5, w1_6, w1_7;
                mega_fp8x4_to_f32(wv0.x, w0_0, w0_1, w0_2, w0_3);
                mega_fp8x4_to_f32(wv0.y, w0_4, w0_5, w0_6, w0_7);
                mega_fp8x4_to_f32(wv1.x, w1_0, w1_1, w1_2, w1_3);
                mega_fp8x4_to_f32(wv1.y, w1_4, w1_5, w1_6, w1_7);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    uint4 xv = x4_base[(long long)r * x_stride4 + (v << 1)];
                    float xa = mega_bf_lo(xv.x), xb = mega_bf_hi(xv.x);
                    acc0[r] = fmaf(xa, w0_0, acc0[r]); acc0[r] = fmaf(xb, w0_1, acc0[r]);
                    acc1[r] = fmaf(xa, w1_0, acc1[r]); acc1[r] = fmaf(xb, w1_1, acc1[r]);
                    xa = mega_bf_lo(xv.y); xb = mega_bf_hi(xv.y);
                    acc0[r] = fmaf(xa, w0_2, acc0[r]); acc0[r] = fmaf(xb, w0_3, acc0[r]);
                    acc1[r] = fmaf(xa, w1_2, acc1[r]); acc1[r] = fmaf(xb, w1_3, acc1[r]);
                    xa = mega_bf_lo(xv.z); xb = mega_bf_hi(xv.z);
                    acc0[r] = fmaf(xa, w0_4, acc0[r]); acc0[r] = fmaf(xb, w0_5, acc0[r]);
                    acc1[r] = fmaf(xa, w1_4, acc1[r]); acc1[r] = fmaf(xb, w1_5, acc1[r]);
                    xa = mega_bf_lo(xv.w); xb = mega_bf_hi(xv.w);
                    acc0[r] = fmaf(xa, w0_6, acc0[r]); acc0[r] = fmaf(xb, w0_7, acc0[r]);
                    acc1[r] = fmaf(xa, w1_6, acc1[r]); acc1[r] = fmaf(xb, w1_7, acc1[r]);
                }
                mega_fp8x4_to_f32(wv0.z, w0_0, w0_1, w0_2, w0_3);
                mega_fp8x4_to_f32(wv0.w, w0_4, w0_5, w0_6, w0_7);
                mega_fp8x4_to_f32(wv1.z, w1_0, w1_1, w1_2, w1_3);
                mega_fp8x4_to_f32(wv1.w, w1_4, w1_5, w1_6, w1_7);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    uint4 xv = x4_base[(long long)r * x_stride4 + (v << 1) + 1];
                    float xa = mega_bf_lo(xv.x), xb = mega_bf_hi(xv.x);
                    acc0[r] = fmaf(xa, w0_0, acc0[r]); acc0[r] = fmaf(xb, w0_1, acc0[r]);
                    acc1[r] = fmaf(xa, w1_0, acc1[r]); acc1[r] = fmaf(xb, w1_1, acc1[r]);
                    xa = mega_bf_lo(xv.y); xb = mega_bf_hi(xv.y);
                    acc0[r] = fmaf(xa, w0_2, acc0[r]); acc0[r] = fmaf(xb, w0_3, acc0[r]);
                    acc1[r] = fmaf(xa, w1_2, acc1[r]); acc1[r] = fmaf(xb, w1_3, acc1[r]);
                    xa = mega_bf_lo(xv.z); xb = mega_bf_hi(xv.z);
                    acc0[r] = fmaf(xa, w0_4, acc0[r]); acc0[r] = fmaf(xb, w0_5, acc0[r]);
                    acc1[r] = fmaf(xa, w1_4, acc1[r]); acc1[r] = fmaf(xb, w1_5, acc1[r]);
                    xa = mega_bf_lo(xv.w); xb = mega_bf_hi(xv.w);
                    acc0[r] = fmaf(xa, w0_6, acc0[r]); acc0[r] = fmaf(xb, w0_7, acc0[r]);
                    acc1[r] = fmaf(xa, w1_6, acc1[r]); acc1[r] = fmaf(xb, w1_7, acc1[r]);
                }
            }
            float ws0 = (lane == 0) ? w_scale[o0] : 0.0f;
            float ws1 = (lane == 0) ? w_scale[o0 + 1] : 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float s0 = mega_warp_sum(acc0[r]);
                float s1 = mega_warp_sum(acc1[r]);
                if (lane == 0) {
                    s0 *= ws0;
                    s1 *= ws1;
                    long long idx0 = (long long)r * out_dim + o0;
                    if (ADD_RESIDUAL && omit_residual == 0) {
                        out_f32[idx0] += s0;
                        out_f32[idx0 + 1] += s1;
                    } else {
                        out_f32[idx0] = s0;
                        out_f32[idx0 + 1] = s1;
                    }
                }
            }
        }
        if ((out_dim & 1) != 0 && global_warp == 0) {
            const int o = out_dim - 1;
            const uint4* wr4 = reinterpret_cast<const uint4*>(w_fp8 + (long long)o * in_dim);
            float acc[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
            for (int v = lane; v < vec_len; v += MEGA_WARP) {
                uint4 wv = __ldcs(wr4 + v);
                float w0, w1, w2, w3, w4, w5, w6, w7;
                mega_fp8x4_to_f32(wv.x, w0, w1, w2, w3);
                mega_fp8x4_to_f32(wv.y, w4, w5, w6, w7);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    acc[r] = mega_fma8_bf16_f32(x4_base[(long long)r * x_stride4 + (v << 1)], w0, w1, w2, w3, w4, w5, w6, w7, acc[r]);
                }
                mega_fp8x4_to_f32(wv.z, w0, w1, w2, w3);
                mega_fp8x4_to_f32(wv.w, w4, w5, w6, w7);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    acc[r] = mega_fma8_bf16_f32(x4_base[(long long)r * x_stride4 + (v << 1) + 1], w0, w1, w2, w3, w4, w5, w6, w7, acc[r]);
                }
            }
            float ws = (lane == 0) ? w_scale[o] : 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float sum = mega_warp_sum(acc[r]);
                if (lane == 0) {
                    sum *= ws;
                    long long idx = (long long)r * out_dim + o;
                    if (ADD_RESIDUAL && omit_residual == 0) out_f32[idx] += sum;
                    else out_f32[idx] = sum;
                }
            }
        }
    } else {
        for (int o = global_warp; o < out_dim; o += total_warps) {
            const uint4* wr4 = reinterpret_cast<const uint4*>(w_fp8 + (long long)o * in_dim);
            float acc[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
            for (int v = lane; v < vec_len; v += MEGA_WARP) {
                uint4 wv = __ldcs(wr4 + v);
                float w0, w1, w2, w3, w4, w5, w6, w7;
                mega_fp8x4_to_f32(wv.x, w0, w1, w2, w3);
                mega_fp8x4_to_f32(wv.y, w4, w5, w6, w7);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    acc[r] = mega_fma8_bf16_f32(x4_base[(long long)r * x_stride4 + (v << 1)], w0, w1, w2, w3, w4, w5, w6, w7, acc[r]);
                }
                mega_fp8x4_to_f32(wv.z, w0, w1, w2, w3);
                mega_fp8x4_to_f32(wv.w, w4, w5, w6, w7);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    acc[r] = mega_fma8_bf16_f32(x4_base[(long long)r * x_stride4 + (v << 1) + 1], w0, w1, w2, w3, w4, w5, w6, w7, acc[r]);
                }
            }
            float ws = (lane == 0) ? w_scale[o] : 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float sum = mega_warp_sum(acc[r]);
                if (lane == 0) {
                    sum *= ws;
                    long long idx = (long long)r * out_dim + o;
                    if (ADD_RESIDUAL && omit_residual == 0) out_f32[idx] += sum;
                    else out_f32[idx] = sum;
                }
            }
        }
    }
}

__device__ __forceinline__ void serve_mega_gate_up_swiglu_rows_m8_bw(
    const mega_bf16* __restrict__ norm_x_bf16,
    const mega_fp8* __restrict__ w_gate_up,
    const float* __restrict__ s_gate_up,
    mega_bf16* __restrict__ act_bf16,
    int h,
    int inter,
    int global_warp,
    int total_warps,
    int lane
) {
    const bool vec16 = ((h & 15) == 0) && mega_aligned16(norm_x_bf16) && mega_aligned16(w_gate_up);
    if (!vec16) {
        serve_mega_gate_up_swiglu_rows<8>(norm_x_bf16, w_gate_up, s_gate_up, act_bf16, h, inter, global_warp, total_warps, lane);
        return;
    }
    const int vec_len = h >> 4;
    const int x_stride4 = h >> 3;
    const uint4* x4_base = reinterpret_cast<const uint4*>(norm_x_bf16);
    for (int i = global_warp; i < inter; i += total_warps) {
        const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate_up + (long long)i * h);
        const uint4* wu4 = reinterpret_cast<const uint4*>(w_gate_up + (long long)(inter + i) * h);
        float gate[8];
        float up[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            gate[r] = 0.0f;
            up[r] = 0.0f;
        }
        for (int v = lane; v < vec_len; v += MEGA_WARP) {
            uint4 wgv = __ldcs(wg4 + v);
            uint4 wuv = __ldcs(wu4 + v);
            float g0, g1, g2, g3, g4, g5, g6, g7;
            float u0, u1, u2, u3, u4, u5, u6, u7;
            mega_fp8x4_to_f32(wgv.x, g0, g1, g2, g3);
            mega_fp8x4_to_f32(wgv.y, g4, g5, g6, g7);
            mega_fp8x4_to_f32(wuv.x, u0, u1, u2, u3);
            mega_fp8x4_to_f32(wuv.y, u4, u5, u6, u7);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                uint4 xv = x4_base[(long long)r * x_stride4 + (v << 1)];
                float xa = mega_bf_lo(xv.x), xb = mega_bf_hi(xv.x);
                gate[r] = fmaf(xa, g0, gate[r]); gate[r] = fmaf(xb, g1, gate[r]);
                up[r] = fmaf(xa, u0, up[r]); up[r] = fmaf(xb, u1, up[r]);
                xa = mega_bf_lo(xv.y); xb = mega_bf_hi(xv.y);
                gate[r] = fmaf(xa, g2, gate[r]); gate[r] = fmaf(xb, g3, gate[r]);
                up[r] = fmaf(xa, u2, up[r]); up[r] = fmaf(xb, u3, up[r]);
                xa = mega_bf_lo(xv.z); xb = mega_bf_hi(xv.z);
                gate[r] = fmaf(xa, g4, gate[r]); gate[r] = fmaf(xb, g5, gate[r]);
                up[r] = fmaf(xa, u4, up[r]); up[r] = fmaf(xb, u5, up[r]);
                xa = mega_bf_lo(xv.w); xb = mega_bf_hi(xv.w);
                gate[r] = fmaf(xa, g6, gate[r]); gate[r] = fmaf(xb, g7, gate[r]);
                up[r] = fmaf(xa, u6, up[r]); up[r] = fmaf(xb, u7, up[r]);
            }
            mega_fp8x4_to_f32(wgv.z, g0, g1, g2, g3);
            mega_fp8x4_to_f32(wgv.w, g4, g5, g6, g7);
            mega_fp8x4_to_f32(wuv.z, u0, u1, u2, u3);
            mega_fp8x4_to_f32(wuv.w, u4, u5, u6, u7);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                uint4 xv = x4_base[(long long)r * x_stride4 + (v << 1) + 1];
                float xa = mega_bf_lo(xv.x), xb = mega_bf_hi(xv.x);
                gate[r] = fmaf(xa, g0, gate[r]); gate[r] = fmaf(xb, g1, gate[r]);
                up[r] = fmaf(xa, u0, up[r]); up[r] = fmaf(xb, u1, up[r]);
                xa = mega_bf_lo(xv.y); xb = mega_bf_hi(xv.y);
                gate[r] = fmaf(xa, g2, gate[r]); gate[r] = fmaf(xb, g3, gate[r]);
                up[r] = fmaf(xa, u2, up[r]); up[r] = fmaf(xb, u3, up[r]);
                xa = mega_bf_lo(xv.z); xb = mega_bf_hi(xv.z);
                gate[r] = fmaf(xa, g4, gate[r]); gate[r] = fmaf(xb, g5, gate[r]);
                up[r] = fmaf(xa, u4, up[r]); up[r] = fmaf(xb, u5, up[r]);
                xa = mega_bf_lo(xv.w); xb = mega_bf_hi(xv.w);
                gate[r] = fmaf(xa, g6, gate[r]); gate[r] = fmaf(xb, g7, gate[r]);
                up[r] = fmaf(xa, u6, up[r]); up[r] = fmaf(xb, u7, up[r]);
            }
        }
        float sg = (lane == 0) ? s_gate_up[i] : 0.0f;
        float su = (lane == 0) ? s_gate_up[inter + i] : 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float gr = mega_warp_sum(gate[r]);
            float ur = mega_warp_sum(up[r]);
            if (lane == 0) {
                gr *= sg;
                ur *= su;
                float silu = gr / (1.0f + __expf(-gr));
                act_bf16[(long long)r * inter + i] = mega_tobf(silu * ur);
            }
        }
    }
}

__device__ __forceinline__ void serve_mega_head_argmax_m8_bw(
    const mega_bf16* __restrict__ x_bf16,
    const mega_fp8* __restrict__ w_fp8,
    const float* __restrict__ head_scale,
    unsigned long long* __restrict__ best,
    float* s_warp_scratch,
    int h,
    int vocab,
    int mo,
    int global_warp,
    int total_warps,
    int lane
) {
    const bool vec16 = ((h & 15) == 0) && mega_aligned16(x_bf16) && mega_aligned16(w_fp8);
    if (!vec16) {
        serve_mega_head_argmax<8>(x_bf16, w_fp8, head_scale, best, h, vocab, mo, global_warp, total_warps, lane);
        return;
    }
    float* best_v = s_warp_scratch;
    int* best_i = reinterpret_cast<int*>(s_warp_scratch + 8);
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            best_v[r] = -3.402823466e+38f;
            best_i[r] = -1;
        }
    }
    const int vec_len = h >> 4;
    const int x_stride4 = h >> 3;
    const uint4* x4_base = reinterpret_cast<const uint4*>(x_bf16);
    const int pairs = vocab >> 1;
    for (int p = global_warp; p < pairs; p += total_warps) {
        const int o0 = p << 1;
        const uint4* wr4_0 = reinterpret_cast<const uint4*>(w_fp8 + (long long)o0 * h);
        const uint4* wr4_1 = wr4_0 + vec_len;
        float acc0[8], acc1[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc0[r] = 0.0f;
            acc1[r] = 0.0f;
        }
        for (int v = lane; v < vec_len; v += MEGA_WARP) {
            uint4 wv0 = __ldcs(wr4_0 + v);
            uint4 wv1 = __ldcs(wr4_1 + v);
            float w0_0, w0_1, w0_2, w0_3, w0_4, w0_5, w0_6, w0_7;
            float w1_0, w1_1, w1_2, w1_3, w1_4, w1_5, w1_6, w1_7;
            mega_fp8x4_to_f32(wv0.x, w0_0, w0_1, w0_2, w0_3);
            mega_fp8x4_to_f32(wv0.y, w0_4, w0_5, w0_6, w0_7);
            mega_fp8x4_to_f32(wv1.x, w1_0, w1_1, w1_2, w1_3);
            mega_fp8x4_to_f32(wv1.y, w1_4, w1_5, w1_6, w1_7);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                uint4 xv = x4_base[(long long)r * x_stride4 + (v << 1)];
                float xa = mega_bf_lo(xv.x), xb = mega_bf_hi(xv.x);
                acc0[r] = fmaf(xa, w0_0, acc0[r]); acc0[r] = fmaf(xb, w0_1, acc0[r]);
                acc1[r] = fmaf(xa, w1_0, acc1[r]); acc1[r] = fmaf(xb, w1_1, acc1[r]);
                xa = mega_bf_lo(xv.y); xb = mega_bf_hi(xv.y);
                acc0[r] = fmaf(xa, w0_2, acc0[r]); acc0[r] = fmaf(xb, w0_3, acc0[r]);
                acc1[r] = fmaf(xa, w1_2, acc1[r]); acc1[r] = fmaf(xb, w1_3, acc1[r]);
                xa = mega_bf_lo(xv.z); xb = mega_bf_hi(xv.z);
                acc0[r] = fmaf(xa, w0_4, acc0[r]); acc0[r] = fmaf(xb, w0_5, acc0[r]);
                acc1[r] = fmaf(xa, w1_4, acc1[r]); acc1[r] = fmaf(xb, w1_5, acc1[r]);
                xa = mega_bf_lo(xv.w); xb = mega_bf_hi(xv.w);
                acc0[r] = fmaf(xa, w0_6, acc0[r]); acc0[r] = fmaf(xb, w0_7, acc0[r]);
                acc1[r] = fmaf(xa, w1_6, acc1[r]); acc1[r] = fmaf(xb, w1_7, acc1[r]);
            }
            mega_fp8x4_to_f32(wv0.z, w0_0, w0_1, w0_2, w0_3);
            mega_fp8x4_to_f32(wv0.w, w0_4, w0_5, w0_6, w0_7);
            mega_fp8x4_to_f32(wv1.z, w1_0, w1_1, w1_2, w1_3);
            mega_fp8x4_to_f32(wv1.w, w1_4, w1_5, w1_6, w1_7);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                uint4 xv = x4_base[(long long)r * x_stride4 + (v << 1) + 1];
                float xa = mega_bf_lo(xv.x), xb = mega_bf_hi(xv.x);
                acc0[r] = fmaf(xa, w0_0, acc0[r]); acc0[r] = fmaf(xb, w0_1, acc0[r]);
                acc1[r] = fmaf(xa, w1_0, acc1[r]); acc1[r] = fmaf(xb, w1_1, acc1[r]);
                xa = mega_bf_lo(xv.y); xb = mega_bf_hi(xv.y);
                acc0[r] = fmaf(xa, w0_2, acc0[r]); acc0[r] = fmaf(xb, w0_3, acc0[r]);
                acc1[r] = fmaf(xa, w1_2, acc1[r]); acc1[r] = fmaf(xb, w1_3, acc1[r]);
                xa = mega_bf_lo(xv.z); xb = mega_bf_hi(xv.z);
                acc0[r] = fmaf(xa, w0_4, acc0[r]); acc0[r] = fmaf(xb, w0_5, acc0[r]);
                acc1[r] = fmaf(xa, w1_4, acc1[r]); acc1[r] = fmaf(xb, w1_5, acc1[r]);
                xa = mega_bf_lo(xv.w); xb = mega_bf_hi(xv.w);
                acc0[r] = fmaf(xa, w0_6, acc0[r]); acc0[r] = fmaf(xb, w0_7, acc0[r]);
                acc1[r] = fmaf(xa, w1_6, acc1[r]); acc1[r] = fmaf(xb, w1_7, acc1[r]);
            }
        }
        float ws0 = (lane == 0 && head_scale != nullptr) ? head_scale[o0] : 1.0f;
        float ws1 = (lane == 0 && head_scale != nullptr) ? head_scale[o0 + 1] : 1.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float s0 = mega_warp_sum(acc0[r]);
            float s1 = mega_warp_sum(acc1[r]);
            if (lane == 0) {
                s0 *= ws0;
                s1 *= ws1;
                if (best_i[r] < 0 || s0 > best_v[r]) { best_v[r] = s0; best_i[r] = o0; }
                if (s1 > best_v[r]) { best_v[r] = s1; best_i[r] = o0 + 1; }
            }
        }
    }
    if ((vocab & 1) != 0 && global_warp == 0) {
        const int o = vocab - 1;
        const uint4* w4 = reinterpret_cast<const uint4*>(w_fp8 + (long long)o * h);
        float acc[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
        for (int v = lane; v < vec_len; v += MEGA_WARP) {
            uint4 wv = __ldcs(w4 + v);
            float w0, w1, w2, w3, w4f, w5, w6, w7;
            mega_fp8x4_to_f32(wv.x, w0, w1, w2, w3);
            mega_fp8x4_to_f32(wv.y, w4f, w5, w6, w7);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                acc[r] = mega_fma8_bf16_f32(x4_base[(long long)r * x_stride4 + (v << 1)], w0, w1, w2, w3, w4f, w5, w6, w7, acc[r]);
            }
            mega_fp8x4_to_f32(wv.z, w0, w1, w2, w3);
            mega_fp8x4_to_f32(wv.w, w4f, w5, w6, w7);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                acc[r] = mega_fma8_bf16_f32(x4_base[(long long)r * x_stride4 + (v << 1) + 1], w0, w1, w2, w3, w4f, w5, w6, w7, acc[r]);
            }
        }
        float ws = (lane == 0 && head_scale != nullptr) ? head_scale[o] : 1.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float s = mega_warp_sum(acc[r]);
            if (lane == 0) {
                s *= ws;
                if (best_i[r] < 0 || s > best_v[r]) {
                    best_v[r] = s;
                    best_i[r] = o;
                }
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < mo && best_i[r] >= 0) {
                atomicMax(best + r, mega_argmax_key(best_v[r], best_i[r]));
            }
        }
    }
}
#else
// Bandwidth-optimal M=8 linear projection: software-pipelined __ldcs weight
// prefetch overlaps DRAM latency with the 8-row FMA inner loop. Uses
// 2-output-row register blocking when out_dim >= 3 * total_warps (halving
// activation L1 traffic & unpacks) and 1-output-row for smaller out_dim
// (e.g. 1B O/Down proj = 2048 on 768 warps) to avoid tail-wave imbalance.
template <bool ADD_RESIDUAL>
__device__ __forceinline__ void serve_mega_linear_rows_m8_bw(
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
    if (!vec8) {
        serve_mega_linear_rows<8, ADD_RESIDUAL>(x_bf16, w_bf16, out_f32, in_dim, out_dim, global_warp, total_warps, lane, omit_residual);
        return;
    }
    const int vec_len = in_dim >> 3;
    const uint4* x4_base = reinterpret_cast<const uint4*>(x_bf16);
    if (out_dim >= 3 * total_warps) {
        const int pairs = out_dim >> 1;
        for (int p = global_warp; p < pairs; p += total_warps) {
            const int o0 = p << 1;
            const uint4* wr4_0 = reinterpret_cast<const uint4*>(w_bf16 + (long long)o0 * in_dim);
            const uint4* wr4_1 = wr4_0 + vec_len;
            float acc0[8];
            float acc1[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                acc0[r] = 0.0f;
                acc1[r] = 0.0f;
            }
            for (int v = lane; v < vec_len; v += MEGA_WARP) {
                uint4 wv0 = __ldcs(wr4_0 + v);
                uint4 wv1 = __ldcs(wr4_1 + v);
                float w0_0 = mega_bf_lo(wv0.x), w0_1 = mega_bf_hi(wv0.x);
                float w0_2 = mega_bf_lo(wv0.y), w0_3 = mega_bf_hi(wv0.y);
                float w0_4 = mega_bf_lo(wv0.z), w0_5 = mega_bf_hi(wv0.z);
                float w0_6 = mega_bf_lo(wv0.w), w0_7 = mega_bf_hi(wv0.w);
                float w1_0 = mega_bf_lo(wv1.x), w1_1 = mega_bf_hi(wv1.x);
                float w1_2 = mega_bf_lo(wv1.y), w1_3 = mega_bf_hi(wv1.y);
                float w1_4 = mega_bf_lo(wv1.z), w1_5 = mega_bf_hi(wv1.z);
                float w1_6 = mega_bf_lo(wv1.w), w1_7 = mega_bf_hi(wv1.w);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    uint4 xv = x4_base[(long long)r * vec_len + v];
                    float x0 = mega_bf_lo(xv.x), x1 = mega_bf_hi(xv.x);
                    float x2 = mega_bf_lo(xv.y), x3 = mega_bf_hi(xv.y);
                    float x4 = mega_bf_lo(xv.z), x5 = mega_bf_hi(xv.z);
                    float x6 = mega_bf_lo(xv.w), x7 = mega_bf_hi(xv.w);
                    acc0[r] = fmaf(x0, w0_0, acc0[r]);
                    acc0[r] = fmaf(x1, w0_1, acc0[r]);
                    acc0[r] = fmaf(x2, w0_2, acc0[r]);
                    acc0[r] = fmaf(x3, w0_3, acc0[r]);
                    acc0[r] = fmaf(x4, w0_4, acc0[r]);
                    acc0[r] = fmaf(x5, w0_5, acc0[r]);
                    acc0[r] = fmaf(x6, w0_6, acc0[r]);
                    acc0[r] = fmaf(x7, w0_7, acc0[r]);
                    acc1[r] = fmaf(x0, w1_0, acc1[r]);
                    acc1[r] = fmaf(x1, w1_1, acc1[r]);
                    acc1[r] = fmaf(x2, w1_2, acc1[r]);
                    acc1[r] = fmaf(x3, w1_3, acc1[r]);
                    acc1[r] = fmaf(x4, w1_4, acc1[r]);
                    acc1[r] = fmaf(x5, w1_5, acc1[r]);
                    acc1[r] = fmaf(x6, w1_6, acc1[r]);
                    acc1[r] = fmaf(x7, w1_7, acc1[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float s0 = mega_warp_sum(acc0[r]);
                float s1 = mega_warp_sum(acc1[r]);
                if (lane == 0) {
                    long long idx0 = (long long)r * out_dim + o0;
                    if (ADD_RESIDUAL && omit_residual == 0) {
                        out_f32[idx0] += s0;
                        out_f32[idx0 + 1] += s1;
                    } else {
                        out_f32[idx0] = s0;
                        out_f32[idx0 + 1] = s1;
                    }
                }
            }
        }
        if ((out_dim & 1) != 0 && global_warp == 0) {
            const int o = out_dim - 1;
            const uint4* wr4 = reinterpret_cast<const uint4*>(w_bf16 + (long long)o * in_dim);
            float acc[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
            for (int v = lane; v < vec_len; v += MEGA_WARP) {
                uint4 wv = __ldcs(wr4 + v);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    acc[r] += mega_dot8_bf16(x4_base[(long long)r * vec_len + v], wv);
                }
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float sum = mega_warp_sum(acc[r]);
                if (lane == 0) {
                    long long idx = (long long)r * out_dim + o;
                    if (ADD_RESIDUAL && omit_residual == 0) out_f32[idx] += sum;
                    else out_f32[idx] = sum;
                }
            }
        }
    } else {
        for (int o = global_warp; o < out_dim; o += total_warps) {
            const uint4* wr4 = reinterpret_cast<const uint4*>(w_bf16 + (long long)o * in_dim);
            float acc[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
            for (int v = lane; v < vec_len; v += MEGA_WARP) {
                uint4 wv = __ldcs(wr4 + v);
                float w0 = mega_bf_lo(wv.x), w1 = mega_bf_hi(wv.x);
                float w2 = mega_bf_lo(wv.y), w3 = mega_bf_hi(wv.y);
                float w4 = mega_bf_lo(wv.z), w5 = mega_bf_hi(wv.z);
                float w6 = mega_bf_lo(wv.w), w7 = mega_bf_hi(wv.w);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    uint4 xv = x4_base[(long long)r * vec_len + v];
                    acc[r] = fmaf(mega_bf_lo(xv.x), w0, acc[r]);
                    acc[r] = fmaf(mega_bf_hi(xv.x), w1, acc[r]);
                    acc[r] = fmaf(mega_bf_lo(xv.y), w2, acc[r]);
                    acc[r] = fmaf(mega_bf_hi(xv.y), w3, acc[r]);
                    acc[r] = fmaf(mega_bf_lo(xv.z), w4, acc[r]);
                    acc[r] = fmaf(mega_bf_hi(xv.z), w5, acc[r]);
                    acc[r] = fmaf(mega_bf_lo(xv.w), w6, acc[r]);
                    acc[r] = fmaf(mega_bf_hi(xv.w), w7, acc[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float sum = mega_warp_sum(acc[r]);
                if (lane == 0) {
                    long long idx = (long long)r * out_dim + o;
                    if (ADD_RESIDUAL && omit_residual == 0) out_f32[idx] += sum;
                    else out_f32[idx] = sum;
                }
            }
        }
    }
}

__device__ __forceinline__ void serve_mega_gate_up_swiglu_rows_m8_bw(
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
    if (!vec8) {
        serve_mega_gate_up_swiglu_rows<8>(norm_x_bf16, w_gate_up, act_bf16, h, inter, global_warp, total_warps, lane);
        return;
    }
    const int vec_len = h >> 3;
    const uint4* x4_base = reinterpret_cast<const uint4*>(norm_x_bf16);
    for (int i = global_warp; i < inter; i += total_warps) {
        const uint4* wg4 = reinterpret_cast<const uint4*>(w_gate_up + (long long)i * h);
        const uint4* wu4 = reinterpret_cast<const uint4*>(w_gate_up + (long long)(inter + i) * h);
        float gate[8];
        float up[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            gate[r] = 0.0f;
            up[r] = 0.0f;
        }
        for (int v = lane; v < vec_len; v += MEGA_WARP) {
            uint4 wgv = __ldcs(wg4 + v);
            uint4 wuv = __ldcs(wu4 + v);
            float g0 = mega_bf_lo(wgv.x), g1 = mega_bf_hi(wgv.x);
            float g2 = mega_bf_lo(wgv.y), g3 = mega_bf_hi(wgv.y);
            float g4 = mega_bf_lo(wgv.z), g5 = mega_bf_hi(wgv.z);
            float g6 = mega_bf_lo(wgv.w), g7 = mega_bf_hi(wgv.w);
            float u0 = mega_bf_lo(wuv.x), u1 = mega_bf_hi(wuv.x);
            float u2 = mega_bf_lo(wuv.y), u3 = mega_bf_hi(wuv.y);
            float u4 = mega_bf_lo(wuv.z), u5 = mega_bf_hi(wuv.z);
            float u6 = mega_bf_lo(wuv.w), u7 = mega_bf_hi(wuv.w);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                uint4 xv = x4_base[(long long)r * vec_len + v];
                float x0 = mega_bf_lo(xv.x), x1 = mega_bf_hi(xv.x);
                float x2 = mega_bf_lo(xv.y), x3 = mega_bf_hi(xv.y);
                float x4 = mega_bf_lo(xv.z), x5 = mega_bf_hi(xv.z);
                float x6 = mega_bf_lo(xv.w), x7 = mega_bf_hi(xv.w);
                gate[r] = fmaf(x0, g0, gate[r]);
                gate[r] = fmaf(x1, g1, gate[r]);
                gate[r] = fmaf(x2, g2, gate[r]);
                gate[r] = fmaf(x3, g3, gate[r]);
                gate[r] = fmaf(x4, g4, gate[r]);
                gate[r] = fmaf(x5, g5, gate[r]);
                gate[r] = fmaf(x6, g6, gate[r]);
                gate[r] = fmaf(x7, g7, gate[r]);
                up[r] = fmaf(x0, u0, up[r]);
                up[r] = fmaf(x1, u1, up[r]);
                up[r] = fmaf(x2, u2, up[r]);
                up[r] = fmaf(x3, u3, up[r]);
                up[r] = fmaf(x4, u4, up[r]);
                up[r] = fmaf(x5, u5, up[r]);
                up[r] = fmaf(x6, u6, up[r]);
                up[r] = fmaf(x7, u7, up[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float gr = mega_warp_sum(gate[r]);
            float ur = mega_warp_sum(up[r]);
            if (lane == 0) {
                float silu = gr / (1.0f + __expf(-gr));
                act_bf16[(long long)r * inter + i] = mega_tobf(silu * ur);
            }
        }
    }
}

__device__ __forceinline__ void serve_mega_head_argmax_m8_bw(
    const mega_bf16* __restrict__ x_bf16,
    const mega_bf16* __restrict__ w_bf16,
    unsigned long long* __restrict__ best,
    float* s_warp_scratch,
    int h,
    int vocab,
    int mo,
    int global_warp,
    int total_warps,
    int lane
) {
    const bool vec8 = ((h & 7) == 0) && mega_aligned16(x_bf16) && mega_aligned16(w_bf16);
    if (!vec8) {
        serve_mega_head_argmax<8>(x_bf16, w_bf16, best, h, vocab, mo, global_warp, total_warps, lane);
        return;
    }
    float* best_v = s_warp_scratch;
    int* best_i = reinterpret_cast<int*>(s_warp_scratch + 8);
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            best_v[r] = -3.402823466e+38f;
            best_i[r] = -1;
        }
    }
    const int vec_len = h >> 3;
    const uint4* x4_base = reinterpret_cast<const uint4*>(x_bf16);
    const int quads = vocab >> 2;
    for (int q = global_warp; q < quads; q += total_warps) {
        const int o0 = q << 2;
        const uint4* wr4_0 = reinterpret_cast<const uint4*>(w_bf16 + (long long)o0 * h);
        const uint4* wr4_1 = wr4_0 + vec_len;
        const uint4* wr4_2 = wr4_1 + vec_len;
        const uint4* wr4_3 = wr4_2 + vec_len;
        float acc0[8], acc1[8], acc2[8], acc3[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            acc0[r] = 0.0f;
            acc1[r] = 0.0f;
            acc2[r] = 0.0f;
            acc3[r] = 0.0f;
        }
        for (int v = lane; v < vec_len; v += MEGA_WARP) {
            uint4 wv0 = __ldcs(wr4_0 + v);
            uint4 wv1 = __ldcs(wr4_1 + v);
            uint4 wv2 = __ldcs(wr4_2 + v);
            uint4 wv3 = __ldcs(wr4_3 + v);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                uint4 xv = x4_base[(long long)r * vec_len + v];
                float x0 = mega_bf_lo(xv.x), x1 = mega_bf_hi(xv.x);
                float x2 = mega_bf_lo(xv.y), x3 = mega_bf_hi(xv.y);
                float x4 = mega_bf_lo(xv.z), x5 = mega_bf_hi(xv.z);
                float x6 = mega_bf_lo(xv.w), x7 = mega_bf_hi(xv.w);
                acc0[r] = fmaf(x0, mega_bf_lo(wv0.x), acc0[r]);
                acc0[r] = fmaf(x1, mega_bf_hi(wv0.x), acc0[r]);
                acc0[r] = fmaf(x2, mega_bf_lo(wv0.y), acc0[r]);
                acc0[r] = fmaf(x3, mega_bf_hi(wv0.y), acc0[r]);
                acc0[r] = fmaf(x4, mega_bf_lo(wv0.z), acc0[r]);
                acc0[r] = fmaf(x5, mega_bf_hi(wv0.z), acc0[r]);
                acc0[r] = fmaf(x6, mega_bf_lo(wv0.w), acc0[r]);
                acc0[r] = fmaf(x7, mega_bf_hi(wv0.w), acc0[r]);
                acc1[r] = fmaf(x0, mega_bf_lo(wv1.x), acc1[r]);
                acc1[r] = fmaf(x1, mega_bf_hi(wv1.x), acc1[r]);
                acc1[r] = fmaf(x2, mega_bf_lo(wv1.y), acc1[r]);
                acc1[r] = fmaf(x3, mega_bf_hi(wv1.y), acc1[r]);
                acc1[r] = fmaf(x4, mega_bf_lo(wv1.z), acc1[r]);
                acc1[r] = fmaf(x5, mega_bf_hi(wv1.z), acc1[r]);
                acc1[r] = fmaf(x6, mega_bf_lo(wv1.w), acc1[r]);
                acc1[r] = fmaf(x7, mega_bf_hi(wv1.w), acc1[r]);
                acc2[r] = fmaf(x0, mega_bf_lo(wv2.x), acc2[r]);
                acc2[r] = fmaf(x1, mega_bf_hi(wv2.x), acc2[r]);
                acc2[r] = fmaf(x2, mega_bf_lo(wv2.y), acc2[r]);
                acc2[r] = fmaf(x3, mega_bf_hi(wv2.y), acc2[r]);
                acc2[r] = fmaf(x4, mega_bf_lo(wv2.z), acc2[r]);
                acc2[r] = fmaf(x5, mega_bf_hi(wv2.z), acc2[r]);
                acc2[r] = fmaf(x6, mega_bf_lo(wv2.w), acc2[r]);
                acc2[r] = fmaf(x7, mega_bf_hi(wv2.w), acc2[r]);
                acc3[r] = fmaf(x0, mega_bf_lo(wv3.x), acc3[r]);
                acc3[r] = fmaf(x1, mega_bf_hi(wv3.x), acc3[r]);
                acc3[r] = fmaf(x2, mega_bf_lo(wv3.y), acc3[r]);
                acc3[r] = fmaf(x3, mega_bf_hi(wv3.y), acc3[r]);
                acc3[r] = fmaf(x4, mega_bf_lo(wv3.z), acc3[r]);
                acc3[r] = fmaf(x5, mega_bf_hi(wv3.z), acc3[r]);
                acc3[r] = fmaf(x6, mega_bf_lo(wv3.w), acc3[r]);
                acc3[r] = fmaf(x7, mega_bf_hi(wv3.w), acc3[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float s0 = mega_warp_sum(acc0[r]);
            float s1 = mega_warp_sum(acc1[r]);
            float s2 = mega_warp_sum(acc2[r]);
            float s3 = mega_warp_sum(acc3[r]);
            if (lane == 0) {
                if (best_i[r] < 0 || s0 > best_v[r]) { best_v[r] = s0; best_i[r] = o0; }
                if (s1 > best_v[r]) { best_v[r] = s1; best_i[r] = o0 + 1; }
                if (s2 > best_v[r]) { best_v[r] = s2; best_i[r] = o0 + 2; }
                if (s3 > best_v[r]) { best_v[r] = s3; best_i[r] = o0 + 3; }
            }
        }
    }
    for (int o = (quads << 2) + global_warp; o < vocab; o += total_warps) {
        const uint4* w4 = reinterpret_cast<const uint4*>(w_bf16 + (long long)o * h);
        float acc[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc[r] = 0.0f;
        for (int v = lane; v < vec_len; v += MEGA_WARP) {
            uint4 wv = __ldcs(w4 + v);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                acc[r] += mega_dot8_bf16(x4_base[(long long)r * vec_len + v], wv);
            }
        }
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float s = mega_warp_sum(acc[r]);
            if (lane == 0 && (best_i[r] < 0 || s > best_v[r])) {
                best_v[r] = s;
                best_i[r] = o;
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < mo && best_i[r] >= 0) {
                atomicMax(best + r, mega_argmax_key(best_v[r], best_i[r]));
            }
        }
    }
}
#endif

// Dedicated bandwidth-optimal M=8 entry point compiled independently of M=1..16
// so ServePersistentDecodeMegakernel stays untouched while M=8 fits in <=128
// registers with zero spills under __launch_bounds__(512, 1): 1 CTA/SM with
// 16 warps/SM (2x latency hiding for DRAM streaming) and no extra barrier CTAs.
extern "C" __global__ void __launch_bounds__(512, 1) ServePersistentDecodeMegakernelM8(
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
    unsigned int* abort_code,
    unsigned long long sync_budget_ns,
#ifdef SERVE_MEGA_FP8
    const mega_fp8* __restrict__ lm_head,
    const float* __restrict__ head_scale,
#else
    const mega_bf16* __restrict__ lm_head,
#endif
    int vocab,
    unsigned long long* __restrict__ head_best,
    int* __restrict__ out_tokens,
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
    int omit_residual,
    const mega_bf16* __restrict__ k_pool,
    const mega_bf16* __restrict__ v_pool,
    const int* __restrict__ block_table,
    int max_blocks
) {
    __shared__ float s_red[16];
    __shared__ float s_m[4][16];
    __shared__ float s_l[4][16];
    __shared__ float s_acc[16][256];
    __shared__ unsigned int s_stop[2];

    if (threadIdx.x == 0u) {
        s_stop[0] = *(volatile unsigned int*)abort_code;
        s_stop[1] = 0u;
    }
    __syncthreads();
    if (s_stop[0] != 0u) {
        return;
    }
    if (m != 8) {
        if (threadIdx.x == 0u) {
            atomicCAS(abort_code, 0u, MEGA_ABORT_BAD_LAUNCH);
        }
        return;
    }

    const int warps_per_cta = blockDim.x / MEGA_WARP;
    const int total_warps = gridDim.x * warps_per_cta;
    const int wid = threadIdx.x / MEGA_WARP;
    const int lane = threadIdx.x % MEGA_WARP;
    const int global_warp = blockIdx.x * warps_per_cta + wid;
    const int q_dim = q_heads * head_dim;
    const int kv_dim = kv_heads * head_dim;
    const int qkv_dim = q_dim + 2 * kv_dim;
    const int group = q_heads / kv_heads;

    unsigned long long t_cursor = 0ULL;
    if (prof_ns != nullptr && blockIdx.x == 0u && threadIdx.x == 0u) {
        t_cursor = mega_globaltimer();
    }
    if (lm_head != nullptr && blockIdx.x == 0u && threadIdx.x < 8u) {
        head_best[threadIdx.x] = 0ull;
    }

    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < 8 * h; idx += gridDim.x * blockDim.x) {
        int r = idx / h;
        int c = idx % h;
        int tok = tokens[r];
        x_buf[idx] = mega_bf(embed[(long long)tok * h + c]);
    }
    if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 1, &t_cursor)) return;

    for (int layer = 0; layer < layers; ++layer) {
        const ServeMegaLayerDesc desc = layer_descs[layer];

        for (int r = blockIdx.x; r < 8; r += gridDim.x) {
#ifdef SERVE_MEGA_FP8
            serve_mega_rmsnorm_row(x_buf + (long long)r * h, desc.in_norm, norm_x_bf16 + (long long)r * h, s_red, h, eps, desc.in_min_w);
#else
            serve_mega_rmsnorm_row(x_buf + (long long)r * h, desc.in_norm, norm_x_bf16 + (long long)r * h, s_red, h, eps);
#endif
        }
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 2, &t_cursor)) return;

#ifdef SERVE_MEGA_FP8
        serve_mega_linear_rows_m8_bw<false>(norm_x_bf16, desc.w_qkv, desc.s_qkv, qkv_buf, h, qkv_dim, global_warp, total_warps, lane, 0);
#else
        serve_mega_linear_rows_m8_bw<false>(norm_x_bf16, desc.w_qkv, qkv_buf, h, qkv_dim, global_warp, total_warps, lane, 0);
#endif
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 3, &t_cursor)) return;

        for (int r = blockIdx.x; r < 8; r += gridDim.x) {
            int slot = slots[r];
            if (slot >= 0) {
                int p = pos[r];
                float* row = qkv_buf + (long long)r * qkv_dim;
                long long base = (((long long)slot * layers + layer) * max_seq + p) * kv_dim;
                serve_mega_rope_kv(row, inv_freq, desc.q_norm, desc.k_norm, desc.qkv_bias, eps, k_cache + base, v_cache + base, p, q_heads, kv_heads, head_dim);
            }
        }
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 4, &t_cursor)) return;

        if (head_dim == 64 && group == 4 && mega_aligned16(k_cache) && mega_aligned16(v_cache)) {
            // GQA-grouped attention for head_dim=64, group=4: all 4 Q-heads
            // sharing a KV head execute in parallel across the 32 lanes of each
            // warp (4 sub-warps of 8 lanes), cutting KV cache reads 4x and
            // achieving 100% warp lane utilization.
            const int g = lane >> 3;
            const int dl = lane & 7;
            for (int item = blockIdx.x; item < 8 * kv_heads; item += gridDim.x) {
                int r = item / kv_heads;
                int kh = item % kv_heads;
                int qh0 = kh * 4;
                int slot = slots[r];
                mega_bf16* out_base = attn_bf16 + (long long)(r * q_heads + qh0) * 64;
                if (slot < 0) {
                    for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
                        out_base[idx] = 0u;
                    }
                } else {
                    int p = pos[r];
                    const float* q_head = qkv_buf + (long long)r * qkv_dim + (qh0 + g) * 64;
                    long long kv_base = ((long long)slot * layers + layer) * max_seq * kv_dim + kh * 64;
                    const int* slot_bt = (block_table != nullptr && k_pool != nullptr && max_blocks > 0)
                        ? (block_table + (long long)slot * max_blocks)
                        : nullptr;
                    float q_reg[8];
                    float acc_reg[8];
                    const int d0 = dl << 3;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        q_reg[j] = q_head[d0 + j] * attn_scale;
                        acc_reg[j] = 0.0f;
                    }
                    float m_w = -3.402823466e+38f;
                    float l_w = 0.0f;
                    for (int t = wid; t <= p; t += warps_per_cta) {
                        const mega_bf16* kt = k_cache + kv_base + (long long)t * kv_dim;
                        const mega_bf16* vt = v_cache + kv_base + (long long)t * kv_dim;
                        if (slot_bt != nullptr) {
                            int pool_blk = slot_bt[t >> 4];
                            if (pool_blk >= 0) {
                                long long poff = (((long long)pool_blk * layers + layer) * 16 + (t & 15)) * kv_dim + kh * 64;
                                kt = k_pool + poff;
                                vt = v_pool + poff;
                            }
                        }
                        uint4 ku = reinterpret_cast<const uint4*>(kt)[dl];
                        float dot = q_reg[0] * mega_bf_lo(ku.x);
                        dot = fmaf(q_reg[1], mega_bf_hi(ku.x), dot);
                        dot = fmaf(q_reg[2], mega_bf_lo(ku.y), dot);
                        dot = fmaf(q_reg[3], mega_bf_hi(ku.y), dot);
                        dot = fmaf(q_reg[4], mega_bf_lo(ku.z), dot);
                        dot = fmaf(q_reg[5], mega_bf_hi(ku.z), dot);
                        dot = fmaf(q_reg[6], mega_bf_lo(ku.w), dot);
                        dot = fmaf(q_reg[7], mega_bf_hi(ku.w), dot);
                        dot += __shfl_xor_sync(MEGA_FULL, dot, 4);
                        dot += __shfl_xor_sync(MEGA_FULL, dot, 2);
                        dot += __shfl_xor_sync(MEGA_FULL, dot, 1);
                        float mn = fmaxf(m_w, dot);
                        float c_scale = __expf(m_w - mn);
                        float e_val = __expf(dot - mn);
                        l_w = l_w * c_scale + e_val;
                        m_w = mn;
                        uint4 vu = reinterpret_cast<const uint4*>(vt)[dl];
                        acc_reg[0] = fmaf(acc_reg[0], c_scale, e_val * mega_bf_lo(vu.x));
                        acc_reg[1] = fmaf(acc_reg[1], c_scale, e_val * mega_bf_hi(vu.x));
                        acc_reg[2] = fmaf(acc_reg[2], c_scale, e_val * mega_bf_lo(vu.y));
                        acc_reg[3] = fmaf(acc_reg[3], c_scale, e_val * mega_bf_hi(vu.y));
                        acc_reg[4] = fmaf(acc_reg[4], c_scale, e_val * mega_bf_lo(vu.z));
                        acc_reg[5] = fmaf(acc_reg[5], c_scale, e_val * mega_bf_hi(vu.z));
                        acc_reg[6] = fmaf(acc_reg[6], c_scale, e_val * mega_bf_lo(vu.w));
                        acc_reg[7] = fmaf(acc_reg[7], c_scale, e_val * mega_bf_hi(vu.w));
                    }
                    if (dl == 0) {
                        s_m[g][wid] = m_w;
                        s_l[g][wid] = l_w;
                    }
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        s_acc[wid][g * 64 + d0 + j] = acc_reg[j];
                    }
                    __syncthreads();
                    for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
                        int gg = idx >> 6;
                        float mg = s_m[gg][0];
                        for (int w = 1; w < warps_per_cta; ++w) {
                            mg = fmaxf(mg, s_m[gg][w]);
                        }
                        float a_sum = 0.0f;
                        float l_sum = 0.0f;
                        for (int w = 0; w < warps_per_cta; ++w) {
                            if (s_l[gg][w] > 0.0f) {
                                float c_scale = __expf(s_m[gg][w] - mg);
                                a_sum += s_acc[w][idx] * c_scale;
                                l_sum += s_l[gg][w] * c_scale;
                            }
                        }
                        out_base[idx] = mega_tobf(l_sum > 0.0f ? (a_sum / l_sum) : 0.0f);
                    }
                }
                __syncthreads();
            }
        } else if (head_dim == 128 && (group & 1) == 0 && mega_aligned16(k_cache) && mega_aligned16(v_cache)) {
            // GQA-grouped attention for head_dim=128: 2 Q-heads per warp
            // (2 sub-warps of 16 lanes), cutting KV cache reads 2x with 100%
            // warp lane utilization.
            const int g = lane >> 4;
            const int dl = lane & 15;
            const int q_pairs = q_heads >> 1;
            for (int item = blockIdx.x; item < 8 * q_pairs; item += gridDim.x) {
                int r = item / q_pairs;
                int qp = item % q_pairs;
                int qh0 = qp << 1;
                int kh = qh0 / group;
                int slot = slots[r];
                mega_bf16* out_base = attn_bf16 + (long long)(r * q_heads + qh0) * 128;
                if (slot < 0) {
                    for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
                        out_base[idx] = 0u;
                    }
                } else {
                    int p = pos[r];
                    const float* q_head = qkv_buf + (long long)r * qkv_dim + (qh0 + g) * 128;
                    long long kv_base = ((long long)slot * layers + layer) * max_seq * kv_dim + kh * 128;
                    const int* slot_bt = (block_table != nullptr && k_pool != nullptr && max_blocks > 0)
                        ? (block_table + (long long)slot * max_blocks)
                        : nullptr;
                    float q_reg[8];
                    float acc_reg[8];
                    const int d0 = dl << 3;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        q_reg[j] = q_head[d0 + j] * attn_scale;
                        acc_reg[j] = 0.0f;
                    }
                    float m_w = -3.402823466e+38f;
                    float l_w = 0.0f;
                    for (int t = wid; t <= p; t += warps_per_cta) {
                        const mega_bf16* kt = k_cache + kv_base + (long long)t * kv_dim;
                        const mega_bf16* vt = v_cache + kv_base + (long long)t * kv_dim;
                        if (slot_bt != nullptr) {
                            int pool_blk = slot_bt[t >> 4];
                            if (pool_blk >= 0) {
                                long long poff = (((long long)pool_blk * layers + layer) * 16 + (t & 15)) * kv_dim + kh * 128;
                                kt = k_pool + poff;
                                vt = v_pool + poff;
                            }
                        }
                        uint4 ku = reinterpret_cast<const uint4*>(kt)[dl];
                        float dot = q_reg[0] * mega_bf_lo(ku.x);
                        dot = fmaf(q_reg[1], mega_bf_hi(ku.x), dot);
                        dot = fmaf(q_reg[2], mega_bf_lo(ku.y), dot);
                        dot = fmaf(q_reg[3], mega_bf_hi(ku.y), dot);
                        dot = fmaf(q_reg[4], mega_bf_lo(ku.z), dot);
                        dot = fmaf(q_reg[5], mega_bf_hi(ku.z), dot);
                        dot = fmaf(q_reg[6], mega_bf_lo(ku.w), dot);
                        dot = fmaf(q_reg[7], mega_bf_hi(ku.w), dot);
                        dot += __shfl_xor_sync(MEGA_FULL, dot, 8);
                        dot += __shfl_xor_sync(MEGA_FULL, dot, 4);
                        dot += __shfl_xor_sync(MEGA_FULL, dot, 2);
                        dot += __shfl_xor_sync(MEGA_FULL, dot, 1);
                        float mn = fmaxf(m_w, dot);
                        float c_scale = __expf(m_w - mn);
                        float e_val = __expf(dot - mn);
                        l_w = l_w * c_scale + e_val;
                        m_w = mn;
                        uint4 vu = reinterpret_cast<const uint4*>(vt)[dl];
                        acc_reg[0] = fmaf(acc_reg[0], c_scale, e_val * mega_bf_lo(vu.x));
                        acc_reg[1] = fmaf(acc_reg[1], c_scale, e_val * mega_bf_hi(vu.x));
                        acc_reg[2] = fmaf(acc_reg[2], c_scale, e_val * mega_bf_lo(vu.y));
                        acc_reg[3] = fmaf(acc_reg[3], c_scale, e_val * mega_bf_hi(vu.y));
                        acc_reg[4] = fmaf(acc_reg[4], c_scale, e_val * mega_bf_lo(vu.z));
                        acc_reg[5] = fmaf(acc_reg[5], c_scale, e_val * mega_bf_hi(vu.z));
                        acc_reg[6] = fmaf(acc_reg[6], c_scale, e_val * mega_bf_lo(vu.w));
                        acc_reg[7] = fmaf(acc_reg[7], c_scale, e_val * mega_bf_hi(vu.w));
                    }
                    if (dl == 0) {
                        s_m[g][wid] = m_w;
                        s_l[g][wid] = l_w;
                    }
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        s_acc[wid][g * 128 + d0 + j] = acc_reg[j];
                    }
                    __syncthreads();
                    for (int idx = threadIdx.x; idx < 256; idx += blockDim.x) {
                        int gg = idx >> 7;
                        float mg = s_m[gg][0];
                        for (int w = 1; w < warps_per_cta; ++w) {
                            mg = fmaxf(mg, s_m[gg][w]);
                        }
                        float a_sum = 0.0f;
                        float l_sum = 0.0f;
                        for (int w = 0; w < warps_per_cta; ++w) {
                            if (s_l[gg][w] > 0.0f) {
                                float c_scale = __expf(s_m[gg][w] - mg);
                                a_sum += s_acc[w][idx] * c_scale;
                                l_sum += s_l[gg][w] * c_scale;
                            }
                        }
                        out_base[idx] = mega_tobf(l_sum > 0.0f ? (a_sum / l_sum) : 0.0f);
                    }
                }
                __syncthreads();
            }
        } else {
            for (int item = blockIdx.x; item < 8 * q_heads; item += gridDim.x) {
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
                    const int* slot_bt = (block_table != nullptr && k_pool != nullptr && max_blocks > 0)
                        ? (block_table + (long long)slot * max_blocks)
                        : nullptr;

                    float m_w = -3.402823466e+38f;
                    float l_w = 0.0f;
                    float q_reg[4];
                    float acc_reg[4];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int d = lane + k * MEGA_WARP;
                        q_reg[k] = (d < head_dim) ? (q_head[d] * attn_scale) : 0.0f;
                        acc_reg[k] = 0.0f;
                    }

                    for (int t = wid; t <= p; t += warps_per_cta) {
                        const mega_bf16* kt = k_cache + kv_base + (long long)t * kv_dim;
                        const mega_bf16* vt = v_cache + kv_base + (long long)t * kv_dim;
                        if (slot_bt != nullptr) {
                            int pool_blk = slot_bt[t >> 4];
                            if (pool_blk >= 0) {
                                long long poff = (((long long)pool_blk * layers + layer) * 16 + (t & 15)) * kv_dim + kh * head_dim;
                                kt = k_pool + poff;
                                vt = v_pool + poff;
                            }
                        }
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
                        s_m[0][wid] = m_w;
                        s_l[0][wid] = l_w;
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
                        float mg = s_m[0][0];
                        for (int w = 1; w < warps_per_cta; ++w) {
                            mg = fmaxf(mg, s_m[0][w]);
                        }
                        float a_sum = 0.0f;
                        float l_sum = 0.0f;
                        for (int w = 0; w < warps_per_cta; ++w) {
                            if (s_l[0][w] > 0.0f) {
                                float c_scale = __expf(s_m[0][w] - mg);
                                a_sum += s_acc[w][d] * c_scale;
                                l_sum += s_l[0][w] * c_scale;
                            }
                        }
                        out_head[d] = mega_tobf(l_sum > 0.0f ? (a_sum / l_sum) : 0.0f);
                    }
                }
                __syncthreads();
            }
        }
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 5, &t_cursor)) return;

#ifdef SERVE_MEGA_FP8
        serve_mega_linear_rows_m8_bw<true>(attn_bf16, desc.w_o, desc.s_o, x_buf, q_dim, h, global_warp, total_warps, lane, omit_residual);
#else
        serve_mega_linear_rows_m8_bw<true>(attn_bf16, desc.w_o, x_buf, q_dim, h, global_warp, total_warps, lane, omit_residual);
#endif
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 6, &t_cursor)) return;

        for (int r = blockIdx.x; r < 8; r += gridDim.x) {
#ifdef SERVE_MEGA_FP8
            serve_mega_rmsnorm_row(x_buf + (long long)r * h, desc.post_norm, norm_x_bf16 + (long long)r * h, s_red, h, eps, desc.post_min_w);
#else
            serve_mega_rmsnorm_row(x_buf + (long long)r * h, desc.post_norm, norm_x_bf16 + (long long)r * h, s_red, h, eps);
#endif
        }
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 7, &t_cursor)) return;

#ifdef SERVE_MEGA_FP8
        serve_mega_gate_up_swiglu_rows_m8_bw(norm_x_bf16, desc.w_gate_up, desc.s_gate_up, act_bf16, h, inter, global_warp, total_warps, lane);
#else
        serve_mega_gate_up_swiglu_rows_m8_bw(norm_x_bf16, desc.w_gate_up, act_bf16, h, inter, global_warp, total_warps, lane);
#endif
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 8, &t_cursor)) return;

#ifdef SERVE_MEGA_FP8
        serve_mega_linear_rows_m8_bw<true>(act_bf16, desc.w_down, desc.s_down, x_buf, inter, h, global_warp, total_warps, lane, omit_residual);
#else
        serve_mega_linear_rows_m8_bw<true>(act_bf16, desc.w_down, x_buf, inter, h, global_warp, total_warps, lane, omit_residual);
#endif
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 9, &t_cursor)) return;
    }

    if (mo > 0) {
        for (int r = blockIdx.x; r < mo; r += gridDim.x) {
            int src_r = out_idx ? out_idx[r] : r;
            serve_mega_rmsnorm_row(x_buf + (long long)src_r * h, final_norm, norm_x_bf16 + (long long)r * h, s_red, h, eps);
        }
    }
    if (prof_ns != nullptr && blockIdx.x == 0u && threadIdx.x == 0u) {
        prof_ns[10] += (mega_globaltimer() - t_cursor);
    }

    if (lm_head == nullptr || mo <= 0) {
        return;
    }
    if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, nullptr, 0, &t_cursor)) return;
#ifdef SERVE_MEGA_FP8
    serve_mega_head_argmax_m8_bw(norm_x_bf16, lm_head, head_scale, head_best, s_acc[wid], h, vocab, mo, global_warp, total_warps, lane);
#else
    serve_mega_head_argmax_m8_bw(norm_x_bf16, lm_head, head_best, s_acc[wid], h, vocab, mo, global_warp, total_warps, lane);
#endif
    if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, nullptr, 0, &t_cursor)) return;
    if (blockIdx.x == 0u && threadIdx.x < (unsigned)mo) {
        const unsigned long long k = head_best[threadIdx.x];
        out_tokens[threadIdx.x] = k == 0ull ? 0 : (int)(0xffffffffu - (unsigned)k);
    }
}
`
