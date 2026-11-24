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

const serveMegakernelBody = `
#define MEGA_WARP 32
#define MEGA_FULL 0xffffffffu

typedef unsigned short mega_bf16;

struct ServeMegaLayerDesc {
    const mega_bf16* in_norm;
    const mega_bf16* post_norm;
    const mega_bf16* q_norm;
    const mega_bf16* k_norm;
    const mega_bf16* w_qkv;
    const mega_bf16* w_o;
    const mega_bf16* w_gate_up;
    const mega_bf16* w_down;
};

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
                __threadfence();
            } else {
                volatile unsigned long long* vready = (volatile unsigned long long*)ready_epoch;
                const unsigned long long t_wait0 = mega_globaltimer();
                for (unsigned int spins = 1u; (unsigned int)(*vready >> 32) == cur_epoch; ++spins) {
                    if ((spins & 63u) == 0u && (stop = *vabort) != 0u) {
                        vabort[MEGA_ABORT_CTA0 + blockIdx.x] = bar;
                        break;
                    }
                    if (mega_globaltimer() - t_wait0 > sync_budget_ns) {
                        vabort[MEGA_ABORT_CTA0 + blockIdx.x] = bar;
                        serve_mega_record_stop(abort_code, ready_epoch, stage_slot, bar, cur_epoch);
                        stop = *vabort;
                        break;
                    }
                    __nanosleep(32);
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

// mega_argmax_key orders (logit, index) pairs so that the largest key has
// the largest logit and, among equal logits, the smallest index: the rule
// ServeArgmax applies. A zero key is below every real one.
__device__ __forceinline__ unsigned long long mega_argmax_key(float v, int i) {
    unsigned u = __float_as_uint(v);
    u = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return ((unsigned long long)u << 32) | (unsigned long long)(0xffffffffu - (unsigned)i);
}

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

__device__ __forceinline__ void serve_mega_rope_kv(
    float* __restrict__ row,
    const float* __restrict__ inv_freq,
    const mega_bf16* __restrict__ q_norm,
    const mega_bf16* __restrict__ k_norm,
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
            float ss = 0.0f;
            for (int d = lane; d < head_dim; d += MEGA_WARP) {
                float x = v[d];
                ss += x * x;
            }
            float rms = rsqrtf(mega_warp_sum(ss) / (float)head_dim + eps);
            for (int i = lane; i < half; i += MEGA_WARP) {
                float s_val, c_val;
                sincosf((float)p * inv_freq[i], &s_val, &c_val);
                float a = v[i] * rms * mega_bf(nw_ptr[i]);
                float b = v[i + half] * rms * mega_bf(nw_ptr[i + half]);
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
    for (int t = threadIdx.x; t < kv_dim; t += blockDim.x) {
        v_cache_row[t] = mega_tobf(vrow[t]);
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
    const mega_bf16* __restrict__ lm_head,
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
            serve_mega_rmsnorm_row(x_buf + (long long)r * h, desc.in_norm, norm_x_bf16 + (long long)r * h, s_red, h, eps);
        }
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 2, &t_cursor)) return;

        // Stage 2b: Register-blocked QKV linear projection (norm_x_bf16 x w_qkv -> qkv_buf).
        serve_mega_linear_rows<M, false>(norm_x_bf16, desc.w_qkv, qkv_buf, h, qkv_dim, global_warp, total_warps, lane, 0);
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 3, &t_cursor)) return;

        // Stage 2c: Optional per-head QK RMSNorm + half-split RoPE + KV Cache Store.
        for (int r = blockIdx.x; r < M; r += gridDim.x) {
            int slot = slots[r];
            if (slot >= 0) {
                int p = pos[r];
                float* row = qkv_buf + (long long)r * qkv_dim;
                long long base = (((long long)slot * layers + layer) * max_seq + p) * kv_dim;
                serve_mega_rope_kv(row, inv_freq, desc.q_norm, desc.k_norm, eps, k_cache + base, v_cache + base, p, q_heads, kv_heads, head_dim);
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

                const bool kv_vec8 = ((head_dim & 7) == 0) && head_dim > 0 && head_dim <= 128 &&
                    mega_aligned16(k_cache) && mega_aligned16(v_cache);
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
        serve_mega_linear_rows<M, true>(attn_bf16, desc.w_o, x_buf, q_dim, h, global_warp, total_warps, lane, omit_residual);
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 6, &t_cursor)) return;

        // Stage 2f: Post-attention RMSNorm (x_buf -> norm_x_bf16).
        for (int r = blockIdx.x; r < M; r += gridDim.x) {
            serve_mega_rmsnorm_row(x_buf + (long long)r * h, desc.post_norm, norm_x_bf16 + (long long)r * h, s_red, h, eps);
        }
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 7, &t_cursor)) return;

        // Stage 2g: Register-blocked fused Gate+Up projection + SwiGLU -> act_bf16.
        serve_mega_gate_up_swiglu_rows<M>(norm_x_bf16, desc.w_gate_up, act_bf16, h, inter, global_warp, total_warps, lane);
        if (serve_mega_grid_sync(ready_epoch, abort_code, sync_budget_ns, s_stop, omit_sync, prof_ns, 8, &t_cursor)) return;

        // Stage 2h: Register-blocked Down projection + residual into x_buf.
        serve_mega_linear_rows<M, true>(act_bf16, desc.w_down, x_buf, inter, h, global_warp, total_warps, lane, omit_residual);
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
    serve_mega_head_argmax<M>(norm_x_bf16, lm_head, head_best, h, vocab, mo, global_warp, total_warps, lane);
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
    const mega_bf16* __restrict__ lm_head,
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
    int omit_residual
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
#define SERVE_MEGA_CASE(N) \
    case N: \
        serve_mega_run_layers<N>(embed, tokens, slots, pos, out_idx, layer_descs, final_norm, inv_freq, \
            k_cache, v_cache, x_buf, qkv_buf, attn_bf16, act_bf16, norm_x_bf16, ready_epoch, prof_ns, abort_code, sync_budget_ns, s_stop, lm_head, vocab, head_best, out_tokens, \
            s_red, s_m, s_l, s_acc, mo, h, inter, q_heads, kv_heads, head_dim, max_seq, layers, eps, attn_scale, omit_sync, omit_residual); \
        break;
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
`
