//go:build !darwin && !tpu

package main

import (
	"fmt"
	"math"
	"os"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// serveMegakernelEnabled reports whether decode steps of M <= 4 rows should
// execute through the persistent cooperative decode megakernel (`x/cudamega`).
// Off unless LLAMA_SERVE_MEGAKERNEL=1.
func serveMegakernelEnabled() bool { return os.Getenv("LLAMA_SERVE_MEGAKERNEL") == "1" }

const (
	serveMegaMaxRows = 4
	serveMegaThreads = 256
)

// serveMegakernelSource is the NVRTC CUDA C++ source for the persistent
// cooperative decode megakernel used by serveStep when LLAMA_SERVE_MEGAKERNEL=1
// for M <= 4 decode steps.
//
// All NumHiddenLayers transformer decoder layers (`Embed -> [RMSNorm -> QKV ->
// RoPE + KV Store -> GQA Causal Decode Attention -> O Proj + Residual -> Post
// RMSNorm -> GateUp + SwiGLU -> Down Proj + Residual] x Layers -> Final
// RMSNorm`) execute inside a single persistent cooperative grid launch.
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

__device__ __forceinline__ float mega_bf(mega_bf16 b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ mega_bf16 mega_tobf(float f) {
    unsigned int u = __float_as_uint(f);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return (mega_bf16)((u >> 16) | ((u & 0xffffu) ? 0x40u : 0u));
    }
    u += 0x7fffu + ((u >> 16) & 1u);
    return (mega_bf16)(u >> 16);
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

// Epoch-tagged 64-bit monotonic grid barrier:
// High 32 bits hold the current barrier epoch; low 32 bits hold the CTA arrival
// count within that epoch. Because atomicAdd(ready_epoch, 1ULL) only increments
// the low 32 bits, every arriving CTA extracts the same cur_epoch = prev >> 32.
// The final arriving CTA (count == num_ctas) advances the word to
// ((cur_epoch + 1) << 32) | 0 via atomicExch, releasing all spinning CTAs with
// zero host cudaMemsetAsync between steps or CUDA graph replays.
__device__ __forceinline__ void serve_mega_grid_sync(
    unsigned long long* ready_epoch,
    int omit_sync
) {
    __syncthreads();
    if (omit_sync != 0 || gridDim.x <= 1u) {
        return;
    }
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
            }
            __threadfence();
        }
    }
    __syncthreads();
}

extern "C" __global__ void __launch_bounds__(256) ServePersistentDecodeMegakernel(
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
    float* __restrict__ norm_x_f32,
    float* __restrict__ qkv_buf,
    float* __restrict__ attn_f32,
    float* __restrict__ act_f32,
    mega_bf16* __restrict__ norm_x_bf16,
    unsigned long long* __restrict__ ready_epoch,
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
    __shared__ float s_red[MEGA_WARP];
    __shared__ float s_m[8];
    __shared__ float s_l[8];
    __shared__ float s_acc[8][128];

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

    // 1. Embedding lookup into x_buf [m, h].
    for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < m * h; idx += gridDim.x * blockDim.x) {
        int r = idx / h;
        int c = idx % h;
        int tok = tokens[r];
        x_buf[idx] = mega_bf(embed[(long long)tok * h + c]);
    }
    serve_mega_grid_sync(ready_epoch, omit_sync);

    // 2. Persistent cooperative loop over all transformer decoder layers.
    for (int layer = 0; layer < layers; ++layer) {
        const ServeMegaLayerDesc desc = layer_descs[layer];

        // Stage 2a: Input RMSNorm (x_buf -> norm_x_f32 with BF16 round-trip).
        for (int r = blockIdx.x; r < m; r += gridDim.x) {
            const float* xr = x_buf + (long long)r * h;
            float* nr = norm_x_f32 + (long long)r * h;
            float ss = 0.0f;
            for (int c = threadIdx.x; c < h; c += blockDim.x) {
                float v = xr[c];
                ss += v * v;
            }
            float scale = rsqrtf(mega_block_sum(ss, s_red) / (float)h + eps);
            for (int c = threadIdx.x; c < h; c += blockDim.x) {
                nr[c] = mega_bf(mega_tobf(xr[c] * scale * mega_bf(desc.in_norm[c])));
            }
            __syncthreads();
        }
        serve_mega_grid_sync(ready_epoch, omit_sync);

        // Stage 2b: QKV linear projection (norm_x_f32 x w_qkv -> qkv_buf).
        for (int idx = global_warp; idx < m * qkv_dim; idx += total_warps) {
            int r = idx / qkv_dim;
            int o = idx % qkv_dim;
            const float* xr = norm_x_f32 + (long long)r * h;
            const mega_bf16* wr = desc.w_qkv + (long long)o * h;
            float acc = 0.0f;
            for (int c = lane; c < h; c += MEGA_WARP) {
                acc += xr[c] * mega_bf(wr[c]);
            }
            acc = mega_warp_sum(acc);
            if (lane == 0) {
                qkv_buf[idx] = acc;
            }
        }
        serve_mega_grid_sync(ready_epoch, omit_sync);

        // Stage 2c: Half-split RoPE + KV Cache Store into k_cache / v_cache.
        for (int r = blockIdx.x; r < m; r += gridDim.x) {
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
        serve_mega_grid_sync(ready_epoch, omit_sync);

        // Stage 2d: Grouped-Query Causal Decode Attention with online softmax.
        for (int item = blockIdx.x; item < m * q_heads; item += gridDim.x) {
            int r = item / q_heads;
            int qh = item % q_heads;
            int slot = slots[r];
            float* out_head = attn_f32 + (long long)(r * q_heads + qh) * head_dim;
            if (slot < 0) {
                for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
                    out_head[d] = 0.0f;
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
                    out_head[d] = mega_bf(mega_tobf(l_sum > 0.0f ? (a_sum / l_sum) : 0.0f));
                }
            }
            __syncthreads();
        }
        serve_mega_grid_sync(ready_epoch, omit_sync);

        // Stage 2e: Output projection + residual accumulation into x_buf.
        for (int idx = global_warp; idx < m * h; idx += total_warps) {
            int r = idx / h;
            int c = idx % h;
            const float* ar = attn_f32 + (long long)r * q_dim;
            const mega_bf16* wo = desc.w_o + (long long)c * q_dim;
            float acc = 0.0f;
            for (int k = lane; k < q_dim; k += MEGA_WARP) {
                acc += ar[k] * mega_bf(wo[k]);
            }
            acc = mega_warp_sum(acc);
            if (lane == 0) {
                if (omit_residual != 0) {
                    x_buf[idx] = acc;
                } else {
                    x_buf[idx] += acc;
                }
            }
        }
        serve_mega_grid_sync(ready_epoch, omit_sync);

        // Stage 2f: Post-attention RMSNorm (x_buf -> norm_x_f32).
        for (int r = blockIdx.x; r < m; r += gridDim.x) {
            const float* xr = x_buf + (long long)r * h;
            float* nr = norm_x_f32 + (long long)r * h;
            float ss = 0.0f;
            for (int c = threadIdx.x; c < h; c += blockDim.x) {
                float v = xr[c];
                ss += v * v;
            }
            float scale = rsqrtf(mega_block_sum(ss, s_red) / (float)h + eps);
            for (int c = threadIdx.x; c < h; c += blockDim.x) {
                nr[c] = mega_bf(mega_tobf(xr[c] * scale * mega_bf(desc.post_norm[c])));
            }
            __syncthreads();
        }
        serve_mega_grid_sync(ready_epoch, omit_sync);

        // Stage 2g: Fused Gate + Up projection + SwiGLU activation -> act_f32.
        for (int idx = global_warp; idx < m * inter; idx += total_warps) {
            int r = idx / inter;
            int i = idx % inter;
            const float* xr = norm_x_f32 + (long long)r * h;
            const mega_bf16* wg = desc.w_gate_up + (long long)i * h;
            const mega_bf16* wu = desc.w_gate_up + (long long)(inter + i) * h;
            float gate = 0.0f;
            float up = 0.0f;
            for (int c = lane; c < h; c += MEGA_WARP) {
                float xv = xr[c];
                gate += xv * mega_bf(wg[c]);
                up += xv * mega_bf(wu[c]);
            }
            gate = mega_warp_sum(gate);
            up = mega_warp_sum(up);
            if (lane == 0) {
                float silu = gate / (1.0f + __expf(-gate));
                act_f32[idx] = mega_bf(mega_tobf(silu * up));
            }
        }
        serve_mega_grid_sync(ready_epoch, omit_sync);

        // Stage 2h: Down projection + residual accumulation into x_buf.
        for (int idx = global_warp; idx < m * h; idx += total_warps) {
            int r = idx / h;
            int c = idx % h;
            const float* ar = act_f32 + (long long)r * inter;
            const mega_bf16* wd = desc.w_down + (long long)c * inter;
            float acc = 0.0f;
            for (int k = lane; k < inter; k += MEGA_WARP) {
                acc += ar[k] * mega_bf(wd[k]);
            }
            acc = mega_warp_sum(acc);
            if (lane == 0) {
                if (omit_residual != 0) {
                    x_buf[idx] = acc;
                } else {
                    x_buf[idx] += acc;
                }
            }
        }
        serve_mega_grid_sync(ready_epoch, omit_sync);
    }

    // 3. Final RMSNorm for output rows (x_buf[out_idx[r]] -> norm_x_bf16[r]).
    if (mo > 0) {
        for (int r = blockIdx.x; r < mo; r += gridDim.x) {
            int src_r = out_idx ? out_idx[r] : r;
            const float* xr = x_buf + (long long)src_r * h;
            mega_bf16* out_r = norm_x_bf16 + (long long)r * h;
            float ss = 0.0f;
            for (int c = threadIdx.x; c < h; c += blockDim.x) {
                float v = xr[c];
                ss += v * v;
            }
            float scale = rsqrtf(mega_block_sum(ss, s_red) / (float)h + eps);
            for (int c = threadIdx.x; c < h; c += blockDim.x) {
                out_r[c] = mega_tobf(xr[c] * scale * mega_bf(final_norm[c]));
            }
            __syncthreads();
        }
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
	normXF32     cudamem.Slice[float32]
	attnF32      cudamem.Slice[float32]
	actF32       cudamem.Slice[float32]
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
	maxActiveRaw, err := fn.Raw().MaxActiveBlocksPerMultiprocessor(serveMegaThreads, 0)
	maxActive := int(maxActiveRaw)
	if err != nil || maxActive <= 0 {
		maxActive = 1
	}
	maxResident := maxActive * smCount
	requestedCTAs := min(64, maxResident)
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

	h := s.cfg.HiddenSize
	inter := s.cfg.IntermediateSize
	qDim := s.cfg.NumAttentionHeads * s.cfg.HeadDim()
	numLayers := len(s.layers)

	m.layerDescs = cudamem.AllocIn[uint64](a, "serve-mega-layer-descs", numLayers*6)
	m.readyEpoch = cudamem.AllocIn[uint64](a, "serve-mega-ready-epoch", 1)
	m.normXF32 = cudamem.AllocIn[float32](a, "serve-mega-norm-x-f32", serveMegaMaxRows*h)
	m.attnF32 = cudamem.AllocIn[float32](a, "serve-mega-attn-f32", serveMegaMaxRows*qDim)
	m.actF32 = cudamem.AllocIn[float32](a, "serve-mega-act-f32", serveMegaMaxRows*inter)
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
	return m, nil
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

	ops := []serveOp{
		{
			name: "megakernel-decode",
			run: func() error {
				return k(m.fn).
					Grid(uint32(m.grid.CTAs), 1, 1).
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
						m.normXF32,
						s.qkv,
						m.attnF32,
						m.actF32,
						s.normX,
						m.readyEpoch,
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
