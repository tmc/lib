//go:build !darwin && !tpu

package main

import (
	"errors"
	"fmt"
	"os"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudaattn"
	"github.com/tmc/lib/nvidia/x/cudagraph"
	"github.com/tmc/lib/nvidia/x/cudakv"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// cudaGraphEnabled reports whether the single-stream decode step should be
// replayed as a CUDA graph. Off unless LLAMA_INFER_CUDA_GRAPH=1.
func cudaGraphEnabled() bool { return os.Getenv("LLAMA_INFER_CUDA_GRAPH") == "1" }

// decodeGraphDevicePosKernelsCUDA provides device-resident position (`const int* pos_ptr`)
// variants of ApplyRoPE, StoreKVCache, and CausalFlashAttentionDecode so that
// decodeGraph captures once with fixed maximum dynamic shared memory
// (`cfg.MaxSeqLen * 4`) and replays across arbitrary token positions via a
// device-staged position scalar (`sp.PosIn`) with zero per-token
// cuGraphExecUpdate calls.
const decodeGraphDevicePosKernelsCUDA = `
static __device__ __forceinline__ bool dg_aligned16(const void* p) {
    return (reinterpret_cast<unsigned long long>(p) & 15ULL) == 0ULL;
}

extern "C" __global__ void ApplyRoPEDevicePos(
    float* __restrict__ q,
    float* __restrict__ k,
    const int* __restrict__ pos_ptr,
    int q_heads,
    int kv_heads,
    int head_dim,
    float theta
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    if (i >= head_dim / 2) return;
    int pos = pos_ptr[0];

    float freq = 1.0f / powf(theta, (2.0f * i) / float(head_dim));
    float val = float(pos) * freq;
    float cos_val = cosf(val);
    float sin_val = sinf(val);

    if (h < q_heads) {
        float* head_q = q + h * head_dim;
        float v0 = head_q[i];
        float v1 = head_q[i + head_dim / 2];
        head_q[i] = v0 * cos_val - v1 * sin_val;
        head_q[i + head_dim / 2] = v0 * sin_val + v1 * cos_val;
    }

    if (h < kv_heads) {
        float* head_k = k + h * head_dim;
        float v0 = head_k[i];
        float v1 = head_k[i + head_dim / 2];
        head_k[i] = v0 * cos_val - v1 * sin_val;
        head_k[i + head_dim / 2] = v0 * sin_val + v1 * cos_val;
    }
}

extern "C" __global__ void StoreKVCacheDevicePos(
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const int* __restrict__ pos_ptr,
    int num_kv_heads,
    int head_dim
) {
    int pos = pos_ptr[0];
    int kv_dim = num_kv_heads * head_dim;
    float* k_row = k_cache + pos * kv_dim;
    float* v_row = v_cache + pos * kv_dim;
    float4* k_dest4 = reinterpret_cast<float4*>(k_row);
    float4* v_dest4 = reinterpret_cast<float4*>(v_row);
    const float4* k4 = reinterpret_cast<const float4*>(k);
    const float4* v4 = reinterpret_cast<const float4*>(v);
    int dim4 = (dg_aligned16(k_row) && dg_aligned16(v_row) && dg_aligned16(k) && dg_aligned16(v)) ? kv_dim / 4 : 0;

    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < dim4; i += blockDim.x * gridDim.x) {
        k_dest4[i] = k4[i];
        v_dest4[i] = v4[i];
    }
    for (int i = dim4 * 4 + blockIdx.x * blockDim.x + threadIdx.x; i < kv_dim; i += blockDim.x * gridDim.x) {
        k_row[i] = k[i];
        v_row[i] = v[i];
    }
}

extern "C" __global__ void CausalFlashAttentionDecodeDevicePos(
    const float* __restrict__ q,
    const float* __restrict__ k_cache,
    const float* __restrict__ v_cache,
    float* __restrict__ out,
    const int* __restrict__ pos_ptr,
    int max_seq_len,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    float scale
) {
    int head_idx = blockIdx.x;
    if (head_idx >= num_q_heads) return;

    int cur_pos = pos_ptr[0];
    if (cur_pos < 0) cur_pos = 0;
    if (cur_pos >= max_seq_len) cur_pos = max_seq_len - 1;

    int kv_group_size = num_q_heads / num_kv_heads;
    int kv_head_idx = head_idx / kv_group_size;

    extern __shared__ float smem[];
    float* s_scores = smem;
    float* reduce = smem + (cur_pos + 1);

    const float* q_ptr = q + head_idx * head_dim;

    float thread_max = -1e20f;
    for (int t = threadIdx.x; t <= cur_pos; t += blockDim.x) {
        const float* k_ptr = k_cache + (t * num_kv_heads + kv_head_idx) * head_dim;
        float dot = 0.0f;
        for (int d = 0; d < head_dim; d++) {
            dot += q_ptr[d] * k_ptr[d];
        }
        dot *= scale;
        s_scores[t] = dot;
        thread_max = fmaxf(thread_max, dot);
    }
    float max_score = thread_max;
    if (blockDim.x > 1) {
        reduce[threadIdx.x] = thread_max;
        __syncthreads();
        for (int n = blockDim.x; n > 1; ) {
            int half = (n + 1) >> 1;
            if (threadIdx.x < n - half) {
                reduce[threadIdx.x] = fmaxf(reduce[threadIdx.x], reduce[threadIdx.x + half]);
            }
            __syncthreads();
            n = half;
        }
        max_score = reduce[0];
        __syncthreads();
    }

    float thread_sum = 0.0f;
    for (int t = threadIdx.x; t <= cur_pos; t += blockDim.x) {
        float e = expf(s_scores[t] - max_score);
        s_scores[t] = e;
        thread_sum += e;
    }
    float sum_exp = thread_sum;
    if (blockDim.x > 1) {
        reduce[threadIdx.x] = thread_sum;
        __syncthreads();
        for (int n = blockDim.x; n > 1; ) {
            int half = (n + 1) >> 1;
            if (threadIdx.x < n - half) {
                reduce[threadIdx.x] += reduce[threadIdx.x + half];
            }
            __syncthreads();
            n = half;
        }
        sum_exp = reduce[0];
        __syncthreads();
    }

    float* out_ptr = out + head_idx * head_dim;
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        float acc = 0.0f;
        for (int t = 0; t <= cur_pos; t++) {
            const float* v_ptr = v_cache + (t * num_kv_heads + kv_head_idx) * head_dim;
            acc += s_scores[t] * v_ptr[d];
        }
        if (sum_exp > 0.0f) {
            acc /= sum_exp;
        }
        out_ptr[d] = acc;
    }
}
`

// decodeGraph replays the single-stream decode step as one CUDA graph launch
// instead of the several dozen kernel launches the step otherwise submits.
//
// Both the input token ID (`sp.TokenIn`) and the current decode position
// (`sp.PosIn`) are staged to device-resident scalar slots ahead of the graph
// launch, and the captured attention kernel reserves the fixed maximum dynamic
// shared memory (`cfg.MaxSeqLen * 4`) up front. Because neither kernel
// parameters nor shared-memory bytes vary with token position, the graph is
// captured and instantiated once (`rebuilds == 1`) and replayed on every
// subsequent token with zero `cuGraphExecUpdate` calls.
type decodeGraph struct {
	exec      *cudagraph.Exec
	replays   uint64
	rebuilds  uint64
	mod       *cuda.Module
	ropeFn    *cuda.Kernel
	storeKVFn *cuda.Kernel
	attnFn    *boundedKernel
}

func (g *decodeGraph) ensureKernels(dev *cuda.Device) error {
	if g.mod != nil {
		return nil
	}
	compiled, err := nvrtcx.Compile(decodeGraphDevicePosKernelsCUDA,
		nvrtcx.WithName("decode_graph_pos.cu"),
		nvrtcx.WithDeviceArch(dev),
	)
	if err != nil {
		return fmt.Errorf("cuda graph: compile device-pos kernels: %w", err)
	}
	mod, err := loadCUDAProgram(dev, compiled)
	if err != nil {
		return fmt.Errorf("cuda graph: load device-pos module: %w", err)
	}
	ropeFn, err := mod.Function("ApplyRoPEDevicePos")
	if err != nil {
		_ = mod.Close()
		return fmt.Errorf("cuda graph: bind ApplyRoPEDevicePos: %w", err)
	}
	storeKVFn, err := mod.Function("StoreKVCacheDevicePos")
	if err != nil {
		_ = mod.Close()
		return fmt.Errorf("cuda graph: bind StoreKVCacheDevicePos: %w", err)
	}
	rawAttnFn, err := mod.Function("CausalFlashAttentionDecodeDevicePos")
	if err != nil {
		_ = mod.Close()
		return fmt.Errorf("cuda graph: bind CausalFlashAttentionDecodeDevicePos: %w", err)
	}
	attnFn, err := newBoundedKernel(dev, rawAttnFn)
	if err != nil {
		_ = mod.Close()
		return fmt.Errorf("cuda graph: bound CausalFlashAttentionDecodeDevicePos: %w", err)
	}
	g.mod = mod
	g.ropeFn = ropeFn
	g.storeKVFn = storeKVFn
	g.attnFn = attnFn
	return nil
}

// step runs one decode step through the graph and returns the sampled token.
func (g *decodeGraph) step(
	gpuW *GPUModelWeights,
	cfg *ModelConfig,
	kv *cudakv.Cache,
	sp *GPUScratchpad,
	gm *GPUModules,
	_ *boundedKernel,
	sampleFn *cuda.Kernel,
	tokenID int32,
	pos int,
	stream *cuda.Stream,
	counter *cudalaunch.Counter,
) (int32, error) {
	if g == nil {
		return 0, errors.New("cuda graph: nil")
	}
	dev := sp.arena.Device()
	if stream == nil {
		stream = dev.DefaultStream()
	}
	if err := gpuStageTokenAndPos(sp, tokenID, pos, stream); err != nil {
		return 0, err
	}

	if g.exec == nil {
		if err := g.ensureKernels(dev); err != nil {
			return 0, err
		}
		var bodyErr error
		graph, err := cudagraph.Capture(stream, func() {
			bodyErr = g.captureBody(gpuW, cfg, kv, sp, gm, sampleFn, stream, counter)
		})
		if err != nil {
			if bodyErr != nil {
				return 0, fmt.Errorf("cuda graph: capture decode step at position %d: %w", pos, errors.Join(bodyErr, err))
			}
			return 0, fmt.Errorf("cuda graph: capture decode step at position %d: %w", pos, err)
		}
		defer graph.Destroy()
		if bodyErr != nil {
			return 0, bodyErr
		}
		if g.exec, err = graph.Instantiate(); err != nil {
			return 0, fmt.Errorf("cuda graph: instantiate: %w", err)
		}
		g.rebuilds++
	}

	if err := g.exec.Launch(stream); err != nil {
		return 0, fmt.Errorf("cuda graph: launch at position %d: %w", pos, err)
	}
	g.replays++
	return gpuReadToken(sp, stream)
}

func (g *decodeGraph) captureBody(
	gpuW *GPUModelWeights,
	cfg *ModelConfig,
	kv *cudakv.Cache,
	sp *GPUScratchpad,
	gm *GPUModules,
	sampleFn *cuda.Kernel,
	stream *cuda.Stream,
	counter *cudalaunch.Counter,
) error {
	headDim := cfg.HeadDim()
	qHeads := cfg.NumAttentionHeads
	kvHeads := cfg.NumKeyValueHeads
	hiddenSize := cfg.HiddenSize
	interSize := cfg.IntermediateSize
	vocabSize := cfg.VocabSize

	var noBias WeightSlice
	launcher := func(fn *cuda.Kernel) *cudalaunch.Launcher {
		return cudalaunch.OwnedKernel(fn).On(stream).Count(counter)
	}
	gemv := func(x cudamem.Slice[float32], w, bias WeightSlice, out cudamem.Slice[float32], inDim, outDim int, mx *mxfp4Matrix) error {
		if mx != nil {
			return gpuW.mx.linear(stream, launcher, gm, x, mx, bias, out)
		}
		return launcher(gm.GEMV).Grid(uint32(outDim), 1, 1).Block(128, 1, 1).
			Launch(x, w, bias, out, int32(inDim), int32(outDim))
	}

	if err := launcher(gm.Embed).Grid(1, 1, 1).Block(256, 1, 1).
		Launch(gpuW.EmbedTokens, sp.TokenIn, sp.X, int32(hiddenSize)); err != nil {
		return err
	}

	attnCfg := cudaattn.DefaultConfig(qHeads, kvHeads, headDim)
	attnShared, err := g.attnFn.sharedMem(cfg.MaxSeqLen * 4)
	if err != nil {
		return fmt.Errorf("attention max shared memory (%d bytes): %w", cfg.MaxSeqLen*4, err)
	}

	for i := 0; i < cfg.NumHiddenLayers; i++ {
		layerW := &gpuW.Layers[i]
		layerMX := gpuW.mx.layer(i)

		if cfg.FuseEGraph && layerW.QBias.Len() == 0 && layerMX == nil {
			if err := launcher(gm.FusedQKV).Grid(uint32(qHeads*headDim), 1, 1).Block(128, 1, 1).
				Launch(sp.X, layerW.InputNorm, layerW.WQ, layerW.WK, layerW.WV,
					sp.Q, sp.K, sp.V,
					int32(hiddenSize), int32(qHeads*headDim), int32(kvHeads*headDim), cfg.RmsNormEps); err != nil {
				return err
			}
		} else {
			if err := launcher(gm.Norm).Grid(1, 1, 1).Block(256, 1, 1).
				Launch(sp.X, layerW.InputNorm, sp.NormX, int32(hiddenSize), cfg.RmsNormEps); err != nil {
				return err
			}
			if err := gemv(sp.NormX, layerW.WQ, layerW.QBias, sp.Q, hiddenSize, qHeads*headDim, layerMX.q()); err != nil {
				return err
			}
			if err := gemv(sp.NormX, layerW.WK, layerW.KBias, sp.K, hiddenSize, kvHeads*headDim, layerMX.k()); err != nil {
				return err
			}
			if err := gemv(sp.NormX, layerW.WV, layerW.VBias, sp.V, hiddenSize, kvHeads*headDim, layerMX.v()); err != nil {
				return err
			}
		}

		if kv == nil {
			return fmt.Errorf("layer %d: no kv cache", i)
		}
		layerKV, err := kv.Layer(i)
		if err != nil {
			return err
		}

		if err := launcher(g.ropeFn).Grid(uint32(qHeads), 1, 1).Block(uint32(headDim/2), 1, 1).
			Launch(sp.Q, sp.K, sp.PosIn, int32(qHeads), int32(kvHeads), int32(headDim), cfg.RopeTheta); err != nil {
			return err
		}

		if err := launcher(g.storeKVFn).Grid(1, 1, 1).Block(128, 1, 1).
			Launch(sp.K, sp.V, layerKV.K, layerKV.V, sp.PosIn, int32(kvHeads), int32(headDim)); err != nil {
			return err
		}

		if err := launcher(g.attnFn.fn).Grid(uint32(qHeads), 1, 1).Block(1, 1, 1).SharedMem(attnShared).
			Launch(sp.Q, layerKV.K, layerKV.V, sp.AttnOut, sp.PosIn, int32(cfg.MaxSeqLen), int32(qHeads), int32(kvHeads), int32(headDim), attnCfg.Scale); err != nil {
			return err
		}

		if err := gemv(sp.AttnOut, layerW.WO, noBias, sp.NormX, qHeads*headDim, hiddenSize, layerMX.o()); err != nil {
			return err
		}

		if err := launcher(gm.AddResidual).Grid(1, 1, 1).Block(256, 1, 1).
			Launch(sp.X, sp.NormX, int32(hiddenSize)); err != nil {
			return err
		}

		if err := launcher(gm.Norm).Grid(1, 1, 1).Block(256, 1, 1).
			Launch(sp.X, layerW.PostNorm, sp.NormX, int32(hiddenSize), cfg.RmsNormEps); err != nil {
			return err
		}

		if err := gemv(sp.NormX, layerW.WGate, noBias, sp.Gate, hiddenSize, interSize, layerMX.gate()); err != nil {
			return err
		}
		if err := gemv(sp.NormX, layerW.WUp, noBias, sp.Up, hiddenSize, interSize, layerMX.up()); err != nil {
			return err
		}

		if cfg.FuseEGraph && layerMX == nil {
			if err := launcher(gm.FusedSwiGLU).Grid(uint32(hiddenSize), 1, 1).Block(128, 1, 1).
				Launch(sp.Gate, sp.Up, layerW.WDown, sp.FFNOut, int32(hiddenSize), int32(interSize)); err != nil {
				return err
			}
		} else {
			if err := launcher(gm.SwiGLU).Grid(1, 1, 1).Block(256, 1, 1).
				Launch(sp.Gate, sp.Up, sp.FFNAct, int32(interSize)); err != nil {
				return err
			}
			if err := gemv(sp.FFNAct, layerW.WDown, noBias, sp.FFNOut, interSize, hiddenSize, layerMX.down()); err != nil {
				return err
			}
		}

		if err := launcher(gm.AddResidual).Grid(1, 1, 1).Block(256, 1, 1).
			Launch(sp.X, sp.FFNOut, int32(hiddenSize)); err != nil {
			return err
		}
	}

	if err := launcher(gm.Norm).Grid(1, 1, 1).Block(256, 1, 1).
		Launch(sp.X, gpuW.Norm, sp.NormX, int32(hiddenSize), cfg.RmsNormEps); err != nil {
		return err
	}

	if err := gemv(sp.NormX, gpuW.LMHead, noBias, sp.Logits, hiddenSize, vocabSize, gpuW.mx.head()); err != nil {
		return err
	}

	if err := launcher(sampleFn).Grid(1, 1, 1).Block(256, 1, 1).
		Launch(sp.Logits, sp.TokenOut, int32(vocabSize)); err != nil {
		return err
	}
	return nil
}

// close releases the executable graph and its device-pos kernel module. The
// caller must have drained the stream it last launched on.
func (g *decodeGraph) close() error {
	if g == nil {
		return nil
	}
	var err error
	if g.exec != nil {
		err = errors.Join(err, g.exec.Destroy())
		g.exec = nil
	}
	if g.mod != nil {
		err = errors.Join(err, g.mod.Close())
		g.mod = nil
	}
	g.ropeFn = nil
	g.storeKVFn = nil
	g.attnFn = nil
	return err
}
