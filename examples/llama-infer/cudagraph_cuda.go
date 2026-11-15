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

// decodeGraphDevicePosKernelsCUDA provides device-resident position
// (`const int* pos_ptr`) variants of ApplyRoPE and StoreKVCache. With
// cudaattn's CausalFlashAttentionDecodeDevicePos, they let decodeGraph capture
// once with fixed maximum dynamic shared memory (`cfg.MaxSeqLen * 4`) and
// replay across arbitrary token positions via a device-staged position scalar
// (`sp.PosIn`) with zero per-token cuGraphExecUpdate calls.
//
// ApplyRoPEDevicePos computes its angles with forward.cu's rope_turns and
// sincos_2pi, copied verbatim, from the same inverse-frequency table
// (GPUScratchpad.InvFreq), so a graph replay rotates by exactly the values
// the eager ApplyRoPE does.
const decodeGraphDevicePosKernelsCUDA = `
static __device__ __forceinline__ bool dg_aligned16(const void* p) {
    return (reinterpret_cast<unsigned long long>(p) & 15ULL) == 0ULL;
}

// rope_turns returns pos*inv_freq/2π, the RoPE angle in turns, reduced to
// [-0.5, 0.5]. The products keep their rounding error (1/2π and pos*f as
// hi+lo), so the result is within about 2^-24 turns for pos below 2^24,
// where rounding the angle to float first loses 2^-8 radians at 131072.
// It matches eg_rope_turns in nvidia/x/tcgen05.
__device__ __forceinline__ float rope_turns(float pos, float inv_freq) {
    const float inv_2pi_hi = 0.159154937f;    // float(1/2π)
    const float inv_2pi_lo = 6.42063824e-09f; // 1/2π - inv_2pi_hi
    const float f_hi = __fmul_rn(inv_freq, inv_2pi_hi);
    const float f_lo = fmaf(inv_freq, inv_2pi_lo, fmaf(inv_freq, inv_2pi_hi, -f_hi));
    const float t_hi = __fmul_rn(pos, f_hi);
    const float t_lo = fmaf(pos, f_lo, fmaf(pos, f_hi, -t_hi));
    return __fadd_rn(t_hi - rintf(t_hi), t_lo);
}

// sincos_2pi sets *s and *c to sin and cos of turns*2π, for turns in
// [-1, 1]. CUDA 13.5 issues PTX 9.5 sin/cos.approx.2pi.ftz.f32 (two MUFU
// ops, 2^-20 max error); older toolkits use sincospif.
__device__ __forceinline__ void sincos_2pi(float turns, float* s, float* c) {
#if defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ > 13 || (__CUDACC_VER_MAJOR__ == 13 && __CUDACC_VER_MINOR__ >= 5))
    asm("sin.approx.2pi.ftz.f32 %0, %1;" : "=f"(*s) : "f"(turns));
    asm("cos.approx.2pi.ftz.f32 %0, %1;" : "=f"(*c) : "f"(turns));
#else
    sincospif(2.0f * turns, s, c);
#endif
}

extern "C" __global__ void ApplyRoPEDevicePos(
    float* __restrict__ q,
    float* __restrict__ k,
    const int* __restrict__ pos_ptr,
    int q_heads,
    int kv_heads,
    int head_dim,
    const float* __restrict__ inv_freq
) {
    int h = blockIdx.x;
    int i = threadIdx.x;
    if (i >= head_dim / 2) return;
    int pos = pos_ptr[0];

    float freq = inv_freq[i];
    float sin_val, cos_val;
    sincos_2pi(rope_turns(float(pos), freq), &sin_val, &cos_val);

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
	attnMod   *cuda.Module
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
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		_ = mod.Close()
		return fmt.Errorf("cuda graph: compute capability: %w", err)
	}
	attnCompiled, err := cudaattn.Compile(major, minor)
	if err != nil {
		_ = mod.Close()
		return fmt.Errorf("cuda graph: compile attention: %w", err)
	}
	attnMod, err := loadCUDAProgram(dev, attnCompiled)
	if err != nil {
		_ = mod.Close()
		return fmt.Errorf("cuda graph: load attention module: %w", err)
	}
	closeAll := func() { _ = attnMod.Close(); _ = mod.Close() }
	rawAttnFn, err := attnMod.Function("CausalFlashAttentionDecodeDevicePos")
	if err != nil {
		closeAll()
		return fmt.Errorf("cuda graph: bind CausalFlashAttentionDecodeDevicePos: %w", err)
	}
	attnFn, err := newBoundedKernel(dev, rawAttnFn)
	if err != nil {
		closeAll()
		return fmt.Errorf("cuda graph: bound CausalFlashAttentionDecodeDevicePos: %w", err)
	}
	g.mod = mod
	g.attnMod = attnMod
	g.ropeFn = ropeFn
	g.storeKVFn = storeKVFn
	g.attnFn = attnFn
	return nil
}

// step runs one decode step through the graph and returns the sampled token.
//
// The captured kernels read the position from sp.PosIn and do not bound it:
// StoreKVCacheDevicePos writes the row at pos unchecked, and the attention
// kernel clamps to the last row. step therefore refuses a position outside
// [0, cfg.MaxSeqLen) before staging anything, rather than letting the replay
// write past the KV cache.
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
	if pos < 0 || pos >= cfg.MaxSeqLen {
		return 0, fmt.Errorf("cuda graph: position %d outside KV cache of %d positions", pos, cfg.MaxSeqLen)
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
			Launch(sp.Q, sp.K, sp.PosIn, int32(qHeads), int32(kvHeads), int32(headDim), sp.InvFreq); err != nil {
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

// close releases the executable graph and its kernel modules. The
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
	if g.attnMod != nil {
		err = errors.Join(err, g.attnMod.Close())
		g.attnMod = nil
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
