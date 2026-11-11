package main

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudakv"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

// GPUScratchpad holds runtime activation tensors on the GPU.
type GPUScratchpad struct {
	X        cudamem.Slice[float32]
	NormX    cudamem.Slice[float32]
	Q        cudamem.Slice[float32]
	K        cudamem.Slice[float32]
	V        cudamem.Slice[float32]
	FFNAct   cudamem.Slice[float32]
	TokenIn  cudamem.Slice[int32]
	TokenOut cudamem.Slice[int32]
}

// Free releases scratchpad buffers.
func (sp *GPUScratchpad) Free() {
	sp.X.Free()
	sp.NormX.Free()
	sp.Q.Free()
	sp.K.Free()
	sp.V.Free()
	sp.FFNAct.Free()
	sp.TokenIn.Free()
	sp.TokenOut.Free()
}

// NewGPUScratchpad allocates activation memory.
func NewGPUScratchpad(dev *cuda.Device, cfg *QwenConfig) (*GPUScratchpad, error) {
	headDim := cfg.HeadDim()
	qDim := cfg.NumAttentionHeads * headDim
	kvDim := cfg.NumKeyValueHeads * headDim

	x, _ := cudamem.Alloc[float32](dev, cfg.HiddenSize)
	normX, _ := cudamem.Alloc[float32](dev, cfg.HiddenSize)
	q, _ := cudamem.Alloc[float32](dev, qDim)
	k, _ := cudamem.Alloc[float32](dev, kvDim)
	v, _ := cudamem.Alloc[float32](dev, kvDim)
	ffnAct, _ := cudamem.Alloc[float32](dev, cfg.IntermediateSize)
	tIn, _ := cudamem.Alloc[int32](dev, 1)
	tOut, _ := cudamem.Alloc[int32](dev, 1)

	return &GPUScratchpad{
		X:        x,
		NormX:    normX,
		Q:        q,
		K:        k,
		V:        v,
		FFNAct:   ffnAct,
		TokenIn:  tIn,
		TokenOut: tOut,
	}, nil
}

// QwenInferenceRuntime runs the e-graph fused decoder-layer kernels on the
// GPU. It has no attention, final norm or LM head, so it does not decode.
type QwenInferenceRuntime struct {
	dev     *cuda.Device
	stream  *cuda.Stream
	cfg     *QwenConfig
	engine  *FusedQwenEngine
	weights *GPUModelWeights
	kvCache *cudakv.Cache
	sp      *GPUScratchpad
}

// NewQwenInferenceRuntime initializes the GPU runtime for Qwen layer kernels.
func NewQwenInferenceRuntime(dev *cuda.Device, cfg *QwenConfig, engine *FusedQwenEngine, weights *GPUModelWeights) (*QwenInferenceRuntime, error) {
	stream, err := dev.NewStream()
	if err != nil {
		return nil, fmt.Errorf("create cuda stream: %w", err)
	}

	kv, err := cudakv.New(dev, cfg.NumHiddenLayers, cfg.NumKeyValueHeads, cfg.HeadDim(), cfg.MaxSeqLen)
	if err != nil {
		return nil, fmt.Errorf("create kv cache: %w", err)
	}

	sp, err := NewGPUScratchpad(dev, cfg)
	if err != nil {
		return nil, fmt.Errorf("create scratchpad: %w", err)
	}

	return &QwenInferenceRuntime{
		dev:     dev,
		stream:  stream,
		cfg:     cfg,
		engine:  engine,
		weights: weights,
		kvCache: kv,
		sp:      sp,
	}, nil
}

// ForwardToken runs the embedding lookup for tokenID and the fused layer
// kernels of every layer at position pos. It returns the argmax index of
// the final hidden state, which is below HiddenSize and is not a token:
// there are no logits to take it over.
func (rt *QwenInferenceRuntime) ForwardToken(tokenID int32, pos int) (int32, error) {
	cfg := rt.cfg
	headDim := cfg.HeadDim()
	qDim := cfg.NumAttentionHeads * headDim
	kvDim := cfg.NumKeyValueHeads * headDim

	var argmax int32
	err := rt.dev.WithContext(func() error {
		// Copy input token ID (4 bytes) to GPU
		if err := rt.sp.TokenIn.CopyFromHost([]int32{tokenID}); err != nil {
			return err
		}

		// 1. Embedding lookup: one thread per hidden element.
		if err := cudalaunch.Kernel(rt.engine.embedFn).Grid(ceilDiv(cfg.HiddenSize, 256), 1, 1).Block(256, 1, 1).
			Launch(rt.weights.EmbedTokens, rt.sp.TokenIn, rt.sp.X, int32(cfg.HiddenSize)); err != nil {
			return err
		}

		// 2. Transformer Decoder Layers using Fused Megakernels
		for i := 0; i < cfg.NumHiddenLayers; i++ {
			layerW := &rt.weights.Layers[i]
			layerKV, err := rt.kvCache.Layer(i)
			if err != nil {
				return err
			}

			// (a) Pre-Attention RMSNorm
			if err := cudalaunch.Kernel(rt.engine.normFn).Grid(1, 1, 1).Block(256, 1, 1).
				Launch(rt.sp.X, layerW.InputNorm, rt.sp.NormX, int32(cfg.HiddenSize), cfg.RmsNormEps); err != nil {
				return err
			}

			// (b) Fused QKV GEMV Projections
			maxQKV := qDim
			if kvDim > maxQKV {
				maxQKV = kvDim
			}
			if err := cudalaunch.Kernel(rt.engine.fusedQKVFn).
				Grid(uint32((maxQKV+127)/128), 1, 1).Block(128, 1, 1).
				Launch(rt.sp.NormX, layerW.WQ, layerW.WK, layerW.WV,
					rt.sp.Q, rt.sp.K, rt.sp.V,
					int32(cfg.HiddenSize), int32(qDim), int32(kvDim)); err != nil {
				return err
			}

			// (c) Fused RoPE + Paged KV Cache Store
			if err := cudalaunch.Kernel(rt.engine.fusedRoPEKV).
				Grid(uint32(cfg.NumAttentionHeads), 1, 1).Block(uint32(headDim/2), 1, 1).
				Launch(rt.sp.Q, rt.sp.K, rt.sp.V,
					layerKV.K, layerKV.V,
					int32(pos), int32(cfg.NumAttentionHeads), int32(cfg.NumKeyValueHeads),
					int32(headDim), cfg.RopeTheta, int32(cfg.MaxSeqLen)); err != nil {
				return err
			}

			// (d) Post-Attention RMSNorm
			if err := cudalaunch.Kernel(rt.engine.normFn).Grid(1, 1, 1).Block(256, 1, 1).
				Launch(rt.sp.X, layerW.PostNorm, rt.sp.NormX, int32(cfg.HiddenSize), cfg.RmsNormEps); err != nil {
				return err
			}

			// (e) Fused Gate + Up + SiLU + Product
			if err := cudalaunch.Kernel(rt.engine.fusedGateUp).
				Grid(uint32((cfg.IntermediateSize+127)/128), 1, 1).Block(128, 1, 1).
				Launch(rt.sp.NormX, layerW.WGate, layerW.WUp, rt.sp.FFNAct,
					int32(cfg.HiddenSize), int32(cfg.IntermediateSize)); err != nil {
				return err
			}

			// (f) Fused Down-Projection + Residual Add
			if err := cudalaunch.Kernel(rt.engine.fusedDownAdd).
				Grid(uint32((cfg.HiddenSize+127)/128), 1, 1).Block(128, 1, 1).
				Launch(rt.sp.FFNAct, layerW.WDown, rt.sp.X, rt.sp.X,
					int32(cfg.HiddenSize), int32(cfg.IntermediateSize)); err != nil {
				return err
			}
		}

		// 3. Argmax, not wired to logits
		//
		// The argument should be the logits, VocabSize entries, but
		// nothing computes them: there is no final norm (weights.Norm),
		// no lm_head projection (weights.LMHead), and no logits buffer.
		// Argmax over the hidden state returns an index below HiddenSize,
		// not a token.
		if err := cudalaunch.Kernel(rt.engine.argmaxFn).Grid(1, 1, 1).Block(1, 1, 1).
			Launch(rt.sp.X, rt.sp.TokenOut, int32(cfg.HiddenSize)); err != nil {
			return err
		}

		// Read the argmax index back (4 bytes)
		out := make([]int32, 1)
		if err := rt.sp.TokenOut.CopyToHost(out); err != nil {
			return err
		}

		argmax = out[0]
		return nil
	})

	return argmax, err
}

// ceilDiv returns the number of blocks of d threads that cover n
// elements.
func ceilDiv(n, d int) uint32 {
	return uint32((n + d - 1) / d)
}

// Close frees runtime allocations.
func (rt *QwenInferenceRuntime) Close() {
	if rt.sp != nil {
		rt.sp.Free()
	}
	if rt.kvCache != nil {
		_ = rt.kvCache.Close()
	}
}
