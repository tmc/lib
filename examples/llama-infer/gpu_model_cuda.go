//go:build !darwin && !tpu

package main

import (
	"context"
	"fmt"

	"github.com/tmc/lib/nvidia/x/cuda"

	cudaattn "github.com/tmc/lib/nvidia/x/nn/attn"
	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

// GPULayerWeights holds GPU-resident parameter slices for one transformer layer.
type GPULayerWeights struct {
	InputNorm WeightSlice
	PostNorm  WeightSlice
	QNorm     WeightSlice
	KNorm     WeightSlice
	WQ        WeightSlice
	WK        WeightSlice
	WV        WeightSlice
	QBias     WeightSlice
	KBias     WeightSlice
	VBias     WeightSlice
	WO        WeightSlice
	WGate     WeightSlice
	WUp       WeightSlice
	WDown     WeightSlice
}

// GPUModelWeights holds all model parameters in device GPU memory.
type GPUModelWeights struct {
	EmbedTokens WeightSlice
	Layers      []GPULayerWeights
	Norm        WeightSlice
	LMHead      WeightSlice
	dtype       WeightDType
	arena       *cuda.Arena

	// mx holds MXFP4 copies of the linear projections when
	// LLAMA_INFER_MXFP4=1; nil otherwise.
	mx *mxfp4Weights
	// fp8 selects E4M3 projections in serveStep when Precision is "fp8".
	fp8 bool
	// fp8w holds the projections in E4M3 when they were loaded by
	// loadFP8Weights, which leaves the bfloat16 projections above empty.
	fp8w *fp8Weights
	// tpSharded marks weights whose unsharded GPU arena was released into the
	// TP=2 serving step, so direct single-GPU engine forward calls refuse cleanly.
	tpSharded bool
	// mapped holds the registered checkpoint mappings that weights read in
	// place when the engine was compiled with -mmap-weights; nil otherwise.
	mapped *mappedCheckpoint
	mmap   mmapReceipt
}

// Free releases all model parameter storage. It is safe to call more than once.
func (w *GPUModelWeights) Free() {
	if w == nil {
		return
	}
	if w.arena != nil {
		arena := w.arena
		w.arena = nil
		_ = w.mx.close()
		w.mx = nil
		_ = arena.Close()
	}
	if w.mapped != nil {
		_ = w.mapped.Close()
		w.mapped = nil
	}
}

// GPUScratchpad holds intermediate GPU-resident activation and logit buffers.
type GPUScratchpad struct {
	X            cuda.Slice[float32]
	NormX        cuda.Slice[float32]
	Q            cuda.Slice[float32]
	K            cuda.Slice[float32]
	V            cuda.Slice[float32]
	AttnOut      cuda.Slice[float32]
	Gate         cuda.Slice[float32]
	Up           cuda.Slice[float32]
	FFNAct       cuda.Slice[float32]
	FFNOut       cuda.Slice[float32]
	Logits       cuda.Slice[float32]
	TokenIn      cuda.Slice[int32]
	PosIn        cuda.Slice[int32]
	TokenOut     cuda.Slice[int32]
	HostTokenIn  []int32
	HostPosIn    []int32
	HostTokenOut []int32

	// InvFreq is the model's HeadDim/2 rotary inverse frequencies,
	// ModelConfig.RopeInvFreq, which ApplyRoPE and the decode graph's
	// ApplyRoPEDevicePos read.
	InvFreq cuda.Slice[float32]

	arena *cuda.Arena

	// graph replays the decode step when LLAMA_INFER_CUDA_GRAPH=1; nil
	// otherwise. It lives here because it captures exactly these buffers.
	graph *decodeGraph

	// paged is the paged attention of the current step when the engine was
	// compiled with LLAMA_INFER_PAGED_KV=1; nil otherwise. The engine binds
	// it before every forward call (paged_kv_step_cuda.go). fp8 is the same
	// for LLAMA_INFER_FP8_KV=1 (fp8_kv_cuda.go); at most one is set.
	paged *pagedStep
	fp8   *fp8Step
}

// NewGPUScratchpad allocates all intermediate scratchpad activation buffers on dev.
func NewGPUScratchpad(dev *cuda.Device, tracker *cuda.Tracker, cfg *ModelConfig) (*GPUScratchpad, error) {
	invFreq, err := cfg.RopeInvFreq()
	if err != nil {
		return nil, err
	}
	headDim := cfg.HeadDim()
	qDim := cfg.NumAttentionHeads * headDim
	kvDim := cfg.NumKeyValueHeads * headDim

	a := cuda.NewTrackedArena(dev, tracker)
	sp := &GPUScratchpad{
		X:            cuda.AllocIn[float32](a, "x", cfg.HiddenSize),
		NormX:        cuda.AllocIn[float32](a, "normX", cfg.HiddenSize),
		Q:            cuda.AllocIn[float32](a, "q", qDim),
		K:            cuda.AllocIn[float32](a, "k", kvDim),
		V:            cuda.AllocIn[float32](a, "v", kvDim),
		AttnOut:      cuda.AllocIn[float32](a, "attnOut", qDim),
		Gate:         cuda.AllocIn[float32](a, "gate", cfg.IntermediateSize),
		Up:           cuda.AllocIn[float32](a, "up", cfg.IntermediateSize),
		FFNAct:       cuda.AllocIn[float32](a, "ffnAct", cfg.IntermediateSize),
		FFNOut:       cuda.AllocIn[float32](a, "ffnOut", cfg.HiddenSize),
		Logits:       cuda.AllocIn[float32](a, "logits", cfg.VocabSize),
		TokenIn:      cuda.AllocIn[int32](a, "tokenIn", 1),
		PosIn:        cuda.AllocIn[int32](a, "posIn", 1),
		TokenOut:     cuda.AllocIn[int32](a, "tokenOut", 1),
		HostTokenIn:  make([]int32, 1),
		HostPosIn:    make([]int32, 1),
		HostTokenOut: make([]int32, 1),
		InvFreq:      cuda.AllocIn[float32](a, "invFreq", len(invFreq)),
		arena:        a,
	}
	if err := a.Err(); err != nil {
		_ = a.Close()
		return nil, err
	}
	if err := sp.InvFreq.CopyFromHost(invFreq); err != nil {
		_ = a.Close()
		return nil, fmt.Errorf("upload rope inverse frequencies: %w", err)
	}
	if cudaGraphEnabled() {
		sp.graph = &decodeGraph{}
	}
	return sp, nil
}

// Free releases all allocated GPU intermediate buffers.
func (sp *GPUScratchpad) Free() {
	if sp == nil {
		return
	}
	_ = sp.graph.close()
	_ = sp.arena.Close()
}

// UploadModelToGPU transfers all host model weights directly into GPU VRAM.
func UploadModelToGPU(dev *cuda.Device, tracker *cuda.Tracker, w *ModelWeights, cfg *ModelConfig) (*GPUModelWeights, error) {
	return UploadModelToGPUAs(dev, tracker, w, cfg, WeightF32)
}

// UploadModelToGPUAs transfers all host model weights into GPU VRAM in dtype d.
//
// d decides both how many bytes each weight occupies on the device and which
// kernel entry points will read it. Passing WeightF32 is the original behavior.
func UploadModelToGPUAs(dev *cuda.Device, tracker *cuda.Tracker, w *ModelWeights, cfg *ModelConfig, d WeightDType) (*GPUModelWeights, error) {
	if err := d.check(); err != nil {
		return nil, err
	}
	if cfg != nil && cfg.QKNorm {
		if d != WeightBF16 {
			return nil, cfg.refuseQKNorm(fmt.Sprintf("cuda %s upload", d))
		}
		if w == nil || len(w.Layers) != cfg.NumHiddenLayers {
			return nil, fmt.Errorf("cuda upload: %d layers, config has %d", len(w.Layers), cfg.NumHiddenLayers)
		}
		hd := cfg.HeadDim()
		for i, hw := range w.Layers {
			if len(hw.QNorm) != hd || len(hw.KNorm) != hd {
				return nil, fmt.Errorf("cuda upload: layer %d: q_norm/k_norm length %d/%d, want %d", i, len(hw.QNorm), len(hw.KNorm), hd)
			}
		}
	}
	arena := cuda.NewTrackedArena(dev, tracker)
	committed := false
	defer func() {
		if !committed {
			_ = arena.Close()
		}
	}()
	upload := func(host []float32) (WeightSlice, error) {
		return uploadWeights(arena, d, host)
	}

	embed, err := upload(w.EmbedTokens)
	if err != nil {
		return nil, fmt.Errorf("upload embed: %w", err)
	}
	norm, err := upload(w.Norm)
	if err != nil {
		return nil, fmt.Errorf("upload norm: %w", err)
	}
	lmHead, err := upload(w.LMHead)
	if err != nil {
		return nil, fmt.Errorf("upload lm_head: %w", err)
	}

	layers := make([]GPULayerWeights, cfg.NumHiddenLayers)
	for i := 0; i < cfg.NumHiddenLayers; i++ {
		hw := &w.Layers[i]
		inNorm, err := upload(hw.InputNorm)
		if err != nil {
			return nil, fmt.Errorf("upload layer %d input_norm: %w", i, err)
		}
		postNorm, err := upload(hw.PostNorm)
		if err != nil {
			return nil, fmt.Errorf("upload layer %d post_norm: %w", i, err)
		}
		var qNorm, kNorm WeightSlice
		if cfg.QKNorm {
			if qNorm, err = upload(hw.QNorm); err != nil {
				return nil, fmt.Errorf("upload layer %d q_norm: %w", i, err)
			}
			if kNorm, err = upload(hw.KNorm); err != nil {
				return nil, fmt.Errorf("upload layer %d k_norm: %w", i, err)
			}
		}
		qkv, err := uploadGroup(arena, d, hw.WQ, hw.WK, hw.WV)
		if err != nil {
			return nil, fmt.Errorf("upload layer %d wq, wk, wv: %w", i, err)
		}
		wq, wk, wv := qkv[0], qkv[1], qkv[2]
		qbias, _ := upload(hw.QBias)
		kbias, _ := upload(hw.KBias)
		vbias, _ := upload(hw.VBias)
		wo, err := upload(hw.WO)
		if err != nil {
			return nil, fmt.Errorf("upload layer %d wo: %w", i, err)
		}
		gateUp, err := uploadGroup(arena, d, hw.WGate, hw.WUp)
		if err != nil {
			return nil, fmt.Errorf("upload layer %d wgate, wup: %w", i, err)
		}
		wgate, wup := gateUp[0], gateUp[1]
		wdown, err := upload(hw.WDown)
		if err != nil {
			return nil, fmt.Errorf("upload layer %d wdown: %w", i, err)
		}

		layers[i] = GPULayerWeights{
			InputNorm: inNorm,
			PostNorm:  postNorm,
			QNorm:     qNorm,
			KNorm:     kNorm,
			WQ:        wq,
			WK:        wk,
			WV:        wv,
			QBias:     qbias,
			KBias:     kbias,
			VBias:     vbias,
			WO:        wo,
			WGate:     wgate,
			WUp:       wup,
			WDown:     wdown,
		}
	}

	var mx *mxfp4Weights
	if mxfp4Enabled() {
		if mx, err = uploadMXFP4(dev, tracker, w, cfg); err != nil {
			return nil, err
		}
	}

	committed = true
	return &GPUModelWeights{
		EmbedTokens: embed,
		Layers:      layers,
		Norm:        norm,
		LMHead:      lmHead,
		dtype:       d,
		arena:       arena,
		mx:          mx,
	}, nil
}

// GPUForwardPassStep executes one full transformer decoder forward step on stream,
// or on the device's default stream when stream is nil. Every operation is
// stream-ordered; when syncHost is set the step synchronizes the stream and returns
// the sampled token, and otherwise returns 0 with work still in flight.
func GPUForwardPassStep(
	gpuW *GPUModelWeights,
	cfg *ModelConfig,
	kv *cudakv.Cache,
	sp *GPUScratchpad,
	gm *GPUModules,
	attnFn *boundedKernel,
	sampleFn *cuda.Kernel,
	tokenID int32,
	pos int,
	stream *cuda.Stream,
	syncHost bool,
) (int32, error) {
	return gpuForwardPassStep(gpuW, cfg, kv, sp, gm, attnFn, sampleFn, tokenID, pos, stream, syncHost, nil)
}

func gpuForwardPassStep(
	gpuW *GPUModelWeights,
	cfg *ModelConfig,
	kv *cudakv.Cache,
	sp *GPUScratchpad,
	gm *GPUModules,
	attnFn *boundedKernel,
	sampleFn *cuda.Kernel,
	tokenID int32,
	pos int,
	stream *cuda.Stream,
	syncHost bool,
	counter *cuda.Counter,
) (int32, error) {
	// StoreKV writes the K and V rows at pos with no bound on the device, so
	// a position outside the cache would write past it. Refuse it before
	// staging anything.
	if pos < 0 || pos >= cfg.MaxSeqLen {
		return 0, fmt.Errorf("decode step: position %d outside KV cache of %d positions", pos, cfg.MaxSeqLen)
	}
	// Every step is stream-ordered: a caller that named no stream gets the device's
	// default one, and asks for a host-visible result with syncHost.
	if stream == nil {
		stream = sp.arena.Device().DefaultStream()
	}
	if err := gpuStageToken(sp, tokenID, stream); err != nil {
		return 0, err
	}
	if err := gpuForwardPassBody(gpuW, cfg, kv, sp, gm, attnFn, sampleFn, pos, stream, counter); err != nil {
		return 0, err
	}
	if !syncHost {
		return 0, nil
	}
	return gpuReadToken(sp, stream)
}

// gpuStageToken copies the input token to the device ahead of the step. It
// uses an isolated per-step host slice to avoid an async lifetime hazard, and
// is kept apart from the body because a pageable host copy cannot be captured
// into a graph.
func gpuStageToken(sp *GPUScratchpad, tokenID int32, stream *cuda.Stream) error {
	hostTokenIn := []int32{tokenID}
	return sp.TokenIn.CopyFromHostAsync(hostTokenIn, stream)
}

// gpuStageTokenAndPos copies both the input token and the decode position to
// device-resident scalar slots in sp ahead of a CUDA graph replay so the
// captured graph needs no per-token cuGraphExecUpdate.
func gpuStageTokenAndPos(sp *GPUScratchpad, tokenID int32, pos int, stream *cuda.Stream) error {
	if err := gpuStageToken(sp, tokenID, stream); err != nil {
		return err
	}
	hostPosIn := []int32{int32(pos)}
	return sp.PosIn.CopyFromHostAsync(hostPosIn, stream)
}

// gpuReadToken returns the sampled token once the stream has drained.
func gpuReadToken(sp *GPUScratchpad, stream *cuda.Stream) (int32, error) {
	if err := sp.TokenOut.CopyToHostAsync(sp.HostTokenOut, stream); err != nil {
		return 0, err
	}
	if err := stream.Synchronize(context.Background()); err != nil {
		return 0, err
	}
	return sp.HostTokenOut[0], nil
}

// gpuForwardPassBody runs one decode step from the embedding lookup through
// sampling, all on stream and all from device-resident inputs: the token is
// already in sp.TokenIn and the result is left in sp.TokenOut. Everything it
// submits is stream work with no host synchronization, which is what lets a
// graph capture it.
func gpuForwardPassBody(
	gpuW *GPUModelWeights,
	cfg *ModelConfig,
	kv *cudakv.Cache,
	sp *GPUScratchpad,
	gm *GPUModules,
	attnFn *boundedKernel,
	sampleFn *cuda.Kernel,
	pos int,
	stream *cuda.Stream,
	counter *cuda.Counter,
) error {
	if err := gpuW.checkForward(); err != nil {
		return err
	}
	if err := cfg.refuseQKNorm("cuda forward pass"); err != nil {
		return err
	}
	headDim := cfg.HeadDim()
	qHeads := cfg.NumAttentionHeads
	kvHeads := cfg.NumKeyValueHeads
	hiddenSize := cfg.HiddenSize
	interSize := cfg.IntermediateSize
	vocabSize := cfg.VocabSize
	seqLen := pos + 1

	// noBias stands in for an absent optional kernel argument: an empty slice
	// packs as a null device pointer.
	var noBias WeightSlice

	launcher := func(fn *cuda.Kernel) *cuda.Launcher {
		return cuda.OwnedKernel(fn).On(stream).Count(counter)
	}

	// gemv is one linear projection, out = W x + bias. It reads the MXFP4 copy
	// when the model carries one for this matrix and the dtype kernel otherwise.
	gemv := func(x cuda.Slice[float32], w, bias WeightSlice, out cuda.Slice[float32], inDim, outDim int, mx *mxfp4Matrix) error {
		if mx != nil {
			return gpuW.mx.linear(stream, launcher, gm, x, mx, bias, out)
		}
		return launcher(gm.GEMV).Grid(uint32(outDim), 1, 1).Block(128, 1, 1).
			Launch(x, w, bias, out, int32(inDim), int32(outDim))
	}

	// 1. Embedding lookup
	if err := launcher(gm.Embed).Grid(1, 1, 1).Block(256, 1, 1).
		Launch(gpuW.EmbedTokens, sp.TokenIn, sp.X, int32(hiddenSize)); err != nil {
		return err
	}

	// 2. Transformer Decoder Layers
	for i := 0; i < cfg.NumHiddenLayers; i++ {
		layerW := &gpuW.Layers[i]
		layerMX := gpuW.mx.layer(i)

		// Step 2a & 2b: Input RMSNorm + QKV Linear Projection
		if cfg.FuseEGraph && layerW.QBias.Len() == 0 && layerMX == nil {
			// Fused RMSNorm + QKV Projection (Single kernel launch, zero intermediate DRAM writes)
			if err := launcher(gm.FusedQKV).Grid(uint32(qHeads*headDim), 1, 1).Block(128, 1, 1).
				Launch(sp.X, layerW.InputNorm, layerW.WQ, layerW.WK, layerW.WV,
					sp.Q, sp.K, sp.V,
					int32(hiddenSize), int32(qHeads*headDim), int32(kvHeads*headDim), cfg.RmsNormEps); err != nil {
				return err
			}
		} else {
			// Unfused fallback path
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

		// Steps 2c-2e rotate q and k, store k and v at pos and attend over
		// the cache. A paged step, bound by the engine when the engine was
		// compiled with LLAMA_INFER_PAGED_KV=1, does all three through its
		// block table; an FP8 step (LLAMA_INFER_FP8_KV=1) does them through
		// its E4M3 cache; otherwise the dense cache is read and written in
		// place.
		if sp.paged != nil {
			if err := sp.paged.attend(stream, counter, i, sp.Q, sp.K, sp.V, sp.AttnOut, 1, sp.InvFreq); err != nil {
				return err
			}
		} else if sp.fp8 != nil {
			if err := sp.fp8.attend(stream, counter, i, sp.Q, sp.K, sp.V, sp.AttnOut, 1, sp.InvFreq); err != nil {
				return err
			}
		} else {
			if kv == nil {
				return fmt.Errorf("layer %d: no kv cache", i)
			}
			layerKV, err := kv.Layer(i)
			if err != nil {
				return err
			}

			// Step 2c: RoPE
			if err := launcher(gm.RoPE).Grid(uint32(qHeads), 1, 1).Block(uint32(headDim/2), 1, 1).
				Launch(sp.Q, sp.K, int32(pos), int32(qHeads), int32(kvHeads), int32(headDim), sp.InvFreq); err != nil {
				return err
			}

			// Step 2d: Store K and V in KV Cache
			if err := launcher(gm.StoreKV).Grid(1, 1, 1).Block(128, 1, 1).
				Launch(sp.K, sp.V, layerKV.K, layerKV.V, int32(pos), int32(kvHeads), int32(headDim)); err != nil {
				return err
			}

			// Step 2e: Causal FlashAttention Decode
			// A one-thread block needs 4*seqLen bytes, per DecodeSharedMemoryBytes:
			// the reduction scratch is never touched. The request grows with the
			// position, so it is checked against the device on every step.
			attnCfg := cudaattn.DefaultConfig(qHeads, kvHeads, headDim)
			attnShared, err := attnFn.sharedMem(seqLen * 4)
			if err != nil {
				return fmt.Errorf("attention at position %d: %w", pos, err)
			}
			if err := launcher(attnFn.fn).Grid(uint32(qHeads), 1, 1).Block(1, 1, 1).SharedMem(attnShared).
				Launch(sp.Q, layerKV.K, layerKV.V, sp.AttnOut, int32(pos), int32(cfg.MaxSeqLen), int32(qHeads), int32(kvHeads), int32(headDim), attnCfg.Scale); err != nil {
				return err
			}
		}

		// Step 2f: Output GEMV
		if err := gemv(sp.AttnOut, layerW.WO, noBias, sp.NormX, qHeads*headDim, hiddenSize, layerMX.o()); err != nil {
			return err
		}

		// Step 2g: Residual 1
		if err := launcher(gm.AddResidual).Grid(1, 1, 1).Block(256, 1, 1).
			Launch(sp.X, sp.NormX, int32(hiddenSize)); err != nil {
			return err
		}

		// Step 2h: FFN Pre-RMSNorm
		if err := launcher(gm.Norm).Grid(1, 1, 1).Block(256, 1, 1).
			Launch(sp.X, layerW.PostNorm, sp.NormX, int32(hiddenSize), cfg.RmsNormEps); err != nil {
			return err
		}

		// Step 2i: Gate & Up GEMVs
		if err := gemv(sp.NormX, layerW.WGate, noBias, sp.Gate, hiddenSize, interSize, layerMX.gate()); err != nil {
			return err
		}
		if err := gemv(sp.NormX, layerW.WUp, noBias, sp.Up, hiddenSize, interSize, layerMX.up()); err != nil {
			return err
		}

		// Step 2j & 2k: Fused SwiGLU + Down GEMV
		if cfg.FuseEGraph && layerMX == nil {
			// Fused SwiGLU Down Projection (Single kernel launch)
			if err := launcher(gm.FusedSwiGLU).Grid(uint32(hiddenSize), 1, 1).Block(128, 1, 1).
				Launch(sp.Gate, sp.Up, layerW.WDown, sp.FFNOut, int32(hiddenSize), int32(interSize)); err != nil {
				return err
			}
		} else {
			// Step 2j: SwiGLU: ffnAct = silu(gate) * up
			if err := launcher(gm.SwiGLU).Grid(1, 1, 1).Block(256, 1, 1).
				Launch(sp.Gate, sp.Up, sp.FFNAct, int32(interSize)); err != nil {
				return err
			}

			// Step 2k: Down GEMV
			if err := gemv(sp.FFNAct, layerW.WDown, noBias, sp.FFNOut, interSize, hiddenSize, layerMX.down()); err != nil {
				return err
			}
		}

		// Step 2l: Residual 2
		if err := launcher(gm.AddResidual).Grid(1, 1, 1).Block(256, 1, 1).
			Launch(sp.X, sp.FFNOut, int32(hiddenSize)); err != nil {
			return err
		}
	}

	// 3. Final RMSNorm
	if err := launcher(gm.Norm).Grid(1, 1, 1).Block(256, 1, 1).
		Launch(sp.X, gpuW.Norm, sp.NormX, int32(hiddenSize), cfg.RmsNormEps); err != nil {
		return err
	}

	// 4. LM Head Logits GEMV
	if err := gemv(sp.NormX, gpuW.LMHead, noBias, sp.Logits, hiddenSize, vocabSize, gpuW.mx.head()); err != nil {
		return err
	}

	// 5. In-GPU Argmax Sampling
	if err := launcher(sampleFn).Grid(1, 1, 1).Block(256, 1, 1).
		Launch(sp.Logits, sp.TokenOut, int32(vocabSize)); err != nil {
		return err
	}
	return nil
}

// GPUForwardPassStream executes one full transformer decoder forward step with synchronous host copy.
func GPUForwardPassStream(
	gpuW *GPUModelWeights,
	cfg *ModelConfig,
	kv *cudakv.Cache,
	sp *GPUScratchpad,
	gm *GPUModules,
	attnFn *boundedKernel,
	sampleFn *cuda.Kernel,
	tokenID int32,
	pos int,
	stream *cuda.Stream,
) (int32, error) {
	if sp.graph != nil {
		return sp.graph.step(gpuW, cfg, kv, sp, gm, attnFn, sampleFn, tokenID, pos, stream, nil)
	}
	return GPUForwardPassStep(gpuW, cfg, kv, sp, gm, attnFn, sampleFn, tokenID, pos, stream, true)
}
