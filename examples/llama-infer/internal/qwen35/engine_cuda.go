//go:build !darwin && !tpu

package qwen35

import (
	"context"
	"fmt"
	"log"
	"sync"

	rawcublaslt "github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/cublaslt"
	cudagraph "github.com/tmc/lib/nvidia/x/cuda/graph"
)

const maxPrefillChunk = 512

// EngineOptions configures a CUDA Qwen3.5 inference engine.
type EngineOptions struct {
	DeviceOrdinal int
	MaxBatch      int  // max concurrent slots (1..8, or 1..16 with FP4 KV)
	MaxSeqLen     int  // max sequence length per slot for full-attention KV cache
	UseCUDAGraph  bool // capture & replay decode graphs

	// KVQuant selects bf16 (default), nvfp4, or mxfp4 attention cache.
	KVQuant string

	// SelfOptAdvice names a timed cudaprof advice JSON report for optional B=1 tuning.
	SelfOptAdvice string

	// ExactReplay runs prefill and decode through the same one-token kernels.
	ExactReplay bool

	// BatchInvariant uses the same tensor-core reduction at every batch size.
	// It is available for supported block-FP8 and NVFP4 checkpoints.
	BatchInvariant bool

	// PrefillFP8MMA uses dynamically scaled FP8 activations on large packed
	// block-FP8 projections. Exact modes retain their established arithmetic.
	PrefillFP8MMA bool
	// PrefillFP8Fuse fuses activation preparation for dense M277 prefill.
	PrefillFP8Fuse bool
	// PrefillFP8RegisterRecurrenceCubin opts into the GB10 M277 DeltaNet module.
	PrefillFP8RegisterRecurrenceCubin string

	// PrefillTileFP8 opts into Tile IR for packed block-FP8 projections.
	// Missing prepared kernels use groupwise CUDA prefill.
	PrefillTileFP8 bool

	// PrefillTileFP8Panel uses the experimental TMA projection for the
	// measured packed shape. Other shapes use groupwise CUDA prefill.
	PrefillTileFP8Panel bool
	// PrefillTileFP8Overlap uses loop-carried TMA staging on the same shapes.
	PrefillTileFP8Overlap bool
	// PrefillTileFP8Wide uses 64 output columns on the validated wide projection.
	PrefillTileFP8Wide bool
	// PrefillFP8CooperativeCubin selects the exact qualified GB10 device program.
	PrefillFP8CooperativeCubin string
	// PrefillFP8CooperativeFencedGateCubin selects the Gate/Up variant
	// that explicitly orders shared reads before async-proxy slot reuse.
	PrefillFP8CooperativeFencedGateCubin string
	// PrefillFP8CooperativeDownCubin selects the qualified wide-depth projection.
	PrefillFP8CooperativeDownCubin string
	// PrefillFP8CooperativeFencedDownCubin selects the Down variant with
	// explicit ordering across shared-memory proxies.
	PrefillFP8CooperativeFencedDownCubin string
	// PrefillFP8CooperativeQKVCubin selects the qualified DeltaNet QKV projection.
	PrefillFP8CooperativeQKVCubin string
	// PrefillFP8CooperativeFencedQKVCubin selects the DeltaNet QKV variant
	// with explicit ordering across shared-memory proxies.
	PrefillFP8CooperativeFencedQKVCubin string
	// PrefillFP8CooperativeFencedOutputCubin selects the qualified 6144-wide
	// DeltaNet and full-attention output projection.
	PrefillFP8CooperativeFencedOutputCubin string
	// PrefillFP8CooperativeFencedInputCubin selects the GB10 packed Q/K/V and DeltaNet Z module.
	PrefillFP8CooperativeFencedInputCubin string

	// MTP enables the experimental one-slot dense native draft path.
	MTP bool

	// MTPPair enables the experimental paired target for dense MTP.
	MTPPair bool
}

type kernels struct {
	prefillQuantFP8, prefillMMAFP8, prefillSwiGLUQuantFP8, prefillNormQuantFP8 *cuda.Kernel
	invPack, invPrefill, invSmall                                              *cuda.Kernel
	invPrefillNVFP4                                                            *cuda.Kernel
	moeRoute, moeNVFP4, moeCombine                                             *cuda.Kernel
	nextRoute, nextMoEGroup, nextMoEGateUpFP8, nextMoEDownFP8                  *cuda.Kernel
	f32ToF16Pad8                                                               *cuda.Kernel
	f32ToBF16                                                                  *cuda.Kernel
	prefillFP8Block                                                            *cuda.Kernel
	dequantFP8BlockToBF16                                                      *cuda.Kernel
	dequantFP8BlockVector                                                      *cuda.Kernel
	dequantFP8BlockTable                                                       *cuda.Kernel
	dequantFP8TensorToBF16                                                     *cuda.Kernel
	dequantNVFP4ToBF16                                                         *cuda.Kernel
	embedGather                                                                *cuda.Kernel
	rmsnormGemma                                                               *cuda.Kernel
	residualAdd                                                                *cuda.Kernel
	swigluMul                                                                  *cuda.Kernel
	gemvFP8BlockB1                                                             *cuda.Kernel
	gemvFP8BlockB8                                                             *cuda.Kernel
	gemvFP8TensorB1                                                            *cuda.Kernel
	gemvFP8TensorB8                                                            *cuda.Kernel
	gemvNVFP4B1                                                                *cuda.Kernel
	gemvNVFP4B8                                                                *cuda.Kernel
	gemvBF16B1                                                                 *cuda.Kernel
	gemvBF16B8                                                                 *cuda.Kernel
	gemvBF16F16B8                                                              *cuda.Kernel
	gemvBF16F16Small                                                           *cuda.Kernel
	gemvBF16F16SmallPair                                                       *cuda.Kernel
	gdnConv1DSiLU                                                              *cuda.Kernel
	gdnConv1DSiLUPrefill                                                       *cuda.Kernel
	gdnRecurrenceNorm                                                          *cuda.Kernel
	gdnRecurrencePrefill                                                       *cuda.Kernel
	attnQKNormRoPEKV                                                           *cuda.Kernel
	attnQKNormRoPEKVPref                                                       *cuda.Kernel
	attnDecodeGated                                                            *cuda.Kernel
	attnCausalPrefillGated                                                     *cuda.Kernel
	argmax                                                                     *cuda.Kernel
}

// Engine executes Qwen3.5 / Qwen3.8 forward passes on a CUDA GPU with native
// compressed weights, Tensor-Core cublaslt prefill, Tensor-Core MMA B=2..8
// decode, and CUDA Graph replay.
type Engine struct {
	cfg      *Config
	opts     EngineOptions
	dev      *cuda.Device
	stream   *cuda.Stream
	lt       *cublaslt.Engine
	mod      *cuda.Module
	k        kernels
	weights  *GPUModelWeights
	moe      moeScratch
	mtp      *cudaMTP
	mtpPair  *cudaMTPPairedTarget
	mu       sync.Mutex
	useGraph bool
	graphs   map[int]*cudagraph.Exec
	selfOpt  *selfOptProjection

	// Device-resident control inputs for CUDA Graph replay.
	dTokenIDs  cuda.Slice[int32]
	dSlotIDs   cuda.Slice[int32]
	dPosIDs    cuda.Slice[int32]
	dOutTokens cuda.Slice[int32]

	// Scratch activation buffers sized for MaxBatch (decode).
	dHidden  cuda.Slice[float32] // [MaxBatch, HiddenSize]
	dNormed  cuda.Slice[float32] // [MaxBatch, HiddenSize]
	dMixOut  cuda.Slice[float32] // [MaxBatch, HiddenSize]
	dQKV     cuda.Slice[float32] // [MaxBatch, max(ConvDim, QProjOut)]
	dZ       cuda.Slice[float32] // [MaxBatch, ValueDim]
	dA       cuda.Slice[float32] // [MaxBatch, NumVHeads]
	dB       cuda.Slice[float32] // [MaxBatch, NumVHeads]
	dGDNOut  cuda.Slice[float32] // [MaxBatch, ValueDim]
	dQ       cuda.Slice[float32] // [MaxBatch, NumAttentionHeads * HeadDim]
	dGate    cuda.Slice[float32] // [MaxBatch, NumAttentionHeads * HeadDim]
	dK       cuda.Slice[float32] // [MaxBatch, NumKeyValueHeads * HeadDim]
	dV       cuda.Slice[float32] // [MaxBatch, NumKeyValueHeads * HeadDim]
	dAttnOut cuda.Slice[float32] // [MaxBatch, NumAttentionHeads * HeadDim]
	dMLPGate cuda.Slice[float32] // [MaxBatch, IntermediateSize]
	dMLPUp   cuda.Slice[float32] // [MaxBatch, IntermediateSize]
	dLogits  cuda.Slice[float32] // [MaxBatch, VocabSize]
	dXF16    cuda.Slice[uint16]  // [8, max(HiddenSize, IntermediateSize, ValueDim)] for MMA B=2..8

	// Prefill scratch buffers (chunked at M <= maxPrefillChunk).
	dInvariantX                                                                                                          cuda.Slice[uint16]
	dPrefillXFP8                                                                                                         cuda.Slice[uint8]
	dPrefillXFP8Scale                                                                                                    cuda.Slice[float32]
	dDeqW                                                                                                                cuda.Slice[uint16] // [maxLayerWeightElems] BF16 on-the-fly dequant scratch
	tilePrefill                                                                                                          tilePrefill
	cooperativePrefill, cooperativeDownPrefill, cooperativeQKVPrefill, cooperativeOutputPrefill, cooperativeInputPrefill cooperativePrefill
	prefillRecurrenceModule                                                                                              *cuda.Module
	prefillRegisterRecurrence                                                                                            *cuda.Kernel
	dPrefillXBF16                                                                                                        cuda.Slice[uint16]  // [maxPrefillChunk, IntermediateSize]
	dPrefillTokens                                                                                                       cuda.Slice[int32]   // [maxPrefillChunk]
	dPrefillHidden                                                                                                       cuda.Slice[float32] // [maxPrefillChunk, HiddenSize]
	dPrefillNormed                                                                                                       cuda.Slice[float32] // [maxPrefillChunk, HiddenSize]
	dPrefillMixOut                                                                                                       cuda.Slice[float32] // [maxPrefillChunk, HiddenSize]
	dPrefillQKV                                                                                                          cuda.Slice[float32] // [maxPrefillChunk, max(ConvDim, QProjOut)]
	dPrefillZ                                                                                                            cuda.Slice[float32] // [maxPrefillChunk, ValueDim]
	dPrefillA                                                                                                            cuda.Slice[float32] // [maxPrefillChunk, NumVHeads]
	dPrefillB                                                                                                            cuda.Slice[float32] // [maxPrefillChunk, NumVHeads]
	dPrefillGDNOut                                                                                                       cuda.Slice[float32] // [maxPrefillChunk, ValueDim]
	dPrefillQ                                                                                                            cuda.Slice[float32] // [maxPrefillChunk, NumAttentionHeads * HeadDim]
	dPrefillGate                                                                                                         cuda.Slice[float32] // [maxPrefillChunk, NumAttentionHeads * HeadDim]
	dPrefillK                                                                                                            cuda.Slice[float32] // [maxPrefillChunk, NumKeyValueHeads * HeadDim]
	dPrefillV                                                                                                            cuda.Slice[float32] // [maxPrefillChunk, NumKeyValueHeads * HeadDim]
	dPrefillAttn                                                                                                         cuda.Slice[float32] // [maxPrefillChunk, NumAttentionHeads * HeadDim]
	dPrefillGateM                                                                                                        cuda.Slice[float32] // [maxPrefillChunk, IntermediateSize]
	dPrefillUpM                                                                                                          cuda.Slice[float32] // [maxPrefillChunk, IntermediateSize]

	// Per-slot persistent caches.
	dConvState cuda.Slice[float32] // [MaxBatch, NumLin, ConvDim, 3]
	dSSMState  cuda.Slice[byte]    // [MaxBatch, NumLin, NumVHeads, 128, 128], FP32 or BF16
	quantKV    *quantizedKV
	dKCache    cuda.Slice[uint16] // [MaxBatch, NumFull, MaxSeqLen, NumKV, 256]
	dVCache    cuda.Slice[uint16] // [MaxBatch, NumFull, MaxSeqLen, NumKV, 256]

	convSlotStride int
	ssmSlotBytes   int
}

// NewEngine initializes CUDA, compiles sm_121a kernels via NVRTC, initializes
// cublasLt for Tensor-Core prefill, streams native quantized weights from
// modelDir, and allocates per-slot caches.
func NewEngine(modelDir string, opts EngineOptions) (*Engine, error) {
	if opts.MaxBatch <= 0 {
		opts.MaxBatch = 8
	}
	kvFormat, quantizedKV, err := kvCacheFormat(opts.KVQuant)
	if err != nil {
		return nil, err
	}
	limit := maxDecodeBatch
	if quantizedKV {
		limit = maxQuantizedKVSlots
	}
	opts.MaxBatch = min(opts.MaxBatch, limit)
	if opts.MaxSeqLen <= 0 {
		opts.MaxSeqLen = 4096
	}

	cfg, err := LoadConfig(modelDir)
	if err != nil {
		return nil, err
	}
	if quantizedKV {
		if err := validateKVQuant(cfg, opts); err != nil {
			return nil, err
		}
	}
	blockFP8 := cfg.Quant.Method == "fp8" && cfg.Quant.WeightBlockSize == [2]int{128, 128}
	nvfp4 := cfg.Quant.Method == "modelopt" &&
		(cfg.Quant.Algo == "NVFP4" || cfg.Quant.Algo == "MIXED_PRECISION")
	if opts.BatchInvariant && (opts.ExactReplay || (!blockFP8 && !nvfp4) ||
		!cfg.AttnOutputGate || cfg.HeadDim != 256 ||
		cfg.LinearKeyHeadDim != 128 || cfg.LinearValueHeadDim != 128 || cfg.LinearConvKernelDim != 4) {
		return nil, fmt.Errorf("qwen35: batch-invariant mode requires a supported block-FP8 or NVFP4 checkpoint and exact replay off")
	}
	if opts.BatchInvariant || opts.ExactReplay {
		opts = selectTilePrefill(opts, blockFP8, cfg.IsMoE(), 0)
	}
	requestedTile := opts.PrefillTileFP8 || opts.PrefillTileFP8Panel || opts.PrefillTileFP8Overlap || opts.PrefillTileFP8Wide || opts.PrefillFP8CooperativeCubin != "" || opts.PrefillFP8CooperativeFencedGateCubin != "" || opts.PrefillFP8CooperativeDownCubin != "" || opts.PrefillFP8CooperativeFencedDownCubin != "" || opts.PrefillFP8CooperativeQKVCubin != "" || opts.PrefillFP8CooperativeFencedQKVCubin != "" || opts.PrefillFP8CooperativeFencedOutputCubin != "" || opts.PrefillFP8CooperativeFencedInputCubin != ""
	if opts.PrefillFP8Fuse && (!opts.PrefillFP8MMA || opts.BatchInvariant || opts.ExactReplay) {
		return nil, fmt.Errorf("qwen35: fused FP8 prefill requires FP8 MMA and both exact modes off")
	}
	if opts.PrefillFP8RegisterRecurrenceCubin != "" && (!opts.PrefillFP8Fuse || !blockFP8 || cfg.IsMoE() ||
		cfg.HiddenSize != 5120 || cfg.LinearKeyHeadDim != 128 || cfg.LinearValueHeadDim != 128 ||
		cfg.LinearNumKeyHeads != 16 || cfg.LinearNumValueHeads != 48) {
		return nil, fmt.Errorf("qwen35: register recurrence requires fused prefill and the dense 27B block-FP8 layout")
	}
	if opts.PrefillFP8MMA && (cfg.IsMoE() || !blockFP8) {
		return nil, fmt.Errorf("qwen35: FP8 MMA prefill requires a dense block-FP8 checkpoint")
	}
	if opts.MTP {
		if err := validateCUDAOptionsMTP(cfg, opts); err != nil {
			return nil, err
		}
	}
	if opts.MTPPair {
		if err := validateMTPPairMode(cfg, opts.MTP); err != nil {
			return nil, err
		}
	}
	if err := cuda.Init(); err != nil {
		return nil, fmt.Errorf("qwen35: cuda init: %w", err)
	}
	dev, err := cuda.NewDevice(opts.DeviceOrdinal)
	if err != nil {
		return nil, fmt.Errorf("qwen35: cuda device %d: %w", opts.DeviceOrdinal, err)
	}
	if quantizedKV {
		major, minor, err := dev.ComputeCapability()
		if err != nil {
			_ = dev.Close()
			return nil, fmt.Errorf("qwen35: FP4 KV cache compute capability: %w", err)
		}
		if major != 12 || minor != 1 {
			_ = dev.Close()
			return nil, fmt.Errorf("qwen35: FP4 KV cache requires sm_121a, got %d.%d", major, minor)
		}
	}
	if opts.PrefillFP8MMA || requestedTile {
		major, minor, err := dev.ComputeCapability()
		if err != nil {
			_ = dev.Close()
			return nil, fmt.Errorf("qwen35: FP8 MMA prefill compute capability: %w", err)
		}
		if opts.PrefillFP8RegisterRecurrenceCubin != "" && major*10+minor != 121 {
			_ = dev.Close()
			return nil, fmt.Errorf("qwen35: register recurrence requires sm_121")
		}
		opts = selectTilePrefill(opts, blockFP8, cfg.IsMoE(), major*10+minor)
		if requestedTile && !opts.PrefillTileFP8 && !opts.PrefillTileFP8Panel && !opts.PrefillTileFP8Overlap && !opts.PrefillTileFP8Wide && opts.PrefillFP8CooperativeFencedGateCubin == "" && opts.PrefillFP8CooperativeDownCubin == "" && opts.PrefillFP8CooperativeFencedDownCubin == "" && opts.PrefillFP8CooperativeQKVCubin == "" && opts.PrefillFP8CooperativeFencedQKVCubin == "" && opts.PrefillFP8CooperativeFencedOutputCubin == "" && opts.PrefillFP8CooperativeFencedInputCubin == "" {
			log.Printf("qwen35: Tile IR prefill needs sm_121 dense block-FP8 and packed mode")
		}
		if opts.PrefillFP8MMA && major*10+minor < 89 {
			_ = dev.Close()
			return nil, fmt.Errorf("qwen35: FP8 MMA prefill requires compute capability 8.9 or later")
		}
	}
	stream, err := dev.NewStream()
	if err != nil {
		_ = dev.Close()
		return nil, fmt.Errorf("qwen35: cuda stream: %w", err)
	}
	lt, err := cublaslt.NewEngine(dev)
	if err != nil {
		_ = stream.Close()
		_ = dev.Close()
		return nil, fmt.Errorf("qwen35: cublaslt init: %w", err)
	}

	kernelOptions := []nvrtc.Option{
		nvrtc.WithName("qwen35_kernels.cu"),
		nvrtc.WithDeviceArch(dev),
	}
	ssmElemBytes := 4
	if blockFP8 && !cfg.isQwen3Next() {
		kernelOptions = append(kernelOptions, nvrtc.WithDefines("QWEN35_GDN_STATE_BF16"))
		ssmElemBytes = 2
	}
	source := KernelSourceCUDA
	if opts.PrefillFP8MMA {
		source += prefillFP8KernelSourceCUDA
	}
	if opts.MTPPair {
		source += mtpPairKernelSourceCUDA
		if nvfp4 {
			source += mtpNVPairKernelSourceCUDA
		}
	}
	if opts.BatchInvariant {
		source += InvariantKernelSourceCUDA
		if nvfp4 {
			source += InvariantNVFP4KernelSourceCUDA
		}
	}
	if cfg.IsMoE() {
		source += MoEKernelSourceCUDA
		if cfg.isQwen3Next() {
			source += NextMoEKernelSourceCUDA
		}
	}
	compiled, err := nvrtc.Compile(source, kernelOptions...)
	if err != nil {
		_ = lt.Close()
		_ = stream.Close()
		_ = dev.Close()
		return nil, fmt.Errorf("qwen35: nvrtc compile: %w", err)
	}
	kind := nvrtc.OutputPTX
	if len(compiled.CUBIN()) != 0 {
		kind = nvrtc.OutputCUBIN
	}
	mod, log, err := compiled.LoadOwnedOutput(dev, kind)
	if err != nil {
		_ = lt.Close()
		_ = stream.Close()
		_ = dev.Close()
		return nil, fmt.Errorf("qwen35: load module (info=%q err=%q): %w", log.Info, log.Error, err)
	}

	e := &Engine{
		cfg:      cfg,
		opts:     opts,
		dev:      dev,
		stream:   stream,
		lt:       lt,
		mod:      mod,
		useGraph: opts.UseCUDAGraph,
		graphs:   make(map[int]*cudagraph.Exec),
	}

	if err := e.resolveKernels(); err != nil {
		e.Close()
		return nil, err
	}

	weights, err := LoadGPUWeights(dev, cfg, modelDir)
	if err != nil {
		e.Close()
		return nil, err
	}
	e.weights = weights
	if opts.BatchInvariant {
		if err := validateInvariantWeights(cfg, weights); err != nil {
			e.Close()
			return nil, err
		}
	}

	if opts.MTPPair {
		if err := validateMTPPairWeights(cfg, weights); err != nil {
			e.Close()
			return nil, err
		}
	}
	if err := e.allocScratchAndCaches(ssmElemBytes); err != nil {
		e.Close()
		return nil, err
	}
	if quantizedKV {
		if err := e.allocQuantizedKV(kvFormat); err != nil {
			e.Close()
			return nil, err
		}
	}
	if opts.SelfOptAdvice != "" {
		if err := e.prepareSelfOpt(opts.SelfOptAdvice); err != nil {
			e.Close()
			return nil, err
		}
	}
	if opts.PrefillTileFP8 || opts.PrefillTileFP8Panel || opts.PrefillTileFP8Overlap || opts.PrefillTileFP8Wide {
		e.prepareTilePrefill()
	}
	gatePath, gateDigest := opts.PrefillFP8CooperativeCubin, cooperativePrefillDigest
	if opts.PrefillFP8CooperativeFencedGateCubin != "" {
		gatePath, gateDigest = opts.PrefillFP8CooperativeFencedGateCubin, cooperativeFencedGateDigest
	}
	if gatePath != "" {
		if err := e.prepareCooperativePrefill(&e.cooperativePrefill, gatePath, gateDigest, cooperativeGateShape); err != nil {
			e.Close()
			return nil, err
		}
	}
	downPath, downDigest := opts.PrefillFP8CooperativeDownCubin, cooperativeDownDigest
	if opts.PrefillFP8CooperativeFencedDownCubin != "" {
		downPath, downDigest = opts.PrefillFP8CooperativeFencedDownCubin, cooperativeFencedDownDigest
	}
	if downPath != "" {
		if err := e.prepareCooperativePrefill(&e.cooperativeDownPrefill, downPath, downDigest, cooperativeDownShape); err != nil {
			e.Close()
			return nil, err
		}
	}
	qkvPath, qkvDigest := opts.PrefillFP8CooperativeQKVCubin, cooperativeQKVDigest
	if opts.PrefillFP8CooperativeFencedQKVCubin != "" {
		qkvPath, qkvDigest = opts.PrefillFP8CooperativeFencedQKVCubin, cooperativeFencedQKVDigest
	}
	if qkvPath != "" {
		if err := e.prepareCooperativePrefill(&e.cooperativeQKVPrefill, qkvPath, qkvDigest, cooperativeQKVShape); err != nil {
			e.Close()
			return nil, err
		}
	}
	if opts.PrefillFP8CooperativeFencedOutputCubin != "" {
		if err := e.prepareCooperativePrefill(&e.cooperativeOutputPrefill, opts.PrefillFP8CooperativeFencedOutputCubin, cooperativeFencedOutputDigest, cooperativeOutputShape); err != nil {
			e.Close()
			return nil, err
		}
	}
	if opts.PrefillFP8CooperativeFencedInputCubin != "" {
		if err := e.prepareCooperativePrefill(&e.cooperativeInputPrefill, opts.PrefillFP8CooperativeFencedInputCubin, cooperativeFencedInputDigest, cooperativeInputShape); err != nil {
			e.Close()
			return nil, err
		}
	}
	if opts.PrefillFP8RegisterRecurrenceCubin != "" {
		if err := e.preparePrefillRegisterRecurrence(opts.PrefillFP8RegisterRecurrenceCubin); err != nil {
			e.Close()
			return nil, err
		}
	}
	if opts.MTP {
		e.mtp, err = e.loadCUDAMTP(modelDir)
		if err != nil {
			e.Close()
			return nil, err
		}
	}
	if opts.MTPPair {
		e.mtpPair, err = e.initMTPPairedTarget()
		if err != nil {
			e.Close()
			return nil, err
		}
	}
	return e, nil
}

func (e *Engine) resolveKernels() error {
	lookup := func(name string, dst **cuda.Kernel) error {
		fn, err := e.mod.Function(name)
		if err != nil {
			return fmt.Errorf("qwen35: kernel %q: %w", name, err)
		}
		*dst = fn
		return nil
	}
	type entry struct {
		name string
		dst  **cuda.Kernel
	}
	entries := []entry{
		{"qwen35_f32_to_f16_pad8", &e.k.f32ToF16Pad8},
		{"qwen35_f32_to_bf16", &e.k.f32ToBF16},
		{"qwen35_prefill_fp8_block", &e.k.prefillFP8Block},
		{"qwen35_dequant_fp8_block_to_bf16", &e.k.dequantFP8BlockToBF16},
		{"qwen35_dequant_fp8_block_to_bf16_vector", &e.k.dequantFP8BlockVector},
		{"qwen35_dequant_fp8_block_to_bf16_table", &e.k.dequantFP8BlockTable},
		{"qwen35_dequant_fp8_tensor_to_bf16", &e.k.dequantFP8TensorToBF16},
		{"qwen35_dequant_nvfp4_to_bf16", &e.k.dequantNVFP4ToBF16},
		{"qwen35_embed_gather", &e.k.embedGather},
		{"qwen35_rmsnorm_gemma", &e.k.rmsnormGemma},
		{"qwen35_residual_add", &e.k.residualAdd},
		{"qwen35_swiglu_mul", &e.k.swigluMul},
		{"qwen35_gemv_fp8_block_b1", &e.k.gemvFP8BlockB1},
		{"qwen35_gemv_fp8_block_b8", &e.k.gemvFP8BlockB8},
		{"qwen35_gemv_fp8_tensor_b1", &e.k.gemvFP8TensorB1},
		{"qwen35_gemv_fp8_tensor_b8", &e.k.gemvFP8TensorB8},
		{"qwen35_gemv_nvfp4_b1", &e.k.gemvNVFP4B1},
		{"qwen35_gemv_nvfp4_b8", &e.k.gemvNVFP4B8},
		{"qwen35_gemv_bf16_b1", &e.k.gemvBF16B1},
		{"qwen35_gemv_bf16_b8", &e.k.gemvBF16B8},
		{"qwen35_gemv_bf16_f16_b8", &e.k.gemvBF16F16B8},
		{"qwen35_gemv_bf16_f16_small", &e.k.gemvBF16F16Small},
		{"qwen35_gemv_bf16_f16_small_pair", &e.k.gemvBF16F16SmallPair},
		{"qwen35_gdn_conv1d_silu", &e.k.gdnConv1DSiLU},
		{"qwen35_gdn_conv1d_silu_prefill", &e.k.gdnConv1DSiLUPrefill},
		{"qwen35_gdn_recurrence_norm", &e.k.gdnRecurrenceNorm},
		{"qwen35_gdn_recurrence_norm_prefill", &e.k.gdnRecurrencePrefill},
		{"qwen35_attn_qk_norm_rope_kv", &e.k.attnQKNormRoPEKV},
		{"qwen35_attn_qk_norm_rope_kv_prefill", &e.k.attnQKNormRoPEKVPref},
		{"qwen35_attn_decode_gated", &e.k.attnDecodeGated},
		{"qwen35_attn_causal_prefill_gated", &e.k.attnCausalPrefillGated},
		{"qwen35_argmax", &e.k.argmax},
	}
	if e.cfg.IsMoE() {
		entries = append(entries,
			entry{"qwen35_moe_route", &e.k.moeRoute},
			entry{"qwen35_moe_nvfp4", &e.k.moeNVFP4},
			entry{"qwen35_moe_combine", &e.k.moeCombine},
		)
	}
	if e.cfg.isQwen3Next() {
		entries = append(entries,
			entry{"qwen35_next_route", &e.k.nextRoute},
			entry{"qwen35_next_moe_group", &e.k.nextMoEGroup},
			entry{"qwen35_next_moe_gate_up_fp8", &e.k.nextMoEGateUpFP8},
			entry{"qwen35_next_moe_down_fp8", &e.k.nextMoEDownFP8},
		)
	}
	if e.opts.BatchInvariant {
		entries = append(entries,
			entry{"qwen35_invariant_pack_f16", &e.k.invPack},
			entry{"qwen35_invariant_prefill_mma", &e.k.invPrefill},
			entry{"qwen35_invariant_prefill_small", &e.k.invSmall},
		)
	}
	if e.opts.BatchInvariant && e.cfg.Quant.Method == "modelopt" {
		entries = append(entries, entry{"qwen35_invariant_prefill_nvfp4", &e.k.invPrefillNVFP4})
	}
	if e.opts.PrefillFP8MMA {
		entries = append(entries,
			entry{"qwen35_prefill_quantize_fp8", &e.k.prefillQuantFP8},
			entry{"qwen35_prefill_swiglu_quantize_fp8", &e.k.prefillSwiGLUQuantFP8},
			entry{"qwen35_prefill_norm_quantize_fp8", &e.k.prefillNormQuantFP8},
			entry{"qwen35_prefill_block_fp8_mma", &e.k.prefillMMAFP8},
		)
	}
	for _, ent := range entries {
		if err := lookup(ent.name, ent.dst); err != nil {
			return err
		}
	}
	return nil
}

func (e *Engine) allocScratchAndCaches(ssmElemBytes int) error {
	c := e.cfg
	mb := e.opts.MaxBatch
	decodeRows := mb
	if e.opts.MTPPair {
		decodeRows = max(decodeRows, 2)
	}
	mc := maxPrefillChunk
	if c.IsMoE() {
		if err := e.allocMoEScratch(mc); err != nil {
			return err
		}
	}
	var err error

	if e.dTokenIDs, err = cuda.Alloc[int32](e.dev, decodeRows); err != nil {
		return err
	}
	if e.dSlotIDs, err = cuda.Alloc[int32](e.dev, decodeRows); err != nil {
		return err
	}
	if e.dPosIDs, err = cuda.Alloc[int32](e.dev, decodeRows); err != nil {
		return err
	}
	if e.dOutTokens, err = cuda.Alloc[int32](e.dev, decodeRows); err != nil {
		return err
	}

	if e.dHidden, err = cuda.Alloc[float32](e.dev, decodeRows*c.HiddenSize); err != nil {
		return err
	}
	if e.dNormed, err = cuda.Alloc[float32](e.dev, decodeRows*c.HiddenSize); err != nil {
		return err
	}
	if e.dMixOut, err = cuda.Alloc[float32](e.dev, decodeRows*c.HiddenSize); err != nil {
		return err
	}

	qProjOut := c.NumAttentionHeads * c.HeadDim * 2
	qkvDim := c.LinearConvDim()
	if qProjOut > qkvDim {
		qkvDim = qProjOut
	}
	maxInDim := c.HiddenSize
	if c.IntermediateSize > maxInDim {
		maxInDim = c.IntermediateSize
	}
	if c.LinearValueDim() > maxInDim {
		maxInDim = c.LinearValueDim()
	}
	if c.NumAttentionHeads*c.HeadDim > maxInDim {
		maxInDim = c.NumAttentionHeads * c.HeadDim
	}

	if e.dQKV, err = cuda.Alloc[float32](e.dev, decodeRows*qkvDim); err != nil {
		return err
	}
	if e.dZ, err = cuda.Alloc[float32](e.dev, decodeRows*c.LinearValueDim()); err != nil {
		return err
	}
	if e.dA, err = cuda.Alloc[float32](e.dev, decodeRows*c.LinearNumValueHeads); err != nil {
		return err
	}
	if e.dB, err = cuda.Alloc[float32](e.dev, decodeRows*c.LinearNumValueHeads); err != nil {
		return err
	}
	if e.dGDNOut, err = cuda.Alloc[float32](e.dev, decodeRows*c.LinearValueDim()); err != nil {
		return err
	}
	if e.dQ, err = cuda.Alloc[float32](e.dev, decodeRows*c.NumAttentionHeads*c.HeadDim); err != nil {
		return err
	}
	if e.dGate, err = cuda.Alloc[float32](e.dev, decodeRows*c.NumAttentionHeads*c.HeadDim); err != nil {
		return err
	}
	if e.dK, err = cuda.Alloc[float32](e.dev, decodeRows*c.NumKeyValueHeads*c.HeadDim); err != nil {
		return err
	}
	if e.dV, err = cuda.Alloc[float32](e.dev, decodeRows*c.NumKeyValueHeads*c.HeadDim); err != nil {
		return err
	}
	if e.dAttnOut, err = cuda.Alloc[float32](e.dev, decodeRows*c.NumAttentionHeads*c.HeadDim); err != nil {
		return err
	}
	if e.dMLPGate, err = cuda.Alloc[float32](e.dev, decodeRows*c.IntermediateSize); err != nil {
		return err
	}
	if e.dMLPUp, err = cuda.Alloc[float32](e.dev, decodeRows*c.IntermediateSize); err != nil {
		return err
	}
	if e.dLogits, err = cuda.Alloc[float32](e.dev, decodeRows*c.VocabSize); err != nil {
		return err
	}
	if e.dXF16, err = cuda.Alloc[uint16](e.dev, 8*maxInDim); err != nil {
		return err
	}

	// Prefill scratch buffers.
	if e.opts.BatchInvariant {
		if e.dInvariantX, err = cuda.Alloc[uint16](e.dev, mc*maxInDim); err != nil {
			return err
		}
	}
	if e.opts.PrefillFP8MMA {
		if e.dPrefillXFP8, err = cuda.Alloc[uint8](e.dev, mc*maxInDim); err != nil {
			return err
		}
		if e.dPrefillXFP8Scale, err = cuda.Alloc[float32](e.dev, mc*((maxInDim+127)/128)); err != nil {
			return err
		}
	}
	maxLayerW := c.IntermediateSize * c.HiddenSize
	if qkvDim*c.HiddenSize > maxLayerW {
		maxLayerW = qkvDim * c.HiddenSize
	}
	if e.dDeqW, err = cuda.Alloc[uint16](e.dev, maxLayerW); err != nil {
		return err
	}
	if e.dPrefillXBF16, err = cuda.Alloc[uint16](e.dev, mc*maxInDim); err != nil {
		return err
	}
	if e.dPrefillTokens, err = cuda.Alloc[int32](e.dev, mc); err != nil {
		return err
	}
	if e.dPrefillHidden, err = cuda.Alloc[float32](e.dev, mc*c.HiddenSize); err != nil {
		return err
	}
	if e.dPrefillNormed, err = cuda.Alloc[float32](e.dev, mc*c.HiddenSize); err != nil {
		return err
	}
	if e.dPrefillMixOut, err = cuda.Alloc[float32](e.dev, mc*c.HiddenSize); err != nil {
		return err
	}
	if e.dPrefillQKV, err = cuda.Alloc[float32](e.dev, mc*qkvDim); err != nil {
		return err
	}
	if e.dPrefillZ, err = cuda.Alloc[float32](e.dev, mc*c.LinearValueDim()); err != nil {
		return err
	}
	if e.dPrefillA, err = cuda.Alloc[float32](e.dev, mc*c.LinearNumValueHeads); err != nil {
		return err
	}
	if e.dPrefillB, err = cuda.Alloc[float32](e.dev, mc*c.LinearNumValueHeads); err != nil {
		return err
	}
	if e.dPrefillGDNOut, err = cuda.Alloc[float32](e.dev, mc*c.LinearValueDim()); err != nil {
		return err
	}
	if e.dPrefillQ, err = cuda.Alloc[float32](e.dev, mc*c.NumAttentionHeads*c.HeadDim); err != nil {
		return err
	}
	if e.dPrefillGate, err = cuda.Alloc[float32](e.dev, mc*c.NumAttentionHeads*c.HeadDim); err != nil {
		return err
	}
	if e.dPrefillK, err = cuda.Alloc[float32](e.dev, mc*c.NumKeyValueHeads*c.HeadDim); err != nil {
		return err
	}
	if e.dPrefillV, err = cuda.Alloc[float32](e.dev, mc*c.NumKeyValueHeads*c.HeadDim); err != nil {
		return err
	}
	if e.dPrefillAttn, err = cuda.Alloc[float32](e.dev, mc*c.NumAttentionHeads*c.HeadDim); err != nil {
		return err
	}
	if e.dPrefillGateM, err = cuda.Alloc[float32](e.dev, mc*c.IntermediateSize); err != nil {
		return err
	}
	if e.dPrefillUpM, err = cuda.Alloc[float32](e.dev, mc*c.IntermediateSize); err != nil {
		return err
	}

	numLin := c.NumLinearAttnLayers()
	e.convSlotStride = numLin * c.LinearConvDim() * (c.LinearConvKernelDim - 1)
	e.ssmSlotBytes = numLin * c.LinearNumValueHeads * c.LinearKeyHeadDim * c.LinearValueHeadDim * ssmElemBytes
	if e.dConvState, err = cuda.Alloc[float32](e.dev, mb*e.convSlotStride); err != nil {
		return err
	}
	if e.dSSMState, err = cuda.Alloc[byte](e.dev, mb*e.ssmSlotBytes); err != nil {
		return err
	}
	if err := e.dConvState.MemsetAsync(0, e.stream); err != nil {
		return err
	}
	if err := e.dSSMState.MemsetAsync(0, e.stream); err != nil {
		return err
	}

	numFull := c.NumFullAttnLayers()
	if e.opts.KVQuant != "" && e.opts.KVQuant != "bf16" {
		return e.stream.Synchronize(context.Background())
	}
	kvElems := mb * numFull * e.opts.MaxSeqLen * c.NumKeyValueHeads * c.HeadDim
	if e.dKCache, err = cuda.Alloc[uint16](e.dev, kvElems); err != nil {
		return err
	}
	if e.dVCache, err = cuda.Alloc[uint16](e.dev, kvElems); err != nil {
		return err
	}
	return e.stream.Synchronize(context.Background())
}

// Config returns the loaded model Config.
func (e *Engine) Config() *Config { return e.cfg }

// GPUWeightBytes returns the total GPU memory occupied by native model weights.
func (e *Engine) GPUWeightBytes() int64 {
	if e.weights == nil {
		return 0
	}
	if e.mtp != nil {
		return e.weights.TotalBytes + e.mtp.totalBytes
	}
	return e.weights.TotalBytes
}

// ResetSlot zeros the recurrent conv1d and SSM states for slot.
func (e *Engine) ResetSlot(slot int32) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.resetSlotLocked(slot)
}

func (e *Engine) resetSlotLocked(slot int32) error {
	if slot < 0 || int(slot) >= e.opts.MaxBatch {
		return fmt.Errorf("qwen35: slot %d out of range [0, %d)", slot, e.opts.MaxBatch)
	}
	if e.mtp != nil {
		e.mtp.next = -1
	}
	s := int(slot)
	if err := e.dConvState.Slice(s*e.convSlotStride, (s+1)*e.convSlotStride).MemsetAsync(0, e.stream); err != nil {
		return err
	}
	return e.dSSMState.Slice(s*e.ssmSlotBytes, (s+1)*e.ssmSlotBytes).MemsetAsync(0, e.stream)
}

// Close releases all GPU resources.
func (e *Engine) Close() {
	if e == nil {
		return
	}
	if e.quantKV != nil || e.selfOpt != nil {
		_ = e.stream.Synchronize(context.Background())
	}
	for _, g := range e.graphs {
		_ = g.Close()
	}
	e.selfOpt.close()
	if e.cooperativePrefill.module != nil || e.cooperativeDownPrefill.module != nil || e.cooperativeQKVPrefill.module != nil || e.cooperativeOutputPrefill.module != nil || e.cooperativeInputPrefill.module != nil {
		_ = e.stream.Synchronize(context.Background())
		for _, p := range []*cooperativePrefill{&e.cooperativePrefill, &e.cooperativeDownPrefill, &e.cooperativeQKVPrefill, &e.cooperativeOutputPrefill, &e.cooperativeInputPrefill} {
			if p.module != nil {
				_ = p.module.Close()
				*p = cooperativePrefill{}
			}
		}
	}
	if e.prefillRecurrenceModule != nil {
		_ = e.stream.Synchronize(context.Background())
		_ = e.prefillRecurrenceModule.Close()
		e.prefillRecurrenceModule = nil
		e.prefillRegisterRecurrence = nil
	}
	e.tilePrefill.close()
	e.mtpPair.close()
	e.mtp.close()
	e.weights.Close()
	e.moe.close()
	_ = e.dTokenIDs.Close()
	_ = e.dSlotIDs.Close()
	_ = e.dPosIDs.Close()
	_ = e.dOutTokens.Close()
	_ = e.dHidden.Close()
	_ = e.dNormed.Close()
	_ = e.dMixOut.Close()
	_ = e.dQKV.Close()
	_ = e.dZ.Close()
	_ = e.dA.Close()
	_ = e.dB.Close()
	_ = e.dGDNOut.Close()
	_ = e.dQ.Close()
	_ = e.dGate.Close()
	_ = e.dK.Close()
	_ = e.dV.Close()
	_ = e.dAttnOut.Close()
	_ = e.dMLPGate.Close()
	_ = e.dMLPUp.Close()
	_ = e.dLogits.Close()
	_ = e.dXF16.Close()
	_ = e.dDeqW.Close()
	_ = e.dInvariantX.Close()
	_ = e.dPrefillXBF16.Close()
	_ = e.dPrefillXFP8.Close()
	_ = e.dPrefillXFP8Scale.Close()
	_ = e.dPrefillTokens.Close()
	_ = e.dPrefillHidden.Close()
	_ = e.dPrefillNormed.Close()
	_ = e.dPrefillMixOut.Close()
	_ = e.dPrefillQKV.Close()
	_ = e.dPrefillZ.Close()
	_ = e.dPrefillA.Close()
	_ = e.dPrefillB.Close()
	_ = e.dPrefillGDNOut.Close()
	_ = e.dPrefillQ.Close()
	_ = e.dPrefillGate.Close()
	_ = e.dPrefillK.Close()
	_ = e.dPrefillV.Close()
	_ = e.dPrefillAttn.Close()
	_ = e.dPrefillGateM.Close()
	_ = e.dPrefillUpM.Close()
	_ = e.dConvState.Close()
	_ = e.dSSMState.Close()
	e.quantKV.close()
	_ = e.dKCache.Close()
	_ = e.dVCache.Close()
	if e.mod != nil {
		_ = e.mod.Close()
	}
	if e.lt != nil {
		_ = e.lt.Close()
	}
	if e.stream != nil {
		_ = e.stream.Close()
	}
	if e.dev != nil {
		_ = e.dev.Close()
	}
}

func (e *Engine) convertXF32ToF16Pad8(x cuda.Slice[float32], cols, batch int) error {
	total := 8 * cols
	return e.k.f32ToF16Pad8.Grid(uint32((total+255)/256), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		x.Ptr(), e.dXF16.Ptr(), int32(cols), int32(batch),
	)
}

// launchSwiGLU replaces gate in place. Up must be a disjoint buffer.
func (e *Engine) launchSwiGLU(gate, up cuda.Slice[float32], n int) error {
	return e.k.swigluMul.Grid(uint32((n+255)/256), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		gate.Ptr(), up.Ptr(), int32(n),
	)
}

func (e *Engine) launchLinearB1(w *GPUWeight, x, y cuda.Slice[float32]) error {
	gridX := uint32((w.Rows + 3) / 4)
	switch w.Format {
	case QuantFP8Block:
		return e.k.gemvFP8BlockB1.Grid(gridX, 1, 1).Block(128, 1, 1).On(e.stream).Launch(
			w.Data.Ptr(), w.BlockScales.Ptr(), x.Ptr(), y.Ptr(),
			int32(w.Rows), int32(w.Cols), int32(w.ScaleCols),
		)
	case QuantFP8Tensor:
		return e.k.gemvFP8TensorB1.Grid(gridX, 1, 1).Block(128, 1, 1).On(e.stream).Launch(
			w.Data.Ptr(), w.ScaleScalar, x.Ptr(), y.Ptr(),
			int32(w.Rows), int32(w.Cols),
		)
	case QuantNVFP4:
		return e.k.gemvNVFP4B1.Grid(gridX, 1, 1).Block(128, 1, 1).On(e.stream).Launch(
			w.Data.Ptr(), w.FP4Scales.Ptr(), w.ScaleScalar, x.Ptr(), y.Ptr(),
			int32(w.Rows), int32(w.Cols),
		)
	case QuantBF16:
		return e.k.gemvBF16B1.Grid(gridX, 1, 1).Block(128, 1, 1).On(e.stream).Launch(
			w.Data.Ptr(), x.Ptr(), y.Ptr(),
			int32(w.Rows), int32(w.Cols),
		)
	default:
		return fmt.Errorf("qwen35: unsupported weight format %v", w.Format)
	}
}

// launchLinearMMA assumes e.dXF16 already holds X[8, w.Cols] in F16.
func (e *Engine) launchLinearMMA(w *GPUWeight, y cuda.Slice[float32], batch int) error {
	// 2 warps/block (64 threads) * 16 rows/warp = 32 output rows/block.
	gridX := uint32((w.Rows + 31) / 32)
	switch w.Format {
	case QuantFP8Block:
		return e.k.gemvFP8BlockB8.Grid(gridX, 1, 1).Block(64, 1, 1).On(e.stream).Launch(
			w.Data.Ptr(), w.BlockScales.Ptr(), e.dXF16.Ptr(), y.Ptr(),
			int32(w.Rows), int32(w.Cols), int32(w.ScaleCols), int32(batch),
		)
	case QuantFP8Tensor:
		return e.k.gemvFP8TensorB8.Grid(gridX, 1, 1).Block(64, 1, 1).On(e.stream).Launch(
			w.Data.Ptr(), w.ScaleScalar, e.dXF16.Ptr(), y.Ptr(),
			int32(w.Rows), int32(w.Cols), int32(batch),
		)
	case QuantNVFP4:
		return e.k.gemvNVFP4B8.Grid(gridX, 1, 1).Block(64, 1, 1).On(e.stream).Launch(
			w.Data.Ptr(), w.FP4Scales.Ptr(), w.ScaleScalar, e.dXF16.Ptr(), y.Ptr(),
			int32(w.Rows), int32(w.Cols), int32(batch),
		)
	case QuantBF16:
		if w.Rows <= 64 && w.Cols%2 == 0 {
			return e.k.gemvBF16F16Small.Grid(uint32(w.Rows), 1, 1).Block(uint32(32*batch), 1, 1).On(e.stream).Launch(
				w.Data.Ptr(), e.dXF16.Ptr(), y.Ptr(), int32(w.Rows), int32(w.Cols),
			)
		}
		return e.k.gemvBF16F16B8.Grid(gridX, 1, 1).Block(64, 1, 1).On(e.stream).Launch(
			w.Data.Ptr(), e.dXF16.Ptr(), y.Ptr(),
			int32(w.Rows), int32(w.Cols), int32(batch),
		)
	default:
		return fmt.Errorf("qwen35: unsupported weight format %v", w.Format)
	}
}

func (e *Engine) launchDeltaProjections(lw *GPULayerWeights, batch int) error {
	a, b := &lw.InProjA, &lw.InProjB
	if (batch > 1 || e.opts.BatchInvariant) && a.Format == QuantBF16 && b.Format == QuantBF16 &&
		a.Rows == b.Rows && a.Rows <= 64 && a.Cols == b.Cols && a.Cols%2 == 0 {
		return e.k.gemvBF16F16SmallPair.Grid(uint32(a.Rows), 1, 1).Block(uint32(32*batch), 1, 1).On(e.stream).Launch(
			a.Data.Ptr(), b.Data.Ptr(), e.dXF16.Ptr(), e.dA.Ptr(), e.dB.Ptr(),
			int32(a.Rows), int32(a.Cols),
		)
	}
	if err := e.launchLinear(a, e.dNormed, e.dA, batch, true); err != nil {
		return err
	}
	return e.launchLinear(b, e.dNormed, e.dB, batch, true)
}

func (e *Engine) launchLinear(w *GPUWeight, x, y cuda.Slice[float32], batch int, reuseXF16 bool) error {
	if batch == 1 && !e.opts.BatchInvariant {
		if p := e.selfOpt; p != nil && p.capture != nil && p.weight == w {
			return e.captureSelfOpt(x, y)
		}
		return e.launchLinearB1(w, x, y)
	}
	if !reuseXF16 {
		if err := e.convertXF32ToF16Pad8(x, w.Cols, batch); err != nil {
			return err
		}
	}
	return e.launchLinearMMA(w, y, batch)
}

func (e *Engine) launchForwardGraphBody(batch int) error {
	c := e.cfg
	h := c.HiddenSize
	numLin := c.NumLinearAttnLayers()
	numFull := c.NumFullAttnLayers()

	// 1. Embedding gather.
	if err := e.k.embedGather.Grid(uint32((h+255)/256), uint32(batch), 1).Block(256, 1, 1).On(e.stream).Launch(
		e.weights.EmbedTokens.Ptr(), e.dTokenIDs.Ptr(), e.dHidden.Ptr(),
		int32(h), int32(batch),
	); err != nil {
		return err
	}

	linIdx := 0
	fullIdx := 0
	for i := 0; i < c.NumHiddenLayers; i++ {
		lw := &e.weights.Layers[i]

		// Input Gemma-RMSNorm.
		if err := e.k.rmsnormGemma.Grid(uint32(batch), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
			e.dHidden.Ptr(), lw.InputNorm.Ptr(), e.dNormed.Ptr(),
			int32(h), c.RMSNormEps,
		); err != nil {
			return err
		}

		if lw.IsLinear {
			if err := e.launchLinear(&lw.InProjQKV, e.dNormed, e.dQKV, batch, false); err != nil {
				return err
			}
			// Reuse e.dXF16 across in_proj_z, in_proj_a, in_proj_b (same dNormed input!).
			if err := e.launchLinear(&lw.InProjZ, e.dNormed, e.dZ, batch, true); err != nil {
				return err
			}
			if err := e.launchDeltaProjections(lw, batch); err != nil {
				return err
			}
			if err := e.launchDecodeDeltaState(lw, batch, numLin, linIdx, e.dSlotIDs,
				e.dQKV, e.dZ, e.dA, e.dB, e.dGDNOut); err != nil {
				return err
			}
			if err := e.launchLinear(&lw.OutProj, e.dGDNOut, e.dMixOut, batch, false); err != nil {
				return err
			}
			linIdx++
		} else {
			if err := e.launchDecodeAttention(lw, batch, numFull, fullIdx, e.dKCache, e.dVCache); err != nil {
				return err
			}
			fullIdx++
		}

		// Residual add: hidden += mixOut.
		totalH := batch * h
		if err := e.k.residualAdd.Grid(uint32((totalH+255)/256), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
			e.dHidden.Ptr(), e.dMixOut.Ptr(), int32(totalH),
		); err != nil {
			return err
		}

		if err := e.launchDecodeMLP(lw, batch); err != nil {
			return err
		}
	}

	// Final Gemma-RMSNorm + lm_head + argmax.
	if err := e.k.rmsnormGemma.Grid(uint32(batch), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		e.dHidden.Ptr(), e.weights.FinalNorm.Ptr(), e.dNormed.Ptr(),
		int32(h), c.RMSNormEps,
	); err != nil {
		return err
	}
	if err := e.launchDecodeLMHead(batch); err != nil {
		return err
	}
	return e.k.argmax.Grid(uint32(batch), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		e.dLogits.Ptr(), e.dOutTokens.Ptr(), int32(c.VocabSize),
	)
}

func (e *Engine) launchDecodeDeltaState(lw *GPULayerWeights, batch, numLin, linIdx int,
	slots cuda.Slice[int32], qkv, z, a, b, out cuda.Slice[float32],
) error {
	c := e.cfg
	convDim := c.LinearConvDim()
	if err := e.k.gdnConv1DSiLU.Grid(uint32((convDim+255)/256), uint32(batch), 1).Block(256, 1, 1).On(e.stream).Launch(
		qkv.Ptr(), e.dConvState.Ptr(), lw.Conv1DW.Ptr(), slots.Ptr(),
		int32(numLin), int32(linIdx), int32(convDim), int32(batch),
	); err != nil {
		return err
	}
	if err := e.k.gdnRecurrenceNorm.Grid(uint32(c.LinearNumValueHeads), uint32(batch), 1).Block(128, 1, 1).On(e.stream).Launch(
		qkv.Ptr(), z.Ptr(), a.Ptr(), b.Ptr(),
		lw.ALog.Ptr(), lw.DtBias.Ptr(), lw.LinearNorm.Ptr(),
		e.dSSMState.Ptr(), out.Ptr(), slots.Ptr(),
		int32(numLin), int32(linIdx),
		int32(c.LinearNumKeyHeads), int32(c.LinearNumValueHeads),
		c.RMSNormEps,
	); err != nil {
		return err
	}
	return nil
}

func (e *Engine) launchDecodeQKV(lw *GPULayerWeights, batch, numFull, fullIdx int, kcache, vcache cuda.Slice[uint16]) error {
	if err := e.launchLinear(&lw.QProj, e.dNormed, e.dQKV, batch, false); err != nil {
		return err
	}
	// Reuse e.dXF16 across k_proj and v_proj (same dNormed input!).
	if err := e.launchLinear(&lw.KProj, e.dNormed, e.dK, batch, true); err != nil {
		return err
	}
	if err := e.launchLinear(&lw.VProj, e.dNormed, e.dV, batch, true); err != nil {
		return err
	}
	if e.quantKV != nil {
		return e.launchQuantizedKVStore(lw, batch, fullIdx)
	}
	return e.launchDecodeQKStore(lw, batch, numFull, fullIdx, kcache, vcache)
}

func (e *Engine) launchDecodeQKStore(lw *GPULayerWeights, batch, numFull, fullIdx int, kcache, vcache cuda.Slice[uint16]) error {
	c := e.cfg
	if err := e.k.attnQKNormRoPEKV.Grid(uint32(c.NumAttentionHeads+c.NumKeyValueHeads), uint32(batch), 1).Block(256, 1, 1).On(e.stream).Launch(
		e.dQKV.Ptr(), e.dK.Ptr(), e.dV.Ptr(),
		lw.QNorm.Ptr(), lw.KNorm.Ptr(),
		e.dQ.Ptr(), e.dGate.Ptr(),
		kcache.Ptr(), vcache.Ptr(),
		e.dSlotIDs.Ptr(), e.dPosIDs.Ptr(),
		int32(c.NumAttentionHeads), int32(c.NumKeyValueHeads),
		int32(numFull), int32(fullIdx), int32(e.opts.MaxSeqLen),
		int32(c.RotaryDim()), float32(c.RopeTheta), c.RMSNormEps,
	); err != nil {
		return err
	}
	return nil
}

func (e *Engine) launchDecodeAttention(lw *GPULayerWeights, batch, numFull, fullIdx int, kcache, vcache cuda.Slice[uint16]) error {
	if err := e.launchDecodeQKV(lw, batch, numFull, fullIdx, kcache, vcache); err != nil {
		return err
	}
	if err := e.launchDecodeAttentionMix(batch, numFull, fullIdx, kcache, vcache); err != nil {
		return err
	}
	return e.launchLinear(&lw.OProj, e.dAttnOut, e.dMixOut, batch, false)
}

func (e *Engine) launchDecodeAttentionMix(batch, numFull, fullIdx int, kcache, vcache cuda.Slice[uint16]) error {
	if e.quantKV != nil {
		return e.launchQuantizedKVAttention(batch, fullIdx)
	}
	c := e.cfg
	if err := e.k.attnDecodeGated.Grid(uint32(c.NumAttentionHeads), uint32(batch), 1).Block(256, 1, 1).On(e.stream).Launch(
		e.dQ.Ptr(), e.dGate.Ptr(),
		kcache.Ptr(), vcache.Ptr(),
		e.dAttnOut.Ptr(),
		e.dSlotIDs.Ptr(), e.dPosIDs.Ptr(),
		int32(c.NumAttentionHeads), int32(c.NumKeyValueHeads),
		int32(numFull), int32(fullIdx), int32(e.opts.MaxSeqLen),
	); err != nil {
		return err
	}
	return nil
}

func (e *Engine) launchDecodeMLP(lw *GPULayerWeights, batch int) error {
	c := e.cfg
	h := c.HiddenSize
	totalH := batch * h
	// Post-attention Gemma-RMSNorm + SwiGLU MLP.
	if err := e.k.rmsnormGemma.Grid(uint32(batch), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		e.dHidden.Ptr(), lw.PostNorm.Ptr(), e.dNormed.Ptr(),
		int32(h), c.RMSNormEps,
	); err != nil {
		return err
	}
	if err := e.launchLinear(&lw.GateProj, e.dNormed, e.dMLPGate, batch, false); err != nil {
		return err
	}
	// Reuse e.dXF16 for up_proj!
	if err := e.launchLinear(&lw.UpProj, e.dNormed, e.dMLPUp, batch, true); err != nil {
		return err
	}
	totalInter := batch * c.IntermediateSize
	if err := e.launchSwiGLU(e.dMLPGate, e.dMLPUp, totalInter); err != nil {
		return err
	}
	if err := e.launchLinear(&lw.DownProj, e.dMLPGate, e.dMixOut, batch, false); err != nil {
		return err
	}
	if lw.MoE != nil {
		if err := e.combineMoE(lw.MoE, e.dNormed, e.dMixOut, batch, false); err != nil {
			return err
		}
	}
	if err := e.k.residualAdd.Grid(uint32((totalH+255)/256), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		e.dHidden.Ptr(), e.dMixOut.Ptr(), int32(totalH),
	); err != nil {
		return err
	}
	return nil
}

func (e *Engine) launchDecodeLMHead(batch int) error {
	w := &e.weights.LMHead
	if batch == 1 && !e.opts.BatchInvariant || w.Format != QuantBF16 {
		return e.launchLinear(w, e.dNormed, e.dLogits, batch, false)
	}
	// All layer projections have finished, so the head can use the MMA
	// activation scratch in BF16 instead of F16.
	n := batch * w.Cols
	if e.opts.BatchInvariant && batch < 8 {
		if err := e.dXF16.Slice(n, 8*w.Cols).MemsetAsync(0, e.stream); err != nil {
			return err
		}
	}
	if err := e.k.f32ToBF16.Grid(uint32((n+255)/256), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		e.dNormed.Ptr(), e.dXF16.Ptr(), int32(n),
	); err != nil {
		return err
	}
	return e.k.gemvBF16B8.Grid(uint32((w.Rows+31)/32), 1, 1).Block(64, 1, 1).On(e.stream).Launch(
		w.Data.Ptr(), e.dXF16.Ptr(), e.dLogits.Ptr(),
		int32(w.Rows), int32(w.Cols), int32(batch),
	)
}

func (e *Engine) getOrCaptureGraph(batch int) (*cudagraph.Exec, error) {
	if exec, ok := e.graphs[batch]; ok {
		return exec, nil
	}
	if batch == 1 && e.selfOpt != nil {
		return e.captureSelfOptGraph()
	}
	var launchErr error
	g, capErr := cudagraph.CaptureWithMode(e.stream, driver.StreamCaptureModeThreadLocal, func() {
		launchErr = e.launchForwardGraphBody(batch)
	})
	if capErr != nil {
		if g != nil {
			_ = g.Close()
		}
		return nil, fmt.Errorf("qwen35: capture graph B=%d: %w", batch, capErr)
	}
	if launchErr != nil {
		_ = g.Close()
		return nil, fmt.Errorf("qwen35: graph body B=%d: %w", batch, launchErr)
	}
	exec, err := g.Instantiate()
	_ = g.Close()
	if err != nil {
		return nil, fmt.Errorf("qwen35: instantiate graph B=%d: %w", batch, err)
	}
	e.graphs[batch] = exec
	return exec, nil
}

// ForwardBatch executes one decode step for B active slots (1 <= B <= MaxBatch),
// updating each slot's recurrent/KV state at positions[b] and returning greedy
// argmax next tokens (and optionally full logits when wantLogits is true).
func (e *Engine) ForwardBatch(tokens, slots, positions []int32, wantLogits bool) ([]int32, [][]float32, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.mtp != nil {
		return nil, nil, fmt.Errorf("qwen35: MTP decode requires ForwardMTP")
	}

	batch := len(tokens)
	if batch == 0 || batch > e.opts.MaxBatch {
		return nil, nil, fmt.Errorf("qwen35: batch %d out of range [1, %d]", batch, e.opts.MaxBatch)
	}
	if len(slots) != batch || len(positions) != batch {
		return nil, nil, fmt.Errorf("qwen35: mismatched batch lengths tokens=%d slots=%d pos=%d",
			len(tokens), len(slots), len(positions))
	}
	var seen uint16
	for b := 0; b < batch; b++ {
		if slots[b] < 0 || int(slots[b]) >= e.opts.MaxBatch {
			return nil, nil, fmt.Errorf("qwen35: slot[%d]=%d out of range [0, %d)", b, slots[b], e.opts.MaxBatch)
		}
		bit := uint16(1) << slots[b]
		if seen&bit != 0 {
			return nil, nil, fmt.Errorf("qwen35: duplicate slot %d", slots[b])
		}
		seen |= bit
		if tokens[b] < 0 || int(tokens[b]) >= e.cfg.VocabSize {
			return nil, nil, fmt.Errorf("qwen35: token[%d]=%d out of range [0, %d)", b, tokens[b], e.cfg.VocabSize)
		}
		if positions[b] < 0 || int(positions[b]) >= e.opts.MaxSeqLen {
			return nil, nil, fmt.Errorf("qwen35: pos[%d]=%d out of range [0, %d)", b, positions[b], e.opts.MaxSeqLen)
		}
	}

	if e.opts.ExactReplay && batch > 1 {
		out := make([]int32, batch)
		var logits [][]float32
		if wantLogits {
			logits = make([][]float32, batch)
		}
		for i := range tokens {
			one, row, err := e.forwardBatchLocked(tokens[i:i+1], slots[i:i+1], positions[i:i+1], wantLogits)
			if err != nil {
				return nil, nil, err
			}
			out[i] = one[0]
			if wantLogits {
				logits[i] = row[0]
			}
		}
		return out, logits, nil
	}
	return e.forwardBatchLocked(tokens, slots, positions, wantLogits)
}

func (e *Engine) forwardBatchLocked(tokens, slots, positions []int32, wantLogits bool) ([]int32, [][]float32, error) {
	if e.quantKV != nil && len(tokens) > maxDecodeBatch {
		return e.forwardQuantizedGroups(tokens, slots, positions, wantLogits)
	}
	return e.forwardBatchRememberLocked(tokens, slots, positions, wantLogits, cuda.Slice[float32]{})
}

// forwardBatchRememberLocked retains the final normalized row for the MTP
// draft on the same stream as the ordinary decode and output copy.
func (e *Engine) forwardBatchRememberLocked(tokens, slots, positions []int32, wantLogits bool, hidden cuda.Slice[float32]) ([]int32, [][]float32, error) {
	batch := len(tokens)
	if p := e.selfOpt; batch == 1 && p != nil && p.fatal != nil {
		return nil, nil, p.fatal
	}
	if err := e.dTokenIDs.Slice(0, batch).CopyFromHostAsync(tokens, e.stream); err != nil {
		return nil, nil, err
	}
	if err := e.dSlotIDs.Slice(0, batch).CopyFromHostAsync(slots, e.stream); err != nil {
		return nil, nil, err
	}
	if err := e.dPosIDs.Slice(0, batch).CopyFromHostAsync(positions, e.stream); err != nil {
		return nil, nil, err
	}

	if e.useGraph {
		exec, err := e.getOrCaptureGraph(batch)
		if err != nil {
			return nil, nil, err
		}
		if err := exec.Launch(e.stream); err != nil {
			return nil, nil, fmt.Errorf("qwen35: launch graph B=%d: %w", batch, err)
		}
	} else {
		if err := e.launchForwardGraphBody(batch); err != nil {
			return nil, nil, err
		}
	}

	if hidden.Len() != 0 {
		if err := hidden.CopyDeviceToDeviceAsync(e.dNormed.Slice(0, hidden.Len()), e.stream); err != nil {
			return nil, nil, err
		}
	}
	outTokens := make([]int32, batch)
	if err := e.dOutTokens.Slice(0, batch).CopyToHostAsync(outTokens, e.stream); err != nil {
		return nil, nil, err
	}

	var logits [][]float32
	if wantLogits {
		flat := make([]float32, batch*e.cfg.VocabSize)
		if err := e.dLogits.Slice(0, len(flat)).CopyToHostAsync(flat, e.stream); err != nil {
			return nil, nil, err
		}
		logits = make([][]float32, batch)
		for b := 0; b < batch; b++ {
			logits[b] = flat[b*e.cfg.VocabSize : (b+1)*e.cfg.VocabSize]
		}
	}

	if err := e.stream.Synchronize(context.Background()); err != nil {
		return nil, nil, err
	}
	if batch == 1 {
		if err := e.observeSelfOpt(); err != nil {
			return nil, nil, err
		}
	}
	return outTokens, logits, nil
}

// ---------- Batched cublasLt Tensor-Core Prefill (chunked at M <= 128) ----------

func (e *Engine) usesPrefillFP8(w *GPUWeight, tokens int) bool {
	return e.opts.PrefillFP8MMA && w.Format == QuantFP8Block && w.Cols > 0 &&
		w.Cols%128 == 0 && w.ScaleCols == w.Cols/128 && !e.tilePrefill.useLegacy(w, tokens)
}

func (e *Engine) prefillLinear(w *GPUWeight, xF32, yF32 cuda.Slice[float32], M int, reuseXBF16 bool) error {
	return e.prefillLinearInput(w, xF32, yF32, M, reuseXBF16, nil)
}

// previous shares xF32 and freshly prepared FP8 activation scratch with w.
func (e *Engine) prefillLinearInput(w *GPUWeight, xF32, yF32 cuda.Slice[float32], M int, reuseXBF16 bool, previous *GPUWeight) error {
	if e.opts.BatchInvariant {
		return e.prefillInvariantLinear(w, xF32, yF32, M, reuseXBF16)
	}
	if !reuseXBF16 {
		n := M * w.Cols
		if err := e.k.f32ToBF16.Grid(uint32((n+255)/256), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
			xF32.Ptr(), e.dPrefillXBF16.Ptr(), int32(n),
		); err != nil {
			return err
		}
	}

	var wPtr driver.DevicePtr
	switch w.Format {
	case QuantBF16:
		wPtr = w.Data.Ptr()
	case QuantFP8Block:
		// For up to two token tiles, rereading FP8 weights costs less
		// memory traffic than materializing BF16 for cuBLASLt.
		if e.tilePrefill.useLegacy(w, M) {
			return e.k.prefillFP8Block.Grid(uint32((w.Rows+15)/16), uint32((M+31)/32), 1).Block(128, 1, 1).On(e.stream).Launch(
				w.Data.Ptr(), w.BlockScales.Ptr(), e.dPrefillXBF16.Ptr(), yF32.Ptr(),
				int32(w.Rows), int32(w.Cols), int32(w.ScaleCols), int32(M),
			)
		}
		if e.usesPrefillFP8(w, M) {
			if e.opts.PrefillFP8Fuse && M == panelPrefillTokens && previous != nil &&
				previous.Cols == w.Cols && e.usesPrefillFP8(previous, M) {
				return e.prefillFP8MMAPrepared(w, yF32, M)
			}
			return e.prefillFP8MMA(w, xF32, yF32, M)
		}
		if w.Cols%128 == 0 && w.Rows >= 128 && (w.Rows+127)/128 <= 65535 {
			if err := e.k.dequantFP8BlockTable.Grid(uint32(w.Cols/128), uint32((w.Rows+127)/128), 1).Block(128, 1, 1).On(e.stream).Launch(
				w.Data.Ptr(), w.BlockScales.Ptr(), e.dDeqW.Ptr(),
				int32(w.Rows), int32(w.Cols), int32(w.ScaleCols),
			); err != nil {
				return err
			}
		} else if w.Cols%16 == 0 && w.Rows <= 65535 {
			// Each thread reads 16 FP8 values and writes 32 BF16 bytes.
			const colsPerBlock = 128 * 16
			if err := e.k.dequantFP8BlockVector.Grid(uint32((w.Cols+colsPerBlock-1)/colsPerBlock), uint32(w.Rows), 1).Block(128, 1, 1).On(e.stream).Launch(
				w.Data.Ptr(), w.BlockScales.Ptr(), e.dDeqW.Ptr(), int32(w.Cols), int32(w.ScaleCols),
			); err != nil {
				return err
			}
		} else {
			pairs := (w.Rows * w.Cols) / 2
			if err := e.k.dequantFP8BlockToBF16.Grid(uint32((pairs+255)/256), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
				w.Data.Ptr(), w.BlockScales.Ptr(), e.dDeqW.Ptr(),
				int32(w.Rows), int32(w.Cols), int32(w.ScaleCols),
			); err != nil {
				return err
			}
		}
		wPtr = e.dDeqW.Ptr()
	case QuantFP8Tensor:
		total := w.Rows * w.Cols
		pairs := total / 2
		if err := e.k.dequantFP8TensorToBF16.Grid(uint32((pairs+255)/256), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
			w.Data.Ptr(), w.ScaleScalar, e.dDeqW.Ptr(), int32(total),
		); err != nil {
			return err
		}
		wPtr = e.dDeqW.Ptr()
	case QuantNVFP4:
		bytes := (w.Rows * w.Cols) / 2
		if err := e.k.dequantNVFP4ToBF16.Grid(uint32((bytes+255)/256), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
			w.Data.Ptr(), w.FP4Scales.Ptr(), w.ScaleScalar, e.dDeqW.Ptr(),
			int32(w.Rows), int32(w.Cols),
		); err != nil {
			return err
		}
		wPtr = e.dDeqW.Ptr()
	default:
		return fmt.Errorf("qwen35: unsupported weight format %v", w.Format)
	}

	return e.lt.MatMulRaw(e.stream, cublaslt.MatMulConfig{
		ComputeType: rawcublaslt.Compute32F,
		ScaleType:   rawcublaslt.R32F,
		AType:       rawcublaslt.R16BF,
		BType:       rawcublaslt.R16BF,
		DType:       rawcublaslt.R32F,
		TransA:      true,
		Alpha:       1.0,
	}, wPtr, w.Cols, w.Rows, w.Cols,
		e.dPrefillXBF16.Ptr(), w.Cols, M, w.Cols,
		yF32.Ptr(), w.Rows, M, w.Rows)
}

type prefillSeg struct {
	slot     int32
	offset   int
	length   int
	startPos int
}

func (e *Engine) runPrefillSegmentsLocked(allTokens []int32, segs []prefillSeg) error {
	M := len(allTokens)
	recurrence := e.k.gdnRecurrencePrefill
	if M == panelPrefillTokens && e.prefillRegisterRecurrence != nil {
		recurrence = e.prefillRegisterRecurrence
	}
	c := e.cfg
	h := c.HiddenSize
	numLin := c.NumLinearAttnLayers()
	numFull := c.NumFullAttnLayers()
	convDim := c.LinearConvDim()
	valDim := c.LinearValueDim()
	qProjOut := c.NumAttentionHeads * c.HeadDim * 2
	qDim := c.NumAttentionHeads * c.HeadDim
	kvDim := c.NumKeyValueHeads * c.HeadDim
	rotDim := c.RotaryDim()

	if err := e.dPrefillTokens.Slice(0, M).CopyFromHostAsync(allTokens, e.stream); err != nil {
		return err
	}
	if err := e.k.embedGather.Grid(uint32((h+255)/256), uint32(M), 1).Block(256, 1, 1).On(e.stream).Launch(
		e.weights.EmbedTokens.Ptr(), e.dPrefillTokens.Ptr(), e.dPrefillHidden.Ptr(),
		int32(h), int32(M),
	); err != nil {
		return err
	}

	linIdx := 0
	fullIdx := 0
	for i := 0; i < c.NumHiddenLayers; i++ {
		lw := &e.weights.Layers[i]

		if lw.IsLinear {
			if err := e.prefillNormProjection(&lw.InProjQKV, lw.InputNorm, e.dPrefillQKV, M, false); err != nil {
				return err
			}
			if err := e.prefillLinearInput(&lw.InProjZ, e.dPrefillNormed, e.dPrefillZ, M, true, &lw.InProjQKV); err != nil {
				return err
			}
			if err := e.prefillLinear(&lw.InProjA, e.dPrefillNormed, e.dPrefillA, M, true); err != nil {
				return err
			}
			if err := e.prefillLinear(&lw.InProjB, e.dPrefillNormed, e.dPrefillB, M, true); err != nil {
				return err
			}
			for _, seg := range segs {
				qkvS := e.dPrefillQKV.Slice(seg.offset*convDim, (seg.offset+seg.length)*convDim)
				zS := e.dPrefillZ.Slice(seg.offset*valDim, (seg.offset+seg.length)*valDim)
				aS := e.dPrefillA.Slice(seg.offset*c.LinearNumValueHeads, (seg.offset+seg.length)*c.LinearNumValueHeads)
				bS := e.dPrefillB.Slice(seg.offset*c.LinearNumValueHeads, (seg.offset+seg.length)*c.LinearNumValueHeads)
				outS := e.dPrefillGDNOut.Slice(seg.offset*valDim, (seg.offset+seg.length)*valDim)
				if err := e.k.gdnConv1DSiLUPrefill.Grid(uint32((convDim+255)/256), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
					qkvS.Ptr(), e.dConvState.Ptr(), lw.Conv1DW.Ptr(),
					seg.slot, int32(numLin), int32(linIdx), int32(convDim), int32(seg.length),
				); err != nil {
					return err
				}
				if err := recurrence.Grid(uint32(c.LinearNumValueHeads), 1, 1).Block(128, 1, 1).On(e.stream).Launch(
					qkvS.Ptr(), zS.Ptr(), aS.Ptr(), bS.Ptr(),
					lw.ALog.Ptr(), lw.DtBias.Ptr(), lw.LinearNorm.Ptr(),
					e.dSSMState.Ptr(), outS.Ptr(),
					seg.slot, int32(numLin), int32(linIdx),
					int32(c.LinearNumKeyHeads), int32(c.LinearNumValueHeads),
					c.RMSNormEps, int32(seg.length),
				); err != nil {
					return err
				}
			}
			if err := e.prefillLinear(&lw.OutProj, e.dPrefillGDNOut, e.dPrefillMixOut, M, false); err != nil {
				return err
			}
			linIdx++
		} else {
			if err := e.prefillNormProjection(&lw.QProj, lw.InputNorm, e.dPrefillQKV, M, false); err != nil {
				return err
			}
			if err := e.prefillLinearInput(&lw.KProj, e.dPrefillNormed, e.dPrefillK, M, true, &lw.QProj); err != nil {
				return err
			}
			if err := e.prefillLinearInput(&lw.VProj, e.dPrefillNormed, e.dPrefillV, M, true, &lw.KProj); err != nil {
				return err
			}
			for _, seg := range segs {
				qpS := e.dPrefillQKV.Slice(seg.offset*qProjOut, (seg.offset+seg.length)*qProjOut)
				kS := e.dPrefillK.Slice(seg.offset*kvDim, (seg.offset+seg.length)*kvDim)
				vS := e.dPrefillV.Slice(seg.offset*kvDim, (seg.offset+seg.length)*kvDim)
				qS := e.dPrefillQ.Slice(seg.offset*qDim, (seg.offset+seg.length)*qDim)
				gS := e.dPrefillGate.Slice(seg.offset*qDim, (seg.offset+seg.length)*qDim)
				aoS := e.dPrefillAttn.Slice(seg.offset*qDim, (seg.offset+seg.length)*qDim)
				if err := e.k.attnQKNormRoPEKVPref.Grid(uint32(c.NumAttentionHeads+c.NumKeyValueHeads), uint32(seg.length), 1).Block(256, 1, 1).On(e.stream).Launch(
					qpS.Ptr(), kS.Ptr(), vS.Ptr(),
					lw.QNorm.Ptr(), lw.KNorm.Ptr(),
					qS.Ptr(), gS.Ptr(),
					e.dKCache.Ptr(), e.dVCache.Ptr(),
					seg.slot, int32(seg.startPos),
					int32(c.NumAttentionHeads), int32(c.NumKeyValueHeads),
					int32(numFull), int32(fullIdx), int32(e.opts.MaxSeqLen),
					int32(rotDim), float32(c.RopeTheta), c.RMSNormEps,
				); err != nil {
					return err
				}
				if err := e.k.attnCausalPrefillGated.Grid(uint32(c.NumAttentionHeads), uint32(seg.length), 1).Block(256, 1, 1).On(e.stream).Launch(
					qS.Ptr(), gS.Ptr(),
					e.dKCache.Ptr(), e.dVCache.Ptr(),
					aoS.Ptr(),
					seg.slot, int32(seg.startPos),
					int32(c.NumAttentionHeads), int32(c.NumKeyValueHeads),
					int32(numFull), int32(fullIdx), int32(e.opts.MaxSeqLen),
				); err != nil {
					return err
				}
			}
			if err := e.prefillLinear(&lw.OProj, e.dPrefillAttn, e.dPrefillMixOut, M, false); err != nil {
				return err
			}
			fullIdx++
		}

		totalH := M * h

		if err := e.prefillNormProjection(&lw.GateProj, lw.PostNorm, e.dPrefillGateM, M, true); err != nil {
			return err
		}
		if err := e.prefillLinearInput(&lw.UpProj, e.dPrefillNormed, e.dPrefillUpM, M, true, &lw.GateProj); err != nil {
			return err
		}
		if e.opts.PrefillFP8Fuse && M == panelPrefillTokens && e.usesPrefillFP8(&lw.DownProj, M) {
			if err := e.prefillSwiGLUFP8(&lw.DownProj, e.dPrefillGateM, e.dPrefillUpM, e.dPrefillMixOut, M); err != nil {
				return err
			}
		} else {
			if err := e.launchSwiGLU(e.dPrefillGateM, e.dPrefillUpM, M*c.IntermediateSize); err != nil {
				return err
			}
			if err := e.prefillLinear(&lw.DownProj, e.dPrefillGateM, e.dPrefillMixOut, M, false); err != nil {
				return err
			}
		}
		if lw.MoE != nil {
			if err := e.combineMoE(lw.MoE, e.dPrefillNormed, e.dPrefillMixOut, M, true); err != nil {
				return err
			}
		}
		if err := e.k.residualAdd.Grid(uint32((totalH+255)/256), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
			e.dPrefillHidden.Ptr(), e.dPrefillMixOut.Ptr(), int32(totalH),
		); err != nil {
			return err
		}
	}
	return nil
}

// PrefillBatch resets each slot in slots and prefills all prompts together in
// packed cublasLt Tensor-Core GEMMs (reading weights once across all prompts
// whose combined length fits in maxPrefillChunk), returning the first predicted
// next token for each slot.
func (e *Engine) PrefillBatch(slots []int32, prompts [][]int32) ([]int32, error) {
	if len(slots) != len(prompts) || len(slots) == 0 || len(slots) > e.opts.MaxBatch {
		return nil, fmt.Errorf("qwen35: invalid PrefillBatch len slots=%d prompts=%d", len(slots), len(prompts))
	}
	if e.quantKV != nil {
		return e.prefillQuantizedBatch(slots, prompts)
	}
	if e.opts.ExactReplay {
		return e.prefillExactBatch(slots, prompts)
	}
	if e.opts.BatchInvariant {
		if err := e.validateBatchPrompts(slots, prompts); err != nil {
			return nil, err
		}
	}
	if len(slots) == 1 {
		tok, _, err := e.Prefill(slots[0], prompts[0], false)
		if err != nil {
			return nil, err
		}
		return []int32{tok}, nil
	}

	// Check if all prompts fit together in a single packed maxPrefillChunk pass.
	totalM := 0
	for _, p := range prompts {
		if len(p) == 0 {
			return nil, fmt.Errorf("qwen35: empty prompt in PrefillBatch")
		}
		totalM += len(p)
	}
	if totalM > maxPrefillChunk {
		// Fallback: pack greedily or run Prefill per slot when prompts are huge.
		out := make([]int32, len(slots))
		for i := range slots {
			tok, _, err := e.Prefill(slots[i], prompts[i], false)
			if err != nil {
				return nil, err
			}
			out[i] = tok
		}
		return out, nil
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	allTokens := make([]int32, 0, totalM)
	segs := make([]prefillSeg, len(slots))
	for i, slot := range slots {
		if len(prompts[i]) > e.opts.MaxSeqLen {
			return nil, fmt.Errorf("qwen35: prompt len %d exceeds max_seq %d", len(prompts[i]), e.opts.MaxSeqLen)
		}
		if err := e.resetSlotLocked(slot); err != nil {
			return nil, err
		}
		segs[i] = prefillSeg{
			slot:     slot,
			offset:   len(allTokens),
			length:   len(prompts[i]),
			startPos: 0,
		}
		allTokens = append(allTokens, prompts[i]...)
	}

	if err := e.runPrefillSegmentsLocked(allTokens, segs); err != nil {
		return nil, err
	}

	// Copy each slot's final prompt token hidden state into dHidden[0..K-1],
	// then run FinalNorm + LMHead + argmax in a single batched step!
	h := e.cfg.HiddenSize
	k := len(slots)
	for i, seg := range segs {
		lastIdx := seg.offset + seg.length - 1
		src := e.dPrefillHidden.Slice(lastIdx*h, (lastIdx+1)*h)
		dst := e.dHidden.Slice(i*h, (i+1)*h)
		if err := dst.CopyDeviceToDeviceAsync(src, e.stream); err != nil {
			return nil, err
		}
	}
	if err := e.k.rmsnormGemma.Grid(uint32(k), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		e.dHidden.Ptr(), e.weights.FinalNorm.Ptr(), e.dNormed.Ptr(),
		int32(h), e.cfg.RMSNormEps,
	); err != nil {
		return nil, err
	}
	if e.opts.BatchInvariant {
		if err := e.launchDecodeLMHead(k); err != nil {
			return nil, err
		}
	} else if err := e.launchLinear(&e.weights.LMHead, e.dNormed, e.dLogits, k, false); err != nil {
		return nil, err
	}
	if err := e.k.argmax.Grid(uint32(k), 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		e.dLogits.Ptr(), e.dOutTokens.Ptr(), int32(e.cfg.VocabSize),
	); err != nil {
		return nil, err
	}

	outToks := make([]int32, k)
	if err := e.dOutTokens.Slice(0, k).CopyToHostAsync(outToks, e.stream); err != nil {
		return nil, err
	}
	if err := e.stream.Synchronize(context.Background()); err != nil {
		return nil, err
	}
	return outToks, nil
}

// Prefill resets slot and runs promptTokens using chunked cublasLt Tensor-Core
// GEMMs (M <= maxPrefillChunk) and fused multi-token Gated DeltaNet / causal
// attention kernels, returning the predicted next token after the final prompt
// token (and optionally its logits).
func (e *Engine) Prefill(slot int32, promptTokens []int32, wantLogits bool) (int32, []float32, error) {
	if e.opts.BatchInvariant {
		if err := e.validateExactPrompt(slot, promptTokens); err != nil {
			return 0, nil, err
		}
	}
	if e.opts.ExactReplay || e.quantKV != nil {
		e.mu.Lock()
		defer e.mu.Unlock()
		if err := e.validateExactPrompt(slot, promptTokens); err != nil {
			return 0, nil, err
		}
		return e.prefillExactLocked(slot, promptTokens, wantLogits)
	}
	if len(promptTokens) == 0 {
		return 0, nil, fmt.Errorf("qwen35: empty prompt")
	}
	if e.mtp != nil && len(promptTokens) == 1 {
		e.mu.Lock()
		defer e.mu.Unlock()
		if err := e.validateExactPrompt(slot, promptTokens); err != nil {
			return 0, nil, err
		}
		if err := e.resetSlotLocked(slot); err != nil {
			return 0, nil, err
		}
		toks, logits, err := e.forwardBatchRememberLocked(promptTokens, []int32{slot}, []int32{0}, wantLogits, e.mtp.previous)
		if err != nil {
			return 0, nil, err
		}
		e.mtp.next = 1
		if wantLogits {
			return toks[0], logits[0], nil
		}
		return toks[0], nil, nil
	}
	if len(promptTokens) == 1 {
		if err := e.ResetSlot(slot); err != nil {
			return 0, nil, err
		}
		nexts, lg, err := e.ForwardBatch(promptTokens, []int32{slot}, []int32{0}, wantLogits)
		if err != nil {
			return 0, nil, err
		}
		var logits []float32
		if wantLogits && len(lg) > 0 {
			logits = lg[0]
		}
		return nexts[0], logits, nil
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	if e.mtp != nil {
		if err := e.validateExactPrompt(slot, promptTokens); err != nil {
			return 0, nil, err
		}
	}
	if len(promptTokens) > e.opts.MaxSeqLen {
		return 0, nil, fmt.Errorf("qwen35: prompt len %d exceeds max_seq %d", len(promptTokens), e.opts.MaxSeqLen)
	}
	if err := e.resetSlotLocked(slot); err != nil {
		return 0, nil, err
	}

	lastChunkLen := 0
	for start := 0; start < len(promptTokens); start += maxPrefillChunk {
		end := start + maxPrefillChunk
		if end > len(promptTokens) {
			end = len(promptTokens)
		}
		chunk := promptTokens[start:end]
		if err := e.runPrefillSegmentsLocked(chunk, []prefillSeg{{
			slot:     slot,
			offset:   0,
			length:   len(chunk),
			startPos: start,
		}}); err != nil {
			return 0, nil, err
		}
		if e.mtp != nil {
			if err := e.seedMTPChunk(chunk, start); err != nil {
				return 0, nil, err
			}
		}
		lastChunkLen = len(chunk)
	}

	// Final Gemma-RMSNorm + lm_head + argmax on the last prompt token only (B=1).
	h := e.cfg.HiddenSize
	lastHidden := e.dPrefillHidden.Slice((lastChunkLen-1)*h, lastChunkLen*h)
	if err := e.k.rmsnormGemma.Grid(1, 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		lastHidden.Ptr(), e.weights.FinalNorm.Ptr(), e.dNormed.Ptr(),
		int32(h), e.cfg.RMSNormEps,
	); err != nil {
		return 0, nil, err
	}
	if e.opts.BatchInvariant {
		if err := e.launchDecodeLMHead(1); err != nil {
			return 0, nil, err
		}
	} else if err := e.launchLinearB1(&e.weights.LMHead, e.dNormed, e.dLogits); err != nil {
		return 0, nil, err
	}
	if err := e.k.argmax.Grid(1, 1, 1).Block(256, 1, 1).On(e.stream).Launch(
		e.dLogits.Ptr(), e.dOutTokens.Ptr(), int32(e.cfg.VocabSize),
	); err != nil {
		return 0, nil, err
	}

	outTok := make([]int32, 1)
	if err := e.dOutTokens.Slice(0, 1).CopyToHostAsync(outTok, e.stream); err != nil {
		return 0, nil, err
	}
	var logits []float32
	if wantLogits {
		logits = make([]float32, e.cfg.VocabSize)
		if err := e.dLogits.Slice(0, e.cfg.VocabSize).CopyToHostAsync(logits, e.stream); err != nil {
			return 0, nil, err
		}
	}
	if err := e.stream.Synchronize(context.Background()); err != nil {
		return 0, nil, err
	}
	if e.mtp != nil {
		e.mtp.next = int32(len(promptTokens))
	}
	return outTok[0], logits, nil
}
