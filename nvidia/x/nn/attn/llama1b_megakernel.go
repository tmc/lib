package attn

import (
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/x/compile/nvrtc"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/host/shape/rope"

	nnhostemu "github.com/tmc/lib/nvidia/x/nn/hostemu"
	nnspec "github.com/tmc/lib/nvidia/x/nn/spec"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/iket/ring"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

// RegionRMSNormQKV is the canonical IKET region name for the fused
// pre-attention RMSNorm + QKV projection stage in the Llama decode megakernel.
const RegionRMSNormQKV = "rmsnorm_qkv"

// Canonical cudaprofile / IKET event IDs for [LlamaDecodeMegakernelSource].
const (
	EventIDMegaRMSNormQKV uint16 = 1
	EventIDMegaRoPE       uint16 = 2
	EventIDMegaAttn       uint16 = 3
	EventIDMegaOProj      uint16 = 4
	EventIDMegaMLP        uint16 = 5
	EventIDMegaTokenDone  uint16 = 10
)

// Llama1BMaxVerifyM is the maximum number of tokens (M = K + 1, 1 pending
// token plus up to 7 draft tokens) verified in parallel per weight read by the
// persistent decode megakernel.
const Llama1BMaxVerifyM = 8

// DecodeWeightDType identifies the weight storage format of the decode
// megakernel. FP8 mode is strictly labelled "fp8" so benchmark records never
// compare 1-byte FP8 runs against 2-byte BF16 baselines.
type DecodeWeightDType string

const (
	WeightDTypeBF16 DecodeWeightDType = "bf16"
	WeightDTypeFP8  DecodeWeightDType = "fp8"
)

// BytesPerWeight returns the byte width of one projection weight element.
func (d DecodeWeightDType) BytesPerWeight() (int, error) {
	switch d {
	case "", WeightDTypeBF16:
		return 2, nil
	case WeightDTypeFP8:
		return 1, nil
	default:
		return 0, fmt.Errorf("cudalayer: unsupported weight dtype %q: %w", d, cuda.ErrUnsupported)
	}
}

// LlamaRoPEScaling configures Llama-3 smooth wavelength rotary frequency
// scaling. The factors are float64, as a checkpoint's config.json gives
// them: transformers divides by them in float64 before rounding to float32,
// so a factor rounded to float32 first can move a frequency by an ulp.
type LlamaRoPEScaling struct {
	Factor         float64
	LowFreqFactor  float64
	HighFreqFactor float64
	OrigMaxPos     int
}

// Enabled reports whether Llama-3 smooth wavelength scaling is active.
func (s LlamaRoPEScaling) Enabled() bool {
	return s.Factor > 0 && s.LowFreqFactor > 0 && s.HighFreqFactor > s.LowFreqFactor && s.OrigMaxPos > 0
}

// LlamaDecodeConfig specifies the model geometry, launch grid, and weight
// precision for the persistent Llama decode megakernel.
type LlamaDecodeConfig struct {
	HiddenSize        int
	IntermediateSize  int
	NumHiddenLayers   int
	NumAttentionHeads int
	NumKeyValueHeads  int
	HeadDim           int
	VocabSize         int
	MaxSeqLen         int
	PageSize          int
	RMSNormEps        float32
	RoPETheta         float32
	RoPEScaling       LlamaRoPEScaling
	TieWordEmbeddings bool
	WeightDType       DecodeWeightDType
	FP8Scale          float32
	GridCTAs          int

	// ThreadsPerCTA is the block width. Above 256 the kernel is
	// compiled with __launch_bounds__ of it, so the launch fits, but the
	// register cap that implies is below what the kernel uses, and it
	// spills.
	ThreadsPerCTA int

	// BarrierTimeout bounds each CTA's wait at a grid barrier, measured
	// on %globaltimer. A wait that outlives it aborts the step with an
	// [*AbortError] that matches [ErrBarrierTimeout], so a grid whose CTAs
	// are not all resident fails instead of hanging the device. Zero means
	// [DefaultBarrierTimeout].
	BarrierTimeout time.Duration

	// TileReadySync replaces grid-wide barriers with epoch-tagged tile-ready
	// handoffs aligned with nvidia/x/tile/mega/ready.cuh (release fence +
	// atomicMax/atomicAdd signal, acquire-poll with bounded spin-abort).
	// Asymmetric handoffs (out-of-SMEM RMSNorm broadcast and LM-head argmax
	// fan-in) avoid waiting on CTAs with no dependent work.
	TileReadySync bool

	// TileReadySysScope promotes tile-ready release/acquire fencing, the
	// acquire polls and the signal atomics from GPU scope (.gpu) to system
	// scope (.sys), for peers that may be outside the GPU. Requires
	// TileReadySync.
	TileReadySysScope bool

	// SpinLimit bounds acquire-poll iterations per wait before aborting with
	// an [*AbortError] matching [ErrSpinExhausted] ([mega.AbortSpinExhausted]).
	// When TileReadySync is true and SpinLimit is zero, [DefaultSpinLimit] is
	// used.
	SpinLimit uint64
}

// DefaultBarrierTimeout is the [LlamaDecodeConfig.BarrierTimeout] used
// when none is set. A step's longest phase takes milliseconds alone, and
// tens of milliseconds while a co-running kernel holds SMs until it is
// told to yield, so a second leaves room for both.
const DefaultBarrierTimeout = time.Second

// DefaultSpinLimit is the default poll-iteration bound used when
// [LlamaDecodeConfig.TileReadySync] is enabled and [LlamaDecodeConfig.SpinLimit]
// is zero.
const DefaultSpinLimit uint64 = 1 << 24

// Llama32_1BConfig returns the canonical configuration for
// unsloth/Llama-3.2-1B-Instruct (rev 5a8abab4a5d6f164389b1079fb721cfab8d7126c).
func Llama32_1BConfig() LlamaDecodeConfig {
	return LlamaDecodeConfig{
		HiddenSize:        2048,
		IntermediateSize:  8192,
		NumHiddenLayers:   16,
		NumAttentionHeads: 32,
		NumKeyValueHeads:  8,
		HeadDim:           64,
		VocabSize:         128256,
		MaxSeqLen:         4096,
		PageSize:          16,
		RMSNormEps:        1e-5,
		RoPETheta:         500000.0,
		RoPEScaling: LlamaRoPEScaling{
			Factor:         32.0,
			LowFreqFactor:  1.0,
			HighFreqFactor: 4.0,
			OrigMaxPos:     8192,
		},
		TieWordEmbeddings: true,
		WeightDType:       WeightDTypeBF16,
		FP8Scale:          1.0,
		GridCTAs:          48,
		ThreadsPerCTA:     256,
	}
}

// Validate checks all model and launch invariants.
func (c LlamaDecodeConfig) Validate() error {
	if c.HiddenSize <= 0 || c.IntermediateSize <= 0 || c.NumHiddenLayers <= 0 {
		return fmt.Errorf("%w: non-positive model dimensions", ErrInvalidConfig)
	}
	if c.HiddenSize%16 != 0 || c.IntermediateSize%16 != 0 {
		return fmt.Errorf("%w: hidden_size=%d and intermediate_size=%d must be multiples of 16", ErrInvalidConfig, c.HiddenSize, c.IntermediateSize)
	}
	if c.NumAttentionHeads <= 0 || c.NumKeyValueHeads <= 0 || c.NumAttentionHeads%c.NumKeyValueHeads != 0 {
		return fmt.Errorf("%w: invalid GQA head counts q=%d kv=%d", ErrInvalidConfig, c.NumAttentionHeads, c.NumKeyValueHeads)
	}
	if c.HeadDim <= 0 || c.HeadDim%2 != 0 || c.HeadDim > 128 {
		return fmt.Errorf("%w: head_dim=%d must be even and in [2, 128]", ErrInvalidConfig, c.HeadDim)
	}
	if c.VocabSize <= 0 || c.MaxSeqLen <= 0 {
		return fmt.Errorf("%w: non-positive vocab_size=%d or max_seq_len=%d", ErrInvalidConfig, c.VocabSize, c.MaxSeqLen)
	}
	if !(c.RMSNormEps > 0) || math.IsNaN(float64(c.RMSNormEps)) || math.IsInf(float64(c.RMSNormEps), 0) {
		return fmt.Errorf("%w: invalid rms_norm_eps=%v", ErrInvalidConfig, c.RMSNormEps)
	}
	if !(c.RoPETheta > 0) || math.IsNaN(float64(c.RoPETheta)) || math.IsInf(float64(c.RoPETheta), 0) {
		return fmt.Errorf("%w: invalid rope_theta=%v", ErrInvalidConfig, c.RoPETheta)
	}
	if _, err := c.WeightDType.BytesPerWeight(); err != nil {
		return err
	}
	if c.ThreadsPerCTA != 0 {
		if c.ThreadsPerCTA < 32 || c.ThreadsPerCTA > 1024 || c.ThreadsPerCTA%32 != 0 || c.ThreadsPerCTA&(c.ThreadsPerCTA-1) != 0 {
			return fmt.Errorf("%w: threads_per_cta=%d must be a power-of-two multiple of 32 in [32, 1024]", ErrInvalidConfig, c.ThreadsPerCTA)
		}
	}
	if c.GridCTAs < 0 || c.GridCTAs > 256 {
		return fmt.Errorf("%w: grid_ctas=%d outside [0, 256]", ErrInvalidConfig, c.GridCTAs)
	}
	if c.BarrierTimeout < 0 {
		return fmt.Errorf("%w: negative barrier timeout %v", ErrInvalidConfig, c.BarrierTimeout)
	}
	if c.TileReadySysScope && !c.TileReadySync {
		return fmt.Errorf("%w: tile_ready_sys_scope requires tile_ready_sync", ErrInvalidConfig)
	}
	return nil
}

const megaTileReadySlotCount = 9

func (c LlamaDecodeConfig) barSlotWords() int {
	if c.TileReadySync {
		return megaTileReadySlotCount
	}
	return 1
}

func (c LlamaDecodeConfig) effectiveSpinLimit() uint64 {
	if c.SpinLimit > 0 {
		return c.SpinLimit
	}
	if c.TileReadySync {
		return DefaultSpinLimit
	}
	return 0
}

func (c LlamaDecodeConfig) withDefaults() LlamaDecodeConfig {
	if c.WeightDType == "" {
		c.WeightDType = WeightDTypeBF16
	}
	if c.FP8Scale <= 0 {
		c.FP8Scale = 1.0
	}
	if c.PageSize <= 0 {
		c.PageSize = 16
	}
	if c.GridCTAs <= 0 {
		c.GridCTAs = 1
	}
	if c.ThreadsPerCTA <= 0 {
		c.ThreadsPerCTA = 128
	}
	if c.BarrierTimeout == 0 {
		c.BarrierTimeout = DefaultBarrierTimeout
	}
	return c
}

// DecodeRoofline summarizes the exact HBM byte traffic and theoretical
// bandwidth ceiling for a single decode or M-token speculative verification step.
type DecodeRoofline struct {
	WeightDType              DecodeWeightDType
	VerifyM                  int
	SeqLen                   int
	LayerWeightBytes         int64
	AllLayersWeightBytes     int64
	LMHeadWeightBytes        int64
	FinalNormBytes           int64
	TotalWeightBytes         int64
	KVCacheBytes             int64
	TotalHBMBytes            int64
	HBMBandwidthGBps         float64
	StepRooflineMs           float64
	SingleTokenTPOTMs        float64
	SingleTokenTokPerSec     float64
	VerifyEffectiveTPOTMs    float64
	VerifyEffectiveTokPerSec float64
}

// Roofline computes the exact HBM weight + KV-cache byte traffic and theoretical
// latency ceiling at sequence length seqLen and verification batch verifyM
// (M = K + 1) for a measured streaming-read HBM bandwidth in GB/s (10^9 B/s).
func (c LlamaDecodeConfig) Roofline(seqLen, verifyM int, hbmBandwidthGBps float64) (DecodeRoofline, error) {
	if err := c.Validate(); err != nil {
		return DecodeRoofline{}, err
	}
	if seqLen <= 0 || seqLen > c.MaxSeqLen {
		return DecodeRoofline{}, fmt.Errorf("%w: seqLen=%d outside [1, %d]", ErrInvalidConfig, seqLen, c.MaxSeqLen)
	}
	if verifyM <= 0 || verifyM > Llama1BMaxVerifyM {
		return DecodeRoofline{}, fmt.Errorf("%w: verifyM=%d outside [1, %d]", ErrInvalidConfig, verifyM, Llama1BMaxVerifyM)
	}
	if !(hbmBandwidthGBps > 0) || math.IsNaN(hbmBandwidthGBps) || math.IsInf(hbmBandwidthGBps, 0) {
		return DecodeRoofline{}, fmt.Errorf("%w: invalid hbmBandwidthGBps=%v", ErrInvalidConfig, hbmBandwidthGBps)
	}
	wBytes, err := c.WeightDType.BytesPerWeight()
	if err != nil {
		return DecodeRoofline{}, err
	}
	dtype := c.WeightDType
	if dtype == "" {
		dtype = WeightDTypeBF16
	}

	h := int64(c.HiddenSize)
	inter := int64(c.IntermediateSize)
	qDim := int64(c.NumAttentionHeads * c.HeadDim)
	kvDim := int64(c.NumKeyValueHeads * c.HeadDim)
	wb := int64(wBytes)
	const normElemBytes = 2 // bf16 norm weights in safetensors

	// Per-layer projections: wq (qDim*h) + wk (kvDim*h) + wv (kvDim*h) + wo (h*qDim)
	// + wgate (inter*h) + wup (inter*h) + wdown (h*inter), plus 2 RMSNorm vectors.
	layerProjElems := (qDim + 2*kvDim + qDim + 3*inter) * h
	layerNormBytes := 2 * h * normElemBytes
	layerWeightBytes := layerProjElems*wb + layerNormBytes
	allLayersBytes := int64(c.NumHiddenLayers) * layerWeightBytes
	lmHeadBytes := int64(c.VocabSize) * h * wb
	finalNormBytes := h * normElemBytes
	totalWeightBytes := allLayersBytes + lmHeadBytes + finalNormBytes

	// KV cache read per step at context length seqLen (2 bytes per bf16 K/V element).
	kvCacheBytes := int64(c.NumHiddenLayers) * 2 * kvDim * 2 * int64(seqLen)
	totalHBMBytes := totalWeightBytes + kvCacheBytes

	stepSec := float64(totalHBMBytes) / (hbmBandwidthGBps * 1e9)
	stepMs := stepSec * 1e3
	singleTokPerSec := 1.0 / stepSec
	verifyTPOTMs := stepMs / float64(verifyM)
	verifyTokPerSec := float64(verifyM) / stepSec

	return DecodeRoofline{
		WeightDType:              dtype,
		VerifyM:                  verifyM,
		SeqLen:                   seqLen,
		LayerWeightBytes:         layerWeightBytes,
		AllLayersWeightBytes:     allLayersBytes,
		LMHeadWeightBytes:        lmHeadBytes,
		FinalNormBytes:           finalNormBytes,
		TotalWeightBytes:         totalWeightBytes,
		KVCacheBytes:             kvCacheBytes,
		TotalHBMBytes:            totalHBMBytes,
		HBMBandwidthGBps:         hbmBandwidthGBps,
		StepRooflineMs:           stepMs,
		SingleTokenTPOTMs:        stepMs,
		SingleTokenTokPerSec:     singleTokPerSec,
		VerifyEffectiveTPOTMs:    verifyTPOTMs,
		VerifyEffectiveTokPerSec: verifyTokPerSec,
	}, nil
}

// LlamaMegakernelIKETRegions returns the five ordered causal stage regions of
// the fused Llama decode megakernel (rmsnorm_qkv -> rope -> attn -> o_proj -> mlp).
func LlamaMegakernelIKETRegions() []string {
	return []string{
		RegionRMSNormQKV,
		RegionRoPE,
		RegionAttn,
		RegionOProj,
		RegionMLP,
	}
}

// LlamaMegakernelIKETEventNames returns the event-ID-to-name mapping for the
// five fused megakernel stage regions and the token_done marker.
func LlamaMegakernelIKETEventNames() map[uint16]string {
	return map[uint16]string{
		EventIDMegaRMSNormQKV: RegionRMSNormQKV,
		EventIDMegaRoPE:       RegionRoPE,
		EventIDMegaAttn:       RegionAttn,
		EventIDMegaOProj:      RegionOProj,
		EventIDMegaMLP:        RegionMLP,
		EventIDMegaTokenDone:  MarkerTokenDone,
	}
}

// LlamaMegakernelIKETDAG constructs the five-stage causal dependency DAG
// (rmsnorm_qkv -> rope -> attn -> o_proj -> mlp) for the fused Llama decode
// megakernel.
func LlamaMegakernelIKETDAG() (*iket.DAG, error) {
	dag, err := iket.NewDAG("llama1b_decode_megakernel")
	if err != nil {
		return nil, err
	}
	edges := [][4]string{
		{RegionRMSNormQKV, RegionRoPE, "qkv_raw", "grid_sync"},
		{RegionRoPE, RegionAttn, "qk_rot_kv", "grid_sync"},
		{RegionAttn, RegionOProj, "attn_out", "grid_sync"},
		{RegionOProj, RegionMLP, "attn_resid", "grid_sync"},
	}
	for _, e := range edges {
		if err := dag.AddEdge(e[0], e[1], e[2], e[3]); err != nil {
			return nil, err
		}
	}
	return dag, nil
}

// EncodeBF16RNE converts a float32 to round-to-nearest-even bfloat16 bits.
func EncodeBF16RNE(f float32) uint16 {
	u := math.Float32bits(f)
	if u&0x7f800000 == 0x7f800000 && u&0x007fffff != 0 {
		return uint16((u >> 16) | 0x0040)
	}
	round := uint32(0x7fff) + ((u >> 16) & 1)
	return uint16((u + round) >> 16)
}

// DecodeBF16 widens a bfloat16 bit pattern to float32.
func DecodeBF16(b uint16) float32 {
	return math.Float32frombits(uint32(b) << 16)
}

// DecodeFP8E4M3 widens an FP8 E4M3FN byte to float32 using the exact device
// bit-manipulation schedule.
func DecodeFP8E4M3(b uint8) float32 {
	sign := uint32(b>>7) & 1
	exp := uint32(b>>3) & 0x0f
	mant := uint32(b) & 0x07
	if exp == 0 {
		if mant == 0 {
			return math.Float32frombits(sign << 31)
		}
		v := float32(mant) * (1.0 / 512.0)
		if sign != 0 {
			return -v
		}
		return v
	}
	if exp == 15 && mant == 7 {
		return float32(math.NaN())
	}
	u32 := (sign << 31) | ((exp + 120) << 23) | (mant << 20)
	return math.Float32frombits(u32)
}

// EncodeFP8E4M3 quantizes a float32 to the nearest FP8 E4M3FN byte.
func EncodeFP8E4M3(f float32) uint8 {
	if math.IsNaN(float64(f)) {
		return 0x7f
	}
	sign := uint8(0)
	if math.Signbit(float64(f)) {
		sign = 0x80
		f = -f
	}
	if f == 0 {
		return sign
	}
	if f >= 448.0 {
		return sign | 0x7e // max finite E4M3FN = 448.0 (exp=15, mant=6)
	}
	bestCode := uint8(0)
	bestDiff := float32(math.MaxFloat32)
	for code := uint8(0); code < 0x7f; code++ {
		cand := DecodeFP8E4M3(code)
		diff := float32(math.Abs(float64(f - cand)))
		if diff < bestDiff {
			bestDiff = diff
			bestCode = code
		}
	}
	return sign | bestCode
}

const llamaDecodeMegakernelTemplate = `#include "cudaprofile.cuh"
#include "iket.cuh"

#define MEGA_WARP_SIZE 32
#define MEGA_FULL_MASK 0xffffffffu
#define MEGA_MAX_M 8

__device__ __forceinline__ float mega_bf16_to_f32(unsigned short b) {
    return __uint_as_float(((unsigned int)b) << 16);
}

__device__ __forceinline__ float2 mega_bf16_pair_to_f32(unsigned int u) {
    float lo = __uint_as_float(u << 16);
    float hi = __uint_as_float(u & 0xffff0000u);
    return make_float2(lo, hi);
}

__device__ __forceinline__ float mega_fp8_e4m3_to_f32(unsigned int u) {
    unsigned int sign = (u & 0x80u) << 24;
    unsigned int em = u & 0x7fu;
    float norm = __uint_as_float(sign | ((em + 960u) << 20));
    float sub = (float)em * (1.0f / 512.0f);
    sub = (sign != 0u) ? -sub : sub;
    return ((u & 0x78u) == 0u) ? sub : norm;
}

__device__ __forceinline__ float mega_load_weight(const void* __restrict__ w_base, size_t idx, int w_dtype, float fp8_scale) {
#if MEGA_W_DTYPE == 1
    (void)w_dtype;
    const unsigned char* p8 = reinterpret_cast<const unsigned char*>(w_base);
    unsigned int u = (unsigned int)p8[idx];
    if ((u & 0x7fu) == 0x7fu) return __uint_as_float(0x7fffffffu);
    return mega_fp8_e4m3_to_f32(u) * fp8_scale;
#else
    (void)w_dtype;
    (void)fp8_scale;
    const unsigned short* p16 = reinterpret_cast<const unsigned short*>(w_base);
    return mega_bf16_to_f32(p16[idx]);
#endif
}

__device__ __forceinline__ uint4 mega_ld_cs_u4(const uint4* p) {
#if defined(__CUDA_ARCH__)
    return __ldcs(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ uint2 mega_ld_cs_u2(const uint2* p) {
#if defined(__CUDA_ARCH__)
    return __ldcs(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ float mega_ld_cg(const float* p) {
#if defined(__CUDA_ARCH__)
    return __ldcg(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ float2 mega_ld_cg2(const float2* p) {
#if defined(__CUDA_ARCH__)
    return __ldcg(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ float4 mega_ld_cg4(const float4* p) {
#if defined(__CUDA_ARCH__)
    return __ldcg(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ void mega_st_cg(float* p, float v) {
#if defined(__CUDA_ARCH__)
    __stcg(p, v);
#else
    *p = v;
#endif
}

__device__ __forceinline__ int mega_ld_cg_i32(const int* p) {
#if defined(__CUDA_ARCH__)
    return __ldcg(p);
#else
    return *p;
#endif
}

__device__ __forceinline__ void mega_st_cg_i32(int* p, int v) {
#if defined(__CUDA_ARCH__)
    __stcg(p, v);
#else
    *p = v;
#endif
}

__device__ __forceinline__ float mega_warp_sum(float val) {
    #pragma unroll
    for (int offset = MEGA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(MEGA_FULL_MASK, val, offset);
    }
    return val;
}

__device__ __forceinline__ float mega_warp_allreduce_sum(float val) {
    #pragma unroll
    for (int offset = MEGA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(MEGA_FULL_MASK, val, offset);
    }
    return val;
}

// MEGA_WHERE names a barrier for the abort word's second half: its site,
// one of the megaBarrierSites on the host, plus one, and the layer.
#define MEGA_WHERE(site, layer) ((((unsigned int)(layer)) << 8) | ((unsigned int)(site) + 1u))

#define MEGA_SLOT_GRID    0
#define MEGA_SLOT_RMSNORM 1
#define MEGA_SLOT_QKV     2
#define MEGA_SLOT_ROPE    3
#define MEGA_SLOT_ATTN    4
#define MEGA_SLOT_OPROJ   5
#define MEGA_SLOT_GATE_UP 6
#define MEGA_SLOT_DOWN    7
#define MEGA_SLOT_LM_HEAD 8

template <bool SYS = false>
__device__ __forceinline__ void mega_tile_fence_release() {
#if defined(CUDAHOSTEMU)
    std::atomic_thread_fence(std::memory_order_release);
#elif __CUDA_ARCH__ >= 700
    if (SYS) {
        asm volatile("fence.acq_rel.sys;" ::: "memory");
    } else {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
#else
    if (SYS) {
        __threadfence_system();
    } else {
        __threadfence();
    }
#endif
}

template <bool SYS = false>
__device__ __forceinline__ void mega_tile_fence_acquire() {
#if defined(CUDAHOSTEMU)
    std::atomic_thread_fence(std::memory_order_acquire);
#elif __CUDA_ARCH__ >= 700
    if (SYS) {
        asm volatile("fence.acq_rel.sys;" ::: "memory");
    } else {
        asm volatile("fence.acq_rel.gpu;" ::: "memory");
    }
#else
    if (SYS) {
        __threadfence_system();
    } else {
        __threadfence();
    }
#endif
}

// mega_tile_signal publishes n producer arrivals to epoch-tagged counter *slot
// ((epoch << 32) | count), matching nvidia/x/tile/mega/ready.cuh semantics:
// CTA barrier, release fence at GPU or SYS scope, atomicMax to advance the
// epoch without a reset, and atomicAdd to publish n arrivals. The atomics
// take the fence's scope: with SYS, a peer outside the GPU polls the slot,
// and a .gpu atomic would not synchronize with it.
template <bool SYS = false>
__device__ __forceinline__ void mega_tile_signal(
    unsigned long long* slot,
    unsigned int epoch,
    unsigned int n
) {
    __syncthreads();
    if (threadIdx.x == 0u) {
#if defined(CUDAHOSTEMU)
        eg_emu_ready_signal(slot, epoch, n);
#else
        mega_tile_fence_release<SYS>();
        if (SYS) {
            atomicMax_system(slot, (unsigned long long)epoch << 32);
            atomicAdd_system(slot, (unsigned long long)n);
        } else {
            atomicMax(slot, (unsigned long long)epoch << 32);
            atomicAdd(slot, (unsigned long long)n);
        }
#endif
    }
}

// mega_tile_wait waits until epoch-tagged counter *slot reaches at least
// (epoch << 32) | count, polling with acquire loads (ld.acquire.gpu/sys.global.u64)
// bounded by both MEGA_SYNC_BUDGET_NS (STEPDESC_ABORT_DEADLINE) and
// MEGA_SPIN_LIMIT (STEPDESC_ABORT_SPIN_EXHAUSTED). Returns 0 on success, or
// nonzero in every thread of the CTA when thread 0's wait aborted; the
// cause is in the abort record. On a device the outcome reaches the other
// threads through the barrier itself (bar.red.or.pred), not shared memory.
template <bool SYS = false>
__device__ __forceinline__ unsigned int mega_tile_wait(
    unsigned long long* slot,
    unsigned int epoch,
    unsigned int count,
    unsigned int* abort,
    unsigned int where
) {
    unsigned int c = 0u;
    if (threadIdx.x == 0u) {
        if (count > 0u) {
            if (abort != nullptr && eg_load_abort(abort) == 0u) {
                *(volatile unsigned int*)(abort + 4u + blockIdx.x) = epoch;
            }
            const unsigned long long want = ((unsigned long long)epoch << 32) | (unsigned long long)count;
            c = eg_wait_ge<SYS>(slot, want, eg_now_ns() + MEGA_SYNC_BUDGET_NS, abort, MEGA_SPIN_LIMIT);
            if (c == 0u && abort != nullptr) {
                c = eg_load_abort(abort);
            }
            if (c == 0u) {
                mega_tile_fence_acquire<SYS>();
#if defined(CUDAHOSTEMU)
                eg_emu_ready_wait(slot, epoch, count);
#endif
            } else if (abort != nullptr && atomicCAS(abort + 1, 0u, where) == 0u) {
                const unsigned long long cur = eg_load_acquire_u64<SYS>(slot);
                abort[2] = epoch;
                abort[3] = (unsigned int)(cur >> 32) == epoch ? (unsigned int)cur : 0u;
            }
        }
    }
#if defined(CUDAHOSTEMU)
    STEPWAIT_SHARED(unsigned int, s_tile_cause);
    if (threadIdx.x == 0u) {
        s_tile_cause[0] = c;
    }
    __syncthreads();
    return s_tile_cause[0];
#else
    return __syncthreads_or(c != 0u) ? 1u : 0u;
#endif
}

// mega_tile_handoff performs an all-CTA epoch-tagged tile handoff on *slot:
// each CTA signals 1 arrival and waits for gridDim.x arrivals with bounded
// spin-abort.
template <bool SYS = false>
__device__ __forceinline__ unsigned int mega_tile_handoff(
    unsigned long long* slot,
    unsigned int epoch,
    unsigned int* abort,
    unsigned int where
) {
    mega_tile_signal<SYS>(slot, epoch, 1u);
    return mega_tile_wait<SYS>(slot, epoch, gridDim.x, abort, where);
}

// mega_grid_sync is a grid-wide barrier: eg_grid_barrier on bar_slot with
// the CTA's next epoch, which *s_epoch counts from zero in each launch, so
// the host must zero bar_slot before every launch. It waits at most
// MEGA_SYNC_BUDGET_NS, which the host defines from the config's barrier
// timeout, and returns, alike in every thread of the CTA, zero or the
// cause the grid must stop for, which abort[0] then holds.
//
// abort is also the record the host reads after a stop: until a cause is
// raised, each CTA stores the epoch of the barrier it reaches into
// abort[4 + blockIdx.x] before arriving, and the first CTA to see a cause
// stores where into abort[1], the barrier's epoch into abort[2], and how
// many CTAs had arrived at it into abort[3]. A CTA at epoch zero had
// reached no barrier when the grid stopped: it was not resident, or had
// not yet started.
__device__ __forceinline__ unsigned int mega_grid_sync(
    unsigned long long* bar_slot,
    unsigned int* abort,
    unsigned int* s_epoch,
    unsigned int where
) {
    __threadfence();
    const unsigned int epoch = *s_epoch + 1u;
    if (threadIdx.x == 0u && *(volatile unsigned int*)abort == 0u) {
        *(volatile unsigned int*)(abort + 4u + blockIdx.x) = epoch;
    }
    const unsigned int c = eg_grid_barrier(bar_slot, epoch, eg_now_ns() + MEGA_SYNC_BUDGET_NS, abort, MEGA_SPIN_LIMIT);
    if (threadIdx.x == 0u) {
        *s_epoch = epoch;
        if (c != 0u && atomicCAS(abort + 1, 0u, where) == 0u) {
            const unsigned long long slot = *(volatile unsigned long long*)bar_slot;
            abort[2] = epoch;
            abort[3] = (unsigned int)(slot >> 32) == epoch ? (unsigned int)slot : 0u;
        }
    }
    // Orders the *s_epoch store before every thread's read in the next
    // call. A variant that kept *s_epoch in thread 0 alone and dropped
    // this barrier ran 2%% slower on GB10: NVRTC then scheduled the QKV
    // weight loop with one load in flight instead of two.
    __syncthreads();
    return c;
}

// mega_rope_inv_freq holds the HEAD_DIM/2 rotary inverse frequencies,
// computed on the host by package rope with the config's rope scaling.
%s

#define MEGA_SMEM_FLOATS 8192

__device__ __forceinline__ const float* mega_rmsnorm_to_smem(
    const float* x_in,
    const float* __restrict__ norm_w,
    float* norm_out_global,
    float* s_x,
    float* s_warp,
    int num_tokens,
    int dim,
    float eps,
    unsigned long long* bar_slot,
    unsigned int* abort,
    unsigned int* s_bar_phase,
    unsigned int where,
    unsigned int norm_epoch,
    bool* out_in_smem
) {
    int tid = threadIdx.x;
    int lane = tid & 31;
    int wid = tid >> 5;
    int num_warps = blockDim.x >> 5;
    bool fit_smem = (num_tokens * dim <= MEGA_SMEM_FLOATS);

    if (fit_smem || blockIdx.x == 0u) {
        for (int m = 0; m < num_tokens; ++m) {
            const float* xm = x_in + (size_t)m * (size_t)dim;
            float* ym_global = norm_out_global + (size_t)m * (size_t)dim;
            float* ym_smem   = s_x + (size_t)m * (size_t)dim;
            float sq = 0.0f;
            for (int i = tid; i < dim; i += blockDim.x) {
                float v = mega_ld_cg(xm + i);
                sq += v * v;
            }
            sq = mega_warp_sum(sq);
            if (lane == 0) s_warp[wid] = sq;
            __syncthreads();
            float block_sq = (tid < num_warps) ? s_warp[lane] : 0.0f;
            if (wid == 0) block_sq = mega_warp_sum(block_sq);
            if (tid == 0) s_warp[0] = rsqrtf(block_sq / (float)dim + eps);
            __syncthreads();
            float inv_rms = s_warp[0];
            for (int i = tid; i < dim; i += blockDim.x) {
                float v = mega_ld_cg(xm + i);
                float out_v = v * inv_rms * norm_w[i];
                if (fit_smem) {
                    ym_smem[i] = out_v;
                } else {
                    mega_st_cg(ym_global + i, out_v);
                }
            }
            __syncthreads();
        }
    }
    if (!fit_smem) {
#if MEGA_TILE_READY_SYNC
        if (blockIdx.x == 0u) {
            mega_tile_signal<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_RMSNORM, norm_epoch, 1u);
        } else {
            if (mega_tile_wait<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_RMSNORM, norm_epoch, 1u, abort, where) != 0u) {
                return nullptr;
            }
        }
#else
        (void)norm_epoch;
        if (mega_grid_sync(bar_slot, abort, s_bar_phase, where) != 0u) {
            return nullptr;
        }
#endif
        *out_in_smem = false;
        return norm_out_global;
    }
    *out_in_smem = true;
    return s_x;
}

__device__ __forceinline__ const float* mega_stage_x_to_smem(
    const float* src_global,
    float* s_x,
    int total_elems,
    bool* out_in_smem
) {
    if (total_elems <= MEGA_SMEM_FLOATS) {
        for (int i = threadIdx.x; i < total_elems; i += blockDim.x) {
            s_x[i] = mega_ld_cg(src_global + i);
        }
        __syncthreads();
        *out_in_smem = true;
        return s_x;
    }
    *out_in_smem = false;
    return src_global;
}

__device__ __forceinline__ void mega_unpack_bf16x8(uint4 wb, float w[8]) {
    float2 p0 = mega_bf16_pair_to_f32(wb.x);
    float2 p1 = mega_bf16_pair_to_f32(wb.y);
    float2 p2 = mega_bf16_pair_to_f32(wb.z);
    float2 p3 = mega_bf16_pair_to_f32(wb.w);
    w[0] = p0.x; w[1] = p0.y;
    w[2] = p1.x; w[3] = p1.y;
    w[4] = p2.x; w[5] = p2.y;
    w[6] = p3.x; w[7] = p3.y;
}

__device__ __forceinline__ float mega_dot8(float4 x0, float4 x1, const float w[8]) {
    return x0.x * w[0] + x0.y * w[1] + x0.z * w[2] + x0.w * w[3]
         + x1.x * w[4] + x1.y * w[5] + x1.z * w[6] + x1.w * w[7];
}

__device__ __forceinline__ void mega_unpack_fp8x4(unsigned int u, float& f0, float& f1, float& f2, float& f3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    unsigned short lo = (unsigned short)(u & 0xffffu);
    unsigned short hi = (unsigned short)(u >> 16);
    asm("{\n\t"
        ".reg .b32 h01, h23;\n\t"
        ".reg .f16 a0, a1, a2, a3;\n\t"
        "cvt.rn.f16x2.e4m3x2 h01, %%4;\n\t"
        "cvt.rn.f16x2.e4m3x2 h23, %%5;\n\t"
        "mov.b32 {a0, a1}, h01;\n\t"
        "mov.b32 {a2, a3}, h23;\n\t"
        "cvt.f32.f16 %%0, a0;\n\t"
        "cvt.f32.f16 %%1, a1;\n\t"
        "cvt.f32.f16 %%2, a2;\n\t"
        "cvt.f32.f16 %%3, a3;\n\t"
        "}"
        : "=f"(f0), "=f"(f1), "=f"(f2), "=f"(f3)
        : "h"(lo), "h"(hi));
#else
    f0 = mega_fp8_e4m3_to_f32(u & 0xffu);
    f1 = mega_fp8_e4m3_to_f32((u >> 8) & 0xffu);
    f2 = mega_fp8_e4m3_to_f32((u >> 16) & 0xffu);
    f3 = mega_fp8_e4m3_to_f32((u >> 24) & 0xffu);
#endif
}

__device__ __forceinline__ void mega_unpack_fp8x16(uint4 wb, float w[16]) {
    mega_unpack_fp8x4(wb.x, w[0],  w[1],  w[2],  w[3]);
    mega_unpack_fp8x4(wb.y, w[4],  w[5],  w[6],  w[7]);
    mega_unpack_fp8x4(wb.z, w[8],  w[9],  w[10], w[11]);
    mega_unpack_fp8x4(wb.w, w[12], w[13], w[14], w[15]);
}

__device__ __forceinline__ float mega_dot16(float4 x0, float4 x1, float4 x2, float4 x3, const float w[16]) {
    return x0.x * w[0]  + x0.y * w[1]  + x0.z * w[2]  + x0.w * w[3]
         + x1.x * w[4]  + x1.y * w[5]  + x1.z * w[6]  + x1.w * w[7]
         + x2.x * w[8]  + x2.y * w[9]  + x2.z * w[10] + x2.w * w[11]
         + x3.x * w[12] + x3.y * w[13] + x3.z * w[14] + x3.w * w[15];
}

__device__ __forceinline__ void mega_warp_dot_m(
    const void* __restrict__ w_row_base,
    const float* x_in,
    bool x_in_smem,
    int cols,
    int num_tokens,
    int w_dtype,
    float fp8_scale,
    float partial[MEGA_MAX_M]
) {
    (void)w_dtype;
    int lane = threadIdx.x & 31;
    if (num_tokens == 1) {
        float acc0 = 0.0f;
#if MEGA_W_DTYPE == 0
        if ((cols & 7) == 0) {
            int vec8 = cols >> 3;
            const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row_base);
            const float4* x4_base = reinterpret_cast<const float4*>(x_in);
            #pragma unroll 4
            for (int idx = lane; idx < vec8; idx += MEGA_WARP_SIZE) {
                uint4 wb = mega_ld_cs_u4(w_u4 + idx);
                int xIdx = idx << 1;
                float4 x0 = x_in_smem ? x4_base[xIdx]     : mega_ld_cg4(x4_base + xIdx);
                float4 x1 = x_in_smem ? x4_base[xIdx + 1] : mega_ld_cg4(x4_base + xIdx + 1);
                float w[8];
                mega_unpack_bf16x8(wb, w);
                acc0 += mega_dot8(x0, x1, w);
            }
            partial[0] = mega_warp_sum(acc0);
            return;
        }
#else
        if ((cols & 15) == 0) {
            int vec16 = cols >> 4;
            const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row_base);
            const float4* x4_base = reinterpret_cast<const float4*>(x_in);
            #pragma unroll 4
            for (int idx = lane; idx < vec16; idx += MEGA_WARP_SIZE) {
                uint4 wb = mega_ld_cs_u4(w_u4 + idx);
                int xIdx = idx << 2;
                float4 x0 = x_in_smem ? x4_base[xIdx]     : mega_ld_cg4(x4_base + xIdx);
                float4 x1 = x_in_smem ? x4_base[xIdx + 1] : mega_ld_cg4(x4_base + xIdx + 1);
                float4 x2 = x_in_smem ? x4_base[xIdx + 2] : mega_ld_cg4(x4_base + xIdx + 2);
                float4 x3 = x_in_smem ? x4_base[xIdx + 3] : mega_ld_cg4(x4_base + xIdx + 3);
                float w[16];
                mega_unpack_fp8x16(wb, w);
                acc0 += mega_dot16(x0, x1, x2, x3, w);
            }
            partial[0] = mega_warp_sum(acc0) * fp8_scale;
            return;
        }
#endif
    }

    #pragma unroll
    for (int m = 0; m < MEGA_MAX_M; ++m) {
        partial[m] = 0.0f;
    }

#if MEGA_W_DTYPE == 0
    if ((cols & 7) == 0) {
        int vec8 = cols >> 3;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row_base);
        #pragma unroll 2
        for (int idx = lane; idx < vec8; idx += MEGA_WARP_SIZE) {
            uint4 wb = mega_ld_cs_u4(w_u4 + idx);
            float w[8];
            mega_unpack_bf16x8(wb, w);
            int cBase = idx << 3;
            #pragma unroll
            for (int m = 0; m < MEGA_MAX_M; ++m) {
                if (m < num_tokens) {
                    const float4* x4 = reinterpret_cast<const float4*>(x_in + (size_t)m * (size_t)cols + cBase);
                    float4 x0 = x_in_smem ? x4[0] : mega_ld_cg4(x4);
                    float4 x1 = x_in_smem ? x4[1] : mega_ld_cg4(x4 + 1);
                    partial[m] += mega_dot8(x0, x1, w);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MEGA_MAX_M; ++m) {
            if (m < num_tokens) {
                partial[m] = mega_warp_sum(partial[m]);
            }
        }
        return;
    }
#else
    if ((cols & 15) == 0) {
        int vec16 = cols >> 4;
        const uint4* w_u4 = reinterpret_cast<const uint4*>(w_row_base);
        #pragma unroll 2
        for (int idx = lane; idx < vec16; idx += MEGA_WARP_SIZE) {
            uint4 wb = mega_ld_cs_u4(w_u4 + idx);
            float w[16];
            mega_unpack_fp8x16(wb, w);
            int cBase = idx << 4;
            #pragma unroll
            for (int m = 0; m < MEGA_MAX_M; ++m) {
                if (m < num_tokens) {
                    const float4* x4 = reinterpret_cast<const float4*>(x_in + (size_t)m * (size_t)cols + cBase);
                    float4 x0 = x_in_smem ? x4[0] : mega_ld_cg4(x4);
                    float4 x1 = x_in_smem ? x4[1] : mega_ld_cg4(x4 + 1);
                    float4 x2 = x_in_smem ? x4[2] : mega_ld_cg4(x4 + 2);
                    float4 x3 = x_in_smem ? x4[3] : mega_ld_cg4(x4 + 3);
                    partial[m] += mega_dot16(x0, x1, x2, x3, w);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MEGA_MAX_M; ++m) {
            if (m < num_tokens) {
                partial[m] = mega_warp_sum(partial[m]) * fp8_scale;
            }
        }
        return;
    }
#endif
    for (int c = lane; c < cols; c += MEGA_WARP_SIZE) {
        float wv = mega_load_weight(w_row_base, (size_t)c, w_dtype, fp8_scale);
        #pragma unroll
        for (int m = 0; m < MEGA_MAX_M; ++m) {
            if (m < num_tokens) {
                float xv = x_in_smem ? x_in[(size_t)m * (size_t)cols + c] : mega_ld_cg(x_in + (size_t)m * (size_t)cols + c);
                partial[m] += xv * wv;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MEGA_MAX_M; ++m) {
        if (m < num_tokens) {
            partial[m] = mega_warp_sum(partial[m]);
        }
    }
}

__device__ __forceinline__ void mega_warp_dot2_m(
    const void* __restrict__ w0_row_base,
    const void* __restrict__ w1_row_base,
    const float* x_in,
    bool x_in_smem,
    int cols,
    int num_tokens,
    int w_dtype,
    float fp8_scale,
    float partial0[MEGA_MAX_M],
    float partial1[MEGA_MAX_M]
) {
    (void)w_dtype;
    int lane = threadIdx.x & 31;
    if (num_tokens == 1) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
#if MEGA_W_DTYPE == 0
        if ((cols & 7) == 0) {
            int vec8 = cols >> 3;
            const uint4* w0_u4 = reinterpret_cast<const uint4*>(w0_row_base);
            const uint4* w1_u4 = reinterpret_cast<const uint4*>(w1_row_base);
            const float4* x4_base = reinterpret_cast<const float4*>(x_in);
            #pragma unroll 4
            for (int idx = lane; idx < vec8; idx += MEGA_WARP_SIZE) {
                uint4 wb0 = mega_ld_cs_u4(w0_u4 + idx);
                uint4 wb1 = mega_ld_cs_u4(w1_u4 + idx);
                int xIdx = idx << 1;
                float4 x0 = x_in_smem ? x4_base[xIdx]     : mega_ld_cg4(x4_base + xIdx);
                float4 x1 = x_in_smem ? x4_base[xIdx + 1] : mega_ld_cg4(x4_base + xIdx + 1);
                float w0[8], w1[8];
                mega_unpack_bf16x8(wb0, w0);
                mega_unpack_bf16x8(wb1, w1);
                acc0 += mega_dot8(x0, x1, w0);
                acc1 += mega_dot8(x0, x1, w1);
            }
            partial0[0] = mega_warp_sum(acc0);
            partial1[0] = mega_warp_sum(acc1);
            return;
        }
#else
        if ((cols & 15) == 0) {
            int vec16 = cols >> 4;
            const uint4* w0_u4 = reinterpret_cast<const uint4*>(w0_row_base);
            const uint4* w1_u4 = reinterpret_cast<const uint4*>(w1_row_base);
            const float4* x4_base = reinterpret_cast<const float4*>(x_in);
            #pragma unroll 4
            for (int idx = lane; idx < vec16; idx += MEGA_WARP_SIZE) {
                uint4 wb0 = mega_ld_cs_u4(w0_u4 + idx);
                uint4 wb1 = mega_ld_cs_u4(w1_u4 + idx);
                int xIdx = idx << 2;
                float4 x0 = x_in_smem ? x4_base[xIdx]     : mega_ld_cg4(x4_base + xIdx);
                float4 x1 = x_in_smem ? x4_base[xIdx + 1] : mega_ld_cg4(x4_base + xIdx + 1);
                float4 x2 = x_in_smem ? x4_base[xIdx + 2] : mega_ld_cg4(x4_base + xIdx + 2);
                float4 x3 = x_in_smem ? x4_base[xIdx + 3] : mega_ld_cg4(x4_base + xIdx + 3);
                float w0[16], w1[16];
                mega_unpack_fp8x16(wb0, w0);
                mega_unpack_fp8x16(wb1, w1);
                acc0 += mega_dot16(x0, x1, x2, x3, w0);
                acc1 += mega_dot16(x0, x1, x2, x3, w1);
            }
            partial0[0] = mega_warp_sum(acc0) * fp8_scale;
            partial1[0] = mega_warp_sum(acc1) * fp8_scale;
            return;
        }
#endif
    }

    #pragma unroll
    for (int m = 0; m < MEGA_MAX_M; ++m) {
        partial0[m] = 0.0f;
        partial1[m] = 0.0f;
    }

#if MEGA_W_DTYPE == 0
    if ((cols & 7) == 0) {
        int vec8 = cols >> 3;
        const uint4* w0_u4 = reinterpret_cast<const uint4*>(w0_row_base);
        const uint4* w1_u4 = reinterpret_cast<const uint4*>(w1_row_base);
        #pragma unroll 2
        for (int idx = lane; idx < vec8; idx += MEGA_WARP_SIZE) {
            uint4 wb0 = mega_ld_cs_u4(w0_u4 + idx);
            uint4 wb1 = mega_ld_cs_u4(w1_u4 + idx);
            float w0[8], w1[8];
            mega_unpack_bf16x8(wb0, w0);
            mega_unpack_bf16x8(wb1, w1);
            int cBase = idx << 3;
            #pragma unroll
            for (int m = 0; m < MEGA_MAX_M; ++m) {
                if (m < num_tokens) {
                    const float4* x4 = reinterpret_cast<const float4*>(x_in + (size_t)m * (size_t)cols + cBase);
                    float4 x0 = x_in_smem ? x4[0] : mega_ld_cg4(x4);
                    float4 x1 = x_in_smem ? x4[1] : mega_ld_cg4(x4 + 1);
                    partial0[m] += mega_dot8(x0, x1, w0);
                    partial1[m] += mega_dot8(x0, x1, w1);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MEGA_MAX_M; ++m) {
            if (m < num_tokens) {
                partial0[m] = mega_warp_sum(partial0[m]);
                partial1[m] = mega_warp_sum(partial1[m]);
            }
        }
        return;
    }
#else
    if ((cols & 15) == 0) {
        int vec16 = cols >> 4;
        const uint4* w0_u4 = reinterpret_cast<const uint4*>(w0_row_base);
        const uint4* w1_u4 = reinterpret_cast<const uint4*>(w1_row_base);
        #pragma unroll 2
        for (int idx = lane; idx < vec16; idx += MEGA_WARP_SIZE) {
            uint4 wb0 = mega_ld_cs_u4(w0_u4 + idx);
            uint4 wb1 = mega_ld_cs_u4(w1_u4 + idx);
            float w0[16], w1[16];
            mega_unpack_fp8x16(wb0, w0);
            mega_unpack_fp8x16(wb1, w1);
            int cBase = idx << 4;
            #pragma unroll
            for (int m = 0; m < MEGA_MAX_M; ++m) {
                if (m < num_tokens) {
                    const float4* x4 = reinterpret_cast<const float4*>(x_in + (size_t)m * (size_t)cols + cBase);
                    float4 x0 = x_in_smem ? x4[0] : mega_ld_cg4(x4);
                    float4 x1 = x_in_smem ? x4[1] : mega_ld_cg4(x4 + 1);
                    float4 x2 = x_in_smem ? x4[2] : mega_ld_cg4(x4 + 2);
                    float4 x3 = x_in_smem ? x4[3] : mega_ld_cg4(x4 + 3);
                    partial0[m] += mega_dot16(x0, x1, x2, x3, w0);
                    partial1[m] += mega_dot16(x0, x1, x2, x3, w1);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MEGA_MAX_M; ++m) {
            if (m < num_tokens) {
                partial0[m] = mega_warp_sum(partial0[m]) * fp8_scale;
                partial1[m] = mega_warp_sum(partial1[m]) * fp8_scale;
            }
        }
        return;
    }
#endif
    for (int c = lane; c < cols; c += MEGA_WARP_SIZE) {
        float wv0 = mega_load_weight(w0_row_base, (size_t)c, w_dtype, fp8_scale);
        float wv1 = mega_load_weight(w1_row_base, (size_t)c, w_dtype, fp8_scale);
        #pragma unroll
        for (int m = 0; m < MEGA_MAX_M; ++m) {
            if (m < num_tokens) {
                float xv = x_in_smem ? x_in[(size_t)m * (size_t)cols + c] : mega_ld_cg(x_in + (size_t)m * (size_t)cols + c);
                partial0[m] += xv * wv0;
                partial1[m] += xv * wv1;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MEGA_MAX_M; ++m) {
        if (m < num_tokens) {
            partial0[m] = mega_warp_sum(partial0[m]);
            partial1[m] = mega_warp_sum(partial1[m]);
        }
    }
}

__device__ __forceinline__ void spec_verify_greedy(
    const int* __restrict__ targets,
    const int* __restrict__ draft_tokens,
    int M,
    int num_draft_tokens,
    int base_pos,
    int* __restrict__ accepted_tokens_out,
    int* __restrict__ d_num_accepted,
    int* __restrict__ d_pos,
    int* __restrict__ d_next_token
) {
    int K = (num_draft_tokens > 0 && num_draft_tokens < M) ? num_draft_tokens : (M - 1);
    int num_accepted = 1;
    bool all_matched = true;
    #pragma unroll
    for (int k = 0; k < MEGA_MAX_M - 1; ++k) {
        if (k < K && all_matched) {
            int tk = targets[k];
            if (accepted_tokens_out != nullptr) {
                accepted_tokens_out[k] = tk;
            }
            if (draft_tokens == nullptr || draft_tokens[k] != tk) {
                num_accepted = k + 1;
                all_matched = false;
            }
        }
    }
    if (all_matched) {
        int last_t = targets[0];
        #pragma unroll
        for (int k = 0; k < MEGA_MAX_M; ++k) {
            if (k == K) {
                last_t = targets[k];
            }
        }
        if (accepted_tokens_out != nullptr) {
            accepted_tokens_out[K] = last_t;
        }
        num_accepted = K + 1;
    }
    if (d_num_accepted != nullptr) {
        d_num_accepted[0] = num_accepted;
    }
    if (d_pos != nullptr) {
        d_pos[0] = base_pos + num_accepted;
    }
    if (d_next_token != nullptr) {
        int next_t = targets[0];
        #pragma unroll
        for (int k = 0; k < MEGA_MAX_M; ++k) {
            if (k == num_accepted - 1) {
                next_t = targets[k];
            }
        }
        d_next_token[0] = (accepted_tokens_out != nullptr) ? accepted_tokens_out[num_accepted - 1] : next_t;
    }
}

extern "C" __global__ void mk_spec_verify_greedy_i32(
    const int* __restrict__ draft_tokens,
    const int* __restrict__ target_tokens,
    int* __restrict__ accepted_tokens,
    int* __restrict__ d_num_accepted,
    int* __restrict__ d_pos,
    int* __restrict__ d_next_token,
    int num_draft_tokens
) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        int base_pos = (d_pos != nullptr) ? d_pos[0] : 0;
        spec_verify_greedy(
            target_tokens,
            draft_tokens,
            num_draft_tokens + 1,
            num_draft_tokens,
            base_pos,
            accepted_tokens,
            d_num_accepted,
            d_pos,
            d_next_token
        );
    }
}

extern "C" __global__ void %s%s(
    unsigned char* prof,
    const void* __restrict__ embed_w,
    const float* __restrict__ all_attn_norm_w,
    const void* __restrict__ all_wq,
    const void* __restrict__ all_wk,
    const void* __restrict__ all_wv,
    const void* __restrict__ all_wo,
    const float* __restrict__ all_ffn_norm_w,
    const void* __restrict__ all_wgate,
    const void* __restrict__ all_wup,
    const void* __restrict__ all_wdown,
    const float* __restrict__ final_norm_w,
    const void* __restrict__ lm_head_w,
    float* k_cache,
    float* v_cache,
    const int* __restrict__ block_table,
    const int* __restrict__ tokens_in,
    const int* __restrict__ draft_tokens,
    int* d_pos,
    int* target_tokens_out,
    int* accepted_tokens_out,
    int* d_num_accepted,
    int* d_next_token,
    float* x_buf,
    float* x_attn_buf,
    float* norm_x_buf,
    float* q_buf,
    float* k_raw_buf,
    float* attn_out_buf,
    float* hb_buf,
    float* logits_out,
    float* cta_best_val,
    int* cta_best_idx,
    unsigned long long* bar_slot,
    unsigned int* abort,
    int num_tokens,
    int num_draft_tokens,
    int page_size,
    int w_dtype,
    float fp8_scale,
    int disable_causal_mask
) {
    constexpr int HIDDEN = %d;
    constexpr int INTER = %d;
    constexpr int LAYERS = %d;
    constexpr int Q_HEADS = %d;
    constexpr int KV_HEADS = %d;
    constexpr int HEAD_DIM = %d;
    constexpr int VOCAB = %d;
    constexpr int MAX_SEQ = %d;
    constexpr float EPS = %ef;

    constexpr int Q_DIM = Q_HEADS * HEAD_DIM;
    constexpr int KV_DIM = KV_HEADS * HEAD_DIM;
    constexpr int HALF_DIM = HEAD_DIM / 2;
    constexpr int Q_PAIRS = Q_HEADS * HALF_DIM;
    constexpr int KV_PAIRS = KV_HEADS * HALF_DIM;

    __shared__ float4 s_x4[MEGA_SMEM_FLOATS / 4];
    float* s_x = reinterpret_cast<float*>(s_x4);
    __shared__ unsigned int s_bar_phase;
    __shared__ float s_warp[32];
    __shared__ int s_idx[32];
    if (threadIdx.x == 0u) {
        s_bar_phase = 0u;
    }
    __syncthreads();

    const int M = (num_tokens <= MEGA_MAX_M) ? ((num_tokens > 0) ? num_tokens : 1) : MEGA_MAX_M;
    const int base_pos = (d_pos != nullptr) ? d_pos[0] : 0;
#if MEGA_W_DTYPE == 0
    constexpr int elem_bytes = 2;
#else
    constexpr int elem_bytes = 1;
#endif
    (void)w_dtype;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_cta = blockDim.x >> 5;
    const int global_warp = (int)blockIdx.x * warps_per_cta + wid;
    const int total_warps = (int)gridDim.x * warps_per_cta;
    const int global_tid = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int total_threads = (int)gridDim.x * (int)blockDim.x;

    void* wprof = (prof != nullptr && blockIdx.x == 0u && threadIdx.x < 32u) ? (void*)prof : nullptr;
    if (wprof != nullptr) {
        iket_warp_begin(wprof);
    }

    // Step 0: Embedding lookup for all M tokens into x_buf[0 .. M*HIDDEN).
    for (int idx = global_tid; idx < M * HIDDEN; idx += total_threads) {
        int m = idx / HIDDEN;
        int c = idx %% HIDDEN;
        int tok = tokens_in[m];
        if (tok < 0) tok = 0;
        if (tok >= VOCAB) tok = VOCAB - 1;
        mega_st_cg(x_buf + idx, mega_load_weight(embed_w, (size_t)tok * (size_t)HIDDEN + (size_t)c, w_dtype, fp8_scale));
    }
#if MEGA_TILE_READY_SYNC
    if (mega_tile_handoff<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_GRID, 1u, abort, MEGA_WHERE(0, 0)) != 0u) return;
#else
    if (mega_grid_sync(bar_slot, abort, &s_bar_phase, MEGA_WHERE(0, 0)) != 0u) return;
#endif

    for (int l = 0; l < LAYERS; ++l) {
        const unsigned int tok_payload = (unsigned int)l;
        const unsigned int layer_epoch = (unsigned int)l + 1u;
        const float* attn_norm_w = all_attn_norm_w + (size_t)l * (size_t)HIDDEN;
        const float* ffn_norm_w  = all_ffn_norm_w  + (size_t)l * (size_t)HIDDEN;
        const unsigned char* wq_l = reinterpret_cast<const unsigned char*>(all_wq) + (size_t)l * (size_t)Q_DIM * (size_t)HIDDEN * (size_t)elem_bytes;
        const unsigned char* wk_l = reinterpret_cast<const unsigned char*>(all_wk) + (size_t)l * (size_t)KV_DIM * (size_t)HIDDEN * (size_t)elem_bytes;
        const unsigned char* wv_l = reinterpret_cast<const unsigned char*>(all_wv) + (size_t)l * (size_t)KV_DIM * (size_t)HIDDEN * (size_t)elem_bytes;
        const unsigned char* wo_l = reinterpret_cast<const unsigned char*>(all_wo) + (size_t)l * (size_t)HIDDEN * (size_t)Q_DIM * (size_t)elem_bytes;
        const unsigned char* wgate_l = reinterpret_cast<const unsigned char*>(all_wgate) + (size_t)l * (size_t)INTER * (size_t)HIDDEN * (size_t)elem_bytes;
        const unsigned char* wup_l   = reinterpret_cast<const unsigned char*>(all_wup)   + (size_t)l * (size_t)INTER * (size_t)HIDDEN * (size_t)elem_bytes;
        const unsigned char* wdown_l = reinterpret_cast<const unsigned char*>(all_wdown) + (size_t)l * (size_t)HIDDEN * (size_t)INTER * (size_t)elem_bytes;
        float* k_cache_l = k_cache + (size_t)l * (size_t)MAX_SEQ * (size_t)KV_DIM;
        float* v_cache_l = v_cache + (size_t)l * (size_t)MAX_SEQ * (size_t)KV_DIM;

        // Stage 1: rmsnorm_qkv (pre-attention RMSNorm + fused QKV projection).
        iket_range_token tok_rmsnorm_qkv = iket_sentinel_token(1u);
        if (wprof != nullptr) tok_rmsnorm_qkv = iket_range_start(wprof, 1u, tok_payload);

        bool qkv_smem = false;
        const float* qkv_x = mega_rmsnorm_to_smem(x_buf, attn_norm_w, norm_x_buf, s_x, s_warp, M, HIDDEN, EPS, bar_slot, abort, &s_bar_phase, MEGA_WHERE(1, l), (unsigned int)(2 * l + 1), &qkv_smem);
        if (qkv_x == nullptr) return;

        const int qkv_rows = Q_DIM + 2 * KV_DIM;
        for (int row = global_warp; row < qkv_rows; row += total_warps) {
            const void* w_row = nullptr;
            int kind = 0;
            int local_row = row;
            if (row < Q_DIM) {
                w_row = wq_l + (size_t)row * (size_t)HIDDEN * (size_t)elem_bytes;
                kind = 0;
            } else if (row < Q_DIM + KV_DIM) {
                local_row = row - Q_DIM;
                w_row = wk_l + (size_t)local_row * (size_t)HIDDEN * (size_t)elem_bytes;
                kind = 1;
            } else {
                local_row = row - (Q_DIM + KV_DIM);
                w_row = wv_l + (size_t)local_row * (size_t)HIDDEN * (size_t)elem_bytes;
                kind = 2;
            }
            float partial[MEGA_MAX_M];
            mega_warp_dot_m(w_row, qkv_x, qkv_smem, HIDDEN, M, w_dtype, fp8_scale, partial);
            if (lane == 0) {
                #pragma unroll
                for (int m = 0; m < MEGA_MAX_M; ++m) {
                    if (m < M) {
                        if (kind == 0) {
                            mega_st_cg(q_buf + (size_t)m * (size_t)Q_DIM + (size_t)local_row, partial[m]);
                        } else if (kind == 1) {
                            mega_st_cg(k_raw_buf + (size_t)m * (size_t)KV_DIM + (size_t)local_row, partial[m]);
                        } else {
                            int log_pos = base_pos + m;
                            int phys_pos = log_pos;
                            if (block_table != nullptr && page_size > 0) {
                                phys_pos = block_table[log_pos / page_size] * page_size + (log_pos %% page_size);
                            }
                            mega_st_cg(v_cache_l + (size_t)phys_pos * (size_t)KV_DIM + (size_t)local_row, partial[m]);
                        }
                    }
                }
            }
        }
#if MEGA_TILE_READY_SYNC
        if (mega_tile_handoff<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_QKV, layer_epoch, abort, MEGA_WHERE(2, l)) != 0u) return;
#else
        if (mega_grid_sync(bar_slot, abort, &s_bar_phase, MEGA_WHERE(2, l)) != 0u) return;
#endif
        if (wprof != nullptr) iket_range_end(wprof, tok_rmsnorm_qkv, tok_payload);

        // Stage 2: rope (split-half RoPE + KV cache store).
        iket_range_token tok_rope = iket_sentinel_token(2u);
        if (wprof != nullptr) tok_rope = iket_range_start(wprof, 2u, tok_payload);

        const int total_pairs = Q_PAIRS + KV_PAIRS;
        for (int idx = global_tid; idx < M * total_pairs; idx += total_threads) {
            int m = idx / total_pairs;
            int pair_idx = idx %% total_pairs;
            int log_pos = base_pos + m;
            if (pair_idx < Q_PAIRS) {
                int h = pair_idx / HALF_DIM;
                int d = pair_idx %% HALF_DIM;
                int row0 = h * HEAD_DIM + d;
                int row1 = row0 + HALF_DIM;
                float freq = mega_rope_inv_freq[d];
                float angle = (float)log_pos * freq;
                float c = cosf(angle);
                float s = sinf(angle);
                float q0 = mega_ld_cg(q_buf + (size_t)m * (size_t)Q_DIM + row0);
                float q1 = mega_ld_cg(q_buf + (size_t)m * (size_t)Q_DIM + row1);
                mega_st_cg(q_buf + (size_t)m * (size_t)Q_DIM + row0, q0 * c - q1 * s);
                mega_st_cg(q_buf + (size_t)m * (size_t)Q_DIM + row1, q0 * s + q1 * c);
            } else {
                int kv_pair = pair_idx - Q_PAIRS;
                int h = kv_pair / HALF_DIM;
                int d = kv_pair %% HALF_DIM;
                int row0 = h * HEAD_DIM + d;
                int row1 = row0 + HALF_DIM;
                float freq = mega_rope_inv_freq[d];
                float angle = (float)log_pos * freq;
                float c = cosf(angle);
                float s = sinf(angle);
                float k0 = mega_ld_cg(k_raw_buf + (size_t)m * (size_t)KV_DIM + row0);
                float k1 = mega_ld_cg(k_raw_buf + (size_t)m * (size_t)KV_DIM + row1);
                int phys_pos = log_pos;
                if (block_table != nullptr && page_size > 0) {
                    phys_pos = block_table[log_pos / page_size] * page_size + (log_pos %% page_size);
                }
                mega_st_cg(k_cache_l + (size_t)phys_pos * (size_t)KV_DIM + row0, k0 * c - k1 * s);
                mega_st_cg(k_cache_l + (size_t)phys_pos * (size_t)KV_DIM + row1, k0 * s + k1 * c);
            }
        }
#if MEGA_TILE_READY_SYNC
        if (mega_tile_handoff<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_ROPE, layer_epoch, abort, MEGA_WHERE(3, l)) != 0u) return;
#else
        if (mega_grid_sync(bar_slot, abort, &s_bar_phase, MEGA_WHERE(3, l)) != 0u) return;
#endif
        if (wprof != nullptr) iket_range_end(wprof, tok_rope, tok_payload);

        // Stage 3: attn (causal GQA online-softmax attention across all M tokens).
        iket_range_token tok_attn = iket_sentinel_token(3u);
        if (wprof != nullptr) tok_attn = iket_range_start(wprof, 3u, tok_payload);

        constexpr int ELEMS_PER_LANE = (HEAD_DIM + 31) / 32;
        const float attn_scale = rsqrtf((float)HEAD_DIM);
        const int gqa_group = Q_HEADS / KV_HEADS;
        for (int h_idx = global_warp; h_idx < M * Q_HEADS; h_idx += total_warps) {
            int m = h_idx / Q_HEADS;
            int qh = h_idx %% Q_HEADS;
            int kvh = qh / gqa_group;
            int q_pos = (disable_causal_mask != 0) ? (base_pos + M - 1) : (base_pos + m);
            if (q_pos >= MAX_SEQ) q_pos = MAX_SEQ - 1;
            const float* q_vec = q_buf + (size_t)m * (size_t)Q_DIM + (size_t)qh * (size_t)HEAD_DIM;

            float q_reg[ELEMS_PER_LANE];
            float acc[ELEMS_PER_LANE];
            #pragma unroll
            for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                int d = lane + j * MEGA_WARP_SIZE;
                q_reg[j] = (d < HEAD_DIM) ? mega_ld_cg(q_vec + d) : 0.0f;
                acc[j] = 0.0f;
            }

            float m_prev = -1e30f;
            float l_sum  = 0.0f;
            int t = 0;
            for (; t + 3 <= q_pos; t += 4) {
                int pt[4];
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    int tu = t + u;
                    pt[u] = (block_table != nullptr && page_size > 0) ? (block_table[tu / page_size] * page_size + (tu %% page_size)) : tu;
                }
                float kv_k[4][ELEMS_PER_LANE];
                float kv_v[4][ELEMS_PER_LANE];
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const float* ktu = k_cache_l + (size_t)pt[u] * (size_t)KV_DIM + (size_t)kvh * (size_t)HEAD_DIM;
                    const float* vtu = v_cache_l + (size_t)pt[u] * (size_t)KV_DIM + (size_t)kvh * (size_t)HEAD_DIM;
                    #pragma unroll
                    for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                        int d = lane + j * MEGA_WARP_SIZE;
                        kv_k[u][j] = (d < HEAD_DIM) ? mega_ld_cg(ktu + d) : 0.0f;
                        kv_v[u][j] = (d < HEAD_DIM) ? mega_ld_cg(vtu + d) : 0.0f;
                    }
                }
                #pragma unroll
                for (int u = 0; u < 4; ++u) {
                    float local_dot = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                        int d = lane + j * MEGA_WARP_SIZE;
                        if (d < HEAD_DIM) local_dot += q_reg[j] * kv_k[u][j];
                    }
                    float score = mega_warp_allreduce_sum(local_dot) * attn_scale;
                    float m_new = fmaxf(m_prev, score);
                    float alpha = expf(m_prev - m_new);
                    float beta  = expf(score - m_new);
                    l_sum = l_sum * alpha + beta;
                    m_prev = m_new;
                    #pragma unroll
                    for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                        int d = lane + j * MEGA_WARP_SIZE;
                        if (d < HEAD_DIM) acc[j] = acc[j] * alpha + beta * kv_v[u][j];
                    }
                }
            }
            for (; t <= q_pos; ++t) {
                int phys_t = t;
                if (block_table != nullptr && page_size > 0) {
                    phys_t = block_table[t / page_size] * page_size + (t %% page_size);
                }
                const float* kt = k_cache_l + (size_t)phys_t * (size_t)KV_DIM + (size_t)kvh * (size_t)HEAD_DIM;
                const float* vt = v_cache_l + (size_t)phys_t * (size_t)KV_DIM + (size_t)kvh * (size_t)HEAD_DIM;

                float local_dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                    int d = lane + j * MEGA_WARP_SIZE;
                    if (d < HEAD_DIM) local_dot += q_reg[j] * mega_ld_cg(kt + d);
                }
                float score = mega_warp_allreduce_sum(local_dot) * attn_scale;
                float m_new = fmaxf(m_prev, score);
                float alpha = expf(m_prev - m_new);
                float beta  = expf(score - m_new);
                l_sum = l_sum * alpha + beta;
                m_prev = m_new;

                #pragma unroll
                for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                    int d = lane + j * MEGA_WARP_SIZE;
                    if (d < HEAD_DIM) acc[j] = acc[j] * alpha + beta * mega_ld_cg(vt + d);
                }
            }

            float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            float* out_head = attn_out_buf + (size_t)m * (size_t)Q_DIM + (size_t)qh * (size_t)HEAD_DIM;
            #pragma unroll
            for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                int d = lane + j * MEGA_WARP_SIZE;
                if (d < HEAD_DIM) mega_st_cg(out_head + d, acc[j] * inv_l);
            }
        }
#if MEGA_TILE_READY_SYNC
        if (mega_tile_handoff<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_ATTN, layer_epoch, abort, MEGA_WHERE(4, l)) != 0u) return;
#else
        if (mega_grid_sync(bar_slot, abort, &s_bar_phase, MEGA_WHERE(4, l)) != 0u) return;
#endif
        if (wprof != nullptr) iket_range_end(wprof, tok_attn, tok_payload);

        // Stage 4: o_proj (O-projection + residual add into x_attn_buf).
        iket_range_token tok_oproj = iket_sentinel_token(4u);
        if (wprof != nullptr) tok_oproj = iket_range_start(wprof, 4u, tok_payload);

        bool oproj_smem = false;
        const float* oproj_x = mega_stage_x_to_smem(attn_out_buf, s_x, M * Q_DIM, &oproj_smem);
        for (int row0 = global_warp * 2; row0 < HIDDEN; row0 += total_warps * 2) {
            const void* w0_row = wo_l + (size_t)row0 * (size_t)Q_DIM * (size_t)elem_bytes;
            int row1 = row0 + 1;
            if (row1 < HIDDEN) {
                const void* w1_row = wo_l + (size_t)row1 * (size_t)Q_DIM * (size_t)elem_bytes;
                float p0[MEGA_MAX_M], p1[MEGA_MAX_M];
                mega_warp_dot2_m(w0_row, w1_row, oproj_x, oproj_smem, Q_DIM, M, w_dtype, fp8_scale, p0, p1);
                if (lane == 0) {
                    #pragma unroll
                    for (int m = 0; m < MEGA_MAX_M; ++m) {
                        if (m < M) {
                            size_t base = (size_t)m * (size_t)HIDDEN;
                            mega_st_cg(x_attn_buf + base + row0, mega_ld_cg(x_buf + base + row0) + p0[m]);
                            mega_st_cg(x_attn_buf + base + row1, mega_ld_cg(x_buf + base + row1) + p1[m]);
                        }
                    }
                }
            } else {
                float p0[MEGA_MAX_M];
                mega_warp_dot_m(w0_row, oproj_x, oproj_smem, Q_DIM, M, w_dtype, fp8_scale, p0);
                if (lane == 0) {
                    #pragma unroll
                    for (int m = 0; m < MEGA_MAX_M; ++m) {
                        if (m < M) {
                            size_t base = (size_t)m * (size_t)HIDDEN;
                            mega_st_cg(x_attn_buf + base + row0, mega_ld_cg(x_buf + base + row0) + p0[m]);
                        }
                    }
                }
            }
        }
#if MEGA_TILE_READY_SYNC
        if (mega_tile_handoff<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_OPROJ, layer_epoch, abort, MEGA_WHERE(5, l)) != 0u) return;
#else
        if (mega_grid_sync(bar_slot, abort, &s_bar_phase, MEGA_WHERE(5, l)) != 0u) return;
#endif
        if (wprof != nullptr) iket_range_end(wprof, tok_oproj, tok_payload);

        // Stage 5: mlp (post-attention RMSNorm + fused Gate/Up SwiGLU + Down projection + residual).
        iket_range_token tok_mlp = iket_sentinel_token(5u);
        if (wprof != nullptr) tok_mlp = iket_range_start(wprof, 5u, tok_payload);

        bool ffn_smem = false;
        const float* ffn_x = mega_rmsnorm_to_smem(x_attn_buf, ffn_norm_w, norm_x_buf, s_x, s_warp, M, HIDDEN, EPS, bar_slot, abort, &s_bar_phase, MEGA_WHERE(6, l), (unsigned int)(2 * l + 2), &ffn_smem);
        if (ffn_x == nullptr) return;

        for (int row = global_warp; row < INTER; row += total_warps) {
            const void* wg_row = wgate_l + (size_t)row * (size_t)HIDDEN * (size_t)elem_bytes;
            const void* wu_row = wup_l   + (size_t)row * (size_t)HIDDEN * (size_t)elem_bytes;
            float gate_p[MEGA_MAX_M];
            float up_p[MEGA_MAX_M];
            mega_warp_dot2_m(wg_row, wu_row, ffn_x, ffn_smem, HIDDEN, M, w_dtype, fp8_scale, gate_p, up_p);
            if (lane == 0) {
                #pragma unroll
                for (int m = 0; m < MEGA_MAX_M; ++m) {
                    if (m < M) {
                        float g = gate_p[m];
                        float u = up_p[m];
                        mega_st_cg(hb_buf + (size_t)m * (size_t)INTER + row, (g / (1.0f + expf(-g))) * u);
                    }
                }
            }
        }
#if MEGA_TILE_READY_SYNC
        if (mega_tile_handoff<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_GATE_UP, layer_epoch, abort, MEGA_WHERE(7, l)) != 0u) return;
#else
        if (mega_grid_sync(bar_slot, abort, &s_bar_phase, MEGA_WHERE(7, l)) != 0u) return;
#endif

        bool down_smem = false;
        const float* down_x = mega_stage_x_to_smem(hb_buf, s_x, M * INTER, &down_smem);
        for (int row0 = global_warp * 2; row0 < HIDDEN; row0 += total_warps * 2) {
            const void* wd0_row = wdown_l + (size_t)row0 * (size_t)INTER * (size_t)elem_bytes;
            int row1 = row0 + 1;
            if (row1 < HIDDEN) {
                const void* wd1_row = wdown_l + (size_t)row1 * (size_t)INTER * (size_t)elem_bytes;
                float d0[MEGA_MAX_M], d1[MEGA_MAX_M];
                mega_warp_dot2_m(wd0_row, wd1_row, down_x, down_smem, INTER, M, w_dtype, fp8_scale, d0, d1);
                if (lane == 0) {
                    #pragma unroll
                    for (int m = 0; m < MEGA_MAX_M; ++m) {
                        if (m < M) {
                            size_t base = (size_t)m * (size_t)HIDDEN;
                            mega_st_cg(x_buf + base + row0, mega_ld_cg(x_attn_buf + base + row0) + d0[m]);
                            mega_st_cg(x_buf + base + row1, mega_ld_cg(x_attn_buf + base + row1) + d1[m]);
                        }
                    }
                }
            } else {
                float d0[MEGA_MAX_M];
                mega_warp_dot_m(wd0_row, down_x, down_smem, INTER, M, w_dtype, fp8_scale, d0);
                if (lane == 0) {
                    #pragma unroll
                    for (int m = 0; m < MEGA_MAX_M; ++m) {
                        if (m < M) {
                            size_t base = (size_t)m * (size_t)HIDDEN;
                            mega_st_cg(x_buf + base + row0, mega_ld_cg(x_attn_buf + base + row0) + d0[m]);
                        }
                    }
                }
            }
        }
#if MEGA_TILE_READY_SYNC
        if (mega_tile_handoff<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_DOWN, layer_epoch, abort, MEGA_WHERE(8, l)) != 0u) return;
#else
        if (mega_grid_sync(bar_slot, abort, &s_bar_phase, MEGA_WHERE(8, l)) != 0u) return;
#endif
        if (wprof != nullptr) iket_range_end(wprof, tok_mlp, tok_payload);
    }

    // Final RMSNorm + LM Head + per-CTA online argmax + device greedy verification.
    bool lm_smem = false;
    const float* lm_x = mega_rmsnorm_to_smem(x_buf, final_norm_w, norm_x_buf, s_x, s_warp, M, HIDDEN, EPS, bar_slot, abort, &s_bar_phase, MEGA_WHERE(9, 0), (unsigned int)(2 * LAYERS + 1), &lm_smem);
    if (lm_x == nullptr) return;

    float warp_best_val[MEGA_MAX_M];
    int   warp_best_idx[MEGA_MAX_M];
    #pragma unroll
    for (int m = 0; m < MEGA_MAX_M; ++m) {
        warp_best_val[m] = -1e30f;
        warp_best_idx[m] = 0;
    }

    const unsigned char* lm_base = reinterpret_cast<const unsigned char*>(lm_head_w);
    for (int v_row0 = global_warp * 2; v_row0 < VOCAB; v_row0 += total_warps * 2) {
        const void* w0_row = lm_base + (size_t)v_row0 * (size_t)HIDDEN * (size_t)elem_bytes;
        int v_row1 = v_row0 + 1;
        if (v_row1 < VOCAB) {
            const void* w1_row = lm_base + (size_t)v_row1 * (size_t)HIDDEN * (size_t)elem_bytes;
            float lp0[MEGA_MAX_M], lp1[MEGA_MAX_M];
            mega_warp_dot2_m(w0_row, w1_row, lm_x, lm_smem, HIDDEN, M, w_dtype, fp8_scale, lp0, lp1);
            if (lane == 0) {
                #pragma unroll
                for (int m = 0; m < MEGA_MAX_M; ++m) {
                    if (m < M) {
                        float lv0 = lp0[m];
                        float lv1 = lp1[m];
                        if (logits_out != nullptr) {
                            mega_st_cg(logits_out + (size_t)m * (size_t)VOCAB + v_row0, lv0);
                            mega_st_cg(logits_out + (size_t)m * (size_t)VOCAB + v_row1, lv1);
                        }
                        if (lv0 > warp_best_val[m] || (lv0 == warp_best_val[m] && v_row0 < warp_best_idx[m])) {
                            warp_best_val[m] = lv0;
                            warp_best_idx[m] = v_row0;
                        }
                        if (lv1 > warp_best_val[m] || (lv1 == warp_best_val[m] && v_row1 < warp_best_idx[m])) {
                            warp_best_val[m] = lv1;
                            warp_best_idx[m] = v_row1;
                        }
                    }
                }
            }
        } else {
            float lp0[MEGA_MAX_M];
            mega_warp_dot_m(w0_row, lm_x, lm_smem, HIDDEN, M, w_dtype, fp8_scale, lp0);
            if (lane == 0) {
                #pragma unroll
                for (int m = 0; m < MEGA_MAX_M; ++m) {
                    if (m < M) {
                        float lv0 = lp0[m];
                        if (logits_out != nullptr) {
                            mega_st_cg(logits_out + (size_t)m * (size_t)VOCAB + v_row0, lv0);
                        }
                        if (lv0 > warp_best_val[m] || (lv0 == warp_best_val[m] && v_row0 < warp_best_idx[m])) {
                            warp_best_val[m] = lv0;
                            warp_best_idx[m] = v_row0;
                        }
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MEGA_MAX_M; ++m) {
        if (m < M) {
            if (lane == 0) {
                s_warp[wid] = warp_best_val[m];
                s_idx[wid]  = warp_best_idx[m];
            }
            __syncthreads();
            if (threadIdx.x == 0u) {
                float best_v = -1e30f;
                int best_i = 0;
                for (int w = 0; w < warps_per_cta; ++w) {
                    float cv = s_warp[w];
                    int ci = s_idx[w];
                    if (cv > best_v || (cv == best_v && ci < best_i)) {
                        best_v = cv;
                        best_i = ci;
                    }
                }
                mega_st_cg(cta_best_val + (size_t)m * (size_t)gridDim.x + blockIdx.x, best_v);
                mega_st_cg_i32(cta_best_idx + (size_t)m * (size_t)gridDim.x + blockIdx.x, best_i);
            }
            __syncthreads();
        }
    }
#if MEGA_TILE_READY_SYNC
    // Fan-in tile handoff: every CTA publishes its per-CTA argmax to CTA 0;
    // non-zero CTAs exit immediately without waiting on a grid-wide barrier.
    mega_tile_signal<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_LM_HEAD, 1u, 1u);
    if (blockIdx.x != 0u) {
        return;
    }
    if (mega_tile_wait<MEGA_TILE_SYS>(bar_slot + MEGA_SLOT_LM_HEAD, 1u, gridDim.x, abort, MEGA_WHERE(10, 0)) != 0u) {
        return;
    }
#else
    if (mega_grid_sync(bar_slot, abort, &s_bar_phase, MEGA_WHERE(10, 0)) != 0u) return;
#endif

    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        int targets[MEGA_MAX_M];
        #pragma unroll
        for (int m = 0; m < MEGA_MAX_M; ++m) {
            targets[m] = 0;
            if (m < M) {
                float best_v = -1e30f;
                int best_i = 0;
                for (unsigned int c = 0; c < gridDim.x; ++c) {
                    float cv = mega_ld_cg(cta_best_val + (size_t)m * (size_t)gridDim.x + c);
                    int ci = mega_ld_cg_i32(cta_best_idx + (size_t)m * (size_t)gridDim.x + c);
                    if (cv > best_v || (cv == best_v && ci < best_i)) {
                        best_v = cv;
                        best_i = ci;
                    }
                }
                targets[m] = best_i;
                if (target_tokens_out != nullptr) {
                    target_tokens_out[m] = best_i;
                }
            }
        }

        spec_verify_greedy(
            targets,
            draft_tokens,
            M,
            num_draft_tokens,
            base_pos,
            accepted_tokens_out,
            d_num_accepted,
            d_pos,
            d_next_token
        );
    }
    __syncthreads();

    if (wprof != nullptr) {
        for (int m = 0; m < M; ++m) {
            iket_mark(wprof, 10u, (unsigned int)(base_pos + m));
        }
        iket_warp_end(wprof);
    }
}
`

// ropeInvFreq returns the HeadDim/2 rotary inverse frequencies of c,
// with Llama-3 smooth wavelength scaling when c.RoPEScaling is enabled.
func (c LlamaDecodeConfig) ropeInvFreq() ([]float32, error) {
	inv, err := rope.InvFreq(float64(c.RoPETheta), c.HeadDim)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrInvalidConfig, err)
	}
	if s := c.RoPEScaling; s.Enabled() {
		rope.Smooth{
			Factor:                        s.Factor,
			LowFreqFactor:                 s.LowFreqFactor,
			HighFreqFactor:                s.HighFreqFactor,
			OriginalMaxPositionEmbeddings: s.OrigMaxPos,
		}.Scale(inv)
	}
	return inv, nil
}

// ropeInvFreqTable returns the CUDA definition of mega_rope_inv_freq, the
// table inv, in hexadecimal float literals, which are exact.
func ropeInvFreqTable(inv []float32) string {
	var b strings.Builder
	fmt.Fprintf(&b, "__device__ const float mega_rope_inv_freq[%d] = {", len(inv))
	for i, f := range inv {
		if i%4 == 0 {
			b.WriteString("\n    ")
		} else {
			b.WriteString(" ")
		}
		b.WriteString(strconv.FormatFloat(float64(f), 'x', -1, 32))
		b.WriteString("f,")
	}
	b.WriteString("\n};")
	return b.String()
}

// LlamaDecodeMegakernelSource emits the persistent multi-CTA CUDA C++ decode
// megakernel source and entry point for cfg.
func LlamaDecodeMegakernelSource(cfg LlamaDecodeConfig) (source, entry string, err error) {
	if err := cfg.Validate(); err != nil {
		return "", "", err
	}
	cfg = cfg.withDefaults()
	entry = "Llama1BDecodeMegakernel"
	wDTypeDef := "#define MEGA_W_DTYPE 0\n"
	if cfg.WeightDType == WeightDTypeFP8 {
		entry = "llama1b_decode_megakernel_fp8"
		wDTypeDef = "#define MEGA_W_DTYPE 1\n"
	}
	// A block of up to 256 threads fits the 64K register file at any
	// register count ptxas may choose (255 at most), so only a wider block
	// needs the bound, which caps registers and spills.
	bounds := ""
	if cfg.ThreadsPerCTA > 256 {
		bounds = fmt.Sprintf("__launch_bounds__(%d, 1) ", cfg.ThreadsPerCTA)
	}
	timeout := cfg.BarrierTimeout
	if timeout <= 0 {
		timeout = DefaultBarrierTimeout
	}
	budget := fmt.Sprintf("#define MEGA_SYNC_BUDGET_NS %dull\n", timeout.Nanoseconds())
	spinDef := fmt.Sprintf("#define MEGA_SPIN_LIMIT %dull\n", cfg.effectiveSpinLimit())
	tileSyncDef := "#define MEGA_TILE_READY_SYNC 0\n"
	if cfg.TileReadySync {
		tileSyncDef = "#define MEGA_TILE_READY_SYNC 1\n"
	}
	tileSysDef := "#define MEGA_TILE_SYS false\n"
	if cfg.TileReadySysScope {
		tileSysDef = "#define MEGA_TILE_SYS true\n"
	}
	inv, err := cfg.ropeInvFreq()
	if err != nil {
		return "", "", err
	}
	table := ropeInvFreqTable(inv)
	src := wDTypeDef + budget + spinDef + tileSyncDef + tileSysDef + mega.StepWaitHeader() + fmt.Sprintf(
		llamaDecodeMegakernelTemplate,
		table,
		bounds,
		entry,
		cfg.HiddenSize,
		cfg.IntermediateSize,
		cfg.NumHiddenLayers,
		cfg.NumAttentionHeads,
		cfg.NumKeyValueHeads,
		cfg.HeadDim,
		cfg.VocabSize,
		cfg.MaxSeqLen,
		cfg.RMSNormEps,
	)
	return src, entry, nil
}

// LlamaLayerWeightsF32 holds the float32 weights of one decoder layer.
type LlamaLayerWeightsF32 struct {
	InputNorm []float32
	WQ        []float32
	WK        []float32
	WV        []float32
	WO        []float32
	PostNorm  []float32
	WGate     []float32
	WUp       []float32
	WDown     []float32
}

// LlamaModelWeightsF32 holds the float32 weights of a Llama decoder model.
type LlamaModelWeightsF32 struct {
	Embed     []float32
	FinalNorm []float32
	LMHead    []float32
	Layers    []LlamaLayerWeightsF32
}

// NewSyntheticLlamaModelWeights generates deterministic, quantized-clean float32
// model weights for cfg suitable for greedy parity and IKET verification tests.
func NewSyntheticLlamaModelWeights(cfg LlamaDecodeConfig, seed uint64) (*LlamaModelWeightsF32, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	cfg = cfg.withDefaults()
	h := cfg.HiddenSize
	inter := cfg.IntermediateSize
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	vocab := cfg.VocabSize

	snap := func(v float32) float32 {
		if cfg.WeightDType == WeightDTypeFP8 {
			return DecodeFP8E4M3(EncodeFP8E4M3(v/cfg.FP8Scale)) * cfg.FP8Scale
		}
		return DecodeBF16(EncodeBF16RNE(v))
	}

	state := seed ^ 0x9e3779b97f4a7c15
	nextFloat := func(scale, bias float32, quantize bool) float32 {
		state ^= state >> 12
		state ^= state << 25
		state ^= state >> 27
		u := state * 0x2545f4914f6cdd1d
		f := bias + scale*(float32(int32(u>>40)-8388608)/8388608.0)
		if quantize {
			return snap(f)
		}
		return f
	}
	fill := func(n int, scale, bias float32, quantize bool) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = nextFloat(scale, bias, quantize)
		}
		return out
	}

	w := &LlamaModelWeightsF32{
		Embed:     fill(vocab*h, 0.25, 0.0, true),
		FinalNorm: fill(h, 0.08, 1.0, false),
		Layers:    make([]LlamaLayerWeightsF32, cfg.NumHiddenLayers),
	}
	if cfg.TieWordEmbeddings {
		w.LMHead = w.Embed
	} else {
		w.LMHead = fill(vocab*h, 0.15, 0.0, true)
	}
	for l := 0; l < cfg.NumHiddenLayers; l++ {
		w.Layers[l] = LlamaLayerWeightsF32{
			InputNorm: fill(h, 0.08, 1.0, false),
			WQ:        fill(qDim*h, 0.12, 0.0, true),
			WK:        fill(kvDim*h, 0.12, 0.0, true),
			WV:        fill(kvDim*h, 0.12, 0.0, true),
			WO:        fill(h*qDim, 0.12, 0.0, true),
			PostNorm:  fill(h, 0.08, 1.0, false),
			WGate:     fill(inter*h, 0.12, 0.0, true),
			WUp:       fill(inter*h, 0.12, 0.0, true),
			WDown:     fill(h*inter, 0.12, 0.0, true),
		}
	}
	return w, nil
}

// VerifyStepResult holds the outcome of a single-token decode (M=1) or
// multi-token speculative verification step (M=K+1).
type VerifyStepResult struct {
	TargetTokens   []int32
	AcceptedTokens []int32
	EmittedTokens  []int32
	BonusToken     int32
	NextTokenID    int32
	AcceptedCount  int
	NewPos         int
}

// DecodeMegakernelRunner is the clean interface exposed to llama-infer for
// single-token and M=K+1 speculative decode steps.
type DecodeMegakernelRunner interface {
	StepDecode(ctx context.Context, tokenID int32, pos int) (nextTokenID int32, err error)
	StepVerify(ctx context.Context, pendingToken int32, draftTokens []int32, pos int) (VerifyStepResult, error)
	Close() error
}

// LlamaCPUReference is the exact float32 CPU oracle for [LlamaDecodeMegakernelGPU]
// and [TraceLlamaDecodeMegakernelHostEmu].
type LlamaCPUReference struct {
	cfg     LlamaDecodeConfig
	weights *LlamaModelWeightsF32
	invFreq []float32
	kCache  [][]float32
	vCache  [][]float32
}

// NewLlamaCPUReference constructs a float32 CPU reference runner for cfg and weights.
func NewLlamaCPUReference(cfg LlamaDecodeConfig, weights *LlamaModelWeightsF32) (*LlamaCPUReference, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if weights == nil || len(weights.Layers) != cfg.NumHiddenLayers {
		return nil, fmt.Errorf("%w: nil or mismatched layer weights", ErrInvalidConfig)
	}
	cfg = cfg.withDefaults()
	invFreq, err := cfg.ropeInvFreq()
	if err != nil {
		return nil, err
	}
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	kCache := make([][]float32, cfg.NumHiddenLayers)
	vCache := make([][]float32, cfg.NumHiddenLayers)
	for l := 0; l < cfg.NumHiddenLayers; l++ {
		kCache[l] = make([]float32, cfg.MaxSeqLen*kvDim)
		vCache[l] = make([]float32, cfg.MaxSeqLen*kvDim)
	}
	return &LlamaCPUReference{
		cfg:     cfg,
		weights: weights,
		invFreq: invFreq,
		kCache:  kCache,
		vCache:  vCache,
	}, nil
}

// Reset zeroes the CPU reference KV cache.
func (r *LlamaCPUReference) Reset() {
	for l := range r.kCache {
		clear(r.kCache[l])
		clear(r.vCache[l])
	}
}

func (r *LlamaCPUReference) quantizeWeightElem(w float32) float32 {
	if r.cfg.WeightDType == WeightDTypeFP8 {
		return DecodeFP8E4M3(EncodeFP8E4M3(w/r.cfg.FP8Scale)) * r.cfg.FP8Scale
	}
	return DecodeBF16(EncodeBF16RNE(w))
}

// StepDecode executes one float32 reference decode step at pos and returns the
// greedy argmax next token ID and the full vocabulary logits.
func (r *LlamaCPUReference) StepDecode(tokenID int32, pos int) (int32, []float32, error) {
	if pos < 0 || pos >= r.cfg.MaxSeqLen {
		return 0, nil, fmt.Errorf("%w: pos %d outside [0, %d)", ErrInvalidConfig, pos, r.cfg.MaxSeqLen)
	}
	if int(tokenID) < 0 || int(tokenID) >= r.cfg.VocabSize {
		return 0, nil, fmt.Errorf("%w: tokenID %d outside [0, %d)", ErrInvalidConfig, tokenID, r.cfg.VocabSize)
	}
	h := r.cfg.HiddenSize
	inter := r.cfg.IntermediateSize
	qHeads := r.cfg.NumAttentionHeads
	kvHeads := r.cfg.NumKeyValueHeads
	hd := r.cfg.HeadDim
	qDim := qHeads * hd
	kvDim := kvHeads * hd
	halfDim := hd / 2
	eps := r.cfg.RMSNormEps

	x := make([]float32, h)
	embedRow := r.weights.Embed[int(tokenID)*h : (int(tokenID)+1)*h]
	for i := 0; i < h; i++ {
		x[i] = r.quantizeWeightElem(embedRow[i])
	}

	normX := make([]float32, h)
	qVec := make([]float32, qDim)
	kRaw := make([]float32, kvDim)
	attnOut := make([]float32, qDim)
	xAttn := make([]float32, h)
	hb := make([]float32, inter)

	rmsNorm := func(in, nw, out []float32) {
		var sq float32
		for _, v := range in {
			sq += v * v
		}
		invRMS := float32(1.0 / math.Sqrt(float64(sq/float32(len(in))+eps)))
		for i, v := range in {
			out[i] = v * invRMS * nw[i]
		}
	}

	for l := 0; l < r.cfg.NumHiddenLayers; l++ {
		lw := &r.weights.Layers[l]
		rmsNorm(x, lw.InputNorm, normX)

		for row := 0; row < qDim; row++ {
			var sum float32
			wRow := lw.WQ[row*h : (row+1)*h]
			for c := 0; c < h; c++ {
				sum += normX[c] * r.quantizeWeightElem(wRow[c])
			}
			qVec[row] = sum
		}
		for row := 0; row < kvDim; row++ {
			var sk, sv float32
			wkRow := lw.WK[row*h : (row+1)*h]
			wvRow := lw.WV[row*h : (row+1)*h]
			for c := 0; c < h; c++ {
				sk += normX[c] * r.quantizeWeightElem(wkRow[c])
				sv += normX[c] * r.quantizeWeightElem(wvRow[c])
			}
			kRaw[row] = sk
			r.vCache[l][pos*kvDim+row] = sv
		}

		for head := 0; head < qHeads; head++ {
			for d := 0; d < halfDim; d++ {
				freq := r.invFreq[d]
				angle := float64(float32(pos) * freq)
				c := float32(math.Cos(angle))
				s := float32(math.Sin(angle))
				r0 := head*hd + d
				r1 := r0 + halfDim
				q0, q1 := qVec[r0], qVec[r1]
				qVec[r0] = q0*c - q1*s
				qVec[r1] = q0*s + q1*c
			}
		}
		for head := 0; head < kvHeads; head++ {
			for d := 0; d < halfDim; d++ {
				freq := r.invFreq[d]
				angle := float64(float32(pos) * freq)
				c := float32(math.Cos(angle))
				s := float32(math.Sin(angle))
				r0 := head*hd + d
				r1 := r0 + halfDim
				k0, k1 := kRaw[r0], kRaw[r1]
				r.kCache[l][pos*kvDim+r0] = k0*c - k1*s
				r.kCache[l][pos*kvDim+r1] = k0*s + k1*c
			}
		}

		group := qHeads / kvHeads
		scale := float32(1.0 / math.Sqrt(float64(hd)))
		scores := make([]float32, pos+1)
		for qh := 0; qh < qHeads; qh++ {
			kvh := qh / group
			qhSlice := qVec[qh*hd : (qh+1)*hd]
			maxS := float32(-1e30)
			for t := 0; t <= pos; t++ {
				kt := r.kCache[l][t*kvDim+kvh*hd : t*kvDim+(kvh+1)*hd]
				var dot float32
				for d := 0; d < hd; d++ {
					dot += qhSlice[d] * kt[d]
				}
				scores[t] = dot * scale
				if scores[t] > maxS {
					maxS = scores[t]
				}
			}
			var sumExp float32
			for t := 0; t <= pos; t++ {
				scores[t] = float32(math.Exp(float64(scores[t] - maxS)))
				sumExp += scores[t]
			}
			outHead := attnOut[qh*hd : (qh+1)*hd]
			clear(outHead)
			for t := 0; t <= pos; t++ {
				w := scores[t] / sumExp
				vt := r.vCache[l][t*kvDim+kvh*hd : t*kvDim+(kvh+1)*hd]
				for d := 0; d < hd; d++ {
					outHead[d] += w * vt[d]
				}
			}
		}

		for row := 0; row < h; row++ {
			var sum float32
			woRow := lw.WO[row*qDim : (row+1)*qDim]
			for c := 0; c < qDim; c++ {
				sum += attnOut[c] * r.quantizeWeightElem(woRow[c])
			}
			xAttn[row] = x[row] + sum
		}

		rmsNorm(xAttn, lw.PostNorm, normX)
		for row := 0; row < inter; row++ {
			var gSum, uSum float32
			wgRow := lw.WGate[row*h : (row+1)*h]
			wuRow := lw.WUp[row*h : (row+1)*h]
			for c := 0; c < h; c++ {
				gSum += normX[c] * r.quantizeWeightElem(wgRow[c])
				uSum += normX[c] * r.quantizeWeightElem(wuRow[c])
			}
			hb[row] = (gSum / (1.0 + float32(math.Exp(float64(-gSum))))) * uSum
		}
		for row := 0; row < h; row++ {
			var sum float32
			wdRow := lw.WDown[row*inter : (row+1)*inter]
			for c := 0; c < inter; c++ {
				sum += hb[c] * r.quantizeWeightElem(wdRow[c])
			}
			x[row] = xAttn[row] + sum
		}
	}

	rmsNorm(x, r.weights.FinalNorm, normX)
	logits := make([]float32, r.cfg.VocabSize)
	bestTok := int32(0)
	bestVal := float32(-1e30)
	for v := 0; v < r.cfg.VocabSize; v++ {
		var sum float32
		wRow := r.weights.LMHead[v*h : (v+1)*h]
		for c := 0; c < h; c++ {
			sum += normX[c] * r.quantizeWeightElem(wRow[c])
		}
		logits[v] = sum
		if sum > bestVal {
			bestVal = sum
			bestTok = int32(v)
		}
	}
	return bestTok, logits, nil
}

// StepVerify executes M = len(draftTokens) + 1 sequential target steps starting
// at pos with pendingToken followed by draftTokens, verifies the drafts via
// [nnspec.VerifyGreedy], and rolls the KV cache position back to
// pos + AcceptedCount + 1.
func (r *LlamaCPUReference) StepVerify(pendingToken int32, draftTokens []int32, pos int) (VerifyStepResult, error) {
	m := 1 + len(draftTokens)
	if m > Llama1BMaxVerifyM {
		return VerifyStepResult{}, fmt.Errorf("%w: verify M=%d exceeds max %d", ErrInvalidConfig, m, Llama1BMaxVerifyM)
	}
	if pos < 0 || pos+m > r.cfg.MaxSeqLen {
		return VerifyStepResult{}, fmt.Errorf("%w: pos=%d + M=%d exceeds max_seq_len=%d", ErrInvalidConfig, pos, m, r.cfg.MaxSeqLen)
	}
	tokensIn := make([]int32, 0, m)
	tokensIn = append(tokensIn, pendingToken)
	tokensIn = append(tokensIn, draftTokens...)

	targets := make([]int32, m)
	for i, tok := range tokensIn {
		pred, _, err := r.StepDecode(tok, pos+i)
		if err != nil {
			return VerifyStepResult{}, err
		}
		targets[i] = pred
	}
	vr := nnspec.VerifyGreedy(targets, draftTokens)
	emitted := make([]int32, 0, 1+len(vr.AcceptedTokens))
	emitted = append(emitted, pendingToken)
	emitted = append(emitted, vr.AcceptedTokens...)
	return VerifyStepResult{
		TargetTokens:   targets,
		AcceptedTokens: vr.AcceptedTokens,
		EmittedTokens:  emitted,
		BonusToken:     vr.BonusToken,
		NextTokenID:    vr.BonusToken,
		AcceptedCount:  vr.TotalEmitted,
		NewPos:         pos + vr.TotalEmitted,
	}, nil
}

func packModelWeightsBytes(cfg LlamaDecodeConfig, w *LlamaModelWeightsF32) (
	embedB, wqB, wkB, wvB, woB, wgateB, wupB, wdownB, lmHeadB []byte,
	attnNormF32, ffnNormF32 []float32,
) {
	cfg = cfg.withDefaults()
	encodeMatrix := func(src []float32) []byte {
		if cfg.WeightDType == WeightDTypeFP8 {
			out := make([]byte, len(src))
			for i, v := range src {
				out[i] = EncodeFP8E4M3(v / cfg.FP8Scale)
			}
			return out
		}
		out := make([]byte, len(src)*2)
		for i, v := range src {
			binary.LittleEndian.PutUint16(out[i*2:], EncodeBF16RNE(v))
		}
		return out
	}

	embedB = encodeMatrix(w.Embed)
	lmHeadB = encodeMatrix(w.LMHead)

	var allWQ, allWK, allWV, allWO, allWGate, allWUp, allWDown []float32
	for l := 0; l < cfg.NumHiddenLayers; l++ {
		lw := &w.Layers[l]
		attnNormF32 = append(attnNormF32, lw.InputNorm...)
		ffnNormF32 = append(ffnNormF32, lw.PostNorm...)
		allWQ = append(allWQ, lw.WQ...)
		allWK = append(allWK, lw.WK...)
		allWV = append(allWV, lw.WV...)
		allWO = append(allWO, lw.WO...)
		allWGate = append(allWGate, lw.WGate...)
		allWUp = append(allWUp, lw.WUp...)
		allWDown = append(allWDown, lw.WDown...)
	}
	wqB = encodeMatrix(allWQ)
	wkB = encodeMatrix(allWK)
	wvB = encodeMatrix(allWV)
	woB = encodeMatrix(allWO)
	wgateB = encodeMatrix(allWGate)
	wupB = encodeMatrix(allWUp)
	wdownB = encodeMatrix(allWDown)
	return
}

func float32SliceToBytes(s []float32) []byte {
	b := make([]byte, len(s)*4)
	for i, v := range s {
		binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
	}
	return b
}

func int32SliceToBytes(s []int32) []byte {
	b := make([]byte, len(s)*4)
	for i, v := range s {
		binary.LittleEndian.PutUint32(b[i*4:], uint32(v))
	}
	return b
}

// ErrBarrierTimeout matches an [*AbortError] whose cause is
// [stepdesc.AbortDeadline]: a grid barrier wait outlived the config's
// [LlamaDecodeConfig.BarrierTimeout].
var ErrBarrierTimeout = errors.New("cudalayer: grid barrier timed out")

// ErrSpinExhausted matches an [*AbortError] whose cause is
// [mega.AbortSpinExhausted]: a tile-ready or barrier wait exhausted its
// configured [LlamaDecodeConfig.SpinLimit].
var ErrSpinExhausted = errors.New("cudalayer: tile wait spin limit exhausted")

// An AbortError reports that the decode megakernel stopped early, at a
// grid barrier, and the [stepdesc] cause its abort word held: the barrier
// timed out ([stepdesc.AbortDeadline]) or the host raised one. The
// kernel's outputs are then incomplete.
type AbortError struct {
	Cause uint32

	// Barrier names the barrier where the first CTA saw the cause, such
	// as "attn" or "lm_head", and Layer is its decoder layer, or -1 for a
	// barrier outside the layers. Barrier is empty if no CTA recorded one.
	Barrier string
	Layer   int

	// Epoch is the barrier's number in the step, counting from 1, and
	// Arrived how many of the grid's CTAs had arrived at it. Missing
	// lists the CTAs that had not, each with the last barrier it reached
	// before the stop: epoch 0 for a CTA that was not yet resident, a
	// lower epoch for one still in an earlier phase.
	Epoch   uint32
	Arrived int
	Grid    int
	Missing []BarrierCTA
}

// A BarrierCTA is a CTA missing from a barrier that timed out, and the
// epoch of the last barrier it reached.
type BarrierCTA struct {
	CTA   int
	Epoch uint32
}

// megaBarrierSites names the megakernel's grid barriers, indexed by the
// site in MEGA_WHERE: each phase's barrier is the one that ends it.
var megaBarrierSites = []string{"embed", "attn_norm", "qkv", "rope", "attn", "o_proj", "ffn_norm", "gate_up", "down", "final_norm", "lm_head"}

// abortWords is the length of the megakernel's abort record for a grid of
// up to 256 CTAs: cause, where, epoch, arrivals, then one epoch per CTA.
const abortWords = 4 + 256

// abortError returns the error for the abort record w of a grid of grid
// CTAs, laid out as mega_grid_sync writes it.
func abortError(w []uint32, grid int) *AbortError {
	cause, where := w[0], w[1]
	e := &AbortError{Cause: cause, Layer: -1, Epoch: w[2], Arrived: int(w[3]), Grid: grid}
	if e.Epoch != 0 {
		for i := 0; i < grid && 4+i < len(w); i++ {
			if w[4+i] < e.Epoch {
				e.Missing = append(e.Missing, BarrierCTA{CTA: i, Epoch: w[4+i]})
			}
		}
	}
	site := int(where&0xff) - 1
	if site >= 0 && site < len(megaBarrierSites) {
		e.Barrier = megaBarrierSites[site]
		switch e.Barrier {
		case "embed", "final_norm", "lm_head":
		default:
			e.Layer = int(where >> 8)
		}
	}
	return e
}

func (e *AbortError) Error() string {
	at := ""
	switch {
	case e.Barrier != "" && e.Layer >= 0:
		at = fmt.Sprintf(" at the %s barrier of layer %d", e.Barrier, e.Layer)
	case e.Barrier != "":
		at = fmt.Sprintf(" at the %s barrier", e.Barrier)
	}
	msg := fmt.Sprintf("cudalayer: decode megakernel aborted%s: %s (cause %d)", at, mega.AbortName(e.Cause), e.Cause)
	if e.Epoch == 0 {
		return msg
	}
	msg += fmt.Sprintf("; %d of %d CTAs at barrier epoch %d", e.Arrived, e.Grid, e.Epoch)
	if len(e.Missing) > 0 {
		var b strings.Builder
		for i, m := range e.Missing {
			if i == 8 {
				fmt.Fprintf(&b, " and %d more", len(e.Missing)-i)
				break
			}
			if i > 0 {
				b.WriteString(", ")
			}
			fmt.Fprintf(&b, "%d at epoch %d", m.CTA, m.Epoch)
		}
		msg += "; missing CTA " + b.String()
	}
	return msg
}

// Is reports whether target is [ErrBarrierTimeout] or [ErrSpinExhausted] and
// e's cause matches.
func (e *AbortError) Is(target error) bool {
	return (target == ErrBarrierTimeout && e.Cause == mega.AbortDeadline) ||
		(target == ErrSpinExhausted && e.Cause == mega.AbortSpinExhausted)
}

// TraceLlamaDecodeMegakernelHostEmu runs the persistent Llama decode megakernel
// under [nnhostemu.Run] for M = 1 + len(draftTokens) tokens starting at
// basePos, returning the decoded [iket.Trace], the speculative
// verification result, and the M * VocabSize output logits.
//
// If a grid barrier stops the kernel, the error is an [*AbortError], the
// trace is nil, and the result holds only the accepted count, position and
// next token the kernel left, with the logits and KV cache as it left them.
func TraceLlamaDecodeMegakernelHostEmu(
	ctx context.Context,
	cfg LlamaDecodeConfig,
	weights *LlamaModelWeightsF32,
	pendingToken int32,
	draftTokens []int32,
	basePos int,
	kCacheInit, vCacheInit []float32,
) (*iket.Trace, VerifyStepResult, []float32, []float32, []float32, error) {
	return traceLlamaDecodeMegakernelHostEmu(ctx, cfg, weights, pendingToken, draftTokens, basePos, kCacheInit, vCacheInit, hostEmuOptions{})
}

// hostEmuOptions changes how traceLlamaDecodeMegakernelHostEmu runs the
// megakernel, for tests.
type hostEmuOptions struct {
	disableCausalMask bool
	gridCTAs          int      // CTAs to launch; 1 when zero
	abort             uint32   // the abort word before the launch
	flags             []string // extra compiler flags
}

func traceLlamaDecodeMegakernelHostEmu(
	ctx context.Context,
	cfg LlamaDecodeConfig,
	weights *LlamaModelWeightsF32,
	pendingToken int32,
	draftTokens []int32,
	basePos int,
	kCacheInit, vCacheInit []float32,
	opts hostEmuOptions,
) (*iket.Trace, VerifyStepResult, []float32, []float32, []float32, error) {
	if err := cfg.Validate(); err != nil {
		return nil, VerifyStepResult{}, nil, nil, nil, err
	}
	if weights == nil || len(weights.Layers) != cfg.NumHiddenLayers {
		return nil, VerifyStepResult{}, nil, nil, nil, fmt.Errorf("%w: nil or mismatched layer weights", ErrInvalidConfig)
	}
	cfg = cfg.withDefaults()
	m := 1 + len(draftTokens)
	if m <= 0 || m > Llama1BMaxVerifyM {
		return nil, VerifyStepResult{}, nil, nil, nil, fmt.Errorf("%w: verify M=%d outside [1, %d]", ErrInvalidConfig, m, Llama1BMaxVerifyM)
	}
	if basePos < 0 || basePos+m > cfg.MaxSeqLen {
		return nil, VerifyStepResult{}, nil, nil, nil, fmt.Errorf("%w: basePos=%d + M=%d exceeds max_seq_len=%d", ErrInvalidConfig, basePos, m, cfg.MaxSeqLen)
	}

	src, entry, err := LlamaDecodeMegakernelSource(cfg)
	if err != nil {
		return nil, VerifyStepResult{}, nil, nil, nil, err
	}

	dir, err := os.MkdirTemp("", "cudalayer-llama1b-emu-*")
	if err != nil {
		return nil, VerifyStepResult{}, nil, nil, nil, fmt.Errorf("cudalayer: temp dir: %w", err)
	}
	defer os.RemoveAll(dir)

	if err := os.WriteFile(filepath.Join(dir, "cudaprofile.cuh"), []byte(ring.Header), 0o644); err != nil {
		return nil, VerifyStepResult{}, nil, nil, nil, err
	}
	if err := os.WriteFile(filepath.Join(dir, "iket.cuh"), []byte(iket.Header), 0o644); err != nil {
		return nil, VerifyStepResult{}, nil, nil, nil, err
	}

	// cudahostemu executes CTAs sequentially rather than co-resident across SMs,
	// so launch a single CTA on host emulation to avoid cross-CTA spin-waiting.
	gridCTAs := max(opts.gridCTAs, 1)
	threads := cfg.ThreadsPerCTA
	profBuf, err := iket.NewBuffer(iket.Config{
		Grid:             [3]int{gridCTAs, 1, 1},
		Block:            [3]int{threads, 1, 1},
		MaxEventsPerWarp: max(256, cfg.NumHiddenLayers*16),
	})
	if err != nil {
		return nil, VerifyStepResult{}, nil, nil, nil, err
	}

	embedB, wqB, wkB, wvB, woB, wgateB, wupB, wdownB, lmHeadB, attnNormF32, ffnNormF32 := packModelWeightsBytes(cfg, weights)
	tokensIn := make([]int32, 0, m)
	tokensIn = append(tokensIn, pendingToken)
	tokensIn = append(tokensIn, draftTokens...)
	draftPad := make([]int32, max(1, len(draftTokens)))
	copy(draftPad, draftTokens)

	kvTotal := cfg.NumHiddenLayers * cfg.MaxSeqLen * cfg.NumKeyValueHeads * cfg.HeadDim
	kCacheBytes := make([]byte, kvTotal*4)
	vCacheBytes := make([]byte, kvTotal*4)
	if len(kCacheInit) == kvTotal {
		kCacheBytes = float32SliceToBytes(kCacheInit)
	}
	if len(vCacheInit) == kvTotal {
		vCacheBytes = float32SliceToBytes(vCacheInit)
	}

	wDTypeInt := 0
	if cfg.WeightDType == WeightDTypeFP8 {
		wDTypeInt = 1
	}
	disableMaskInt := 0
	if opts.disableCausalMask {
		disableMaskInt = 1
	}

	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	launch := fmt.Sprintf(
		"eg_emu_launch(dim3(%d), dim3(%d), 0, %s, prof, embed_w, all_attn_norm_w, all_wq, all_wk, all_wv, all_wo, all_ffn_norm_w, all_wgate, all_wup, all_wdown, final_norm_w, lm_head_w, k_cache, v_cache, (const int*)nullptr, tokens_in, draft_tokens, d_pos, target_tokens_out, accepted_tokens_out, d_num_accepted, d_next_token, x_buf, x_attn_buf, norm_x_buf, q_buf, k_raw_buf, attn_out_buf, hb_buf, logits_out, cta_best_val, cta_best_idx, bar_slot, abort, %d, %d, %d, %d, %ef, %d)",
		gridCTAs, threads, entry, m, len(draftTokens), cfg.PageSize, wDTypeInt, cfg.FP8Scale, disableMaskInt,
	)

	res, err := nnhostemu.Run(ctx, dir, nnhostemu.Program{
		Source: src,
		Flags:  append([]string{"-I", dir}, opts.flags...),
		Launch: launch,
		Buffers: []nnhostemu.Buffer{
			{Name: "prof", CType: "unsigned char", Data: profBuf},
			{Name: "embed_w", CType: "unsigned char", Data: embedB},
			{Name: "all_attn_norm_w", CType: "float", Data: float32SliceToBytes(attnNormF32)},
			{Name: "all_wq", CType: "unsigned char", Data: wqB},
			{Name: "all_wk", CType: "unsigned char", Data: wkB},
			{Name: "all_wv", CType: "unsigned char", Data: wvB},
			{Name: "all_wo", CType: "unsigned char", Data: woB},
			{Name: "all_ffn_norm_w", CType: "float", Data: float32SliceToBytes(ffnNormF32)},
			{Name: "all_wgate", CType: "unsigned char", Data: wgateB},
			{Name: "all_wup", CType: "unsigned char", Data: wupB},
			{Name: "all_wdown", CType: "unsigned char", Data: wdownB},
			{Name: "final_norm_w", CType: "float", Data: float32SliceToBytes(weights.FinalNorm)},
			{Name: "lm_head_w", CType: "unsigned char", Data: lmHeadB},
			{Name: "k_cache", CType: "float", Data: kCacheBytes},
			{Name: "v_cache", CType: "float", Data: vCacheBytes},
			{Name: "tokens_in", CType: "int", Data: int32SliceToBytes(tokensIn)},
			{Name: "draft_tokens", CType: "int", Data: int32SliceToBytes(draftPad)},
			{Name: "d_pos", CType: "int", Data: int32SliceToBytes([]int32{int32(basePos)})},
			{Name: "target_tokens_out", CType: "int", Data: make([]byte, m*4)},
			{Name: "accepted_tokens_out", CType: "int", Data: make([]byte, m*4)},
			{Name: "d_num_accepted", CType: "int", Data: make([]byte, 4)},
			{Name: "d_next_token", CType: "int", Data: make([]byte, 4)},
			{Name: "x_buf", CType: "float", Data: make([]byte, m*cfg.HiddenSize*4)},
			{Name: "x_attn_buf", CType: "float", Data: make([]byte, m*cfg.HiddenSize*4)},
			{Name: "norm_x_buf", CType: "float", Data: make([]byte, m*cfg.HiddenSize*4)},
			{Name: "q_buf", CType: "float", Data: make([]byte, m*qDim*4)},
			{Name: "k_raw_buf", CType: "float", Data: make([]byte, m*kvDim*4)},
			{Name: "attn_out_buf", CType: "float", Data: make([]byte, m*qDim*4)},
			{Name: "hb_buf", CType: "float", Data: make([]byte, m*cfg.IntermediateSize*4)},
			{Name: "logits_out", CType: "float", Data: make([]byte, m*cfg.VocabSize*4)},
			{Name: "cta_best_val", CType: "float", Data: make([]byte, m*gridCTAs*4)},
			{Name: "cta_best_idx", CType: "int", Data: make([]byte, m*gridCTAs*4)},
			{Name: "bar_slot", CType: "unsigned long long", Data: make([]byte, cfg.barSlotWords()*8)},
			{Name: "abort", CType: "unsigned", Data: binary.LittleEndian.AppendUint32(make([]byte, 0, 4*(4+gridCTAs)), opts.abort)[:4*(4+gridCTAs)]},
		},
	})
	if err != nil {
		return nil, VerifyStepResult{}, nil, nil, nil, fmt.Errorf("cudalayer: hostemu: %w", err)
	}

	readInts := func(b []byte) []int32 {
		out := make([]int32, len(b)/4)
		for i := range out {
			out[i] = int32(binary.LittleEndian.Uint32(b[i*4:]))
		}
		return out
	}
	readFloats := func(b []byte) []float32 {
		out := make([]float32, len(b)/4)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
		}
		return out
	}
	readUints := func(b []byte) []uint32 {
		out := make([]uint32, len(b)/4)
		for i := range out {
			out[i] = binary.LittleEndian.Uint32(b[i*4:])
		}
		return out
	}

	if c := binary.LittleEndian.Uint32(res["abort"]); c != mega.AbortNone {
		left := VerifyStepResult{
			AcceptedCount: int(readInts(res["d_num_accepted"])[0]),
			NewPos:        int(readInts(res["d_pos"])[0]),
			NextTokenID:   readInts(res["d_next_token"])[0],
		}
		return nil, left, readFloats(res["logits_out"]), readFloats(res["k_cache"]), readFloats(res["v_cache"]), abortError(readUints(res["abort"]), gridCTAs)
	}

	it, err := iket.Decode(res["prof"], iket.LaunchInfo{
		ContextID:  0,
		GridID:     1,
		KernelName: entry,
		Grid:       [3]int{gridCTAs, 1, 1},
		Block:      [3]int{threads, 1, 1},
		Names:      LlamaMegakernelIKETEventNames(),
	})
	if err != nil {
		return nil, VerifyStepResult{}, nil, nil, nil, fmt.Errorf("cudalayer: decode IKET: %w", err)
	}

	targets := readInts(res["target_tokens_out"])
	accRaw := readInts(res["accepted_tokens_out"])
	numAcc := int(readInts(res["d_num_accepted"])[0])
	newPos := int(readInts(res["d_pos"])[0])
	nextTok := readInts(res["d_next_token"])[0]

	var accepted []int32
	if numAcc > 1 {
		accepted = append(accepted, accRaw[:numAcc-1]...)
	}
	emitted := make([]int32, 0, numAcc)
	emitted = append(emitted, pendingToken)
	emitted = append(emitted, accepted...)

	vr := VerifyStepResult{
		TargetTokens:   targets,
		AcceptedTokens: accepted,
		EmittedTokens:  emitted,
		BonusToken:     nextTok,
		NextTokenID:    nextTok,
		AcceptedCount:  numAcc,
		NewPos:         newPos,
	}
	return it, vr, readFloats(res["logits_out"]), readFloats(res["k_cache"]), readFloats(res["v_cache"]), nil
}

// LlamaDecodeMegakernelGPU owns the compiled module, device weight buffers,
// KV cache, and scratchpad for executing the persistent Llama decode megakernel
// on a CUDA device. A step whose grid barrier times out or sees a raised
// cause fails with an [*AbortError].
type LlamaDecodeMegakernelGPU struct {
	dev               *cuda.Device
	cfg               LlamaDecodeConfig
	entry             string
	mod               *cuda.Module
	fn                decodeKernel
	stream            decodeStream
	ownStream         bool // the runner made stream and closes it
	toFree            []func()
	disableCausalMask int32

	dProf            cuda.Slice[byte]
	hostProfTemplate []byte
	dEmbed           cuda.Slice[byte]
	dAttnNorm        cuda.Slice[float32]
	dWQ              cuda.Slice[byte]
	dWK              cuda.Slice[byte]
	dWV              cuda.Slice[byte]
	dWO              cuda.Slice[byte]
	dFFNNorm         cuda.Slice[float32]
	dWGate           cuda.Slice[byte]
	dWUp             cuda.Slice[byte]
	dWDown           cuda.Slice[byte]
	dFinalNorm       cuda.Slice[float32]
	dLMHead          cuda.Slice[byte]
	dKCache          cuda.Slice[float32]
	dVCache          cuda.Slice[float32]
	dTokensIn        cuda.Slice[int32]
	dDraftTokens     cuda.Slice[int32]
	dPos             cuda.Slice[int32]
	dTargetTokens    cuda.Slice[int32]
	dAcceptedTokens  cuda.Slice[int32]
	dNumAccepted     cuda.Slice[int32]
	dNextToken       cuda.Slice[int32]
	dX               cuda.Slice[float32]
	dXAttn           cuda.Slice[float32]
	dNormX           cuda.Slice[float32]
	dQ               cuda.Slice[float32]
	dKRaw            cuda.Slice[float32]
	dAttnOut         cuda.Slice[float32]
	dHB              cuda.Slice[float32]
	dLogits          cuda.Slice[float32]
	dCTABestVal      cuda.Slice[float32]
	dCTABestIdx      cuda.Slice[int32]
	dBarSlot         cuda.Slice[uint32] // the 64-bit grid barrier counter, as two words
	dAbort           cuda.Slice[uint32] // the abort record, abortWords long

	// maxGrid is the most CTAs the launch's SMs hold at once, and sms
	// those SMs.
	maxGrid int
	sms     int
}

// Residency returns the runner's grid in CTAs, the most CTAs the SMs its
// launches may use hold at once, and that SM count, as the driver
// reported them when the runner was built.
func (g *LlamaDecodeMegakernelGPU) Residency() (grid, maxGrid, sms int) {
	return g.cfg.GridCTAs, g.maxGrid, g.sms
}

// NewLlamaDecodeMegakernelGPU compiles and loads the persistent Llama decode
// megakernel on dev and uploads weights. With [WithDecodeStream] it launches
// on the caller's stream, such as a green context's, instead of its own.
func NewLlamaDecodeMegakernelGPU(ctx context.Context, dev *cuda.Device, cfg LlamaDecodeConfig, weights *LlamaModelWeightsF32, opts ...DecodeOption) (*LlamaDecodeMegakernelGPU, error) {
	if dev == nil {
		return nil, errors.New("cudalayer: nil CUDA device")
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if weights == nil || len(weights.Layers) != cfg.NumHiddenLayers {
		return nil, fmt.Errorf("%w: nil or mismatched layer weights", ErrInvalidConfig)
	}
	cfg = cfg.withDefaults()
	smCount, _ := dev.MultiprocessorCount()
	cfg, stream, sms, err := decodeSetup(dev, smCount, cfg, opts)
	if err != nil {
		return nil, err
	}

	src, entry, err := LlamaDecodeMegakernelSource(cfg)
	if err != nil {
		return nil, err
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return nil, fmt.Errorf("cudalayer: compute capability: %w", err)
	}
	arch := fmt.Sprintf("sm_%d%d", major, minor)
	if major >= 9 {
		arch += "a"
	}

	cm, err := nvrtc.Compile(
		src,
		nvrtc.WithContext(ctx),
		nvrtc.WithName("llama1b_decode_megakernel.cu"),
		nvrtc.WithHeader("cudaprofile.cuh", ring.Header),
		nvrtc.WithHeader("iket.cuh", iket.Header),
		nvrtc.WithPhysicalArchTarget(arch),
		nvrtc.WithStandard("c++17"),
	)
	if err != nil {
		return nil, fmt.Errorf("cudalayer: compile megakernel for %s: %w", arch, err)
	}
	mod, err := cm.LoadModule(dev)
	if err != nil {
		return nil, fmt.Errorf("cudalayer: load megakernel module: %w", err)
	}
	fn, err := mod.Function(entry)
	if err != nil {
		_ = mod.Close()
		return nil, fmt.Errorf("cudalayer: lookup %s: %w", entry, err)
	}
	if stream != nil {
		// A caller's stream is checked against the SMs the driver
		// gives it, so a green context's grid cannot claim more.
		n, err := streamSMs(stream)
		if err == nil && n < sms {
			err = fmt.Errorf("%w: decode stream holds %d SMs, not %d", ErrInvalidConfig, n, sms)
		}
		if err != nil {
			_ = mod.Close()
			return nil, err
		}
	}
	maxGrid, err := residentGrid(dev, fn, cfg.ThreadsPerCTA, sms)
	if err == nil {
		err = checkResident(cfg, maxGrid)
	}
	if err != nil {
		_ = mod.Close()
		return nil, err
	}
	ownStream := stream == nil
	if ownStream {
		if stream, err = dev.NewStream(); err != nil {
			_ = mod.Close()
			return nil, fmt.Errorf("cudalayer: create stream: %w", err)
		}
	}

	runner := &LlamaDecodeMegakernelGPU{
		dev:       dev,
		cfg:       cfg,
		entry:     entry,
		mod:       mod,
		fn:        fn,
		stream:    stream,
		ownStream: ownStream,
		maxGrid:   maxGrid,
		sms:       sms,
	}
	ok := false
	defer func() {
		if !ok {
			_ = runner.Close()
		}
	}()

	allocBytes := func(host []byte) (cuda.Slice[byte], error) {
		d, err := cuda.Alloc[byte](dev, len(host))
		if err != nil {
			return cuda.Slice[byte]{}, err
		}
		runner.toFree = append(runner.toFree, func() { _ = d.Close() })
		if err := d.CopyFromHost(host); err != nil {
			return cuda.Slice[byte]{}, err
		}
		return d, nil
	}
	allocFloats := func(host []float32) (cuda.Slice[float32], error) {
		d, err := cuda.Alloc[float32](dev, len(host))
		if err != nil {
			return cuda.Slice[float32]{}, err
		}
		runner.toFree = append(runner.toFree, func() { _ = d.Close() })
		if err := d.CopyFromHost(host); err != nil {
			return cuda.Slice[float32]{}, err
		}
		return d, nil
	}
	allocInts := func(n int) (cuda.Slice[int32], error) {
		d, err := cuda.Alloc[int32](dev, n)
		if err != nil {
			return cuda.Slice[int32]{}, err
		}
		runner.toFree = append(runner.toFree, func() { _ = d.Close() })
		if err := d.CopyFromHost(make([]int32, n)); err != nil {
			return cuda.Slice[int32]{}, err
		}
		return d, nil
	}
	allocUints := func(n int) (cuda.Slice[uint32], error) {
		d, err := cuda.Alloc[uint32](dev, n)
		if err != nil {
			return cuda.Slice[uint32]{}, err
		}
		runner.toFree = append(runner.toFree, func() { _ = d.Close() })
		if err := d.CopyFromHost(make([]uint32, n)); err != nil {
			return cuda.Slice[uint32]{}, err
		}
		return d, nil
	}

	profTemplate, err := iket.NewBuffer(iket.Config{
		Grid:             [3]int{cfg.GridCTAs, 1, 1},
		Block:            [3]int{cfg.ThreadsPerCTA, 1, 1},
		MaxEventsPerWarp: max(256, cfg.NumHiddenLayers*16),
	})
	if err != nil {
		return nil, err
	}
	runner.hostProfTemplate = profTemplate
	if runner.dProf, err = allocBytes(profTemplate); err != nil {
		return nil, err
	}

	embedB, wqB, wkB, wvB, woB, wgateB, wupB, wdownB, lmHeadB, attnNormF32, ffnNormF32 := packModelWeightsBytes(cfg, weights)
	if runner.dEmbed, err = allocBytes(embedB); err != nil {
		return nil, err
	}
	if runner.dAttnNorm, err = allocFloats(attnNormF32); err != nil {
		return nil, err
	}
	if runner.dWQ, err = allocBytes(wqB); err != nil {
		return nil, err
	}
	if runner.dWK, err = allocBytes(wkB); err != nil {
		return nil, err
	}
	if runner.dWV, err = allocBytes(wvB); err != nil {
		return nil, err
	}
	if runner.dWO, err = allocBytes(woB); err != nil {
		return nil, err
	}
	if runner.dFFNNorm, err = allocFloats(ffnNormF32); err != nil {
		return nil, err
	}
	if runner.dWGate, err = allocBytes(wgateB); err != nil {
		return nil, err
	}
	if runner.dWUp, err = allocBytes(wupB); err != nil {
		return nil, err
	}
	if runner.dWDown, err = allocBytes(wdownB); err != nil {
		return nil, err
	}
	if runner.dFinalNorm, err = allocFloats(weights.FinalNorm); err != nil {
		return nil, err
	}
	if runner.dLMHead, err = allocBytes(lmHeadB); err != nil {
		return nil, err
	}

	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	kvTotal := cfg.NumHiddenLayers * cfg.MaxSeqLen * kvDim
	if runner.dKCache, err = allocFloats(make([]float32, kvTotal)); err != nil {
		return nil, err
	}
	if runner.dVCache, err = allocFloats(make([]float32, kvTotal)); err != nil {
		return nil, err
	}
	if runner.dTokensIn, err = allocInts(Llama1BMaxVerifyM); err != nil {
		return nil, err
	}
	if runner.dDraftTokens, err = allocInts(Llama1BMaxVerifyM); err != nil {
		return nil, err
	}
	if runner.dPos, err = allocInts(1); err != nil {
		return nil, err
	}
	if runner.dTargetTokens, err = allocInts(Llama1BMaxVerifyM); err != nil {
		return nil, err
	}
	if runner.dAcceptedTokens, err = allocInts(Llama1BMaxVerifyM); err != nil {
		return nil, err
	}
	if runner.dNumAccepted, err = allocInts(1); err != nil {
		return nil, err
	}
	if runner.dNextToken, err = allocInts(1); err != nil {
		return nil, err
	}
	if runner.dX, err = allocFloats(make([]float32, Llama1BMaxVerifyM*cfg.HiddenSize)); err != nil {
		return nil, err
	}
	if runner.dXAttn, err = allocFloats(make([]float32, Llama1BMaxVerifyM*cfg.HiddenSize)); err != nil {
		return nil, err
	}
	if runner.dNormX, err = allocFloats(make([]float32, Llama1BMaxVerifyM*cfg.HiddenSize)); err != nil {
		return nil, err
	}
	if runner.dQ, err = allocFloats(make([]float32, Llama1BMaxVerifyM*qDim)); err != nil {
		return nil, err
	}
	if runner.dKRaw, err = allocFloats(make([]float32, Llama1BMaxVerifyM*kvDim)); err != nil {
		return nil, err
	}
	if runner.dAttnOut, err = allocFloats(make([]float32, Llama1BMaxVerifyM*qDim)); err != nil {
		return nil, err
	}
	if runner.dHB, err = allocFloats(make([]float32, Llama1BMaxVerifyM*cfg.IntermediateSize)); err != nil {
		return nil, err
	}
	if runner.dLogits, err = allocFloats(make([]float32, Llama1BMaxVerifyM*cfg.VocabSize)); err != nil {
		return nil, err
	}
	if runner.dCTABestVal, err = allocFloats(make([]float32, Llama1BMaxVerifyM*cfg.GridCTAs)); err != nil {
		return nil, err
	}
	if runner.dCTABestIdx, err = allocInts(Llama1BMaxVerifyM * cfg.GridCTAs); err != nil {
		return nil, err
	}
	if runner.dBarSlot, err = allocUints(cfg.barSlotWords() * 2); err != nil {
		return nil, err
	}
	if runner.dAbort, err = allocUints(abortWords); err != nil {
		return nil, err
	}

	ok = true
	return runner, nil
}

// Close releases all device allocations, stream, and compiled module.
func (g *LlamaDecodeMegakernelGPU) Close() error {
	if g == nil {
		return nil
	}
	for i := len(g.toFree) - 1; i >= 0; i-- {
		g.toFree[i]()
	}
	g.toFree = nil
	var err error
	if g.stream != nil && g.ownStream {
		err = errors.Join(err, g.stream.Close())
	}
	g.stream = nil
	if g.mod != nil {
		err = errors.Join(err, g.mod.Close())
		g.mod = nil
	}
	return err
}

func (g *LlamaDecodeMegakernelGPU) runStep(
	ctx context.Context,
	pendingToken int32,
	draftTokens []int32,
	pos int,
	wantIKET bool,
	wantLogits bool,
) (*iket.Trace, VerifyStepResult, []float32, error) {
	if g == nil || g.fn == nil {
		return nil, VerifyStepResult{}, nil, errors.New("cudalayer: closed or nil LlamaDecodeMegakernelGPU")
	}
	m := 1 + len(draftTokens)
	if m <= 0 || m > Llama1BMaxVerifyM {
		return nil, VerifyStepResult{}, nil, fmt.Errorf("%w: verify M=%d outside [1, %d]", ErrInvalidConfig, m, Llama1BMaxVerifyM)
	}
	if pos < 0 || pos+m > g.cfg.MaxSeqLen {
		return nil, VerifyStepResult{}, nil, fmt.Errorf("%w: pos=%d + M=%d exceeds max_seq_len=%d", ErrInvalidConfig, pos, m, g.cfg.MaxSeqLen)
	}

	tokensPad := make([]int32, Llama1BMaxVerifyM)
	tokensPad[0] = pendingToken
	copy(tokensPad[1:], draftTokens)
	if err := g.dTokensIn.CopyFromHost(tokensPad); err != nil {
		return nil, VerifyStepResult{}, nil, err
	}
	draftPad := make([]int32, Llama1BMaxVerifyM)
	copy(draftPad, draftTokens)
	if err := g.dDraftTokens.CopyFromHost(draftPad); err != nil {
		return nil, VerifyStepResult{}, nil, err
	}
	if err := g.dPos.CopyFromHost([]int32{int32(pos)}); err != nil {
		return nil, VerifyStepResult{}, nil, err
	}
	if err := g.dBarSlot.CopyFromHost(make([]uint32, g.cfg.barSlotWords()*2)); err != nil {
		return nil, VerifyStepResult{}, nil, err
	}
	if err := g.dAbort.CopyFromHost(make([]uint32, abortWords)); err != nil {
		return nil, VerifyStepResult{}, nil, err
	}
	if wantIKET {
		if err := g.dProf.CopyFromHost(g.hostProfTemplate); err != nil {
			return nil, VerifyStepResult{}, nil, err
		}
	}

	var pProf uint64
	if wantIKET {
		pProf = uint64(g.dProf.Ptr())
	}
	var pLogits uint64
	if wantLogits {
		pLogits = uint64(g.dLogits.Ptr())
	}
	pEmbed := uint64(g.dEmbed.Ptr())
	pAttnNorm := uint64(g.dAttnNorm.Ptr())
	pWQ := uint64(g.dWQ.Ptr())
	pWK := uint64(g.dWK.Ptr())
	pWV := uint64(g.dWV.Ptr())
	pWO := uint64(g.dWO.Ptr())
	pFFNNorm := uint64(g.dFFNNorm.Ptr())
	pWGate := uint64(g.dWGate.Ptr())
	pWUp := uint64(g.dWUp.Ptr())
	pWDown := uint64(g.dWDown.Ptr())
	pFinalNorm := uint64(g.dFinalNorm.Ptr())
	pLMHead := uint64(g.dLMHead.Ptr())
	pKCache := uint64(g.dKCache.Ptr())
	pVCache := uint64(g.dVCache.Ptr())
	var pBlockTable uint64
	pTokensIn := uint64(g.dTokensIn.Ptr())
	pDraftTokens := uint64(g.dDraftTokens.Ptr())
	pPos := uint64(g.dPos.Ptr())
	pTargetTokens := uint64(g.dTargetTokens.Ptr())
	pAcceptedTokens := uint64(g.dAcceptedTokens.Ptr())
	pNumAccepted := uint64(g.dNumAccepted.Ptr())
	pNextToken := uint64(g.dNextToken.Ptr())
	pX := uint64(g.dX.Ptr())
	pXAttn := uint64(g.dXAttn.Ptr())
	pNormX := uint64(g.dNormX.Ptr())
	pQ := uint64(g.dQ.Ptr())
	pKRaw := uint64(g.dKRaw.Ptr())
	pAttnOut := uint64(g.dAttnOut.Ptr())
	pHB := uint64(g.dHB.Ptr())
	pCTABestVal := uint64(g.dCTABestVal.Ptr())
	pCTABestIdx := uint64(g.dCTABestIdx.Ptr())
	pBarSlot := uint64(g.dBarSlot.Ptr())
	pAbort := uint64(g.dAbort.Ptr())

	nTokens := int32(m)
	nDraft := int32(len(draftTokens))
	pageSize := int32(g.cfg.PageSize)
	wDType := int32(0)
	if g.cfg.WeightDType == WeightDTypeFP8 {
		wDType = 1
	}
	fp8Scale := g.cfg.FP8Scale
	disableMask := g.disableCausalMask

	args := []unsafe.Pointer{
		unsafe.Pointer(&pProf),
		unsafe.Pointer(&pEmbed),
		unsafe.Pointer(&pAttnNorm),
		unsafe.Pointer(&pWQ),
		unsafe.Pointer(&pWK),
		unsafe.Pointer(&pWV),
		unsafe.Pointer(&pWO),
		unsafe.Pointer(&pFFNNorm),
		unsafe.Pointer(&pWGate),
		unsafe.Pointer(&pWUp),
		unsafe.Pointer(&pWDown),
		unsafe.Pointer(&pFinalNorm),
		unsafe.Pointer(&pLMHead),
		unsafe.Pointer(&pKCache),
		unsafe.Pointer(&pVCache),
		unsafe.Pointer(&pBlockTable),
		unsafe.Pointer(&pTokensIn),
		unsafe.Pointer(&pDraftTokens),
		unsafe.Pointer(&pPos),
		unsafe.Pointer(&pTargetTokens),
		unsafe.Pointer(&pAcceptedTokens),
		unsafe.Pointer(&pNumAccepted),
		unsafe.Pointer(&pNextToken),
		unsafe.Pointer(&pX),
		unsafe.Pointer(&pXAttn),
		unsafe.Pointer(&pNormX),
		unsafe.Pointer(&pQ),
		unsafe.Pointer(&pKRaw),
		unsafe.Pointer(&pAttnOut),
		unsafe.Pointer(&pHB),
		unsafe.Pointer(&pLogits),
		unsafe.Pointer(&pCTABestVal),
		unsafe.Pointer(&pCTABestIdx),
		unsafe.Pointer(&pBarSlot),
		unsafe.Pointer(&pAbort),
		unsafe.Pointer(&nTokens),
		unsafe.Pointer(&nDraft),
		unsafe.Pointer(&pageSize),
		unsafe.Pointer(&wDType),
		unsafe.Pointer(&fp8Scale),
		unsafe.Pointer(&disableMask),
	}

	if err := g.launch(ctx, args); err != nil {
		return nil, VerifyStepResult{}, nil, err
	}
	abort := make([]uint32, abortWords)
	if err := g.dAbort.CopyToHost(abort); err != nil {
		return nil, VerifyStepResult{}, nil, err
	}
	if abort[0] != mega.AbortNone {
		return nil, VerifyStepResult{}, nil, abortError(abort, g.cfg.GridCTAs)
	}

	targets := make([]int32, Llama1BMaxVerifyM)
	if err := g.dTargetTokens.CopyToHost(targets); err != nil {
		return nil, VerifyStepResult{}, nil, err
	}
	targets = targets[:m]

	accRaw := make([]int32, Llama1BMaxVerifyM)
	if err := g.dAcceptedTokens.CopyToHost(accRaw); err != nil {
		return nil, VerifyStepResult{}, nil, err
	}
	numAccBuf := make([]int32, 1)
	if err := g.dNumAccepted.CopyToHost(numAccBuf); err != nil {
		return nil, VerifyStepResult{}, nil, err
	}
	posBuf := make([]int32, 1)
	if err := g.dPos.CopyToHost(posBuf); err != nil {
		return nil, VerifyStepResult{}, nil, err
	}
	nextBuf := make([]int32, 1)
	if err := g.dNextToken.CopyToHost(nextBuf); err != nil {
		return nil, VerifyStepResult{}, nil, err
	}

	numAcc := int(numAccBuf[0])
	var accepted []int32
	if numAcc > 1 {
		accepted = append(accepted, accRaw[:numAcc-1]...)
	}
	emitted := make([]int32, 0, numAcc)
	emitted = append(emitted, pendingToken)
	emitted = append(emitted, accepted...)

	vr := VerifyStepResult{
		TargetTokens:   targets,
		AcceptedTokens: accepted,
		EmittedTokens:  emitted,
		BonusToken:     nextBuf[0],
		NextTokenID:    nextBuf[0],
		AcceptedCount:  numAcc,
		NewPos:         int(posBuf[0]),
	}

	var it *iket.Trace
	if wantIKET {
		profOut := make([]byte, len(g.hostProfTemplate))
		if err := g.dProf.CopyToHost(profOut); err != nil {
			return nil, VerifyStepResult{}, nil, err
		}
		var err error
		it, err = iket.Decode(profOut, iket.LaunchInfo{
			ContextID:  0,
			GridID:     1,
			KernelName: g.entry,
			Grid:       [3]int{g.cfg.GridCTAs, 1, 1},
			Block:      [3]int{g.cfg.ThreadsPerCTA, 1, 1},
			Names:      LlamaMegakernelIKETEventNames(),
		})
		if err != nil {
			return nil, VerifyStepResult{}, nil, fmt.Errorf("cudalayer: decode IKET: %w", err)
		}
		if it.ResolveTimerResolutionNs() == 0 {
			it.TimerResolutionNs = iket.DefaultGlobalTimerToleranceNs
		}
	}

	var logits []float32
	if wantLogits {
		logitsAll := make([]float32, Llama1BMaxVerifyM*g.cfg.VocabSize)
		if err := g.dLogits.CopyToHost(logitsAll); err != nil {
			return nil, VerifyStepResult{}, nil, err
		}
		logits = logitsAll[:m*g.cfg.VocabSize]
	}

	return it, vr, logits, nil
}

// StepDecode executes one persistent megakernel decode step (M=1) at pos and
// returns the greedy argmax next token ID.
func (g *LlamaDecodeMegakernelGPU) StepDecode(ctx context.Context, tokenID int32, pos int) (int32, error) {
	_, vr, _, err := g.runStep(ctx, tokenID, nil, pos, false, false)
	if err != nil {
		return 0, err
	}
	return vr.NextTokenID, nil
}

// StepVerify executes one persistent megakernel speculative verification step
// over M = 1 + len(draftTokens) tokens starting at pos.
func (g *LlamaDecodeMegakernelGPU) StepVerify(ctx context.Context, pendingToken int32, draftTokens []int32, pos int) (VerifyStepResult, error) {
	_, vr, _, err := g.runStep(ctx, pendingToken, draftTokens, pos, false, false)
	return vr, err
}

// StepVerifyWithIKET executes one persistent megakernel speculative verification
// step with live iket.cuh instrumentation and returns the decoded IKET trace,
// verification result, and output logits.
func (g *LlamaDecodeMegakernelGPU) StepVerifyWithIKET(ctx context.Context, pendingToken int32, draftTokens []int32, pos int) (*iket.Trace, VerifyStepResult, []float32, error) {
	return g.runStep(ctx, pendingToken, draftTokens, pos, true, true)
}

// SetDisableCausalMaskForTest toggles the disable_causal_mask kernel parameter
// for planted causal-leakage negative controls (token m=0 sees KV from m>0).
func (g *LlamaDecodeMegakernelGPU) SetDisableCausalMaskForTest(disable bool) {
	if disable {
		g.disableCausalMask = 1
	} else {
		g.disableCausalMask = 0
	}
}

// DraftProposer proposes up to maxDraft speculative continuation token IDs
// given the committed token history ending with pendingToken (for example, an
// EAGLE-style draft head, early-exit layer drafter, small draft model, or
// prompt-lookup n-gram drafter).
type DraftProposer interface {
	Propose(ctx context.Context, history []int32, pendingToken int32, maxDraft int) ([]int32, error)
}

// SpeculateWithProposer obtains up to maxDraft draft tokens from proposer (such
// as an EAGLE-style draft head or small draft model for chat workloads) and
// verifies all M = 1 + len(drafts) tokens in a single persistent megakernel
// launch at pos.
func (g *LlamaDecodeMegakernelGPU) SpeculateWithProposer(
	ctx context.Context,
	proposer DraftProposer,
	history []int32,
	pendingToken int32,
	maxDraft int,
	pos int,
) (VerifyStepResult, error) {
	if maxDraft < 0 {
		return VerifyStepResult{}, fmt.Errorf("%w: negative maxDraft=%d", ErrInvalidConfig, maxDraft)
	}
	if maxDraft > Llama1BMaxVerifyM-1 {
		maxDraft = Llama1BMaxVerifyM - 1
	}
	var drafts []int32
	if proposer != nil && maxDraft > 0 {
		var err error
		drafts, err = proposer.Propose(ctx, history, pendingToken, maxDraft)
		if err != nil {
			return VerifyStepResult{}, err
		}
		if len(drafts) > maxDraft {
			drafts = drafts[:maxDraft]
		}
		if rem := g.cfg.MaxSeqLen - pos - 1; len(drafts) > rem {
			drafts = drafts[:max(0, rem)]
		}
	}
	return g.StepVerify(ctx, pendingToken, drafts, pos)
}

// SpeculateWithNgram drafts up to maxDraft tokens from history + pendingToken
// using drafter (effective on code-edit and summarization workloads), verifies
// all M = 1 + len(drafts) tokens in a single persistent megakernel launch at
// pos, feeds the emitted tokens back into drafter, and returns the verification
// result.
func (g *LlamaDecodeMegakernelGPU) SpeculateWithNgram(
	ctx context.Context,
	drafter *nnspec.NgramDrafter,
	history []int32,
	pendingToken int32,
	maxDraft int,
	pos int,
) (VerifyStepResult, error) {
	if maxDraft < 0 {
		return VerifyStepResult{}, fmt.Errorf("%w: negative maxDraft=%d", ErrInvalidConfig, maxDraft)
	}
	if maxDraft > Llama1BMaxVerifyM-1 {
		maxDraft = Llama1BMaxVerifyM - 1
	}
	var drafts []int32
	if drafter != nil && maxDraft > 0 {
		queryCtx := make([]int32, 0, len(history)+1)
		queryCtx = append(queryCtx, history...)
		queryCtx = append(queryCtx, pendingToken)
		drafts = drafter.Draft(queryCtx, maxDraft)
		if rem := g.cfg.MaxSeqLen - pos - 1; len(drafts) > rem {
			drafts = drafts[:max(0, rem)]
		}
	}
	vr, err := g.StepVerify(ctx, pendingToken, drafts, pos)
	if err != nil {
		return VerifyStepResult{}, err
	}
	if drafter != nil && len(vr.EmittedTokens) > 0 {
		drafter.Feed(vr.EmittedTokens)
	}
	return vr, nil
}

// CorruptFinalNormForTest overwrites the device final_norm_w buffer with
// mutated values for planted negative-control verification, returning a restore
// function.
func (g *LlamaDecodeMegakernelGPU) CorruptFinalNormForTest(corrupted []float32) (func() error, error) {
	if g == nil || len(corrupted) != g.cfg.HiddenSize {
		return nil, ErrInvalidConfig
	}
	orig := make([]float32, g.cfg.HiddenSize)
	if err := g.dFinalNorm.CopyToHost(orig); err != nil {
		return nil, err
	}
	if err := g.dFinalNorm.CopyFromHost(corrupted); err != nil {
		return nil, err
	}
	return func() error {
		return g.dFinalNorm.CopyFromHost(orig)
	}, nil
}

// CorruptLMHeadForTest overwrites the device lm_head_w buffer with a biased row
// so argmax shifts deterministically for planted negative-control verification,
// returning a restore function.
func (g *LlamaDecodeMegakernelGPU) CorruptLMHeadForTest(forcedToken int, scale float32) (func() error, error) {
	if g == nil || forcedToken < 0 || forcedToken >= g.cfg.VocabSize {
		return nil, ErrInvalidConfig
	}
	nBytes := g.dLMHead.Len()
	orig := make([]byte, nBytes)
	if err := g.dLMHead.CopyToHost(orig); err != nil {
		return nil, err
	}
	mut := make([]byte, nBytes)
	h := g.cfg.HiddenSize
	if g.cfg.WeightDType == WeightDTypeFP8 {
		posByte := EncodeFP8E4M3(scale / g.cfg.FP8Scale)
		negByte := EncodeFP8E4M3(-scale / g.cfg.FP8Scale)
		for v := 0; v < g.cfg.VocabSize; v++ {
			b := negByte
			if v == forcedToken {
				b = posByte
			}
			for c := 0; c < h; c++ {
				mut[v*h+c] = b
			}
		}
	} else {
		posBits := EncodeBF16RNE(scale)
		negBits := EncodeBF16RNE(-scale)
		for v := 0; v < g.cfg.VocabSize; v++ {
			bits := negBits
			if v == forcedToken {
				bits = posBits
			}
			for c := 0; c < h; c++ {
				binary.LittleEndian.PutUint16(mut[(v*h+c)*2:], bits)
			}
		}
	}
	if err := g.dLMHead.CopyFromHost(mut); err != nil {
		return nil, err
	}
	return func() error {
		return g.dLMHead.CopyFromHost(orig)
	}, nil
}

// FormatStageBreakdown formats the five IKET region summaries for diagnostic logging.
func FormatStageBreakdown(summaries []iket.RegionSummary) string {
	byName := make(map[string]iket.RegionSummary, len(summaries))
	for _, s := range summaries {
		byName[s.Name] = s
	}
	var parts []string
	for _, name := range LlamaMegakernelIKETRegions() {
		s := byName[name]
		parts = append(parts, fmt.Sprintf("%s=%dns(n=%d)", name, s.TotalDurNs, s.Ranges))
	}
	return strings.Join(parts, " ")
}

// NewLlamaDecodeMegakernelGPUBenchmark compiles and loads the persistent Llama
// decode megakernel on dev and allocates full-model device weight buffers
// initialized with a deterministic periodic pattern without allocating multi-GB
// float32 host weight structs. It takes the same options as
// [NewLlamaDecodeMegakernelGPU].
func NewLlamaDecodeMegakernelGPUBenchmark(ctx context.Context, dev *cuda.Device, cfg LlamaDecodeConfig, opts ...DecodeOption) (*LlamaDecodeMegakernelGPU, error) {
	if dev == nil {
		return nil, errors.New("cudalayer: nil CUDA device")
	}
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	cfg = cfg.withDefaults()
	smCount, _ := dev.MultiprocessorCount()
	cfg, stream, sms, err := decodeSetup(dev, smCount, cfg, opts)
	if err != nil {
		return nil, err
	}
	wBytes, err := cfg.WeightDType.BytesPerWeight()
	if err != nil {
		return nil, err
	}

	src, entry, err := LlamaDecodeMegakernelSource(cfg)
	if err != nil {
		return nil, err
	}
	major, minor, err := dev.ComputeCapability()
	if err != nil {
		return nil, fmt.Errorf("cudalayer: compute capability: %w", err)
	}
	arch := fmt.Sprintf("sm_%d%d", major, minor)
	if major >= 9 {
		arch += "a"
	}

	cm, err := nvrtc.Compile(
		src,
		nvrtc.WithContext(ctx),
		nvrtc.WithName("llama1b_decode_megakernel.cu"),
		nvrtc.WithHeader("cudaprofile.cuh", ring.Header),
		nvrtc.WithHeader("iket.cuh", iket.Header),
		nvrtc.WithPhysicalArchTarget(arch),
		nvrtc.WithStandard("c++17"),
	)
	if err != nil {
		return nil, fmt.Errorf("cudalayer: compile megakernel for %s: %w", arch, err)
	}
	mod, err := cm.LoadModule(dev)
	if err != nil {
		return nil, fmt.Errorf("cudalayer: load megakernel module: %w", err)
	}
	fn, err := mod.Function(entry)
	if err != nil {
		_ = mod.Close()
		return nil, fmt.Errorf("cudalayer: lookup %s: %w", entry, err)
	}
	if stream != nil {
		// A caller's stream is checked against the SMs the driver
		// gives it, so a green context's grid cannot claim more.
		n, err := streamSMs(stream)
		if err == nil && n < sms {
			err = fmt.Errorf("%w: decode stream holds %d SMs, not %d", ErrInvalidConfig, n, sms)
		}
		if err != nil {
			_ = mod.Close()
			return nil, err
		}
	}
	maxGrid, err := residentGrid(dev, fn, cfg.ThreadsPerCTA, sms)
	if err == nil {
		err = checkResident(cfg, maxGrid)
	}
	if err != nil {
		_ = mod.Close()
		return nil, err
	}
	ownStream := stream == nil
	if ownStream {
		if stream, err = dev.NewStream(); err != nil {
			_ = mod.Close()
			return nil, fmt.Errorf("cudalayer: create stream: %w", err)
		}
	}

	runner := &LlamaDecodeMegakernelGPU{
		dev:       dev,
		cfg:       cfg,
		entry:     entry,
		mod:       mod,
		fn:        fn,
		stream:    stream,
		ownStream: ownStream,
		maxGrid:   maxGrid,
		sms:       sms,
	}
	ok := false
	defer func() {
		if !ok {
			_ = runner.Close()
		}
	}()

	h := cfg.HiddenSize
	inter := cfg.IntermediateSize
	layers := cfg.NumHiddenLayers
	qDim := cfg.NumAttentionHeads * cfg.HeadDim
	kvDim := cfg.NumKeyValueHeads * cfg.HeadDim
	vocab := cfg.VocabSize

	maxBytes := max(vocab*h*wBytes, layers*inter*h*wBytes)
	hostScratch := make([]byte, maxBytes)
	if cfg.WeightDType == WeightDTypeFP8 {
		p0 := EncodeFP8E4M3(0.015625)
		p1 := EncodeFP8E4M3(-0.015625)
		for i := range hostScratch {
			if (i^(i>>3))&1 == 0 {
				hostScratch[i] = p1
			} else {
				hostScratch[i] = p0
			}
		}
	} else {
		p0 := EncodeBF16RNE(0.0078125)
		p1 := EncodeBF16RNE(-0.0078125)
		for i := 0; i < len(hostScratch); i += 2 {
			idx := i / 2
			bits := p0
			if (idx^(idx>>3))&1 == 0 {
				bits = p1
			}
			binary.LittleEndian.PutUint16(hostScratch[i:], bits)
		}
	}

	allocWeightSlice := func(nBytes int) (cuda.Slice[byte], error) {
		d, err := cuda.Alloc[byte](dev, nBytes)
		if err != nil {
			return cuda.Slice[byte]{}, err
		}
		runner.toFree = append(runner.toFree, func() { _ = d.Close() })
		if err := d.CopyFromHost(hostScratch[:nBytes]); err != nil {
			return cuda.Slice[byte]{}, err
		}
		return d, nil
	}
	allocFloatsVal := func(n int, val float32) (cuda.Slice[float32], error) {
		d, err := cuda.Alloc[float32](dev, n)
		if err != nil {
			return cuda.Slice[float32]{}, err
		}
		runner.toFree = append(runner.toFree, func() { _ = d.Close() })
		buf := make([]float32, n)
		if val != 0 {
			for i := range buf {
				buf[i] = val
			}
		}
		if err := d.CopyFromHost(buf); err != nil {
			return cuda.Slice[float32]{}, err
		}
		return d, nil
	}
	allocInts := func(n int) (cuda.Slice[int32], error) {
		d, err := cuda.Alloc[int32](dev, n)
		if err != nil {
			return cuda.Slice[int32]{}, err
		}
		runner.toFree = append(runner.toFree, func() { _ = d.Close() })
		if err := d.CopyFromHost(make([]int32, n)); err != nil {
			return cuda.Slice[int32]{}, err
		}
		return d, nil
	}
	allocUints := func(n int) (cuda.Slice[uint32], error) {
		d, err := cuda.Alloc[uint32](dev, n)
		if err != nil {
			return cuda.Slice[uint32]{}, err
		}
		runner.toFree = append(runner.toFree, func() { _ = d.Close() })
		if err := d.CopyFromHost(make([]uint32, n)); err != nil {
			return cuda.Slice[uint32]{}, err
		}
		return d, nil
	}

	profTemplate, err := iket.NewBuffer(iket.Config{
		Grid:             [3]int{cfg.GridCTAs, 1, 1},
		Block:            [3]int{cfg.ThreadsPerCTA, 1, 1},
		MaxEventsPerWarp: max(256, cfg.NumHiddenLayers*16),
	})
	if err != nil {
		return nil, err
	}
	runner.hostProfTemplate = profTemplate
	dProf, err := cuda.Alloc[byte](dev, len(profTemplate))
	if err != nil {
		return nil, err
	}
	runner.toFree = append(runner.toFree, func() { _ = dProf.Close() })
	if err := dProf.CopyFromHost(profTemplate); err != nil {
		return nil, err
	}
	runner.dProf = dProf

	if runner.dLMHead, err = allocWeightSlice(vocab * h * wBytes); err != nil {
		return nil, err
	}
	if cfg.TieWordEmbeddings {
		runner.dEmbed = runner.dLMHead
	} else {
		if runner.dEmbed, err = allocWeightSlice(vocab * h * wBytes); err != nil {
			return nil, err
		}
	}
	if runner.dAttnNorm, err = allocFloatsVal(layers*h, 1.0); err != nil {
		return nil, err
	}
	if runner.dWQ, err = allocWeightSlice(layers * qDim * h * wBytes); err != nil {
		return nil, err
	}
	if runner.dWK, err = allocWeightSlice(layers * kvDim * h * wBytes); err != nil {
		return nil, err
	}
	if runner.dWV, err = allocWeightSlice(layers * kvDim * h * wBytes); err != nil {
		return nil, err
	}
	if runner.dWO, err = allocWeightSlice(layers * h * qDim * wBytes); err != nil {
		return nil, err
	}
	if runner.dFFNNorm, err = allocFloatsVal(layers*h, 1.0); err != nil {
		return nil, err
	}
	if runner.dWGate, err = allocWeightSlice(layers * inter * h * wBytes); err != nil {
		return nil, err
	}
	if runner.dWUp, err = allocWeightSlice(layers * inter * h * wBytes); err != nil {
		return nil, err
	}
	if runner.dWDown, err = allocWeightSlice(layers * h * inter * wBytes); err != nil {
		return nil, err
	}
	if runner.dFinalNorm, err = allocFloatsVal(h, 1.0); err != nil {
		return nil, err
	}

	kvTotal := layers * cfg.MaxSeqLen * kvDim
	if runner.dKCache, err = allocFloatsVal(kvTotal, 0.01); err != nil {
		return nil, err
	}
	if runner.dVCache, err = allocFloatsVal(kvTotal, 0.01); err != nil {
		return nil, err
	}
	if runner.dTokensIn, err = allocInts(Llama1BMaxVerifyM); err != nil {
		return nil, err
	}
	if runner.dDraftTokens, err = allocInts(Llama1BMaxVerifyM); err != nil {
		return nil, err
	}
	if runner.dPos, err = allocInts(1); err != nil {
		return nil, err
	}
	if runner.dTargetTokens, err = allocInts(Llama1BMaxVerifyM); err != nil {
		return nil, err
	}
	if runner.dAcceptedTokens, err = allocInts(Llama1BMaxVerifyM); err != nil {
		return nil, err
	}
	if runner.dNumAccepted, err = allocInts(1); err != nil {
		return nil, err
	}
	if runner.dNextToken, err = allocInts(1); err != nil {
		return nil, err
	}
	if runner.dX, err = allocFloatsVal(Llama1BMaxVerifyM*h, 0); err != nil {
		return nil, err
	}
	if runner.dXAttn, err = allocFloatsVal(Llama1BMaxVerifyM*h, 0); err != nil {
		return nil, err
	}
	if runner.dNormX, err = allocFloatsVal(Llama1BMaxVerifyM*h, 0); err != nil {
		return nil, err
	}
	if runner.dQ, err = allocFloatsVal(Llama1BMaxVerifyM*qDim, 0); err != nil {
		return nil, err
	}
	if runner.dKRaw, err = allocFloatsVal(Llama1BMaxVerifyM*kvDim, 0); err != nil {
		return nil, err
	}
	if runner.dAttnOut, err = allocFloatsVal(Llama1BMaxVerifyM*qDim, 0); err != nil {
		return nil, err
	}
	if runner.dHB, err = allocFloatsVal(Llama1BMaxVerifyM*inter, 0); err != nil {
		return nil, err
	}
	if runner.dLogits, err = allocFloatsVal(Llama1BMaxVerifyM*vocab, 0); err != nil {
		return nil, err
	}
	if runner.dCTABestVal, err = allocFloatsVal(Llama1BMaxVerifyM*cfg.GridCTAs, 0); err != nil {
		return nil, err
	}
	if runner.dCTABestIdx, err = allocInts(Llama1BMaxVerifyM * cfg.GridCTAs); err != nil {
		return nil, err
	}
	if runner.dBarSlot, err = allocUints(cfg.barSlotWords() * 2); err != nil {
		return nil, err
	}
	if runner.dAbort, err = allocUints(abortWords); err != nil {
		return nil, err
	}

	ok = true
	return runner, nil
}
