package cudamega

import (
	"context"
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaerrors"
	"github.com/tmc/lib/nvidia/x/cudahostemu"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/cudataskgraph"
	"github.com/tmc/lib/nvidia/x/stepdesc"
	"github.com/tmc/lib/nvidia/x/stepwait"
)

// LlamaMaxDecodeM is the maximum batch/verification row count M supported by
// the persistent cooperative decode megakernel.
const LlamaMaxDecodeM = 4

// LlamaDecodeStage identifies an instrumented stage in the persistent
// cooperative Llama decode megakernel.
type LlamaDecodeStage uint16

const (
	IKETStageAttnRMSNorm   LlamaDecodeStage = 1
	IKETStageQKVProj       LlamaDecodeStage = 2
	IKETStageRoPEKVAppend  LlamaDecodeStage = 3
	IKETStageGQAAttn       LlamaDecodeStage = 4
	IKETStageOProjResidual LlamaDecodeStage = 5
	IKETStageFFNRMSNorm    LlamaDecodeStage = 6
	IKETStageSwiGLUMLP     LlamaDecodeStage = 7
	IKETStageFinalRMSNorm  LlamaDecodeStage = 8
	IKETStageLMHeadArgmax  LlamaDecodeStage = 9
	IKETStageTokenDone     LlamaDecodeStage = 10
)

const (
	RegionAttnRMSNorm   = "attn_rmsnorm"
	RegionQKVProj       = "qkv_proj"
	RegionRoPEKVAppend  = "rope_kv_append"
	RegionGQAAttn       = "gqa_attn"
	RegionOProjResidual = "o_proj_residual"
	RegionFFNRMSNorm    = "ffn_rmsnorm"
	RegionSwiGLUMLP     = "swiglu_mlp"
	RegionFinalRMSNorm  = "final_rmsnorm"
	RegionLMHeadArgmax  = "lm_head_argmax"
	MarkerDecodeDone    = "token_done"
)

// String returns the region or marker name for s.
func (s LlamaDecodeStage) String() string {
	switch s {
	case IKETStageAttnRMSNorm:
		return RegionAttnRMSNorm
	case IKETStageQKVProj:
		return RegionQKVProj
	case IKETStageRoPEKVAppend:
		return RegionRoPEKVAppend
	case IKETStageGQAAttn:
		return RegionGQAAttn
	case IKETStageOProjResidual:
		return RegionOProjResidual
	case IKETStageFFNRMSNorm:
		return RegionFFNRMSNorm
	case IKETStageSwiGLUMLP:
		return RegionSwiGLUMLP
	case IKETStageFinalRMSNorm:
		return RegionFinalRMSNorm
	case IKETStageLMHeadArgmax:
		return RegionLMHeadArgmax
	case IKETStageTokenDone:
		return MarkerDecodeDone
	default:
		return fmt.Sprintf("llama_decode_stage_%d", uint16(s))
	}
}

// LlamaDecodeStageEventNames returns the IKET event-ID-to-name map for
// decoding traces captured from the persistent Llama decode megakernel.
func LlamaDecodeStageEventNames() map[uint16]string {
	return map[uint16]string{
		uint16(IKETStageAttnRMSNorm):   RegionAttnRMSNorm,
		uint16(IKETStageQKVProj):       RegionQKVProj,
		uint16(IKETStageRoPEKVAppend):  RegionRoPEKVAppend,
		uint16(IKETStageGQAAttn):       RegionGQAAttn,
		uint16(IKETStageOProjResidual): RegionOProjResidual,
		uint16(IKETStageFFNRMSNorm):    RegionFFNRMSNorm,
		uint16(IKETStageSwiGLUMLP):     RegionSwiGLUMLP,
		uint16(IKETStageFinalRMSNorm):  RegionFinalRMSNorm,
		uint16(IKETStageLMHeadArgmax):  RegionLMHeadArgmax,
		uint16(IKETStageTokenDone):     MarkerDecodeDone,
	}
}

// LlamaDecodeConfig specifies the dimensional and numerical parameters of the
// persistent cooperative Llama decode megakernel.
//
// The zero value is not valid; populate the fields and call [LlamaDecodeConfig.Validate].
type LlamaDecodeConfig struct {
	NumLayers       int
	BatchM          int
	HiddenDim       int
	IntermediateDim int
	NumQHeads       int
	NumKVHeads      int
	HeadDim         int
	MaxSeqLen       int
	MaxSlots        int
	VocabSize       int
	RMSNormEps      float32
	RoPETheta       float32
}

// Validate checks that c describes a supported Llama decode shape for M in [1, 4].
func (c LlamaDecodeConfig) Validate() error {
	if c.NumLayers <= 0 {
		return fmt.Errorf("cudamega: numLayers %d must be positive: %w", c.NumLayers, ErrInvalidConfig)
	}
	if c.BatchM <= 0 || c.BatchM > LlamaMaxDecodeM {
		return fmt.Errorf("cudamega: batchM %d must be in [1, %d]: %w", c.BatchM, LlamaMaxDecodeM, ErrInvalidConfig)
	}
	if c.HiddenDim <= 0 || c.HiddenDim%4 != 0 {
		return fmt.Errorf("cudamega: hiddenDim %d must be a positive multiple of 4: %w", c.HiddenDim, ErrInvalidConfig)
	}
	if c.IntermediateDim <= 0 || c.IntermediateDim%4 != 0 {
		return fmt.Errorf("cudamega: intermediateDim %d must be a positive multiple of 4: %w", c.IntermediateDim, ErrInvalidConfig)
	}
	if c.NumQHeads <= 0 || c.NumKVHeads <= 0 || c.NumQHeads%c.NumKVHeads != 0 {
		return fmt.Errorf("cudamega: invalid head counts q=%d kv=%d: %w", c.NumQHeads, c.NumKVHeads, ErrInvalidConfig)
	}
	if c.HeadDim <= 0 || c.HeadDim%2 != 0 {
		return fmt.Errorf("cudamega: headDim %d must be a positive even integer: %w", c.HeadDim, ErrInvalidConfig)
	}
	if c.NumQHeads*c.HeadDim != c.HiddenDim {
		return fmt.Errorf("cudamega: qDim %d (%d*%d) must equal hiddenDim %d: %w",
			c.NumQHeads*c.HeadDim, c.NumQHeads, c.HeadDim, c.HiddenDim, ErrInvalidConfig)
	}
	if c.MaxSeqLen <= 0 {
		return fmt.Errorf("cudamega: maxSeqLen %d must be positive: %w", c.MaxSeqLen, ErrInvalidConfig)
	}
	if c.VocabSize <= 0 {
		return fmt.Errorf("cudamega: vocabSize %d must be positive: %w", c.VocabSize, ErrInvalidConfig)
	}
	if !(c.RMSNormEps > 0) || math.IsNaN(float64(c.RMSNormEps)) || math.IsInf(float64(c.RMSNormEps), 0) {
		return fmt.Errorf("cudamega: invalid rmsNormEps %v: %w", c.RMSNormEps, ErrInvalidConfig)
	}
	if !(c.RoPETheta > 0) || math.IsNaN(float64(c.RoPETheta)) || math.IsInf(float64(c.RoPETheta), 0) {
		return fmt.Errorf("cudamega: invalid ropeTheta %v: %w", c.RoPETheta, ErrInvalidConfig)
	}
	return nil
}

func (c LlamaDecodeConfig) maxSlots() int {
	if c.MaxSlots > 0 {
		return c.MaxSlots
	}
	return c.BatchM
}

// ReadyCounterWords returns the number of 64-bit monotonic barrier words
// required by one persistent decode megakernel instance for c.
// Slot 0 stores the device-resolved monotonic epoch; slots 1..N store the
// per-stage epoch-tagged arrival counters ((uint64(epoch) << 32) | count).
func (c LlamaDecodeConfig) ReadyCounterWords() int {
	// 8 grid barriers per layer + 3 tail barriers + 1 epoch word.
	return 1 + c.NumLayers*8 + 3
}

// DefaultSyncBudget is the bound on one grid barrier's wait in
// [TraceLlamaDecodeHostEmu] when [LlamaDecodeOptions.SyncBudget] is zero.
const DefaultSyncBudget = time.Minute

// LlamaDecodeOptions configures code generation and negative-control fault
// injection for [LlamaDecodeSource] and [TraceLlamaDecodeHostEmu].
type LlamaDecodeOptions struct {
	EnableIKET               bool
	OmitInterStageGridSync   bool
	OmitResidualAccumulation bool

	// SyncBudget bounds each grid barrier's wait in
	// [TraceLlamaDecodeHostEmu]; zero means [DefaultSyncBudget]. A CTA
	// that waits longer raises [stepdesc.AbortDeadline] and the grid stops.
	SyncBudget time.Duration
	// Abort is the abort word at launch. A nonzero cause, as a host stop
	// request would store, stops the grid at its first barrier.
	Abort uint32

	// Sample, if non-nil, holds one [SampleRow] per batch row, and stage 9
	// draws each row's token by seeded Gumbel-max keyed by the row's
	// decode position. Nil decodes greedily.
	Sample []SampleRow
}

// An AbortError reports that the decode kernel stopped early, and the
// cause from [stepdesc] its abort word held.
type AbortError struct {
	Cause uint32
}

func (e *AbortError) Error() string {
	return fmt.Sprintf("cudamega: decode aborted: %s (cause %d)", stepdesc.AbortName(e.Cause), e.Cause)
}

// NewLlamaDecodeTaskGraph lowers cfg into a validated [cudataskgraph.Graph] and
// per-task [Operation] bindings across all decoder layers and the final
// RMSNorm + LM-head argmax tail.
func NewLlamaDecodeTaskGraph(cfg LlamaDecodeConfig) (cudataskgraph.Graph, map[string]Operation, error) {
	if err := cfg.Validate(); err != nil {
		return cudataskgraph.Graph{}, nil, err
	}
	var tasks []cudataskgraph.Task
	ops := make(map[string]Operation, cfg.NumLayers*7+2)
	rank := 0
	var prev string

	addStage := func(id string, op Operation) {
		var deps []string
		if prev != "" {
			deps = []string{prev}
		}
		tasks = append(tasks, cudataskgraph.Task{
			ID:    id,
			Deps:  deps,
			Rank:  rank,
			Bytes: 64,
			Scope: cudataskgraph.ScopeDevice,
		})
		ops[id] = op
		prev = id
		rank++
	}

	for l := 0; l < cfg.NumLayers; l++ {
		prefix := fmt.Sprintf("layer_%02d_", l)
		addStage(prefix+RegionAttnRMSNorm, Operation{Kind: Add, Scalar: uint32(IKETStageAttnRMSNorm)})
		addStage(prefix+RegionQKVProj, Operation{Kind: Multiply, Scalar: uint32(IKETStageQKVProj)})
		addStage(prefix+RegionRoPEKVAppend, Operation{Kind: Add, Scalar: uint32(IKETStageRoPEKVAppend)})
		addStage(prefix+RegionGQAAttn, Operation{Kind: Multiply, Scalar: uint32(IKETStageGQAAttn)})
		addStage(prefix+RegionOProjResidual, Operation{Kind: Add, Scalar: uint32(IKETStageOProjResidual)})
		addStage(prefix+RegionFFNRMSNorm, Operation{Kind: Add, Scalar: uint32(IKETStageFFNRMSNorm)})
		addStage(prefix+RegionSwiGLUMLP, Operation{Kind: Multiply, Scalar: uint32(IKETStageSwiGLUMLP)})
	}
	addStage(RegionFinalRMSNorm, Operation{Kind: Add, Scalar: uint32(IKETStageFinalRMSNorm)})
	addStage(RegionLMHeadArgmax, Operation{Kind: Multiply, Scalar: uint32(IKETStageLMHeadArgmax)})

	g, err := cudataskgraph.New(tasks)
	if err != nil {
		return cudataskgraph.Graph{}, nil, err
	}
	return g, ops, nil
}

// LlamaDecodeIKETDAG constructs the causal dependency DAG across all stages of
// the persistent cooperative Llama decode megakernel for verifying captured
// [iket.Trace] timelines.
func LlamaDecodeIKETDAG(cfg LlamaDecodeConfig) (*iket.DAG, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	dag, err := iket.NewDAG("cudamega_llama_decode")
	if err != nil {
		return nil, err
	}
	edges := [][4]string{
		{RegionAttnRMSNorm, RegionQKVProj, "norm_x", "epoch_grid_sync"},
		{RegionQKVProj, RegionRoPEKVAppend, "qkv_raw", "epoch_grid_sync"},
		{RegionRoPEKVAppend, RegionGQAAttn, "q_rope_kv_cache", "epoch_grid_sync"},
		{RegionGQAAttn, RegionOProjResidual, "attn_out", "epoch_grid_sync"},
		{RegionOProjResidual, RegionFFNRMSNorm, "x_attn_resid", "epoch_grid_sync"},
		{RegionFFNRMSNorm, RegionSwiGLUMLP, "ffn_norm_x", "epoch_grid_sync"},
		{RegionSwiGLUMLP, RegionFinalRMSNorm, "x_layer_out", "epoch_grid_sync"},
		{RegionFinalRMSNorm, RegionLMHeadArgmax, "final_norm_x", "epoch_grid_sync"},
	}
	for _, e := range edges {
		if err := dag.AddEdge(e[0], e[1], e[2], e[3]); err != nil {
			return nil, err
		}
	}
	return dag, nil
}

const llamaDecodeKernelTemplate = `#include "cudaprofile.cuh"
#include "iket.cuh"

#define CUDAMEGA_WARP_SIZE 32
#define CUDAMEGA_FULL_MASK 0xffffffffu
#define CUDAMEGA_MAX_M 4

#define IKET_STAGE_ATTN_RMSNORM    1u
#define IKET_STAGE_QKV_PROJ        2u
#define IKET_STAGE_ROPE_KV_APPEND  3u
#define IKET_STAGE_GQA_ATTN        4u
#define IKET_STAGE_O_PROJ_RESIDUAL 5u
#define IKET_STAGE_FFN_RMSNORM     6u
#define IKET_STAGE_SWIGLU_MLP      7u
#define IKET_STAGE_FINAL_RMSNORM   8u
#define IKET_STAGE_LM_HEAD_ARGMAX  9u
#define IKET_STAGE_TOKEN_DONE      10u

#if defined(CUDAHOSTEMU)
#define CUDAMEGA_SHARED(T, name, dims) CUDAHOSTEMU_SHARED(T, name, dims)
#else
#define CUDAMEGA_SHARED(T, name, dims) __shared__ T name dims
#endif

// Epoch-tagged 64-bit monotonic ready counter:
// High 32 bits store the invocation epoch (1, 2, ...); low 32 bits store CTA
// arrival counts within that epoch. Advancing the epoch via atomicMax resets
// the low 32 bits to zero without any host cudaMemsetAsync between steps or
// CUDA graph replays. When epoch == 0, every CTA reads the completed epoch of
// the final stage barrier slot (ready_slots[last_slot_idx] >> 32) + 1 before
// arriving at Stage 1's grid barrier, which causally precedes any CTA reaching
// the final stage of the new invocation.
__device__ __forceinline__ unsigned int cudamega_ready_resolve_epoch(
    unsigned long long* ready_slots,
    unsigned int last_slot_idx,
    unsigned int epoch
) {
    if (epoch == 0u) {
        unsigned long long last_word = *reinterpret_cast<const volatile unsigned long long*>(ready_slots + last_slot_idx);
        epoch = (unsigned int)(last_word >> 32) + 1u;
    }
    __syncthreads();
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        ready_slots[0] = (unsigned long long)epoch;
    }
    return epoch;
}

__device__ __forceinline__ void cudamega_ready_stage(
    const unsigned long long* slot,
    unsigned int epoch,
    unsigned int expected,
    void* ptr,
    size_t bytes
) {
#if defined(CUDAHOSTEMU)
    eg_emu_ready_stage(slot, epoch, expected, ptr, bytes);
#else
    (void)slot; (void)epoch; (void)expected; (void)ptr; (void)bytes;
#endif
}

// cudamega_grid_sync is the barrier after a stage: eg_grid_barrier from
// stepwait.Header, bounded by budget_ns from its start, after thread 0
// registers the stage's output [staged_ptr, staged_ptr+staged_bytes) with
// cudahostemu. It returns, alike in every thread of the CTA, zero when
// the grid may go on, or the cause it must stop for, which *abort_code
// then holds.
__device__ __forceinline__ unsigned cudamega_grid_sync(
    unsigned long long* slot,
    unsigned int epoch,
    void* staged_ptr,
    size_t staged_bytes,
    unsigned* abort_code,
    unsigned long long budget_ns
) {
    if (threadIdx.x == 0u) {
        cudamega_ready_stage(slot, epoch, gridDim.x, staged_ptr, staged_bytes);
    }
#if CUDAMEGA_OMIT_GRID_SYNC == 0
    return eg_grid_barrier(slot, epoch, eg_now_ns() + budget_ns, abort_code, 0ull);
#else
    (void)abort_code; (void)budget_ns;
    __syncthreads();
    if (threadIdx.x == 0u) {
        eg_grid_arrive(slot, epoch);
    }
    __syncthreads();
    return 0u;
#endif
}

__device__ __forceinline__ float cudamega_warp_sum(float v) {
    #pragma unroll
    for (int offset = CUDAMEGA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(CUDAMEGA_FULL_MASK, v, offset);
    }
    return v;
}

__device__ __forceinline__ float cudamega_warp_allreduce_sum(float v) {
    #pragma unroll
    for (int offset = CUDAMEGA_WARP_SIZE / 2; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(CUDAMEGA_FULL_MASK, v, offset);
    }
    return v;
}

extern "C" __global__ void cudamega_llama_decode(
    unsigned char* prof,
    const float* __restrict__ all_attn_norm_w,
    const float* __restrict__ all_wq,
    const float* __restrict__ all_wk,
    const float* __restrict__ all_wv,
    const float* __restrict__ all_wo,
    const float* __restrict__ all_ffn_norm_w,
    const float* __restrict__ all_wgate,
    const float* __restrict__ all_wup,
    const float* __restrict__ all_wdown,
    const float* __restrict__ final_norm_w,
    const float* __restrict__ lm_head_w,
    float* __restrict__ x_buf,
    float* __restrict__ x_attn_buf,
    float* __restrict__ norm_x_buf,
    float* __restrict__ q_buf,
    float* __restrict__ k_raw_buf,
    float* __restrict__ attn_out_buf,
    float* __restrict__ hb_buf,
    float* __restrict__ k_cache,
    float* __restrict__ v_cache,
    const int* __restrict__ slots,
    const int* __restrict__ pos,
    float* __restrict__ logits_out,
    float* __restrict__ cta_best_val,
    int* __restrict__ cta_best_idx,
    int* __restrict__ tokens_out,
    const cudamega_sample_row* __restrict__ sample_rows,
    unsigned long long* __restrict__ ready_slots,
    int num_rows,
    unsigned int epoch_arg,
    unsigned* abort_code,
    unsigned long long sync_budget_ns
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
    constexpr float ROPE_THETA = %ef;

    constexpr int Q_DIM = Q_HEADS * HEAD_DIM;
    constexpr int KV_DIM = KV_HEADS * HEAD_DIM;
    constexpr int HALF_DIM = HEAD_DIM / 2;
    constexpr int Q_PAIRS = Q_HEADS * HALF_DIM;
    constexpr int KV_PAIRS = KV_HEADS * HALF_DIM;

    CUDAMEGA_SHARED(float, s_warp, [32]);
    CUDAMEGA_SHARED(int, s_idx, [32]);

    const int M = (num_rows <= CUDAMEGA_MAX_M) ? ((num_rows > 0) ? num_rows : 1) : CUDAMEGA_MAX_M;
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_cta = blockDim.x >> 5;
    const int global_warp = (int)blockIdx.x * warps_per_cta + wid;
    const int total_warps = (int)gridDim.x * warps_per_cta;
    const int global_tid = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    const int total_threads = (int)gridDim.x * (int)blockDim.x;

    constexpr unsigned int LAST_STAGE_SLOT = (unsigned int)(LAYERS * 8 + 3);
    const unsigned int epoch = cudamega_ready_resolve_epoch(ready_slots, LAST_STAGE_SLOT, epoch_arg);
    unsigned int stage_slot = 1u;

#if CUDAMEGA_ENABLE_IKET != 0
    void* wprof = (prof != nullptr && blockIdx.x == 0u && threadIdx.x < 32u) ? (void*)prof : nullptr;
#else
    (void)prof;
    void* wprof = nullptr;
#endif
    if (wprof != nullptr) {
        iket_warp_begin(wprof);
    }

    for (int l = 0; l < LAYERS; ++l) {
        const unsigned int tok_payload = (unsigned int)l;
        const float* attn_norm_w = all_attn_norm_w + (size_t)l * (size_t)HIDDEN;
        const float* ffn_norm_w  = all_ffn_norm_w  + (size_t)l * (size_t)HIDDEN;
        const float* wq_l    = all_wq    + (size_t)l * (size_t)Q_DIM * (size_t)HIDDEN;
        const float* wk_l    = all_wk    + (size_t)l * (size_t)KV_DIM * (size_t)HIDDEN;
        const float* wv_l    = all_wv    + (size_t)l * (size_t)KV_DIM * (size_t)HIDDEN;
        const float* wo_l    = all_wo    + (size_t)l * (size_t)HIDDEN * (size_t)Q_DIM;
        const float* wgate_l = all_wgate + (size_t)l * (size_t)INTER * (size_t)HIDDEN;
        const float* wup_l   = all_wup   + (size_t)l * (size_t)INTER * (size_t)HIDDEN;
        const float* wdown_l = all_wdown + (size_t)l * (size_t)HIDDEN * (size_t)INTER;

        // Stage 1: Pre-attention RMSNorm across M rows.
        iket_range_token tok_norm1 = iket_sentinel_token(IKET_STAGE_ATTN_RMSNORM);
        if (wprof != nullptr) tok_norm1 = iket_range_start(wprof, IKET_STAGE_ATTN_RMSNORM, tok_payload);

        for (int m = (int)blockIdx.x; m < M; m += (int)gridDim.x) {
            const float* xm = x_buf + (size_t)m * (size_t)HIDDEN;
            float* ym = norm_x_buf + (size_t)m * (size_t)HIDDEN;
            float sq = 0.0f;
            for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
                float v = xm[c];
                sq += v * v;
            }
            sq = cudamega_warp_sum(sq);
            if (lane == 0) s_warp[wid] = sq;
            __syncthreads();
            float block_sq = (threadIdx.x < (unsigned int)warps_per_cta) ? s_warp[lane] : 0.0f;
            if (wid == 0) block_sq = cudamega_warp_sum(block_sq);
            if (threadIdx.x == 0u) s_warp[0] = rsqrtf(block_sq / (float)HIDDEN + EPS);
            __syncthreads();
            float inv_rms = s_warp[0];
            for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
                ym[c] = xm[c] * inv_rms * attn_norm_w[c];
            }
            __syncthreads();
        }
        if (cudamega_grid_sync(ready_slots + (stage_slot++), epoch, norm_x_buf, (size_t)M * (size_t)HIDDEN * sizeof(float), abort_code, sync_budget_ns) != 0u) return;
        if (wprof != nullptr) iket_range_end(wprof, tok_norm1, tok_payload);

        // Stage 2: QKV projection across M rows.
        iket_range_token tok_qkv = iket_sentinel_token(IKET_STAGE_QKV_PROJ);
        if (wprof != nullptr) tok_qkv = iket_range_start(wprof, IKET_STAGE_QKV_PROJ, tok_payload);

        const int qkv_rows = Q_DIM + 2 * KV_DIM;
        for (int row = global_warp; row < qkv_rows; row += total_warps) {
            const float* w_row = nullptr;
            int kind = 0;
            int local_row = row;
            if (row < Q_DIM) {
                w_row = wq_l + (size_t)row * (size_t)HIDDEN;
                kind = 0;
            } else if (row < Q_DIM + KV_DIM) {
                local_row = row - Q_DIM;
                w_row = wk_l + (size_t)local_row * (size_t)HIDDEN;
                kind = 1;
            } else {
                local_row = row - (Q_DIM + KV_DIM);
                w_row = wv_l + (size_t)local_row * (size_t)HIDDEN;
                kind = 2;
            }
            float acc[CUDAMEGA_MAX_M];
            #pragma unroll
            for (int m = 0; m < CUDAMEGA_MAX_M; ++m) acc[m] = 0.0f;
            for (int c = lane; c < HIDDEN; c += CUDAMEGA_WARP_SIZE) {
                float wv = w_row[c];
                #pragma unroll
                for (int m = 0; m < CUDAMEGA_MAX_M; ++m) {
                    if (m < M) {
                        acc[m] += norm_x_buf[(size_t)m * (size_t)HIDDEN + c] * wv;
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < CUDAMEGA_MAX_M; ++m) {
                if (m < M) {
                    float sum = cudamega_warp_sum(acc[m]);
                    if (lane == 0) {
                        if (kind == 0) {
                            q_buf[(size_t)m * (size_t)Q_DIM + local_row] = sum;
                        } else if (kind == 1) {
                            k_raw_buf[(size_t)m * (size_t)KV_DIM + local_row] = sum;
                        } else {
                            int slot = (slots != nullptr) ? slots[m] : 0;
                            int p = (pos != nullptr) ? pos[m] : m;
                            size_t kv_off = (((size_t)slot * (size_t)LAYERS + (size_t)l) * (size_t)MAX_SEQ + (size_t)p) * (size_t)KV_DIM + (size_t)local_row;
                            v_cache[kv_off] = sum;
                        }
                    }
                }
            }
        }
        if (cudamega_grid_sync(ready_slots + (stage_slot++), epoch, q_buf, (size_t)M * (size_t)Q_DIM * sizeof(float), abort_code, sync_budget_ns) != 0u) return;
        if (wprof != nullptr) iket_range_end(wprof, tok_qkv, tok_payload);

        // Stage 3: Split-half RoPE + KV cache append.
        iket_range_token tok_rope = iket_sentinel_token(IKET_STAGE_ROPE_KV_APPEND);
        if (wprof != nullptr) tok_rope = iket_range_start(wprof, IKET_STAGE_ROPE_KV_APPEND, tok_payload);

        const int total_pairs = Q_PAIRS + KV_PAIRS;
        for (int idx = global_tid; idx < M * total_pairs; idx += total_threads) {
            int m = idx / total_pairs;
            int pair_idx = idx %% total_pairs;
            int slot = (slots != nullptr) ? slots[m] : 0;
            int p = (pos != nullptr) ? pos[m] : m;
            if (pair_idx < Q_PAIRS) {
                int h = pair_idx / HALF_DIM;
                int d = pair_idx %% HALF_DIM;
                int row0 = h * HEAD_DIM + d;
                int row1 = row0 + HALF_DIM;
                float freq = 1.0f / powf(ROPE_THETA, (float)(2 * d) / (float)HEAD_DIM);
                float angle = (float)p * freq;
                float c = cosf(angle);
                float s = sinf(angle);
                float q0 = q_buf[(size_t)m * (size_t)Q_DIM + row0];
                float q1 = q_buf[(size_t)m * (size_t)Q_DIM + row1];
                q_buf[(size_t)m * (size_t)Q_DIM + row0] = q0 * c - q1 * s;
                q_buf[(size_t)m * (size_t)Q_DIM + row1] = q0 * s + q1 * c;
            } else {
                int kv_pair = pair_idx - Q_PAIRS;
                int h = kv_pair / HALF_DIM;
                int d = kv_pair %% HALF_DIM;
                int row0 = h * HEAD_DIM + d;
                int row1 = row0 + HALF_DIM;
                float freq = 1.0f / powf(ROPE_THETA, (float)(2 * d) / (float)HEAD_DIM);
                float angle = (float)p * freq;
                float c = cosf(angle);
                float s = sinf(angle);
                float k0 = k_raw_buf[(size_t)m * (size_t)KV_DIM + row0];
                float k1 = k_raw_buf[(size_t)m * (size_t)KV_DIM + row1];
                size_t kv_base = (((size_t)slot * (size_t)LAYERS + (size_t)l) * (size_t)MAX_SEQ + (size_t)p) * (size_t)KV_DIM;
                k_cache[kv_base + row0] = k0 * c - k1 * s;
                k_cache[kv_base + row1] = k0 * s + k1 * c;
            }
        }
        if (cudamega_grid_sync(ready_slots + (stage_slot++), epoch, q_buf, (size_t)M * (size_t)Q_DIM * sizeof(float), abort_code, sync_budget_ns) != 0u) return;
        if (wprof != nullptr) iket_range_end(wprof, tok_rope, tok_payload);

        // Stage 4: Causal GQA online-softmax decode attention.
        iket_range_token tok_attn = iket_sentinel_token(IKET_STAGE_GQA_ATTN);
        if (wprof != nullptr) tok_attn = iket_range_start(wprof, IKET_STAGE_GQA_ATTN, tok_payload);

        constexpr int ELEMS_PER_LANE = (HEAD_DIM + 31) / 32;
        const float attn_scale = rsqrtf((float)HEAD_DIM);
        const int gqa_group = Q_HEADS / KV_HEADS;
        for (int h_idx = global_warp; h_idx < M * Q_HEADS; h_idx += total_warps) {
            int m = h_idx / Q_HEADS;
            int qh = h_idx %% Q_HEADS;
            int kvh = qh / gqa_group;
            int slot = (slots != nullptr) ? slots[m] : 0;
            int q_pos = (pos != nullptr) ? pos[m] : m;
            if (q_pos >= MAX_SEQ) q_pos = MAX_SEQ - 1;
            const float* q_vec = q_buf + (size_t)m * (size_t)Q_DIM + (size_t)qh * (size_t)HEAD_DIM;
            const size_t slot_layer_base = ((size_t)slot * (size_t)LAYERS + (size_t)l) * (size_t)MAX_SEQ * (size_t)KV_DIM;

            float q_reg[ELEMS_PER_LANE];
            float acc[ELEMS_PER_LANE];
            #pragma unroll
            for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                int d = lane + j * CUDAMEGA_WARP_SIZE;
                q_reg[j] = (d < HEAD_DIM) ? q_vec[d] : 0.0f;
                acc[j] = 0.0f;
            }

            float m_prev = -1e30f;
            float l_sum = 0.0f;
            for (int t = 0; t <= q_pos; ++t) {
                const float* kt = k_cache + slot_layer_base + (size_t)t * (size_t)KV_DIM + (size_t)kvh * (size_t)HEAD_DIM;
                const float* vt = v_cache + slot_layer_base + (size_t)t * (size_t)KV_DIM + (size_t)kvh * (size_t)HEAD_DIM;
                float local_dot = 0.0f;
                #pragma unroll
                for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                    int d = lane + j * CUDAMEGA_WARP_SIZE;
                    if (d < HEAD_DIM) local_dot += q_reg[j] * kt[d];
                }
                float score = cudamega_warp_allreduce_sum(local_dot) * attn_scale;
                float m_new = fmaxf(m_prev, score);
                float alpha = expf(m_prev - m_new);
                float beta = expf(score - m_new);
                l_sum = l_sum * alpha + beta;
                m_prev = m_new;
                #pragma unroll
                for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                    int d = lane + j * CUDAMEGA_WARP_SIZE;
                    if (d < HEAD_DIM) acc[j] = acc[j] * alpha + beta * vt[d];
                }
            }
            float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
            float* out_head = attn_out_buf + (size_t)m * (size_t)Q_DIM + (size_t)qh * (size_t)HEAD_DIM;
            #pragma unroll
            for (int j = 0; j < ELEMS_PER_LANE; ++j) {
                int d = lane + j * CUDAMEGA_WARP_SIZE;
                if (d < HEAD_DIM) out_head[d] = acc[j] * inv_l;
            }
        }
        if (cudamega_grid_sync(ready_slots + (stage_slot++), epoch, attn_out_buf, (size_t)M * (size_t)Q_DIM * sizeof(float), abort_code, sync_budget_ns) != 0u) return;
        if (wprof != nullptr) iket_range_end(wprof, tok_attn, tok_payload);

        // Stage 5: O projection + attention residual accumulation.
        iket_range_token tok_oproj = iket_sentinel_token(IKET_STAGE_O_PROJ_RESIDUAL);
        if (wprof != nullptr) tok_oproj = iket_range_start(wprof, IKET_STAGE_O_PROJ_RESIDUAL, tok_payload);

        for (int row = global_warp; row < HIDDEN; row += total_warps) {
            const float* w_row = wo_l + (size_t)row * (size_t)Q_DIM;
            float acc[CUDAMEGA_MAX_M];
            #pragma unroll
            for (int m = 0; m < CUDAMEGA_MAX_M; ++m) acc[m] = 0.0f;
            for (int c = lane; c < Q_DIM; c += CUDAMEGA_WARP_SIZE) {
                float wv = w_row[c];
                #pragma unroll
                for (int m = 0; m < CUDAMEGA_MAX_M; ++m) {
                    if (m < M) {
                        acc[m] += attn_out_buf[(size_t)m * (size_t)Q_DIM + c] * wv;
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < CUDAMEGA_MAX_M; ++m) {
                if (m < M) {
                    float sum = cudamega_warp_sum(acc[m]);
                    if (lane == 0) {
                        size_t idx = (size_t)m * (size_t)HIDDEN + (size_t)row;
#if CUDAMEGA_OMIT_RESIDUAL == 0
                        x_attn_buf[idx] = x_buf[idx] + sum;
#else
                        x_attn_buf[idx] = sum;
#endif
                    }
                }
            }
        }
        if (cudamega_grid_sync(ready_slots + (stage_slot++), epoch, x_attn_buf, (size_t)M * (size_t)HIDDEN * sizeof(float), abort_code, sync_budget_ns) != 0u) return;
        if (wprof != nullptr) iket_range_end(wprof, tok_oproj, tok_payload);

        // Stage 6: Post-attention FFN RMSNorm across M rows.
        iket_range_token tok_norm2 = iket_sentinel_token(IKET_STAGE_FFN_RMSNORM);
        if (wprof != nullptr) tok_norm2 = iket_range_start(wprof, IKET_STAGE_FFN_RMSNORM, tok_payload);

        for (int m = (int)blockIdx.x; m < M; m += (int)gridDim.x) {
            const float* xm = x_attn_buf + (size_t)m * (size_t)HIDDEN;
            float* ym = norm_x_buf + (size_t)m * (size_t)HIDDEN;
            float sq = 0.0f;
            for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
                float v = xm[c];
                sq += v * v;
            }
            sq = cudamega_warp_sum(sq);
            if (lane == 0) s_warp[wid] = sq;
            __syncthreads();
            float block_sq = (threadIdx.x < (unsigned int)warps_per_cta) ? s_warp[lane] : 0.0f;
            if (wid == 0) block_sq = cudamega_warp_sum(block_sq);
            if (threadIdx.x == 0u) s_warp[0] = rsqrtf(block_sq / (float)HIDDEN + EPS);
            __syncthreads();
            float inv_rms = s_warp[0];
            for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
                ym[c] = xm[c] * inv_rms * ffn_norm_w[c];
            }
            __syncthreads();
        }
        if (cudamega_grid_sync(ready_slots + (stage_slot++), epoch, norm_x_buf, (size_t)M * (size_t)HIDDEN * sizeof(float), abort_code, sync_budget_ns) != 0u) return;
        if (wprof != nullptr) iket_range_end(wprof, tok_norm2, tok_payload);

        // Stage 7: Fused Gate/Up SwiGLU + Down projection + FFN residual.
        iket_range_token tok_mlp = iket_sentinel_token(IKET_STAGE_SWIGLU_MLP);
        if (wprof != nullptr) tok_mlp = iket_range_start(wprof, IKET_STAGE_SWIGLU_MLP, tok_payload);

        for (int row = global_warp; row < INTER; row += total_warps) {
            const float* wg_row = wgate_l + (size_t)row * (size_t)HIDDEN;
            const float* wu_row = wup_l   + (size_t)row * (size_t)HIDDEN;
            float g_acc[CUDAMEGA_MAX_M];
            float u_acc[CUDAMEGA_MAX_M];
            #pragma unroll
            for (int m = 0; m < CUDAMEGA_MAX_M; ++m) {
                g_acc[m] = 0.0f;
                u_acc[m] = 0.0f;
            }
            for (int c = lane; c < HIDDEN; c += CUDAMEGA_WARP_SIZE) {
                float wgv = wg_row[c];
                float wuv = wu_row[c];
                #pragma unroll
                for (int m = 0; m < CUDAMEGA_MAX_M; ++m) {
                    if (m < M) {
                        float xv = norm_x_buf[(size_t)m * (size_t)HIDDEN + c];
                        g_acc[m] += xv * wgv;
                        u_acc[m] += xv * wuv;
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < CUDAMEGA_MAX_M; ++m) {
                if (m < M) {
                    float g = cudamega_warp_sum(g_acc[m]);
                    float u = cudamega_warp_sum(u_acc[m]);
                    if (lane == 0) {
                        hb_buf[(size_t)m * (size_t)INTER + row] = (g / (1.0f + expf(-g))) * u;
                    }
                }
            }
        }
        if (cudamega_grid_sync(ready_slots + (stage_slot++), epoch, hb_buf, (size_t)M * (size_t)INTER * sizeof(float), abort_code, sync_budget_ns) != 0u) return;

        for (int row = global_warp; row < HIDDEN; row += total_warps) {
            const float* wd_row = wdown_l + (size_t)row * (size_t)INTER;
            float d_acc[CUDAMEGA_MAX_M];
            #pragma unroll
            for (int m = 0; m < CUDAMEGA_MAX_M; ++m) d_acc[m] = 0.0f;
            for (int c = lane; c < INTER; c += CUDAMEGA_WARP_SIZE) {
                float wdv = wd_row[c];
                #pragma unroll
                for (int m = 0; m < CUDAMEGA_MAX_M; ++m) {
                    if (m < M) {
                        d_acc[m] += hb_buf[(size_t)m * (size_t)INTER + c] * wdv;
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < CUDAMEGA_MAX_M; ++m) {
                if (m < M) {
                    float sum = cudamega_warp_sum(d_acc[m]);
                    if (lane == 0) {
                        size_t idx = (size_t)m * (size_t)HIDDEN + (size_t)row;
#if CUDAMEGA_OMIT_RESIDUAL == 0
                        x_buf[idx] = x_attn_buf[idx] + sum;
#else
                        x_buf[idx] = sum;
#endif
                    }
                }
            }
        }
        if (cudamega_grid_sync(ready_slots + (stage_slot++), epoch, x_buf, (size_t)M * (size_t)HIDDEN * sizeof(float), abort_code, sync_budget_ns) != 0u) return;
        if (wprof != nullptr) iket_range_end(wprof, tok_mlp, tok_payload);
    }

    // Stage 8: Final RMSNorm across M rows.
    const unsigned int final_payload = (unsigned int)(LAYERS - 1);
    iket_range_token tok_fnorm = iket_sentinel_token(IKET_STAGE_FINAL_RMSNORM);
    if (wprof != nullptr) tok_fnorm = iket_range_start(wprof, IKET_STAGE_FINAL_RMSNORM, final_payload);

    for (int m = (int)blockIdx.x; m < M; m += (int)gridDim.x) {
        const float* xm = x_buf + (size_t)m * (size_t)HIDDEN;
        float* ym = norm_x_buf + (size_t)m * (size_t)HIDDEN;
        float sq = 0.0f;
        for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
            float v = xm[c];
            sq += v * v;
        }
        sq = cudamega_warp_sum(sq);
        if (lane == 0) s_warp[wid] = sq;
        __syncthreads();
        float block_sq = (threadIdx.x < (unsigned int)warps_per_cta) ? s_warp[lane] : 0.0f;
        if (wid == 0) block_sq = cudamega_warp_sum(block_sq);
        if (threadIdx.x == 0u) s_warp[0] = rsqrtf(block_sq / (float)HIDDEN + EPS);
        __syncthreads();
        float inv_rms = s_warp[0];
        for (int c = threadIdx.x; c < HIDDEN; c += blockDim.x) {
            ym[c] = xm[c] * inv_rms * final_norm_w[c];
        }
        __syncthreads();
    }
    if (cudamega_grid_sync(ready_slots + (stage_slot++), epoch, norm_x_buf, (size_t)M * (size_t)HIDDEN * sizeof(float), abort_code, sync_budget_ns) != 0u) return;
    if (wprof != nullptr) iket_range_end(wprof, tok_fnorm, final_payload);

    // Stage 9: LM head projection + cooperative argmax across M rows of
    // each row's score: the logit, or with sample_rows its seeded
    // Gumbel-max score at the row's position.
    iket_range_token tok_lm = iket_sentinel_token(IKET_STAGE_LM_HEAD_ARGMAX);
    if (wprof != nullptr) tok_lm = iket_range_start(wprof, IKET_STAGE_LM_HEAD_ARGMAX, final_payload);

    float warp_best_val[CUDAMEGA_MAX_M];
    int warp_best_idx[CUDAMEGA_MAX_M];
    #pragma unroll
    for (int m = 0; m < CUDAMEGA_MAX_M; ++m) {
        warp_best_val[m] = -1e30f;
        warp_best_idx[m] = 0;
    }

    for (int v = global_warp; v < VOCAB; v += total_warps) {
        const float* w_row = lm_head_w + (size_t)v * (size_t)HIDDEN;
        float acc[CUDAMEGA_MAX_M];
        #pragma unroll
        for (int m = 0; m < CUDAMEGA_MAX_M; ++m) acc[m] = 0.0f;
        for (int c = lane; c < HIDDEN; c += CUDAMEGA_WARP_SIZE) {
            float wv = w_row[c];
            #pragma unroll
            for (int m = 0; m < CUDAMEGA_MAX_M; ++m) {
                if (m < M) {
                    acc[m] += norm_x_buf[(size_t)m * (size_t)HIDDEN + c] * wv;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < CUDAMEGA_MAX_M; ++m) {
            if (m < M) {
                float lv = cudamega_warp_sum(acc[m]);
                if (lane == 0) {
                    if (logits_out != nullptr) {
                        logits_out[(size_t)m * (size_t)VOCAB + v] = lv;
                    }
                    float sv = lv;
                    if (sample_rows != nullptr) {
                        sv = cudamega_gumbel_score(lv, sample_rows + m, (unsigned int)pos[m], v);
                    }
                    if (sv > warp_best_val[m] || (sv == warp_best_val[m] && v < warp_best_idx[m])) {
                        warp_best_val[m] = sv;
                        warp_best_idx[m] = v;
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < CUDAMEGA_MAX_M; ++m) {
        if (m < M) {
            if (lane == 0) {
                s_warp[wid] = warp_best_val[m];
                s_idx[wid] = warp_best_idx[m];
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
                cta_best_val[(size_t)m * (size_t)gridDim.x + blockIdx.x] = best_v;
                cta_best_idx[(size_t)m * (size_t)gridDim.x + blockIdx.x] = best_i;
            }
            __syncthreads();
        }
    }
    if (cudamega_grid_sync(ready_slots + (stage_slot++), epoch, cta_best_val, (size_t)M * (size_t)gridDim.x * sizeof(float), abort_code, sync_budget_ns) != 0u) return;

    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        for (int m = 0; m < M; ++m) {
            float best_v = -1e30f;
            int best_i = 0;
            for (unsigned int c = 0; c < gridDim.x; ++c) {
                float cv = cta_best_val[(size_t)m * (size_t)gridDim.x + c];
                int ci = cta_best_idx[(size_t)m * (size_t)gridDim.x + c];
                if (cv > best_v || (cv == best_v && ci < best_i)) {
                    best_v = cv;
                    best_i = ci;
                }
            }
            tokens_out[m] = best_i;
        }
    }
    if (cudamega_grid_sync(ready_slots + (stage_slot++), epoch, tokens_out, (size_t)M * sizeof(int), abort_code, sync_budget_ns) != 0u) return;
    if (wprof != nullptr) {
        iket_range_end(wprof, tok_lm, final_payload);
        for (int m = 0; m < M; ++m) {
            int p = (pos != nullptr) ? pos[m] : m;
            iket_mark(wprof, IKET_STAGE_TOKEN_DONE, (unsigned int)p);
        }
        iket_warp_end(wprof);
    }
}
`

// LlamaDecodeSource emits the persistent decode megakernel CUDA C++ source
// for cfg and opts. Its grid barriers wait for every CTA, so it is written
// for a cooperative launch with a grid from [PrepareCooperativeGrid]; this
// package launches it only under [TraceLlamaDecodeHostEmu], and has no GPU
// launcher for it.
func LlamaDecodeSource(cfg LlamaDecodeConfig, opts LlamaDecodeOptions) (string, error) {
	if err := cfg.Validate(); err != nil {
		return "", err
	}
	enableIKET := 0
	if opts.EnableIKET {
		enableIKET = 1
	}
	omitSync := 0
	if opts.OmitInterStageGridSync {
		omitSync = 1
	}
	omitResid := 0
	if opts.OmitResidualAccumulation {
		omitResid = 1
	}
	header := stepwait.Header() + fmt.Sprintf(
		"#define CUDAMEGA_ENABLE_IKET %d\n#define CUDAMEGA_OMIT_GRID_SYNC %d\n#define CUDAMEGA_OMIT_RESIDUAL %d\n",
		enableIKET, omitSync, omitResid,
	) + GumbelHeader
	body := fmt.Sprintf(
		llamaDecodeKernelTemplate,
		cfg.HiddenDim,
		cfg.IntermediateDim,
		cfg.NumLayers,
		cfg.NumQHeads,
		cfg.NumKVHeads,
		cfg.HeadDim,
		cfg.VocabSize,
		cfg.MaxSeqLen,
		cfg.RMSNormEps,
		cfg.RoPETheta,
	)
	return header + body, nil
}

// LlamaLayerWeightsF32 holds the float32 weights for one Llama decoder layer.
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

// LlamaModelWeightsF32 holds the float32 weights for all layers and the final
// RMSNorm + LM head of a Llama decoder model.
type LlamaModelWeightsF32 struct {
	Layers    []LlamaLayerWeightsF32
	FinalNorm []float32
	LMHead    []float32
}

// NewSyntheticLlamaWeights generates deterministic float32 weights for cfg
// suitable for host-emulated and native parity tests.
func NewSyntheticLlamaWeights(cfg LlamaDecodeConfig, seed uint64) (*LlamaModelWeightsF32, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	h := cfg.HiddenDim
	inter := cfg.IntermediateDim
	qDim := cfg.NumQHeads * cfg.HeadDim
	kvDim := cfg.NumKVHeads * cfg.HeadDim

	state := seed ^ 0x9e3779b97f4a7c15
	next := func(scale, bias float32) float32 {
		state ^= state >> 12
		state ^= state << 25
		state ^= state >> 27
		u := state * 0x2545f4914f6cdd1d
		return bias + scale*(float32(int32(u>>40)-8388608)/8388608.0)
	}
	fill := func(n int, scale, bias float32) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = next(scale, bias)
		}
		return out
	}

	layers := make([]LlamaLayerWeightsF32, cfg.NumLayers)
	for l := 0; l < cfg.NumLayers; l++ {
		layers[l] = LlamaLayerWeightsF32{
			InputNorm: fill(h, 0.25, 1.0),
			WQ:        fill(qDim*h, 0.15, 0.0),
			WK:        fill(kvDim*h, 0.15, 0.0),
			WV:        fill(kvDim*h, 0.15, 0.0),
			WO:        fill(h*qDim, 0.15, 0.0),
			PostNorm:  fill(h, 0.25, 1.0),
			WGate:     fill(inter*h, 0.15, 0.0),
			WUp:       fill(inter*h, 0.15, 0.0),
			WDown:     fill(h*inter, 0.15, 0.0),
		}
	}
	return &LlamaModelWeightsF32{
		Layers:    layers,
		FinalNorm: fill(h, 0.25, 1.0),
		LMHead:    fill(cfg.VocabSize*h, 0.2, 0.0),
	}, nil
}

// LlamaDecodeStepResult holds the outputs of one M-row decode step.
type LlamaDecodeStepResult struct {
	XOut       []float32
	FinalNormX []float32
	Logits     []float32
	Tokens     []int32
	KCache     []float32
	VCache     []float32
	ReadySlots []uint64
}

// DecodeLlamaCPUReference executes the exact float32 reference of the
// multi-layer decode block for M = cfg.BatchM rows.
func DecodeLlamaCPUReference(
	cfg LlamaDecodeConfig,
	w *LlamaModelWeightsF32,
	xIn []float32,
	slots, pos []int32,
	kCacheInit, vCacheInit []float32,
) (*LlamaDecodeStepResult, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	if w == nil || len(w.Layers) != cfg.NumLayers {
		return nil, fmt.Errorf("cudamega: mismatched layer weights: %w", ErrInvalidConfig)
	}
	m := cfg.BatchM
	h := cfg.HiddenDim
	inter := cfg.IntermediateDim
	qHeads := cfg.NumQHeads
	kvHeads := cfg.NumKVHeads
	hd := cfg.HeadDim
	qDim := qHeads * hd
	kvDim := kvHeads * hd
	halfDim := hd / 2
	maxSlots := cfg.maxSlots()
	cacheLen := maxSlots * cfg.NumLayers * cfg.MaxSeqLen * kvDim

	if len(xIn) != m*h {
		return nil, fmt.Errorf("cudamega: xIn len %d != %d: %w", len(xIn), m*h, ErrInvalidConfig)
	}
	if len(slots) != m || len(pos) != m {
		return nil, fmt.Errorf("cudamega: slots/pos len (%d/%d) != %d: %w", len(slots), len(pos), m, ErrInvalidConfig)
	}
	kCache := make([]float32, cacheLen)
	vCache := make([]float32, cacheLen)
	copy(kCache, kCacheInit)
	copy(vCache, vCacheInit)

	x := append([]float32(nil), xIn...)
	xAttn := make([]float32, m*h)
	normX := make([]float32, m*h)
	qBuf := make([]float32, m*qDim)
	kRaw := make([]float32, m*kvDim)
	attnOut := make([]float32, m*qDim)
	hb := make([]float32, m*inter)

	rmsNormRows := func(in, nw, out []float32) {
		for r := 0; r < m; r++ {
			xm := in[r*h : (r+1)*h]
			ym := out[r*h : (r+1)*h]
			var sq float32
			for _, v := range xm {
				sq += v * v
			}
			inv := float32(1.0 / math.Sqrt(float64(sq/float32(h)+cfg.RMSNormEps)))
			for c := 0; c < h; c++ {
				ym[c] = xm[c] * inv * nw[c]
			}
		}
	}

	for l := 0; l < cfg.NumLayers; l++ {
		lw := &w.Layers[l]
		rmsNormRows(x, lw.InputNorm, normX)

		for r := 0; r < m; r++ {
			nx := normX[r*h : (r+1)*h]
			for row := 0; row < qDim; row++ {
				var sum float32
				wRow := lw.WQ[row*h : (row+1)*h]
				for c := 0; c < h; c++ {
					sum += nx[c] * wRow[c]
				}
				qBuf[r*qDim+row] = sum
			}
			slot := int(slots[r])
			p := int(pos[r])
			kvBase := ((slot*cfg.NumLayers+l)*cfg.MaxSeqLen + p) * kvDim
			for row := 0; row < kvDim; row++ {
				var sk, sv float32
				wkRow := lw.WK[row*h : (row+1)*h]
				wvRow := lw.WV[row*h : (row+1)*h]
				for c := 0; c < h; c++ {
					sk += nx[c] * wkRow[c]
					sv += nx[c] * wvRow[c]
				}
				kRaw[r*kvDim+row] = sk
				vCache[kvBase+row] = sv
			}

			for qh := 0; qh < qHeads; qh++ {
				for d := 0; d < halfDim; d++ {
					freq := float32(1.0 / math.Pow(float64(cfg.RoPETheta), float64(2*d)/float64(hd)))
					angle := float64(float32(p) * freq)
					cs := float32(math.Cos(angle))
					sn := float32(math.Sin(angle))
					r0 := qh*hd + d
					r1 := r0 + halfDim
					q0, q1 := qBuf[r*qDim+r0], qBuf[r*qDim+r1]
					qBuf[r*qDim+r0] = q0*cs - q1*sn
					qBuf[r*qDim+r1] = q0*sn + q1*cs
				}
			}
			for kh := 0; kh < kvHeads; kh++ {
				for d := 0; d < halfDim; d++ {
					freq := float32(1.0 / math.Pow(float64(cfg.RoPETheta), float64(2*d)/float64(hd)))
					angle := float64(float32(p) * freq)
					cs := float32(math.Cos(angle))
					sn := float32(math.Sin(angle))
					r0 := kh*hd + d
					r1 := r0 + halfDim
					k0, k1 := kRaw[r*kvDim+r0], kRaw[r*kvDim+r1]
					kCache[kvBase+r0] = k0*cs - k1*sn
					kCache[kvBase+r1] = k0*sn + k1*cs
				}
			}
		}

		group := qHeads / kvHeads
		scale := float32(1.0 / math.Sqrt(float64(hd)))
		for r := 0; r < m; r++ {
			slot := int(slots[r])
			qPos := int(pos[r])
			slotLayerBase := (slot*cfg.NumLayers + l) * cfg.MaxSeqLen * kvDim
			scores := make([]float32, qPos+1)
			for qh := 0; qh < qHeads; qh++ {
				kvh := qh / group
				qVec := qBuf[r*qDim+qh*hd : r*qDim+(qh+1)*hd]
				maxS := float32(-1e30)
				for t := 0; t <= qPos; t++ {
					kt := kCache[slotLayerBase+t*kvDim+kvh*hd : slotLayerBase+t*kvDim+(kvh+1)*hd]
					var dot float32
					for d := 0; d < hd; d++ {
						dot += qVec[d] * kt[d]
					}
					scores[t] = dot * scale
					if scores[t] > maxS {
						maxS = scores[t]
					}
				}
				var sumExp float32
				for t := 0; t <= qPos; t++ {
					scores[t] = float32(math.Exp(float64(scores[t] - maxS)))
					sumExp += scores[t]
				}
				outH := attnOut[r*qDim+qh*hd : r*qDim+(qh+1)*hd]
				clear(outH)
				for t := 0; t <= qPos; t++ {
					wt := scores[t] / sumExp
					vt := vCache[slotLayerBase+t*kvDim+kvh*hd : slotLayerBase+t*kvDim+(kvh+1)*hd]
					for d := 0; d < hd; d++ {
						outH[d] += wt * vt[d]
					}
				}
			}

			ao := attnOut[r*qDim : (r+1)*qDim]
			for row := 0; row < h; row++ {
				var sum float32
				woRow := lw.WO[row*qDim : (row+1)*qDim]
				for c := 0; c < qDim; c++ {
					sum += ao[c] * woRow[c]
				}
				xAttn[r*h+row] = x[r*h+row] + sum
			}
		}

		rmsNormRows(xAttn, lw.PostNorm, normX)
		for r := 0; r < m; r++ {
			nx := normX[r*h : (r+1)*h]
			for row := 0; row < inter; row++ {
				var g, u float32
				wgRow := lw.WGate[row*h : (row+1)*h]
				wuRow := lw.WUp[row*h : (row+1)*h]
				for c := 0; c < h; c++ {
					g += nx[c] * wgRow[c]
					u += nx[c] * wuRow[c]
				}
				hb[r*inter+row] = (g / (1.0 + float32(math.Exp(float64(-g))))) * u
			}
			hbr := hb[r*inter : (r+1)*inter]
			for row := 0; row < h; row++ {
				var sum float32
				wdRow := lw.WDown[row*inter : (row+1)*inter]
				for c := 0; c < inter; c++ {
					sum += hbr[c] * wdRow[c]
				}
				x[r*h+row] = xAttn[r*h+row] + sum
			}
		}
	}

	rmsNormRows(x, w.FinalNorm, normX)
	logits := make([]float32, m*cfg.VocabSize)
	tokens := make([]int32, m)
	for r := 0; r < m; r++ {
		nx := normX[r*h : (r+1)*h]
		bestV := float32(-1e30)
		bestI := int32(0)
		for v := 0; v < cfg.VocabSize; v++ {
			var sum float32
			wRow := w.LMHead[v*h : (v+1)*h]
			for c := 0; c < h; c++ {
				sum += nx[c] * wRow[c]
			}
			logits[r*cfg.VocabSize+v] = sum
			if sum > bestV {
				bestV = sum
				bestI = int32(v)
			}
		}
		tokens[r] = bestI
	}

	return &LlamaDecodeStepResult{
		XOut:       x,
		FinalNormX: normX,
		Logits:     logits,
		Tokens:     tokens,
		KCache:     kCache,
		VCache:     vCache,
	}, nil
}

// TraceLlamaDecodeHostEmu executes the persistent cooperative Llama decode
// megakernel under [cudahostemu.Run] across grid.CTAs concurrent CTAs and
// returns the numerical step result and decoded [iket.Trace]. If the
// kernel stops early, because opts.Abort is set or a barrier outwaited
// opts.SyncBudget, the error is an [*AbortError] with the cause, and the
// result holds what the kernel left in its buffers.
func TraceLlamaDecodeHostEmu(
	ctx context.Context,
	cfg LlamaDecodeConfig,
	opts LlamaDecodeOptions,
	grid CooperativeGrid,
	w *LlamaModelWeightsF32,
	xIn []float32,
	slots, pos []int32,
	kCacheInit, vCacheInit []float32,
	readySlotsInit []uint64,
	epoch uint32,
) (*LlamaDecodeStepResult, *iket.Trace, error) {
	if err := cfg.Validate(); err != nil {
		return nil, nil, err
	}
	if err := grid.Validate(); err != nil {
		return nil, nil, err
	}
	if grid.CTAs > 16 {
		return nil, nil, fmt.Errorf("cudamega: host emulation supports at most 16 concurrent CTAs, got %d: %w: %w",
			grid.CTAs, ErrInvalidConfig, cudaerrors.ErrUnsupported)
	}
	if w == nil || len(w.Layers) != cfg.NumLayers {
		return nil, nil, fmt.Errorf("cudamega: mismatched layer weights: %w", ErrInvalidConfig)
	}
	if err := validateSample(opts.Sample, cfg.BatchM); err != nil {
		return nil, nil, err
	}
	src, err := LlamaDecodeSource(cfg, opts)
	if err != nil {
		return nil, nil, err
	}

	dir, err := os.MkdirTemp("", "cudamega-llama-emu-*")
	if err != nil {
		return nil, nil, fmt.Errorf("cudamega: temp dir: %w", err)
	}
	defer os.RemoveAll(dir)

	if err := os.WriteFile(filepath.Join(dir, "cudaprofile.cuh"), []byte(cudaprofile.Header), 0o644); err != nil {
		return nil, nil, err
	}
	if err := os.WriteFile(filepath.Join(dir, "iket.cuh"), []byte(iket.Header), 0o644); err != nil {
		return nil, nil, err
	}

	ctas := int(grid.CTAs)
	threads := int(grid.ThreadsPerCTA)
	budget := opts.SyncBudget
	if budget <= 0 {
		budget = DefaultSyncBudget
	}
	profBuf, err := iket.NewBuffer(iket.Config{
		Grid:             [3]int{ctas, 1, 1},
		Block:            [3]int{threads, 1, 1},
		MaxEventsPerWarp: max(256, cfg.NumLayers*32),
	})
	if err != nil {
		return nil, nil, err
	}

	m := cfg.BatchM
	h := cfg.HiddenDim
	inter := cfg.IntermediateDim
	qDim := cfg.NumQHeads * cfg.HeadDim
	kvDim := cfg.NumKVHeads * cfg.HeadDim
	maxSlots := cfg.maxSlots()
	cacheLen := maxSlots * cfg.NumLayers * cfg.MaxSeqLen * kvDim

	var attnNorm, wq, wk, wv, wo, ffnNorm, wgate, wup, wdown []float32
	for l := 0; l < cfg.NumLayers; l++ {
		lw := &w.Layers[l]
		attnNorm = append(attnNorm, lw.InputNorm...)
		wq = append(wq, lw.WQ...)
		wk = append(wk, lw.WK...)
		wv = append(wv, lw.WV...)
		wo = append(wo, lw.WO...)
		ffnNorm = append(ffnNorm, lw.PostNorm...)
		wgate = append(wgate, lw.WGate...)
		wup = append(wup, lw.WUp...)
		wdown = append(wdown, lw.WDown...)
	}

	kCache := make([]float32, cacheLen)
	vCache := make([]float32, cacheLen)
	copy(kCache, kCacheInit)
	copy(vCache, vCacheInit)

	readyWords := cfg.ReadyCounterWords()
	readySlots := make([]uint64, readyWords)
	copy(readySlots, readySlotsInit)

	f32Bytes := func(s []float32) []byte {
		b := make([]byte, len(s)*4)
		for i, v := range s {
			binary.LittleEndian.PutUint32(b[i*4:], math.Float32bits(v))
		}
		return b
	}
	i32Bytes := func(s []int32) []byte {
		b := make([]byte, len(s)*4)
		for i, v := range s {
			binary.LittleEndian.PutUint32(b[i*4:], uint32(v))
		}
		return b
	}
	u64Bytes := func(s []uint64) []byte {
		b := make([]byte, len(s)*8)
		for i, v := range s {
			binary.LittleEndian.PutUint64(b[i*8:], v)
		}
		return b
	}

	sampleArg := "nullptr"
	var sampleBufs []cudahostemu.Buffer
	if opts.Sample != nil {
		sampleArg = "sample_rows"
		sampleBufs = append(sampleBufs, cudahostemu.Buffer{Name: "sample_rows", CType: "cudamega_sample_row", Data: sampleRowsBytes(opts.Sample)})
	}

	launch := fmt.Sprintf(
		`eg_emu_launch_cluster(dim3(%d), dim3(%d), 0, %d, cudamega_llama_decode, `+
			`prof, all_attn_norm_w, all_wq, all_wk, all_wv, all_wo, all_ffn_norm_w, all_wgate, all_wup, all_wdown, `+
			`final_norm_w, lm_head_w, x_buf, x_attn_buf, norm_x_buf, q_buf, k_raw_buf, attn_out_buf, hb_buf, `+
			`k_cache, v_cache, slots, pos, logits_out, cta_best_val, cta_best_idx, tokens_out, %s, ready_slots, %d, %du, `+
			`abort_code, %dull)`,
		ctas, threads, ctas, sampleArg, m, epoch, budget.Nanoseconds(),
	)

	res, err := cudahostemu.Run(ctx, dir, cudahostemu.Program{
		Source: src,
		Launch: launch,
		Buffers: append([]cudahostemu.Buffer{
			{Name: "prof", CType: "unsigned char", Data: profBuf},
			{Name: "all_attn_norm_w", CType: "float", Data: f32Bytes(attnNorm)},
			{Name: "all_wq", CType: "float", Data: f32Bytes(wq)},
			{Name: "all_wk", CType: "float", Data: f32Bytes(wk)},
			{Name: "all_wv", CType: "float", Data: f32Bytes(wv)},
			{Name: "all_wo", CType: "float", Data: f32Bytes(wo)},
			{Name: "all_ffn_norm_w", CType: "float", Data: f32Bytes(ffnNorm)},
			{Name: "all_wgate", CType: "float", Data: f32Bytes(wgate)},
			{Name: "all_wup", CType: "float", Data: f32Bytes(wup)},
			{Name: "all_wdown", CType: "float", Data: f32Bytes(wdown)},
			{Name: "final_norm_w", CType: "float", Data: f32Bytes(w.FinalNorm)},
			{Name: "lm_head_w", CType: "float", Data: f32Bytes(w.LMHead)},
			{Name: "x_buf", CType: "float", Data: f32Bytes(xIn)},
			{Name: "x_attn_buf", CType: "float", Data: cudahostemu.Poison(m * h * 4)},
			{Name: "norm_x_buf", CType: "float", Data: cudahostemu.Poison(m * h * 4)},
			{Name: "q_buf", CType: "float", Data: cudahostemu.Poison(m * qDim * 4)},
			{Name: "k_raw_buf", CType: "float", Data: cudahostemu.Poison(m * kvDim * 4)},
			{Name: "attn_out_buf", CType: "float", Data: cudahostemu.Poison(m * qDim * 4)},
			{Name: "hb_buf", CType: "float", Data: cudahostemu.Poison(m * inter * 4)},
			{Name: "k_cache", CType: "float", Data: f32Bytes(kCache)},
			{Name: "v_cache", CType: "float", Data: f32Bytes(vCache)},
			{Name: "slots", CType: "int", Data: i32Bytes(slots)},
			{Name: "pos", CType: "int", Data: i32Bytes(pos)},
			{Name: "logits_out", CType: "float", Data: cudahostemu.Poison(m * cfg.VocabSize * 4)},
			{Name: "cta_best_val", CType: "float", Data: cudahostemu.Poison(m * ctas * 4)},
			{Name: "cta_best_idx", CType: "int", Data: cudahostemu.Poison(m * ctas * 4)},
			{Name: "tokens_out", CType: "int", Data: cudahostemu.Poison(m * 4)},
			{Name: "ready_slots", CType: "unsigned long long", Data: u64Bytes(readySlots)},
			{Name: "abort_code", CType: "unsigned", Data: binary.LittleEndian.AppendUint32(nil, opts.Abort)},
		}, sampleBufs...),
	})
	if err != nil {
		return nil, nil, err
	}

	decodeF32 := func(b []byte, n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[i*4:]))
		}
		return out
	}
	decodeI32 := func(b []byte, n int) []int32 {
		out := make([]int32, n)
		for i := range out {
			out[i] = int32(binary.LittleEndian.Uint32(b[i*4:]))
		}
		return out
	}
	decodeU64 := func(b []byte, n int) []uint64 {
		out := make([]uint64, n)
		for i := range out {
			out[i] = binary.LittleEndian.Uint64(b[i*8:])
		}
		return out
	}

	result := &LlamaDecodeStepResult{
		XOut:       decodeF32(res["x_buf"], m*h),
		FinalNormX: decodeF32(res["norm_x_buf"], m*h),
		Logits:     decodeF32(res["logits_out"], m*cfg.VocabSize),
		Tokens:     decodeI32(res["tokens_out"], m),
		KCache:     decodeF32(res["k_cache"], cacheLen),
		VCache:     decodeF32(res["v_cache"], cacheLen),
		ReadySlots: decodeU64(res["ready_slots"], readyWords),
	}
	if c := binary.LittleEndian.Uint32(res["abort_code"]); c != stepdesc.AbortNone {
		return result, nil, &AbortError{Cause: c}
	}
	var trace *iket.Trace
	if opts.EnableIKET {
		trace, err = iket.Decode(res["prof"], iket.LaunchInfo{
			ContextID:  0,
			GridID:     1,
			KernelName: "cudamega_llama_decode",
			Grid:       [3]int{ctas, 1, 1},
			Block:      [3]int{threads, 1, 1},
			Names:      LlamaDecodeStageEventNames(),
		})
		if err != nil {
			return nil, nil, fmt.Errorf("cudamega: decode IKET trace: %w", err)
		}
	}

	return result, trace, nil
}

// CooperativeDecodeConfig is a model-agnostic alias for [LlamaDecodeConfig].
type CooperativeDecodeConfig = LlamaDecodeConfig

// CooperativeDecodeOptions is a model-agnostic alias for [LlamaDecodeOptions].
type CooperativeDecodeOptions = LlamaDecodeOptions

// NewCooperativeDecodeTaskGraph is a model-agnostic wrapper for [NewLlamaDecodeTaskGraph].
func NewCooperativeDecodeTaskGraph(cfg CooperativeDecodeConfig) (cudataskgraph.Graph, map[string]Operation, error) {
	return NewLlamaDecodeTaskGraph(cfg)
}

// CooperativeDecodeIKETDAG is a model-agnostic wrapper for [LlamaDecodeIKETDAG].
func CooperativeDecodeIKETDAG(cfg CooperativeDecodeConfig) (*iket.DAG, error) {
	return LlamaDecodeIKETDAG(cfg)
}

// NewSyntheticDecodeWeights is a model-agnostic wrapper for [NewSyntheticLlamaWeights].
func NewSyntheticDecodeWeights(cfg CooperativeDecodeConfig, seed uint64) (*LlamaModelWeightsF32, error) {
	return NewSyntheticLlamaWeights(cfg, seed)
}

// DecodeCPUReference is a model-agnostic wrapper for [DecodeLlamaCPUReference].
func DecodeCPUReference(
	cfg CooperativeDecodeConfig,
	w *LlamaModelWeightsF32,
	xIn []float32,
	slots, pos []int32,
	kCacheInit, vCacheInit []float32,
) (*LlamaDecodeStepResult, error) {
	return DecodeLlamaCPUReference(cfg, w, xIn, slots, pos, kCacheInit, vCacheInit)
}

// TraceCooperativeDecodeHostEmu is a model-agnostic wrapper for [TraceLlamaDecodeHostEmu].
func TraceCooperativeDecodeHostEmu(
	ctx context.Context,
	cfg CooperativeDecodeConfig,
	opts CooperativeDecodeOptions,
	grid CooperativeGrid,
	w *LlamaModelWeightsF32,
	xIn []float32,
	slots, pos []int32,
	kCacheInit, vCacheInit []float32,
	readySlotsInit []uint64,
	epoch uint32,
) (*LlamaDecodeStepResult, *iket.Trace, error) {
	return TraceLlamaDecodeHostEmu(ctx, cfg, opts, grid, w, xIn, slots, pos, kCacheInit, vCacheInit, readySlotsInit, epoch)
}
