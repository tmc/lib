//go:build !darwin && !tpu

package main

import (
	"cmp"
	"context"
	_ "embed"
	"errors"
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"strings"
	"sync"
	"time"
	"unsafe"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/cublaslt"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	cublasltx "github.com/tmc/lib/nvidia/x/cuda/cublaslt"
	"github.com/tmc/lib/nvidia/x/cuda/graph"

	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
	obs_cudaprof "github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

//go:embed serve.cu
var serveKernelsCUDA string

// serveKernels names the entry points of serve.cu.
type serveKernels struct {
	Embed     *cuda.Kernel `cuda:"ServeEmbed"`
	RMSNorm   *cuda.Kernel `cuda:"ServeRMSNorm"`
	RoPEStore *cuda.Kernel `cuda:"ServeRoPEStore"`
	// Attention4 and Attention8 attend for groups of up to 4 and 8 query
	// heads per key head.
	Attention4 *cuda.Kernel `cuda:"ServeAttention4"`
	Attention8 *cuda.Kernel `cuda:"ServeAttention8"`
	SwiGLU     *cuda.Kernel `cuda:"ServeSwiGLU"`
	// AttentionCombine joins the splits of attention.
	AttentionCombine *cuda.Kernel `cuda:"ServeAttentionCombine"`
	// PrefillAttention and PrefillAttention128 attend tiles of consecutive
	// rows of one sequence, at head dims 64 and 128; see servePrefillTiles.
	PrefillAttention    *cuda.Kernel `cuda:"ServePrefillAttention"`
	PrefillAttention128 *cuda.Kernel `cuda:"ServePrefillAttention128"`
	Argmax              *cuda.Kernel `cuda:"ServeArgmax"`
	QuantRowsFP8        *cuda.Kernel `cuda:"ServeQuantRowsBF16ToFP8"`
	RMSNormFP8          *cuda.Kernel `cuda:"ServeRMSNormFP8"`
	SwiGLUFP8           *cuda.Kernel `cuda:"ServeSwiGLUFP8"`
	ScaleLogitsFP8      *cuda.Kernel `cuda:"ServeScaleLogitsFP8"`
}

// prefillAttention returns the kernel named name, one of servePrefillTiles's, or nil.
func (k *serveKernels) prefillAttention(name string) *cuda.Kernel {
	switch name {
	case "ServePrefillAttention":
		return k.PrefillAttention
	case "ServePrefillAttention128":
		return k.PrefillAttention128
	}
	return nil
}

const (
	// serveAttentionThreads is the attention block width.
	serveAttentionThreads = 128
	serveWorkspaceBytes   = 32 << 20
	// serveHeuristicCandidates is the maximum number of cuBLASLt heuristic
	// algorithms queried and considered during empirical plan autotuning.
	serveHeuristicCandidates = 16
	serveTuneWarmup          = 2
	serveTuneReps            = 5
)

var (
	// serveFP8SmoothMinW is the SmoothQuant clamp floor for RMSNorm channel
	// weights folded into QKV and gate-up FP8 weights: s_c = clamp(|w_c|, minW, 1)
	// shifts ~2 e4m3fn exponent bits (~4x) from outlier activation channels into
	// the 8-bit weights (WikiText-2 2k-token ppl sweep: minW=1.0 -> 10.0084,
	// 0.5 -> 10.0423, 0.24 -> 9.9912, 0.125 -> 10.0564; 0.24 just below 2^-2
	// avoids power-of-two e4m3fn rounding ties under tensor-core prefill
	// attention).
	serveFP8SmoothMinW float32 = 0.24
	// serveFP8ScaleMutant multiplies FP8 weight scales during quantization;
	// tests set it to verify the quality gate rejects corrupted scales.
	serveFP8ScaleMutant float32 = 1
)

// Offsets, in multiples of s.maxRows, of the arrays in serveStep.io.
const (
	ioTokens = iota
	ioSlots
	ioPos
	ioOutputs
	ioTiles  // the last element is the tile count
	ioSingle // the rows attended one at a time, padded with -1
	ioOut
)

// serveShared is the state of a serveStep that a lane made by newLane
// shares with it: the model's shape, the step's row capacity, the weights
// and the KV cache. Neither step changes it after construction, and the
// lane copies it as one value. State a lane must not share, such as
// kernels, activations, host staging, plans and graphs, stays in
// serveStep.
type serveShared struct {
	cfg                  ModelConfig
	slots                int
	prefillRows, maxRows int
	layerRange           serveLayerRange

	embed, lmHead, norm driver.DevicePtr
	layers              []serveLayer
	invFreq             cuda.Slice[float32]
	kCache, vCache      cuda.Slice[uint16]
	kvLayout            cudakv.Layout // of kCache and of vCache, as serve.cu addresses them
	// logprobSink receives the step's -serve-logprobs rows, or is nil.
	logprobSink *serveLogprobSink

	nvfp4KV       bool
	nvfp4MaxPages int
	nvfp4Pages    cuda.Slice[byte]
	nvfp4Recent   cuda.Slice[uint16]
	nvfp4Sink     cuda.Slice[uint16]

	// prefillTile is the most rows of an attention tile and prefillKernel
	// the entry function that attends it, as servePrefillTileRows gives
	// them for the model; prefillTile is 0 if no tiled kernel serves it.
	prefillTile   int
	prefillKernel string
}

// A serveStep runs the bfloat16 forward pass for a batch of rows drawn from
// any number of sequences, each held in one slot of a fixed KV pool.
//
// Projections are cuBLASLt bfloat16 matrix multiplies with float32 output.
// The output and down projections accumulate into the float32 residual
// stream (beta = 1), so the residual adds cost nothing.
type serveStep struct {
	serveShared

	iketNoSubStages     bool
	telemetry           *gpuMonitor
	verifying           bool // consecutive speculative rows use the single-row causal attention path
	kernelResources     map[string]serveKernelResource
	rooflineCeiling     *obs_cudaprof.RooflineCeiling
	rooflineErrors      uint64
	rooflineUnavailable string // why rooflineCeiling is nil
	dev                 *cuda.Device
	// runHook, if set, replaces device execution in runWith.
	// Only tests set it.
	runHook func(rows []serveRow, outputs []int) ([]int32, error)
	stream  *cuda.Stream
	mod     *cuda.Module
	k       serveKernels
	// attention is the attention kernel for the model's group size.
	attention            *cuda.Kernel
	nvfp4Mod             *cuda.Module
	nvfp4K               serveNVFP4KVKernels
	nvfp4Attention       *cuda.Kernel
	nvfp4SinkTokens      int32
	nvfp4RecentTokens    int32
	nvfp4MutantMask      int32
	nvfp4MutantLayerMask uint32 // 0 = all layers; non-zero bitmask = apply nvfp4MutantMask only to layers with bit set
	nvfp4SlotMaxPos      cuda.Slice[int32]
	arena                *cuda.Arena

	x, qkv, gu, logits cuda.Slice[float32]
	partial            cuda.Slice[float32] // split attention results
	normX, attn, act   cuda.Slice[uint16]
	fp8                bool
	scaleLogits        bool // run ServeScaleLogitsFP8 after lm-head for raw logit reads
	// gemmMinRows, if above 1, is the least row count a bf16 projection
	// multiply runs at: a narrower step multiplies its padding rows too,
	// on the wider plan. It must be a width mega.PadWidths returns.
	gemmMinRows       int
	normXFP8, attnFP8 cuda.Slice[byte]
	actFP8            cuda.Slice[byte]
	wScales, xScales  cuda.Slice[float32]
	outScales         cuda.Slice[float32]
	headScale         driver.DevicePtr
	// mu serializes steps, which share the storage below.
	mu sync.Mutex
	// io holds, at multiples of s.maxRows, the step's tokens, slots,
	// positions, output row indices, attention tiles, the indices of the
	// rows attended one at a time, and output tokens; the tile count follows
	// the tiles. hostIO is everything but the output tokens.
	io          cuda.Slice[int32]
	hostIOAlloc cuda.HostAllocation[int32]
	outAlloc    cuda.HostAllocation[int32]
	hostIO      []int32
	out         []int32
	pageable    bool

	hostTiming  bool
	hostTimings []serveHostTiming

	// graphs holds the captured steps, one set per layout and one graph
	// per shape in a set (see captureKey). Eager steps are launched
	// directly.
	graphs map[serveCaptureKey]*graph.Exec
	eager  bool

	// pdl launches pdlKernels with programmatic stream serialization, in
	// eager steps and in captured graphs (serve.pdl). pdlLaunches counts
	// those submissions, eager or captured, not graph replays. pdlEdges
	// holds the programmatic edges of each captured graph. pdlChecked
	// holds the shapes whose launches checkPDL has passed.
	pdl         bool
	pdlKernels  map[*cuda.Kernel]bool
	pdlLaunches cuda.Counter
	pdlEdges    map[serveShape]int
	pdlChecked  map[serveShape]bool
	// kgen is the serve.cu generation the step launches; mod, k,
	// attention, kernelNames and pdlKernels are its values, set
	// together by useGen.
	kgen *serveKernelGen
	// kernelNames names the bound serve.cu kernels. trace, while set,
	// records launches instead of running them; see checkPDL.
	kernelNames map[*cuda.Kernel]string
	trace       *serveTrace
	// splitsOverride, if positive, replaces the attention split heuristic;
	// see attentionSplits and setAttentionVariant. combineMutant, set only
	// by tests, makes ServeAttentionCombine join one split fewer than
	// attention wrote.
	splitsOverride int
	combineMutant  bool
	// verifyRows, if positive, makes steps of up to verifyRows rows
	// compute each row as a 1-row step does; see setVerifyRows.
	// verifyPartial holds the split results that needs, if the arena's
	// partial is too small.
	verifyRows          int
	verifyPartial       cuda.Slice[float32]
	skipFinalNormMutant bool
	// tiled reports whether prefill rows are attended in tiles of up to
	// prefillTile rows, as the model's shape allows unless the settings
	// turn it off.
	tiled bool

	lt                          cublaslt.Handle
	workspace                   cuda.Slice[byte]
	qkvP, oP, guP, downP, headP map[int]*servePlan
	iket                        *serveIKET
	mega                        *serveMegakernel
	exactFP8                    bool
	// stepPlan is the generated step plan, set by serve.step_plan; its
	// hash and each step's bucket are stamped on step spans.
	stepPlan *serveStepPlan
	// reqTrace traces the steps of traced requests; nil unless enabled.
	reqTrace *serveRequestTrace

	runtimeSnapshot                         *servesettings.Snapshot
	managed                                 bool
	graphFallback                           bool
	tracePhase                              string
	traceStepID                             uint64
	traceDecodeRows, tracePromptRows        int
	traceTTFTStart, traceITLStart           time.Time
	traceFailed                             bool
	traceBudget                             serveTraceBudget
	traceSelectionGeneration                uint64
	traceSelectionStep                      uint64
	traceSelectionValid, traceSelectionKeep bool
	traceSampleRate                         int
	traceReason                             string
	warmStats                               serveGraphWarmStats
	stepSeq                                 uint64
	lastWave                                continuousbatch.Wave
	lastHasWave                             bool
	lastStepLabel                           string
	lastExternalID                          uint64
	lastHostStartNs                         uint64
	lastHostLaunchEndNs                     uint64
	lastHostEndNs                           uint64
	lastHostEnd                             iket.HostInstant
	runCtx                                  context.Context
	capturingGraph                          bool
	runningStep                             bool
	// correlate, when set, decides whether a step pushes profiler
	// correlation ranges, in place of the profiler's state; see
	// correlating. runWith sets it from a step control.
	correlate func() bool

	stepLog        *serveStepLogger
	evStart, evEnd *cuda.Event
	lastExec       *serveStepExecStats
	prefixGPU      *servePrefixGPU
	tp             *serveTPStep

	// sampler is loaded by the first sampled step; sampleHost stages the
	// output rows' sampling parameters.
	sampler    *serveSampler
	sampleHost []cudasample.SampleRowParams
	// logprobs records each output row's log-probability when
	// -serve-logprobs is set; the first step creates it.
	logprobs     *serveLogprobs
	logprobsInit bool
	logprobsErr  error

	// iketKernels reports whether the loaded serve kernels have IKET
	// compiled in.
	iketKernels bool
	// repro, if set, keeps a reproducer of each slow step.
	repro *serveReproCapture
	// stepDelay, if set, delays every step by a device spin; replay
	// uses it to repeat a capture's planted delay.
	stepDelay *serveFlightDelay
	// faults are the planted faults of a faultbench build; nil otherwise.
	faults *serveFaults
	// tap, if set, copies chosen layers' normalized inputs; see
	// setFeatureTap.
	tap *serveFeatureTap
}

type serveLayer struct {
	inNorm, postNorm                         driver.DevicePtr
	qNorm, kNorm, qkvBias                    driver.DevicePtr
	qkv, o, gateUp, down                     driver.DevicePtr
	qkvScale, oScale, gateUpScale, downScale driver.DevicePtr
	// inMinW and postMinW are the smoothing floors of the two fp8
	// RMSNorms: 0 when the projections after them carry no norm gains.
	inMinW, postMinW float32
}

// A servePlan is one cuBLASLt bfloat16 multiply D[m,n] = X[m,k] W[n,k]^T
// (+ D when accumulating), with row-major X, W and D.
//
// Row-major D = X W^T is column-major D^T = W X^T, so the plan describes
// the column-major product with W transposed: the layout cuBLAS kernels
// for linear layers are tuned for.
type servePlan struct {
	m, n, k    int
	fp8        bool
	desc       cublaslt.MatmulDesc
	w, x, d    cublaslt.MatrixLayout
	algo       cublaslt.MatmulAlgo
	workspace  uint
	accumulate bool
	splitK     bool
	// candidates are the usable algorithms the heuristic proposed, best
	// first; the step uses the first unless autotuning selects a faster one
	// whose output agrees with the first's (see serveTuneMatch).
	candidates []cublaslt.MatmulHeuristicResult
}

// newServePlan plans the multiply. Unless splitK is set, it excludes
// algorithms that split the k dimension.
//
// An fp8 plan never splits k, whatever splitK says: the step's fp8
// results must not depend on how many rows a step runs, and a split
// reduction sums a row in a different order from the unsplit kernels
// that serve other row counts (see serveTuneTolerance).
func newServePlan(h cublaslt.Handle, m, n, k int, accumulate, splitK bool) (_ *servePlan, err error) {
	return newServePlanDType(h, m, n, k, accumulate, splitK, false, 0)
}

func newServePlanFP8(h cublaslt.Handle, m, n, k int, accumulate, splitK bool, scale driver.DevicePtr) (_ *servePlan, err error) {
	return newServePlanDType(h, m, n, k, accumulate, splitK, true, scale)
}

func newServePlanDType(h cublaslt.Handle, m, n, k int, accumulate, splitK, fp8 bool, scale driver.DevicePtr) (_ *servePlan, err error) {
	splitK = splitK && !fp8
	p := &servePlan{m: m, n: n, k: k, fp8: fp8, accumulate: accumulate, splitK: splitK}
	defer func() {
		if err != nil {
			err = errors.Join(err, p.close())
		}
	}()
	dd := servePlanDescriptorsFor(fp8, m, n, k)
	if p.desc, err = cublaslt.NewMatmulDesc(dd.compute, dd.scale); err != nil {
		return nil, err
	}
	trans := dd.transA
	if err := p.desc.SetAttribute(cublaslt.MatmulDescTransa, unsafe.Pointer(&trans), uint(unsafe.Sizeof(trans))); err != nil {
		return nil, err
	}
	if dd.scaled {
		if err := p.desc.SetAttribute(cublaslt.MatmulDescAScalePointer, unsafe.Pointer(&scale), uint(unsafe.Sizeof(scale))); err != nil {
			return nil, err
		}
		if err := p.desc.SetAttribute(cublaslt.MatmulDescBScalePointer, unsafe.Pointer(&scale), uint(unsafe.Sizeof(scale))); err != nil {
			return nil, err
		}
	}
	if p.w, err = cublaslt.NewMatrixLayout(dd.in, uint64(dd.w[0]), uint64(dd.w[1]), dd.w[2]); err != nil {
		return nil, err
	}
	if p.x, err = cublaslt.NewMatrixLayout(dd.in, uint64(dd.x[0]), uint64(dd.x[1]), dd.x[2]); err != nil {
		return nil, err
	}
	if p.d, err = cublaslt.NewMatrixLayout(dd.out, uint64(dd.d[0]), uint64(dd.d[1]), dd.d[2]); err != nil {
		return nil, err
	}
	pref, err := cublaslt.NewMatmulPreference()
	if err != nil {
		return nil, err
	}
	defer pref.Close()
	ws := uint64(serveWorkspaceBytes)
	if err := pref.SetAttribute(cublaslt.MatmulPrefMaxWorkspaceBytes, unsafe.Pointer(&ws), uint(unsafe.Sizeof(ws))); err != nil {
		return nil, err
	}
	if !splitK {
		mask := uint32(cublaslt.ReductionSchemeNone)
		if err := pref.SetAttribute(cublaslt.MatmulPrefReductionSchemeMask, unsafe.Pointer(&mask), uint(unsafe.Sizeof(mask))); err != nil {
			return nil, err
		}
	}
	var results [serveHeuristicCandidates]cublaslt.MatmulHeuristicResult
	count, err := h.MatmulAlgoGetHeuristic(p.desc, p.w, p.x, p.d, p.d, pref, results[:])
	if err != nil {
		return nil, err
	}
	if fp8 {
		for _, r := range results[:count] {
			if r.State == cublaslt.Success && r.WorkspaceSize == 0 {
				p.candidates = append(p.candidates, r)
			}
		}
	}
	for _, r := range results[:count] {
		if r.State == cublaslt.Success && r.WorkspaceSize <= serveWorkspaceBytes && (!fp8 || r.WorkspaceSize != 0) {
			p.candidates = append(p.candidates, r)
		}
	}
	if !splitK {
		// The mask asks the heuristic for unsplit algorithms; check
		// that each one is.
		p.candidates = slices.DeleteFunc(p.candidates, func(r cublaslt.MatmulHeuristicResult) bool {
			c, err := cublasltx.AlgoConfigOf(&r.Algo)
			return err != nil || c.SplitK > 1
		})
	}
	if len(p.candidates) == 0 {
		return nil, errors.New("no usable algorithm")
	}
	p.algo, p.workspace = p.candidates[0].Algo, p.candidates[0].WorkspaceSize
	return p, nil
}

func (p *servePlan) close() error {
	if p == nil {
		return nil
	}
	var err error
	for _, l := range []cublaslt.MatrixLayout{p.w, p.x, p.d} {
		if l != 0 {
			err = errors.Join(err, l.Close())
		}
	}
	if p.desc != 0 {
		err = errors.Join(err, p.desc.Close())
	}
	return err
}

// newServeStepIKET builds the step over the uploaded bfloat16 weights, with
// a pool of slots sequences of up to cfg.MaxSeqLen positions. IKET is
// compiled into the kernels if withIKET is set.
func newServeStepIKET(dev *cuda.Device, tracker *cuda.Tracker, w *GPUModelWeights, cfg ModelConfig, slots int, withIKET bool) (*serveStep, error) {
	return newServeStepWithSettingsIKET(dev, tracker, w, cfg, slots, defaultServeSettingsSnapshot(), withIKET)
}

func (s *serveStep) hasEmbed() bool        { return s.layerRange.hasEmbed() }
func (s *serveStep) hasHead() bool         { return s.layerRange.hasHead(s.cfg.NumHiddenLayers) }
func (s *serveStep) isPartialLayers() bool { return s.layerRange.isPartial(s.cfg.NumHiddenLayers) }

func newServeStepWithSettingsIKET(dev *cuda.Device, tracker *cuda.Tracker, w *GPUModelWeights, cfg ModelConfig, slots int, snapshot *servesettings.Snapshot, withIKET bool) (*serveStep, error) {
	if snapshot == nil {
		snapshot = defaultServeSettingsSnapshot()
	}
	return newServeStepWithSettings(dev, tracker, w, cfg, slots, snapshot, serveWithIKET(withIKET))
}

func newServeStepWithSettings(dev *cuda.Device, tracker *cuda.Tracker, w *GPUModelWeights, cfg ModelConfig, slots int, snapshot *servesettings.Snapshot, opts ...serveStepOption) (_ *serveStep, err error) {
	var stepCfg serveStepConfig
	for _, opt := range opts {
		if opt != nil {
			opt(&stepCfg)
		}
	}
	if snapshot == nil {
		snapshot = defaultServeSettingsSnapshot()
	}
	if err := snapshot.Validate(); err != nil {
		return nil, fmt.Errorf("serve step settings: %w", err)
	}
	t, err := effectiveServeTracingSettings(snapshot)
	if err != nil {
		return nil, err
	}
	if w == nil || w.DType() != WeightBF16 {
		return nil, errors.New("serve step: needs bfloat16 weights")
	}
	hd := cfg.HeadDim()
	group := 0
	if cfg.NumKeyValueHeads > 0 {
		group = cfg.NumAttentionHeads / cfg.NumKeyValueHeads
	}
	if err := checkServeShape(cfg, false); err != nil {
		return nil, fmt.Errorf("serve step: %w", err)
	}
	nvfp4KV := snapshot.Model.NVFP4KV
	if nvfp4KV {
		if err := checkServeNVFP4Shape(cfg); err != nil {
			return nil, fmt.Errorf("serve step: %w", err)
		}
		major, minor, err := dev.ComputeCapability()
		if err != nil {
			return nil, fmt.Errorf("serve step: %w", err)
		}
		if err := checkServeNVFP4ComputeCapability(major, minor); err != nil {
			return nil, fmt.Errorf("serve step: %w", err)
		}
	}
	layerRange, err := resolveServeLayerRange(stepCfg.layerRange, stepCfg.hasLayerRange, cfg.NumHiddenLayers)
	if err != nil {
		return nil, err
	}
	numLayers := layerRange.count()
	if slots <= 0 || slots > serveDecodeRows {
		return nil, fmt.Errorf("serve step: %d slots, want 1 to %d", slots, serveDecodeRows)
	}
	var srcLayers []GPULayerWeights
	switch len(w.Layers) {
	case cfg.NumHiddenLayers:
		srcLayers = w.Layers[layerRange.lo:layerRange.hi]
	case numLayers:
		srcLayers = w.Layers
	default:
		return nil, fmt.Errorf("serve step: got %d weight layers for range %s of %d", len(w.Layers), layerRange, cfg.NumHiddenLayers)
	}
	qDim, kvDim := cfg.NumAttentionHeads*hd, cfg.NumKeyValueHeads*hd
	qkvDim := qDim + 2*kvDim
	fp8Mode := w.fp8 || strings.EqualFold(snapshot.Model.WeightDType, "fp8")
	hasQKVBiases := false
	for i, l := range srcLayers {
		if l.QBias.Len() != 0 || l.KBias.Len() != 0 || l.VBias.Len() != 0 {
			if fp8Mode || nvfp4KV {
				return nil, errors.New("serve step: projection biases are unsupported with fp8 or nvfp4 kv")
			}
			for _, b := range []struct {
				name string
				s    WeightSlice
				want int
			}{
				{"q_bias", l.QBias, qDim},
				{"k_bias", l.KBias, kvDim},
				{"v_bias", l.VBias, kvDim},
			} {
				if b.s.Len() != 0 && (b.s.Len() != b.want || b.s.DType() != WeightBF16) {
					return nil, fmt.Errorf("serve step: layer %d: %s length %d dtype %v, want %d bfloat16", i, b.name, b.s.Len(), b.s.DType(), b.want)
				}
			}
			hasQKVBiases = true
		}
		if cfg.QKNorm {
			if l.QNorm.Len() != hd || l.KNorm.Len() != hd || l.QNorm.DType() != WeightBF16 || l.KNorm.DType() != WeightBF16 {
				return nil, fmt.Errorf("serve step: layer %d: q_norm/k_norm length %d/%d, want %d bfloat16", i, l.QNorm.Len(), l.KNorm.Len(), hd)
			}
		}
	}
	invFreq, err := cfg.RopeInvFreq()
	if err != nil {
		return nil, fmt.Errorf("serve step: %w", err)
	}
	prefillRows := max(snapshot.Prefill.ChunkRows, snapshot.Prefill.BurstPrefillTokens)
	maxRows := serveStepAllocRows(snapshot)
	h, inter, vocab := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	kvLayout := cudakv.Layout{Codec: cudakv.BF16, Slots: slots, Layers: numLayers, Tokens: cfg.MaxSeqLen, Heads: cfg.NumKeyValueHeads, HeadDim: hd}
	if err := kvLayout.Check(); err != nil {
		return nil, fmt.Errorf("serve step: kv cache: %w", err)
	}
	prefillTile, prefillKernel := servePrefillTiling(cfg, nvfp4KV)
	if _, _, err := servePrefillTileRows(hd, group, nvfp4KV); err != nil {
		log.Printf("serve step: prefill rows are attended one at a time: %v", err)
	}
	s := &serveStep{dev: dev,
		serveShared: serveShared{
			cfg: cfg, slots: slots, prefillRows: prefillRows, maxRows: maxRows, layerRange: layerRange, kvLayout: kvLayout,
			nvfp4KV: nvfp4KV, nvfp4MaxPages: nvfp4KVPagesPerHead(cfg.MaxSeqLen),
			prefillTile: prefillTile, prefillKernel: prefillKernel,
		},
		nvfp4SinkTokens:   nvfp4KVDefaultSinkTokens,
		nvfp4RecentTokens: nvfp4KVPageTokens,
		runtimeSnapshot:   snapshot, graphs: map[serveCaptureKey]*graph.Exec{},
		eager:               snapshot.Prefill.Eager,
		tiled:               prefillTile > 0 && !snapshot.Prefill.UntiledAttention,
		fp8:                 w.fp8 || strings.EqualFold(snapshot.Model.WeightDType, "fp8"),
		skipFinalNormMutant: stepCfg.skipFinalNormMutant,
		pageable:            snapshot.Prefill.PageableIO, hostTiming: snapshot.Tracing.HostTiming}
	if err := checkServeShape(cfg, s.fp8); err != nil {
		return nil, fmt.Errorf("serve step: %w", err)
	}
	defer func() {
		if err != nil {
			err = errors.Join(err, s.close())
		}
	}()
	if s.stream, err = dev.NewStream(); err != nil {
		return nil, fmt.Errorf("serve step: stream: %w", err)
	}
	s.iketNoSubStages = !serveIKETCompileSubStages(snapshot)
	disableIKET := !stepCfg.withIKET && !t.RequestsEnabled && !t.IKETEnabled && t.IKETOTLPOut == "" && t.IKETPerfettoOut == ""
	s.iketKernels = !disableIKET
	if s.pdl = snapshot.Compiler.PDL; s.pdl {
		major, minor, err := dev.ComputeCapability()
		if err != nil {
			return nil, fmt.Errorf("serve step: %w", err)
		}
		if err := checkServePDL(major, minor, !disableIKET); err != nil {
			return nil, fmt.Errorf("serve step: %w", err)
		}
		s.mod, err = loadServePDLKernels(dev)
	} else {
		s.mod, err = loadServeKernels(dev, disableIKET, s.iketNoSubStages)
	}
	if err != nil {
		return nil, fmt.Errorf("serve step: %w", err)
	}
	if s.faults, err = loadServeFaults(); err == nil {
		err = s.faults.setHold(s.mod)
	}
	if err != nil {
		return nil, fmt.Errorf("serve step: %w", err)
	}
	gen, err := newServeKernelGen(s.mod, s.pdl, nil)
	if err != nil {
		return nil, fmt.Errorf("serve step: %w", err)
	}
	s.useGen(gen)
	if err := s.inspectKernelResources(); err != nil {
		s.recordRooflineError(err)
	}
	s.attention = s.k.Attention8
	if group <= 4 {
		s.attention = s.k.Attention4
	}
	if s.nvfp4KV {
		s.nvfp4Mod, err = loadServeNVFP4KVKernels(dev)
		if err != nil {
			return nil, fmt.Errorf("serve step: %w", err)
		}
		if err := cuda.Bind(s.nvfp4Mod, &s.nvfp4K); err != nil {
			return nil, fmt.Errorf("serve step: nvfp4 kv bind: %w", err)
		}
		if s.nvfp4Attention, err = s.nvfp4K.decodeAttentionFor(group, hd); err != nil {
			return nil, fmt.Errorf("serve step: %w", err)
		}
	}
	if !s.isPartialLayers() && !s.nvfp4KV {
		if err := s.initPrefixCache(tracker, snapshot.Model.PrefixEviction); err != nil {
			return nil, fmt.Errorf("serve step: %w", err)
		}
	}

	R := s.maxRows
	cacheLen := int(s.kvLayout.Elements())
	startupMark("serve_bind_inspect")
	a := cuda.NewTrackedArena(dev, tracker)
	s.arena = a
	s.invFreq = cuda.AllocIn[float32](a, "serve-inv-freq", len(invFreq))
	if s.nvfp4KV {
		s.nvfp4Pages = cuda.AllocIn[byte](a, "serve-nvfp4-pages", int(nvfp4KVPoolBytes(slots, numLayers, cfg.NumKeyValueHeads, hd, cfg.MaxSeqLen)))
		s.nvfp4Recent = cuda.AllocIn[uint16](a, "serve-nvfp4-recent", int(nvfp4KVRecentElems(slots, numLayers, cfg.NumKeyValueHeads, hd)))
		s.nvfp4Sink = cuda.AllocIn[uint16](a, "serve-nvfp4-sink", int(nvfp4KVSinkElems(slots, numLayers, cfg.NumKeyValueHeads, hd)))
		s.nvfp4SlotMaxPos = cuda.AllocIn[int32](a, "serve-nvfp4-slot-max-pos", slots)
	} else {
		s.kCache = cuda.AllocIn[uint16](a, "serve-k-cache", cacheLen)
		s.vCache = cuda.AllocIn[uint16](a, "serve-v-cache", cacheLen)
	}
	s.allocActivations(a)
	var (
		qkvW, guW, qkvBias  cuda.Slice[uint16]
		qkvFP8, oFP8, guFP8 cuda.Slice[byte]
		downFP8, headFP8    cuda.Slice[byte]
	)
	if hasQKVBiases {
		qkvBias = cuda.AllocIn[uint16](a, "serve-qkv-bias", numLayers*qkvDim)
	}
	// Weights uploaded adjacently are read in place; otherwise, as for
	// tensor-parallel shards, the step copies them into its own buffers.
	inPlace := serveProjectionsInPlace(srcLayers, qDim, kvDim, inter, h)
	if s.fp8 && w.fp8w != nil {
		s.allocFP8Activations(a, R, h, qDim, inter)
	} else if s.fp8 {
		headScales := 0
		if s.hasHead() {
			headScales = vocab
		}
		numW := 4 + numLayers*(qkvDim+2*h+2*inter) + headScales
		s.normXFP8 = cuda.AllocIn[byte](a, "serve-norm-x-fp8", R*h)
		s.attnFP8 = cuda.AllocIn[byte](a, "serve-attn-fp8", R*qDim)
		s.actFP8 = cuda.AllocIn[byte](a, "serve-act-fp8", R*inter)
		s.wScales = cuda.AllocIn[float32](a, "serve-w-scales", numW)
		s.xScales = cuda.AllocIn[float32](a, "serve-x-scales", R)
		s.outScales = cuda.AllocIn[float32](a, "serve-out-scales", R)
		if inPlace == nil {
			qkvW = cuda.AllocIn[uint16](a, "serve-qkv-staging", qkvDim*h)
			guW = cuda.AllocIn[uint16](a, "serve-gate-up-staging", 2*inter*h)
		}
		qkvFP8 = cuda.AllocIn[byte](a, "serve-qkv-weights-fp8", numLayers*qkvDim*h)
		oFP8 = cuda.AllocIn[byte](a, "serve-o-weights-fp8", numLayers*h*qDim)
		guFP8 = cuda.AllocIn[byte](a, "serve-gate-up-weights-fp8", numLayers*2*inter*h)
		downFP8 = cuda.AllocIn[byte](a, "serve-down-weights-fp8", numLayers*h*inter)
		if s.hasHead() {
			headFP8 = cuda.AllocIn[byte](a, "serve-lm-head-weights-fp8", vocab*h)
		}
	} else if inPlace == nil {
		qkvW = cuda.AllocIn[uint16](a, "serve-qkv-weights", numLayers*qkvDim*h)
		guW = cuda.AllocIn[uint16](a, "serve-gate-up-weights", numLayers*2*inter*h)
	}
	if err := a.Err(); err != nil {
		return nil, fmt.Errorf("serve step: allocate: %w", err)
	}
	if err := dev.WithContext(func() error { return s.persistGateUp(dev) }); err != nil {
		return nil, fmt.Errorf("serve step: %w", err)
	}
	if err := s.allocHostIO(); err != nil {
		return nil, fmt.Errorf("serve step: %w", err)
	}
	if err := s.invFreq.CopyFromHost(invFreq); err != nil {
		return nil, fmt.Errorf("serve step: %w", err)
	}
	if s.fp8 {
		if s.wScales, err = w.fp8w.stepScales(s.wScales); err != nil {
			return nil, fmt.Errorf("serve step: %w", err)
		}
	}

	// The query, key and value projections run as one multiply, and so do
	// gate and up, over weights concatenated by output row.
	if s.hasEmbed() {
		s.embed = w.EmbedTokens.Ptr()
	}
	if s.hasHead() {
		s.lmHead, s.norm = w.LMHead.Ptr(), w.Norm.Ptr()
	}
	wScaleOff := 4
	quantW := func(src cuda.Slice[uint16], colNorm driver.DevicePtr, minW float32, dst cuda.Slice[byte], rows, cols int) (driver.DevicePtr, error) {
		scale := s.wScales.Slice(wScaleOff, wScaleOff+rows)
		wScaleOff += rows
		var noSlots cuda.Slice[int32]
		k := func(fn *cuda.Kernel) *cuda.Launcher { return cuda.OwnedKernel(fn).On(s.stream) }
		if err := k(s.k.QuantRowsFP8).Grid(uint32(rows), 1, 1).Block(256, 1, 1).Launch(src, noSlots, colNorm, minW, dst, scale, int32(cols), serveFP8ScaleMutant); err != nil {
			return 0, err
		}
		return scale.Ptr(), nil
	}
	layers := srcLayers
	if s.fp8 && w.fp8w != nil {
		if err := s.adoptFP8(w); err != nil {
			return nil, fmt.Errorf("serve step: %w", err)
		}
		if s.isPartialLayers() {
			s.layers = s.layers[layerRange.lo:layerRange.hi]
			if !s.hasHead() {
				s.lmHead, s.headScale = 0, 0
			}
		}
		layers = nil
	}
	for i, l := range layers {
		var q, g cuda.Slice[uint16]
		switch {
		case inPlace != nil:
			q, g = inPlace[i].qkv, inPlace[i].gateUp
		case s.fp8:
			q, g = qkvW, guW
		default:
			q = qkvW.Slice(i*qkvDim*h, (i+1)*qkvDim*h)
			g = guW.Slice(i*2*inter*h, (i+1)*2*inter*h)
		}
		if inPlace == nil {
			for _, c := range []struct {
				dst cuda.Slice[uint16]
				src WeightSlice
			}{
				{q.Slice(0, qDim*h), l.WQ},
				{q.Slice(qDim*h, (qDim+kvDim)*h), l.WK},
				{q.Slice((qDim+kvDim)*h, qkvDim*h), l.WV},
				{g.Slice(0, inter*h), l.WGate},
				{g.Slice(inter*h, 2*inter*h), l.WUp},
			} {
				if c.src.half.Len() != c.dst.Len() {
					return nil, fmt.Errorf("serve step: layer %d: weight holds %d values, want %d", i, c.src.half.Len(), c.dst.Len())
				}
				if err := c.dst.CopyDeviceToDevice(c.src.half); err != nil {
					return nil, fmt.Errorf("serve step: layer %d: %w", i, err)
				}
			}
		}
		if !s.fp8 {
			var qkvBiasPtr driver.DevicePtr
			if hasQKVBiases && (l.QBias.Len() != 0 || l.KBias.Len() != 0 || l.VBias.Len() != 0) {
				qb := qkvBias.Slice(i*qkvDim, (i+1)*qkvDim)
				if l.QBias.Len() == 0 || l.KBias.Len() == 0 || l.VBias.Len() == 0 {
					if err := qb.CopyFromHost(make([]uint16, qkvDim)); err != nil {
						return nil, fmt.Errorf("serve step: layer %d: zero qkv bias: %w", i, err)
					}
				}
				for _, bc := range []struct {
					dst cuda.Slice[uint16]
					src WeightSlice
				}{
					{qb.Slice(0, qDim), l.QBias},
					{qb.Slice(qDim, qDim+kvDim), l.KBias},
					{qb.Slice(qDim+kvDim, qkvDim), l.VBias},
				} {
					if bc.src.Len() != 0 {
						if err := bc.dst.CopyDeviceToDevice(bc.src.half); err != nil {
							return nil, fmt.Errorf("serve step: layer %d: copy qkv bias: %w", i, err)
						}
					}
				}
				qkvBiasPtr = qb.Ptr()
			}
			s.layers = append(s.layers, serveLayer{
				inNorm: l.InputNorm.Ptr(), postNorm: l.PostNorm.Ptr(),
				qNorm: l.QNorm.Ptr(), kNorm: l.KNorm.Ptr(), qkvBias: qkvBiasPtr,
				qkv: q.Ptr(), o: l.WO.Ptr(), gateUp: g.Ptr(), down: l.WDown.Ptr(),
			})
			continue
		}
		var sl serveLayer
		sl.inNorm, sl.postNorm = l.InputNorm.Ptr(), l.PostNorm.Ptr()
		sl.qNorm, sl.kNorm = l.QNorm.Ptr(), l.KNorm.Ptr()
		sl.inMinW, sl.postMinW = serveFP8SmoothMinW, serveFP8SmoothMinW
		err := dev.WithContext(func() error {
			qDst := qkvFP8.Slice(i*qkvDim*h, (i+1)*qkvDim*h)
			oDst := oFP8.Slice(i*h*qDim, (i+1)*h*qDim)
			gDst := guFP8.Slice(i*2*inter*h, (i+1)*2*inter*h)
			dDst := downFP8.Slice(i*h*inter, (i+1)*h*inter)
			var err error
			if sl.qkvScale, err = quantW(q, l.InputNorm.Ptr(), serveFP8SmoothMinW, qDst, qkvDim, h); err != nil {
				return err
			}
			if sl.oScale, err = quantW(l.WO.half, 0, 0, oDst, h, qDim); err != nil {
				return err
			}
			if sl.gateUpScale, err = quantW(g, l.PostNorm.Ptr(), serveFP8SmoothMinW, gDst, 2*inter, h); err != nil {
				return err
			}
			if sl.downScale, err = quantW(l.WDown.half, 0, 0, dDst, h, inter); err != nil {
				return err
			}
			sl.qkv, sl.o, sl.gateUp, sl.down = qDst.Ptr(), oDst.Ptr(), gDst.Ptr(), dDst.Ptr()
			return s.stream.Synchronize(context.Background())
		})
		if err != nil {
			return nil, fmt.Errorf("serve step: layer %d fp8 quantize: %w", i, err)
		}
		s.layers = append(s.layers, sl)
	}
	if s.fp8 && w.fp8w == nil && s.hasHead() {
		err := dev.WithContext(func() error {
			var err error
			if s.headScale, err = quantW(w.LMHead.half, 0, 0, headFP8, vocab, h); err != nil {
				return err
			}
			s.lmHead = headFP8.Ptr()
			return s.stream.Synchronize(context.Background())
		})
		if err != nil {
			return nil, fmt.Errorf("serve step: lm_head fp8 quantize: %w", err)
		}
	}

	startupMark("serve_pack")
	if err := dev.WithContext(func() error { return s.buildPlans(snapshot.Compiler.CUBLASLtAutotune) }); err != nil {
		return nil, fmt.Errorf("serve step: %w", err)
	}
	// N-gram verification must pick the tokens greedy decode would. The
	// fp8 step's results do not depend on its width; the NVFP4 kv cache's
	// attention does, and is not made invariant.
	if n := snapshot.Model.SpecNgram; n > 0 && !s.fp8 && !s.nvfp4KV && s.tp == nil {
		if err := dev.WithContext(func() error { return s.setVerifyRows(n + 1) }); err != nil {
			return nil, fmt.Errorf("serve step: %w", err)
		}
	}
	if !t.RequestsEnabled && (t.IKETEnabled || t.IKETOTLPOut != "" || t.IKETPerfettoOut != "") {
		traceConfig, err := serveIKETConfig(snapshot)
		if err != nil {
			return nil, fmt.Errorf("serve step: trace settings: %w", err)
		}
		if err := s.enableIKET(traceConfig); err != nil {
			return nil, fmt.Errorf("serve step: enable iket: %w", err)
		}
	}
	startupMark("serve_plans_iket")
	if snapshot.Compiler.Megakernel && snapshot.Model.TensorParallel <= 1 && s.tp == nil && !s.isPartialLayers() {
		if s.mega, err = newServeMegakernel(s); err != nil {
			return nil, fmt.Errorf("serve step: megakernel: %w", err)
		}
		s.mega.head = snapshot.Compiler.MegakernelHead
	}
	if snapshot.Compiler.StepPlan && !s.isPartialLayers() {
		if snapshot.Model.TensorParallel > 1 {
			return nil, errors.New("serve step: serve.step_plan needs serve.tensor_parallel 1")
		}
		if s.stepPlan, err = newServeStepPlanFromSnapshot(cfg, s.fp8, s.tiled, slots, snapshot); err != nil {
			return nil, fmt.Errorf("serve step: %w", err)
		}
	}
	if s.fp8 && !s.eager {
		err := dev.WithContext(func() error {
			for _, sh := range fp8DecodeWarmShapes() {
				if _, err := s.graph(sh); err != nil {
					return err
				}
			}
			return nil
		})
		if err != nil {
			return nil, fmt.Errorf("serve step: %w", err)
		}
	}
	if snapshot.Model.SpecNgram > 0 && !s.eager {
		if err := dev.WithContext(func() error {
			for _, sh := range specVerifyShapes(snapshot.Model.SpecNgram) {
				if _, err := s.graph(sh); err != nil {
					return err
				}
			}
			return nil
		}); err != nil {
			return nil, fmt.Errorf("serve step: prepare ngram verification: %w", err)
		}
	}
	startupMark("serve_step_tail")
	return s, nil
}

// allocActivations allocates in a the step's activations, its io block
// and its cuBLASLt workspace, sized for s.maxRows rows.
func (s *serveStep) allocActivations(a *cuda.Arena) {
	cfg, R := s.cfg, s.maxRows
	hd := cfg.HeadDim()
	group := cfg.NumAttentionHeads / cfg.NumKeyValueHeads
	h, inter, vocab := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	qDim, kvDim := cfg.NumAttentionHeads*hd, cfg.NumKeyValueHeads*hd
	qkvDim := qDim + 2*kvDim
	s.x = cuda.AllocIn[float32](a, "serve-x", R*h)
	s.normX = cuda.AllocIn[uint16](a, "serve-norm-x", R*h)
	s.qkv = cuda.AllocIn[float32](a, "serve-qkv", R*qkvDim)
	s.attn = cuda.AllocIn[uint16](a, "serve-attn", R*qDim)
	s.gu = cuda.AllocIn[float32](a, "serve-gate-up", R*2*inter)
	s.act = cuda.AllocIn[uint16](a, "serve-act", R*inter)
	if s.hasHead() {
		s.logits = cuda.AllocIn[float32](a, "serve-logits", serveOutputRows*vocab)
	}
	s.partial = cuda.AllocIn[float32](a, "serve-attention-partial", serveSplitBlocks*(qDim/cfg.NumKeyValueHeads+2*group))
	s.io = cuda.AllocIn[int32](a, "serve-io", ioOut*R+R)
	s.workspace = cuda.AllocIn[byte](a, "serve-workspace", serveWorkspaceBytes)
}

// allocHostIO allocates the step's host staging for its io block and
// output tokens: pageable with s.pageable set, pinned otherwise.
func (s *serveStep) allocHostIO() error {
	R := s.maxRows
	if s.pageable {
		s.hostIO = make([]int32, ioOut*R)
		s.out = make([]int32, R)
		return nil
	}
	err := s.dev.WithContext(func() error {
		var err error
		if s.hostIOAlloc, err = cuda.AllocHost[int32](ioOut * R); err != nil {
			return err
		}
		if s.outAlloc, err = cuda.AllocHost[int32](R); err != nil {
			return err
		}
		return nil
	})
	if err != nil {
		return fmt.Errorf("allocate host staging: %w", err)
	}
	s.hostIO = s.hostIOAlloc.Slice()
	s.out = s.outAlloc.Slice()
	return nil
}

// buildPlans creates the step's cuBLASLt handle and the matrix plans of
// every padded width, searching for faster algorithms with autotune set.
// The caller holds the device context.
func (s *serveStep) buildPlans(autotune bool) error {
	cfg, R := s.cfg, s.maxRows
	hd := cfg.HeadDim()
	h, inter, vocab := cfg.HiddenSize, cfg.IntermediateSize, cfg.VocabSize
	qDim, kvDim := cfg.NumAttentionHeads*hd, cfg.NumKeyValueHeads*hd
	qkvDim := qDim + 2*kvDim
	var err error
	if s.lt, err = cublaslt.Create(); err != nil {
		return fmt.Errorf("create cuBLASLt handle: %w", err)
	}
	startupMark("cublaslt_create")
	s.qkvP, s.oP, s.guP, s.downP, s.headP = map[int]*servePlan{}, map[int]*servePlan{}, map[int]*servePlan{}, map[int]*servePlan{}, map[int]*servePlan{}
	for _, m := range mega.PadWidths(R) {
		for _, p := range []struct {
			plans              map[int]*servePlan
			n, k               int
			accumulate, splitK bool
		}{
			{s.qkvP, qkvDim, h, false, true},
			{s.oP, h, qDim, !s.fp8, true},
			// For gate and up at 384 rows the heuristic's first
			// choice splits k in two, and takes 10.0 ms over 16
			// layers on an L4 where the same tile unsplit takes 8.0.
			{s.guP, 2 * inter, h, false, false},
			{s.downP, h, inter, !s.fp8, true},
		} {
			if s.fp8 {
				p.plans[m], err = newServePlanFP8(s.lt, m, p.n, p.k, p.accumulate, p.splitK, s.wScales.Ptr())
			} else {
				p.plans[m], err = newServePlan(s.lt, m, p.n, p.k, p.accumulate, p.splitK)
			}
			if err != nil {
				return fmt.Errorf("plan %dx%dx%d: %w", m, p.n, p.k, err)
			}
		}
	}
	if s.hasHead() {
		for _, m := range mega.PadWidths(serveOutputRows) {
			if s.fp8 {
				s.headP[m], err = newServePlanFP8(s.lt, m, vocab, h, false, true, s.wScales.Ptr())
			} else {
				s.headP[m], err = newServePlan(s.lt, m, vocab, h, false, true)
			}
			if err != nil {
				return fmt.Errorf("plan %dx%dx%d: %w", m, vocab, h, err)
			}
		}
	}
	if autotune {
		if err := s.tunePlans(); err != nil {
			return fmt.Errorf("autotune plans: %w", err)
		}
	}
	return nil
}

// setScaleLogits sets whether ServeScaleLogitsFP8 runs after the lm_head
// projection. In FP8 mode s.logits holds x_scale[r]*w_scale[c]-scaled logits
// only while it is on, so code that reads s.logits must turn it on first.
// invalidateCapturedGraphs closes and deletes every captured CUDA graph on s.
func (s *serveStep) invalidateCapturedGraphs() error {
	var err error
	for sh, e := range s.graphs {
		err = errors.Join(err, e.Close())
		delete(s.graphs, sh)
	}
	return err
}

// Changing it invalidates any captured graphs.
func (s *serveStep) setScaleLogits(on bool) error {
	if s.tp != nil {
		return s.tp.setScaleLogits(on)
	}
	if s.scaleLogits == on {
		return nil
	}
	s.scaleLogits = on
	return s.invalidateCapturedGraphs()
}

// persistGateUp asks the L2 cache to keep the gate and up projections,
// which ServeSwiGLU reads right after the multiply writes them: half of L2,
// or less if the device allows less, is set aside for lines of s.gu. The
// step's stream carries the access policy, clipped to the largest window
// the device accepts, and its captured graphs inherit it. Without it the
// weights streaming through the multiply evict much of
// s.gu, and at 383 rows ServeSwiGLU moves 31 MB at 540 GB/s instead of 1.06
// TB/s. The set-aside is a limit of the context, so it applies to every
// stream in it. On a device with no persisting L2 it does nothing.
// The caller holds the device context.
func (s *serveStep) persistGateUp(dev *cuda.Device) error {
	max, err := dev.Attribute(driver.DevAttrMaxPersistingL2CacheSize)
	if err != nil {
		return err
	}
	l2, err := dev.Attribute(driver.DevAttrL2CacheSize)
	if err != nil {
		return err
	}
	win, err := dev.Attribute(driver.DevAttrMaxAccessPolicyWindowSize)
	if err != nil {
		return err
	}
	set := min(max, l2/2)
	if set <= 0 || win <= 0 {
		return nil
	}
	if err := driver.CtxSetLimit(driver.LimitPersistingL2CacheSize, uint(set)); err != nil {
		return fmt.Errorf("set persisting L2 size: %w", err)
	}
	var v driver.LaunchAttributeValue
	w := v.AccessPolicyWindow()
	w.BasePtr = uintptr(s.gu.Ptr())
	w.NumBytes = min(uint(s.gu.Len())*uint(unsafe.Sizeof(float32(0))), uint(win))
	w.HitRatio = min(1, float32(set)/float32(w.NumBytes))
	w.HitProp = driver.AccessPropertyPersisting
	w.MissProp = driver.AccessPropertyStreaming
	if err := s.stream.Raw().SetAttribute(int32(driver.LaunchAttributeAccessPolicyWindow), &v.Data); err != nil {
		return fmt.Errorf("set gate and up access policy: %w", err)
	}
	return nil
}

// serveSplitBlocks is the number of attention blocks below which a step
// splits each row's positions among more blocks: about nine per SM.
const serveSplitBlocks = 512

// serveMaxSplits is the most blocks one row and key head is split among.
const serveMaxSplits = 16

// attentionSplits returns the number of blocks attending each row and key
// head of a step of m rows. A positive splitsOverride replaces the
// heuristic, still capped by the serveSplitBlocks partial results the step
// holds.
func (s *serveStep) attentionSplits(m int) int {
	if s.fp8 {
		return 1
	}
	if m <= s.verifyRows {
		return serveMaxSplits
	}
	limit := max(1, serveSplitBlocks/(s.cfg.NumKeyValueHeads*m))
	if s.splitsOverride > 0 {
		return min(s.splitsOverride, serveMaxSplits, limit)
	}
	return min(serveMaxSplits, limit)
}

// setAttentionVariant makes the step attend with splits blocks per row and
// key head, 0 restoring the heuristic, and recaptures every graph the step
// holds under the new launch geometry. It runs between steps; on error the
// step keeps its previous variant and graphs.
func (s *serveStep) setAttentionVariant(splits int, combineMutant bool) error {
	if splits < 0 || splits > serveMaxSplits {
		return fmt.Errorf("attention splits %d outside [0, %d]", splits, serveMaxSplits)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if splits == s.splitsOverride && combineMutant == s.combineMutant {
		return nil
	}
	oldGraphs, oldSplits, oldMutant := s.graphs, s.splitsOverride, s.combineMutant
	s.graphs = make(map[serveCaptureKey]*graph.Exec, len(oldGraphs))
	s.splitsOverride, s.combineMutant = splits, combineMutant
	err := s.dev.WithContext(func() error {
		for k := range oldGraphs {
			if _, err := s.graph(k.shape); err != nil {
				return err
			}
		}
		return nil
	})
	if err != nil {
		for _, g := range s.graphs {
			err = errors.Join(err, g.Close())
		}
		s.graphs, s.splitsOverride, s.combineMutant = oldGraphs, oldSplits, oldMutant
		return fmt.Errorf("recapture serving graphs: %w", err)
	}
	for _, g := range oldGraphs {
		_ = g.Close() // the new variant is already live
	}
	return nil
}

// setStepLog configures telemetry during backend initialization. Runtime updates
// use staged preparation under the backend step boundary.
func (s *serveStep) setStepLog(path string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	p, err := s.prepareStepLog(path)
	if err != nil {
		return err
	}
	defer p.close()
	s.commitStepLog(p)
	return nil
}

func (s *serveStep) close() error {
	if s == nil {
		return nil
	}
	if s.hostTiming && len(s.hostTimings) > 0 {
		if summary := s.hostTimingSummary(0); summary != "" {
			fmt.Fprintln(os.Stderr, summary)
		}
	}
	if s.repro != nil {
		s.repro.close()
		s.repro = nil
	}
	var err error
	if s.verifyPartial.Len() > 0 {
		err = s.verifyPartial.Close()
		s.verifyPartial = cuda.Slice[float32]{}
	}
	if s.tp != nil {
		tp := s.tp
		err = errors.Join(err, tp.closePeer())
		if tp.gpuvis != nil && tp.gpuvis.sampler.close != nil {
			return err
		}
		if tp.gpuvis == nil {
			s.tp = nil
		}
	}
	if s.reqTrace != nil {
		err = errors.Join(err, s.reqTrace.close())
		s.reqTrace = nil
	}
	if s.telemetry != nil {
		err = errors.Join(err, s.telemetry.close())
		s.telemetry = nil
	}
	if s.stepLog != nil {
		err = errors.Join(err, s.stepLog.close())
		s.stepLog = nil
	}
	if s.evStart != nil {
		err = errors.Join(err, s.evStart.Close())
		s.evStart = nil
	}
	if s.evEnd != nil {
		err = errors.Join(err, s.evEnd.Close())
		s.evEnd = nil
	}
	if s.iket != nil {
		err = errors.Join(err, s.iket.close())
		s.iket = nil
	}
	for _, e := range s.graphs {
		err = errors.Join(err, e.Close())
	}
	if s.tap != nil {
		err = errors.Join(err, s.tap.buf.Close())
		s.tap = nil
	}
	if s.mega != nil {
		err = errors.Join(err, s.mega.close())
		s.mega = nil
	}
	for _, plans := range []map[int]*servePlan{s.qkvP, s.oP, s.guP, s.downP, s.headP} {
		for _, p := range plans {
			err = errors.Join(err, p.close())
		}
	}
	if s.lt != 0 {
		err = errors.Join(err, s.dev.WithContext(s.lt.Close))
		s.lt = 0
	}
	if s.iket != nil {
		err = errors.Join(err, s.iket.close())
		s.iket = nil
	}
	if s.hostIOAlloc.Ptr() != 0 || s.outAlloc.Ptr() != 0 {
		err = errors.Join(err, s.dev.WithContext(func() error {
			return errors.Join(s.hostIOAlloc.Close(), s.outAlloc.Close())
		}))
		s.hostIOAlloc = cuda.HostAllocation[int32]{}
		s.outAlloc = cuda.HostAllocation[int32]{}
	}
	if s.arena != nil {
		err = errors.Join(err, s.arena.Close())
		s.arena = nil
	}
	err = errors.Join(err, s.closePrefixCache())
	err = errors.Join(err, s.sampler.close())
	s.sampler = nil
	if s.nvfp4Mod != nil {
		err = errors.Join(err, s.nvfp4Mod.Close())
		s.nvfp4Mod = nil
	}
	if s.mod != nil {
		err = errors.Join(err, s.mod.Close())
		s.mod = nil
	}
	if s.stream != nil {
		err = errors.Join(err, s.stream.Close())
		s.stream = nil
	}
	return err
}

// layout writes a step's rows and outputs to hostIO and returns its shape.
func (s *serveStep) layout(rows []serveRow, outputs []int, exact ...exactFP8Wave) (serveShape, error) {
	fixedM8 := len(exact) > 0 && exact[0].active
	n := len(rows)
	if s.verifying {
		limit := serveVerifyRows
		if s.slots > 1 {
			limit = serveBatchVerifyRows
		}
		if n < 1 || n > max(limit, s.verifyRows) || len(outputs) != n {
			return serveShape{}, fmt.Errorf("serve verify: invalid row/output counts %d/%d", n, len(outputs))
		}
		var seenSlots uint64
		for i, row := range rows {
			if outputs[i] != i {
				return serveShape{}, fmt.Errorf("serve verify: row %d output %d != %d", i, outputs[i], i)
			}
			if i > 0 && row.slot == rows[i-1].slot {
				if row.pos != rows[i-1].pos+1 {
					return serveShape{}, fmt.Errorf("serve verify: row %d is not a consecutive causal position", i)
				}
			} else if row.slot >= 0 && row.slot < 64 {
				bit := uint64(1) << uint(row.slot)
				if seenSlots&bit != 0 {
					return serveShape{}, fmt.Errorf("serve verify: row %d re-enters slot %d non-contiguously", i, row.slot)
				}
				seenSlots |= bit
			}
		}
	}
	R := s.maxRows
	m := mega.PadRows(n)
	if fixedM8 {
		m = exactFP8Width
	}
	io := func(i int) []int32 { return s.hostIO[i*R : (i+1)*R] }
	tokens, slots, pos, outIdx, tiles, single := io(ioTokens), io(ioSlots), io(ioPos), io(ioOutputs), io(ioTiles), io(ioSingle)
	for i := range m {
		tokens[i], slots[i], pos[i] = 0, -1, 0
		if i < n {
			r := rows[i]
			if r.token < 0 || int(r.token) >= s.cfg.VocabSize || r.slot < 0 || r.slot >= s.slots || r.pos < 0 || r.pos >= s.cfg.MaxSeqLen {
				return serveShape{}, fmt.Errorf("serve step: invalid row %d: %+v", i, r)
			}
			tokens[i], slots[i], pos[i] = r.token, int32(r.slot), int32(r.pos)
		}
	}
	// Runs of rows of one sequence at consecutive positions are attended a
	// tile at a time; the rest, one row at a time. The grouping is
	// stepdesc's, so the step's shape is stepdesc.Layout's.
	nt, ns := 0, 0
	var sequenceTokens uint64
	tile := 0
	if s.tiled && !s.verifying && !fixedM8 {
		tile = s.prefillTile
	}
	mega.Runs(n, tile, func(i int) bool {
		return rows[i].slot == rows[i-1].slot && rows[i].pos == rows[i-1].pos+1
	}, func(i, k int) {
		if k > 1 {
			tiles[nt] = int32(i | k<<16)
			nt++
		} else {
			sequenceTokens += uint64(rows[i].pos + 1)
			single[ns] = int32(i)
			ns++
		}
	})
	s.hostIO[ioTiles*R+R-1] = int32(nt)
	sh := serveShapeForCounts(n, len(outputs), ns, nt > 0)
	if fixedM8 {
		sh.rows = exactFP8Width
	}
	sh.sequenceTokens = sequenceTokens
	for i := ns; i < sh.singles; i++ {
		single[i] = -1
	}
	if len(outputs) > 0 {
		for i := range sh.outputs {
			outIdx[i] = int32(outputs[min(i, len(outputs)-1)])
			if outIdx[i] < 0 || int(outIdx[i]) >= n {
				return serveShape{}, fmt.Errorf("serve step: output row %d out of range", outIdx[i])
			}
		}
	}
	return sh, nil
}

// run computes one step over rows and returns the argmax next token after
// each row listed in outputs, in order. With no outputs it only fills the
// cache.
func (s *serveStep) run(ctx context.Context, rows []serveRow, outputs []int) ([]int32, error) {
	return s.runWith(ctx, rows, outputs, nil, nil, nil)
}

// runTraced is run, tracing the step when plan names a traced request
// and request tracing is enabled.
func (s *serveStep) runTraced(ctx context.Context, rows []serveRow, outputs []int, plan *serveStepTrace) ([]int32, error) {
	return s.runWith(ctx, rows, outputs, nil, plan, nil)
}

// runSampled is runTraced, drawing the token of output row i from
// sample[i] when its temperature is above 0. Rows past len(sample) and
// greedy rows take the argmax; with no sampled row the step is exactly
// runTraced's.
func (s *serveStep) runSampled(ctx context.Context, rows []serveRow, outputs []int, sample []cudasample.SampleRowParams, plan *serveStepTrace) ([]int32, error) {
	return s.runWith(ctx, rows, outputs, sample, plan, nil)
}

// runWith runs one step. It draws output row i from sample[i] as
// runSampled describes, traces the step when plan names a traced request
// and request tracing is enabled, and takes the step's settings from ctl
// when ctl is not nil and from s otherwise.
func (s *serveStep) runWith(ctx context.Context, rows []serveRow, outputs []int, sample []cudasample.SampleRowParams, plan *serveStepTrace, ctl *serveStepControl) ([]int32, error) {
	if s.tp != nil {
		if *serveLogprobMode != "" {
			return nil, errors.New("serve step: -serve-logprobs: tensor-parallel serving is not supported")
		}
		return s.tp.run(ctx, rows, outputs, sample)
	}
	n := len(rows)
	if n == 0 || n > s.maxRows || len(outputs) > serveOutputRows {
		return nil, fmt.Errorf("serve step: %d rows, %d outputs", n, len(outputs))
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	if !s.logprobsInit {
		s.logprobsInit = true
		s.logprobs, s.logprobsErr = newServeLogprobs(s)
	}
	if s.logprobsErr != nil {
		return nil, fmt.Errorf("serve step: %w", s.logprobsErr)
	}
	eager := s.eager
	if ctl != nil {
		eager = ctl.eager
		s.correlate = ctl.correlating
		defer func() { s.correlate = nil }()
	}
	var (
		ht          serveHostTiming
		t0          time.Time
		wallStart   time.Time
		measureHost = s.hostTiming || s.stepLog != nil
	)
	if measureHost {
		ht.rows = n
		ht.outputs = len(outputs)
		t0 = time.Now()
		wallStart = t0
	}
	exactWave, _ := ctx.Value(exactFP8WaveKey{}).(exactFP8Wave)
	sh, err := s.layout(rows, outputs, exactWave)
	if err != nil {
		return nil, err
	}
	if ctl != nil {
		if err := ctl.checkShape(sh); err != nil {
			return nil, err
		}
	}
	if plan != nil {
		plan.bindings = nil
		plan.outputs = append([]int(nil), outputs...)
		plan.singles = make([]int, sh.singles)
		for i := range plan.singles {
			plan.singles[i] = int(s.hostIO[ioSingle*s.maxRows+i])
		}
		for _, member := range plan.members {
			for i := 0; i < member.rows; i++ {
				r := member.firstRow + i
				if r < 0 || r >= len(rows) {
					return nil, fmt.Errorf("request trace: row %d out of bounds", r)
				}
				row := rows[r]
				tr := member.trace
				plan.bindings = append(plan.bindings, traceRowBinding{Row: r, Slot: row.slot, Pos: row.pos, RequestID: tr.RequestID, TraceID: tr.TraceID, SpanID: tr.SpanID, TraceState: tr.TraceState})
			}
		}
	}

	if len(sample) > 0 && sh.outputs > 0 {
		if s.sampleHost == nil {
			s.sampleHost = make([]cudasample.SampleRowParams, serveOutputRows)
		}
		sh.sampled = layoutSample(s.sampleHost[:sh.outputs], sample)
	}
	if sh.sampled {
		if err := s.dev.WithContext(s.ensureSampler); err != nil {
			return nil, err
		}
	}
	// runHook replaces device execution and has no device to bind.
	if s.runHook == nil {
		if err := s.dev.WithContext(s.ensurePrefixPoolIfNeeded); err != nil {
			return nil, err
		}
	}
	if measureHost {
		ht.pack = time.Since(t0)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	R := s.maxRows
	s.stepSeq++
	stepNum := s.stepSeq
	correlating := s.correlating()
	var (
		wave    continuousbatch.Wave
		hasWave bool
	)
	if correlating || s.reqTrace != nil || s.iket != nil {
		wave, hasWave = continuousbatch.WaveFromContext(ctx)
		s.lastWave = wave
		s.lastHasWave = hasWave
	}
	var (
		out          []int32
		graphHit     bool
		graphOrEager string
		launchCount  int
		gpuMs        float64
	)
	var job *serveTraceJob
	if s.reqTrace != nil {
		if plan == nil {
			plan = &serveStepTrace{}
		}
		immutable := *plan
		immutable.requestIDs = nil
		ids := make(map[string]bool)
		for _, group := range [][]string{plan.requestIDs, wave.RequestIDs} {
			for _, id := range group {
				if !ids[id] {
					immutable.requestIDs = append(immutable.requestIDs, id)
					ids[id] = true
				}
			}
		}
		plan = &immutable
		job = s.reqTrace.plan(stepNum, sh, plan)
	}
	if s.runHook != nil {
		return s.runHook(rows, outputs)
	}
	needHostClock := s.iket != nil || (s.reqTrace != nil && job != nil) || s.repro != nil
	megaActive := s.megaShape(sh)
	h2dLen := ioOut * R
	switch {
	case megaActive:
		if sh.outputs > 0 {
			h2dLen = ioOutputs*R + sh.outputs
		} else {
			h2dLen = ioPos*R + sh.rows
		}
	case sh.singles > 0:
		h2dLen = ioSingle*R + sh.singles
	case sh.tiles:
		h2dLen = ioSingle * R
	case sh.outputs > 0:
		h2dLen = ioOutputs*R + sh.outputs
	default:
		h2dLen = ioPos*R + sh.rows
	}
	runBody := func(stepCtx context.Context) {
		s.runCtx = stepCtx
		defer func() { s.runCtx = nil }()
		err = s.dev.WithContext(func() error {
			if e := s.graphs[s.captureKey(sh)]; e != nil && s.faults.recapture(sh.rows) {
				e.Close()
				delete(s.graphs, s.captureKey(sh))
			}
			hadGraph := s.graphs[s.captureKey(sh)] != nil
			if measureHost {
				t0 = time.Now()
			}
			exec, err := s.graphFor(sh, eager)
			s.graphFallback = exec == nil
			if err != nil {
				return err
			}
			if measureHost && !hadGraph && exec != nil {
				ht.capture = time.Since(t0)
			}
			graphHit = exec != nil
			if s.iket != nil {
				s.iket.lastGraphHit = graphHit
				s.iket.hasLastGraph = true
			}
			if s.stepLog != nil {
				switch {
				case hadGraph && exec != nil:
					graphOrEager = "graph_hit"
					launchCount = 1
				case exec != nil:
					graphOrEager = "graph_capture"
					launchCount = len(s.ops(sh))
				default:
					graphOrEager = "eager"
					launchCount = len(s.ops(sh))
				}
				if s.evStart != nil {
					err = s.evStart.Record(s.stream)
					if err != nil {
						return err
					}
				}
			}
			if needHostClock {
				s.lastHostStartNs, _ = iket.MonotonicNanos()
			}
			if measureHost {
				t0 = time.Now()
			}
			if correlating {
				obs_cudaprof.DoOp(stepCtx, "io_h2d", func(context.Context) {
					err = s.io.Slice(0, h2dLen).CopyFromHostAsync(s.hostIO[:h2dLen], s.stream)
				})
			} else {
				err = s.io.Slice(0, h2dLen).CopyFromHostAsync(s.hostIO[:h2dLen], s.stream)
			}
			if err == nil && sh.sampled {
				err = s.sampler.params.Slice(0, sh.outputs).CopyFromHostAsync(s.sampleHost[:sh.outputs], s.stream)
			}
			if err == nil && s.iket != nil && (s.runtimeSnapshot == nil || s.tracingSettings().IKETEnabled) {

				if correlating {
					obs_cudaprof.DoOp(stepCtx, "iket_reset", func(context.Context) {
						_, err = s.iket.beginStep(s.runtimeSnapshot, s.traceStepID, s.stream)
					})
				} else {
					_, err = s.iket.beginStep(s.runtimeSnapshot, s.traceStepID, s.stream)
				}
			}
			if err == nil && s.reqTrace != nil {
				err = s.reqTrace.beforeLaunch(s.stream, job)
			}
			if err == nil {
				err = s.flushPrefixRestoresAsync()
			}
			if measureHost {
				ht.h2d = time.Since(t0)
				t0 = time.Now()
			}
			if err == nil && s.faults.syncDue() {
				err = s.stream.Synchronize(context.Background())
			}
			// A megakernel step stops early only for its batch owner: ctx
			// is the context the step was run with, which the scheduler
			// derives from its work context, never from one request's, so
			// one request's cancellation or deadline leaves the step to
			// run to its end for the others. Shutdown cancels the work
			// context and so stops a running step at its next grid barrier.
			disarm := func() {}
			if err == nil && megaActive {
				disarm = s.mega.abortWhenDone(ctx)
			}
			if err == nil {
				if exec != nil {
					if correlating {
						obs_cudaprof.DoOp(stepCtx, "graph_launch", func(context.Context) {
							err = exec.Launch(s.stream)
						})
					} else {
						err = exec.Launch(s.stream)
					}
					if err == nil && s.iket != nil && (s.runtimeSnapshot == nil || s.tracingSettings().IKETEnabled) {
						s.iket.noteGraphLaunch(sh, len(s.layers))
					}
				} else {
					s.runningStep = true
					err = s.launch(sh)
					s.runningStep = false
				}
			}
			if err == nil && (!exactWave.active || exactWave.final) {
				err = s.flushPrefixStoresAsync()
			}
			if measureHost {
				ht.launch = time.Since(t0)
				t0 = time.Now()
			}
			if err == nil && s.reqTrace != nil && job != nil && s.reqTrace.flight != nil && s.reqTrace.flight.delay != nil && s.reqTrace.flight.delay.step == uint64(job.id) {
				err = s.reqTrace.flight.delay.launch(s.stream)
			}
			if err == nil && s.stepDelay != nil {
				err = s.stepDelay.launch(s.stream)
			}
			// job is set only when s.reqTrace is; the test makes that
			// visible to TestDescriptorStepBoundary.
			if err == nil && s.reqTrace != nil && job != nil {
				err = s.reqTrace.afterLaunch(s.stream, job)
			}
			if s.pageable && measureHost && err == nil {
				err = s.stream.Synchronize(context.Background())
				ht.syncWait = time.Since(t0)
				t0 = time.Now()
			}
			if err == nil && sh.outputs > 0 {
				if correlating {
					obs_cudaprof.DoOp(stepCtx, "io_d2h", func(context.Context) {
						err = s.io.Slice(ioOut*R, ioOut*R+sh.outputs).CopyToHostAsync(s.out[:sh.outputs], s.stream)
					})
				} else {
					err = s.io.Slice(ioOut*R, ioOut*R+sh.outputs).CopyToHostAsync(s.out[:sh.outputs], s.stream)
				}
			}
			if measureHost && !s.pageable {
				ht.d2h = time.Since(t0)
				t0 = time.Now()
			}
			if err == nil && s.stepLog != nil && s.evEnd != nil {
				err = s.evEnd.Record(s.stream)
			}
			if needHostClock {
				s.lastHostLaunchEndNs, _ = iket.MonotonicNanos()
			}
			// A cancellable context makes Synchronize poll with a backoff that
			// reaches milliseconds, a step's worth of latency. Submitted work
			// cannot be cancelled anyway, so wait for it directly; a
			// megakernel step is stopped through its abort word instead.
			syncErr := s.stream.Synchronize(context.Background())
			disarm()
			// The raw reading lets the causal stitch measure NTP slew
			// of CLOCK_MONOTONIC instead of budgeting for it.
			if needHostClock {
				s.lastHostEnd, _ = iket.ReadHostInstant()
				s.lastHostEndNs = s.lastHostEnd.MonoNs
			}
			err = errors.Join(err, syncErr)
			if err == nil {
				err = s.mega.takeAbort(sh.rows)
			}
			if measureHost && !s.pageable {
				ht.syncWait = time.Since(t0)
				t0 = time.Now()
			}
			if err == nil && s.stepLog != nil && s.evStart != nil && s.evEnd != nil {
				if d, evErr := s.evEnd.ElapsedSince(s.evStart); evErr == nil {
					gpuMs = float64(d.Nanoseconds()) / 1e6
				}
			}
			out = append([]int32(nil), s.out[:len(outputs)]...)
			if measureHost {
				ht.d2h += time.Since(t0)
			}
			return err
		})
	}
	var extID uint64
	if correlating {
		stepLabel := fmt.Sprintf("step_%d", stepNum)
		phase := "decode"
		if sh.tiles || len(rows) > 1 {
			phase = "prefill"
		}
		if hasWave && wave.Phase != "" {
			phase = wave.Phase
		}
		if s.tracePhase != "" {
			phase = s.tracePhase
		}
		s.lastStepLabel = stepLabel
		labelPairs := []string{"step", stepLabel, "phase", phase}
		if hasWave && wave.ID > 0 {
			labelPairs = append(labelPairs, "wave", fmt.Sprintf("%d", wave.ID))
		}
		extID = obs_cudaprof.DoID(ctx, obs_cudaprof.Labels(labelPairs...), runBody)
	} else {
		runBody(ctx)
	}
	if extID == 0 {
		extID = stepNum
	}
	s.lastExternalID = extID
	if s.reqTrace != nil && job != nil {
		job.hostEndNs = uint64(time.Now().UnixNano())
		job.flightStartNs = int64(s.lastHostStartNs)
		job.flightEndNs = int64(s.lastHostEndNs)
		if f := s.reqTrace.flight; f != nil && f.delay != nil && f.delay.step == uint64(job.id) {
			copy(job.testDelayTicks[:], f.delay.host.Slice())
		}
		s.reqTrace.submit(job, err)
	}
	s.traceFailed = err != nil
	if s.repro != nil {
		s.repro.afterStep(s, rows, outputs, sh, stepNum, err)
	}
	if err == nil && s.logprobs != nil {
		err = s.dev.WithContext(func() error { return s.logprobs.afterStep(s, stepNum, rows, outputs, sample, out) })
	}
	if err != nil {
		s.abortPrefixStep()
		s.finishServeTraceStep(ctx, sh, len(rows), err)
		return nil, fmt.Errorf("serve step: %w", err)
	}
	s.finishServeTraceStep(ctx, sh, len(rows), nil)
	if s.hostTiming {
		s.hostTimings = append(s.hostTimings, ht)
	}
	if s.stepLog != nil {
		s.lastExec = &serveStepExecStats{
			wallStart:    wallStart,
			wallEnd:      time.Now(),
			gpuMs:        gpuMs,
			shape:        sh,
			graphOrEager: graphOrEager,
			launchCount:  launchCount,
			ht:           ht,
		}
	}
	if s.iket != nil && (s.runtimeSnapshot == nil || s.tracingSettings().IKETEnabled) && (s.iket.otlpOut != "" || s.iket.perfettoOut != "") {
		if err := s.exportStepOTLP(ctx, sh, len(rows), graphHit); err != nil {
			return nil, fmt.Errorf("serve step otlp: %w", err)
		}
	}
	return out, nil
}

func (s *serveStep) resetHostTimings() {
	s.mu.Lock()
	s.hostTimings = s.hostTimings[:0]
	s.mu.Unlock()
}

// hostTimingSummary formats the mean and median per-step host timing
// breakdown for pure decode steps of decodeRows rows (or all pure decode
// widths when decodeRows == 0).
func (s *serveStep) hostTimingSummary(decodeRows int) string {
	s.mu.Lock()
	samples := slices.Clone(s.hostTimings)
	s.mu.Unlock()
	if len(samples) == 0 {
		return ""
	}
	var widths []int
	if decodeRows > 0 {
		widths = []int{decodeRows}
	} else {
		seen := map[int]bool{}
		for _, h := range samples {
			if h.decode > 0 && h.rows == h.decode && !seen[h.decode] {
				seen[h.decode] = true
				widths = append(widths, h.decode)
			}
		}
		slices.Sort(widths)
	}
	var b strings.Builder
	for _, w := range widths {
		var match []serveHostTiming
		for _, h := range samples {
			if h.decode == w && h.rows == w && h.scheduler > 0 {
				match = append(match, h)
			}
		}
		if len(match) == 0 {
			for _, h := range samples {
				if h.decode == w && h.rows == w {
					match = append(match, h)
				}
			}
		}
		if len(match) == 0 {
			continue
		}
		stat := func(sel func(serveHostTiming) time.Duration) (mean, p50 float64) {
			ds := make([]time.Duration, len(match))
			var sum time.Duration
			for i, h := range match {
				d := sel(h)
				ds[i] = d
				sum += d
			}
			slices.Sort(ds)
			return float64(sum.Nanoseconds()) / 1000 / float64(len(match)), float64(ds[len(ds)/2].Nanoseconds()) / 1000
		}
		packM, packP := stat(func(h serveHostTiming) time.Duration { return h.pack })
		h2dM, h2dP := stat(func(h serveHostTiming) time.Duration { return h.h2d })
		launchM, launchP := stat(func(h serveHostTiming) time.Duration { return h.launch })
		syncM, syncP := stat(func(h serveHostTiming) time.Duration { return h.syncWait })
		d2hM, d2hP := stat(func(h serveHostTiming) time.Duration { return h.d2h })
		detokM, detokP := stat(func(h serveHostTiming) time.Duration { return h.detokenize })
		schedM, schedP := stat(func(h serveHostTiming) time.Duration { return h.scheduler })
		hostM, hostP := stat(func(h serveHostTiming) time.Duration {
			return h.pack + h.h2d + h.launch + h.d2h + h.detokenize + h.scheduler
		})
		if b.Len() > 0 {
			b.WriteByte('\n')
		}
		fmt.Fprintf(&b, "host timing (decode=%d, steps=%d, pageable=%v): "+
			"pack=%.1fus(p50=%.1fus) H2D=%.1fus(p50=%.1fus) launch_or_replay=%.1fus(p50=%.1fus) "+
			"sync_wait=%.1fus(p50=%.1fus) D2H=%.1fus(p50=%.1fus) detokenize=%.1fus(p50=%.1fus) "+
			"scheduler_inter_step=%.1fus(p50=%.1fus) host_overhead=%.1fus(p50=%.1fus)",
			w, len(match), s.pageable,
			packM, packP, h2dM, h2dP, launchM, launchP,
			syncM, syncP, d2hM, d2hP, detokM, detokP,
			schedM, schedP, hostM, hostP)
	}
	return b.String()
}

// correlating reports whether a step pushes profiler correlation ranges:
// what s.correlate says when it is set, and the profiler's state otherwise.
func (s *serveStep) correlating() bool {
	if s.correlate == nil {
		return serveLiveCorrelating()
	}
	return s.correlate()
}

// graph returns the captured step of shape sh, capturing it on first use.
// It returns nil when steps run eagerly.
func (s *serveStep) graph(sh serveShape) (*graph.Exec, error) {
	return s.graphFor(sh, s.eager)
}

// graphFor is graph, returning nil when eager is set.
func (s *serveStep) graphFor(sh serveShape, eager bool) (*graph.Exec, error) {
	sh = sh.graphKey()
	key := s.captureKey(sh)

	if eager {
		return nil, nil
	}
	if e := s.graphs[key]; e != nil {
		return e, nil
	}
	m := sh.rows
	var err error
	s.capturingGraph = true
	g, cerr := graph.CaptureWithMode(s.stream, driver.StreamCaptureModeThreadLocal, func() { err = s.launch(sh) })
	s.capturingGraph = false
	if g != nil {
		defer g.Close()
	}
	if err = errors.Join(err, cerr); err != nil {
		return nil, fmt.Errorf("capture %d rows: %w", m, err)
	}
	if s.pdl {
		n, err := g.ProgrammaticEdges()
		if err != nil {
			return nil, fmt.Errorf("capture %d rows: %w", m, err)
		}
		s.pdlEdges[sh] = n
	}
	e, err := g.Instantiate()
	if err != nil {
		if e != nil {
			e.Close()
		}
		return nil, fmt.Errorf("instantiate %d rows: %w", m, err)
	}
	s.graphs[key] = e
	return e, nil
}

// launch enqueues the kernels of a step of shape sh. It reads the rows from
// io and writes the output tokens there.
func (s *serveStep) launch(sh serveShape) error {
	if s.pdl && !s.pdlChecked[sh] {
		if err := s.checkPDL(sh); err != nil {
			return fmt.Errorf("serve.pdl: %d rows: %w", sh.rows, err)
		}
		s.pdlChecked[sh] = true
	}
	correlating := s.correlating()
	baseCtx := s.runCtx
	if baseCtx == nil {
		baseCtx = context.Background()
	}
	for _, op := range s.ops(sh) {
		var err error
		if correlating {
			obs_cudaprof.DoOp(baseCtx, op.name, func(context.Context) {
				err = op.run()
			})
		} else {
			err = op.run()
		}
		if err != nil {
			return fmt.Errorf("%s: %w", op.name, err)
		}
	}
	return nil
}

// A serveOp is one launch of a step.
type serveOp struct {
	name string
	run  func() error
}

// checkPDL records the launches of a step of shape sh without running
// them and returns an error describing each hazard cudapdl.CheckStream
// finds in them: an access that may run before an earlier launch it
// conflicts with has completed. The megakernel's launches are not
// programmatic and are not checked.
func (s *serveStep) checkPDL(sh serveShape) error {
	if s.megaShape(sh) {
		return nil
	}
	t := &serveTrace{}
	s.trace = t
	defer func() { s.trace = nil }()
	for _, op := range s.ops(sh) {
		if err := op.run(); err != nil && !errors.Is(err, errServeTraced) {
			return fmt.Errorf("%s: %w", op.name, err)
		}
	}
	return t.check()
}

// launcher returns a launcher of fn on the step's stream, programmatic if
// fn is one of pdlKernels, that a trace records instead of running.
func (s *serveStep) launcher(fn *cuda.Kernel) *cuda.Launcher {
	l := cuda.OwnedKernel(fn).On(s.stream)
	programmatic := s.pdlKernels[fn]
	if programmatic {
		l.WithProgrammaticStreamSerialization(true).Count(&s.pdlLaunches)
	}
	if t := s.trace; t != nil {
		name, ok := s.kernelNames[fn]
		if !ok {
			name = "kernel outside serve.cu"
		}
		l.WithCheck(func(args []any) error {
			t.kernel(name, programmatic, args)
			return errServeTraced
		})
	}
	return l
}

// megaShape reports whether a step of shape sh runs as the megakernel.
func (s *serveStep) megaShape(sh serveShape) bool {
	return s.mega != nil && !s.nvfp4KV && s.tp == nil && s.verifyRows == 0 && s.tap == nil && !sh.tiles && sh.rows <= serveMegaMaxRows
}

// gemmRows returns the row count a bf16 projection multiply of a step of
// m rows runs at.
func (s *serveStep) gemmRows(m int) int {
	least := max(s.gemmMinRows, mega.PadRows(s.verifyRows))
	if s.fp8 || m <= 0 || m >= least {
		return m
	}
	return least
}

// ops returns the launches of a step of shape sh.
func (s *serveStep) ops(sh serveShape) []serveOp {
	if s.megaShape(sh) {
		return s.mega.ops(s, sh)
	}
	m, mo, ms := sh.rows, sh.outputs, sh.singles
	gm, gmo := s.gemmRows(m), s.gemmRows(mo)
	cfg := &s.cfg
	R := s.maxRows
	io := func(i int) cuda.Slice[int32] { return s.io.Slice(i*R, (i+1)*R) }
	tokens, slots, pos, outIdx, outTokens := io(ioTokens), io(ioSlots), io(ioPos), io(ioOutputs), io(ioOut)
	tiles, single, ntiles := io(ioTiles), io(ioSingle), s.io.Slice(ioTiles*R+R-1, ioTiles*R+R)
	k := s.launcher
	h, inter, hd := cfg.HiddenSize, cfg.IntermediateSize, cfg.HeadDim()
	normThreads := uint32(h / 8)
	qH, kvH := cfg.NumAttentionHeads, cfg.NumKeyValueHeads
	layers, maxSeq := int32(len(s.layers)), int32(cfg.MaxSeqLen)
	scale := float32(1 / math.Sqrt(float64(hd)))
	var noRows cuda.Slice[int32]
	splits := s.attentionSplits(m)

	qDim := qH * hd
	normOp := func(name string, rows int, rowIdx cuda.Slice[int32], res, resWScale, w driver.DevicePtr, minW float32, outScale cuda.Slice[float32]) serveOp {
		if !s.fp8 {
			return serveOp{name, func() error {
				return k(s.k.RMSNorm).Grid(uint32(rows), 1, 1).Block(normThreads, 1, 1).Launch(s.x, rowIdx, w, s.normX, int32(h), cfg.RmsNormEps)
			}}
		}
		return serveOp{name, func() error {
			return k(s.k.RMSNormFP8).Grid(uint32(rows), 1, 1).Block(normThreads, 1, 1).
				Launch(s.x, rowIdx, slots, res, s.xScales, resWScale, w, minW, s.normXFP8, outScale, int32(h), cfg.RmsNormEps)
		}}
	}

	var ops []serveOp
	if s.hasEmbed() {
		ops = append(ops, serveOp{"embed", func() error {
			return k(s.k.Embed).Grid(uint32(m), 1, 1).Block(256, 1, 1).Launch(s.embed, tokens, s.x, int32(h))
		}})
	}
	for i, l := range s.layers {
		var inRes, inResW driver.DevicePtr
		if s.fp8 && i > 0 {
			inRes = s.qkv.Ptr()
			inResW = s.layers[i-1].downScale
		}
		var postRes, postResW driver.DevicePtr
		if s.fp8 {
			postRes = s.qkv.Ptr()
			postResW = l.oScale
		}
		ops = append(ops, normOp("norm", m, noRows, inRes, inResW, l.inNorm, l.inMinW, s.xScales))
		if op, ok := s.tapOp(i, m); ok {
			ops = append(ops, op)
		}
		ops = append(ops,
			serveOp{"qkv", func() error {
				if s.fp8 {
					return s.gemmAt(i*4+0, s.qkvP[m], s.normXFP8.Ptr(), l.qkv, s.qkv.Ptr())
				}
				return s.gemmAt(i*4+0, s.qkvP[gm], s.normX.Ptr(), l.qkv, s.qkv.Ptr())
			}},
			serveOp{"rope-store", func() error {
				var xScale, wScale driver.DevicePtr
				if s.fp8 {
					xScale, wScale = s.xScales.Ptr(), l.qkvScale
				}
				if s.nvfp4KV {
					return s.launchNVFP4RoPEAndCommitV(k, m, slots, pos, xScale, wScale, qH, kvH, hd, i, layers)
				}
				return k(s.k.RoPEStore).Grid(uint32(m), 1, 1).Block(256, 1, 1).
					Launch(s.qkv, s.invFreq, slots, pos, xScale, wScale, l.qNorm, l.kNorm, l.qkvBias, cfg.RmsNormEps, s.kCache, s.vCache, int32(qH), int32(kvH), int32(hd), maxSeq, int32(i), layers)
			}},
		)
		if ms > 0 {
			ops = append(ops, serveOp{"attention", func() error {
				if s.nvfp4KV {
					return s.launchNVFP4DecodeAttention(k, kvH, ms, splits, single, slots, pos, qH, i, layers, scale)
				}
				kPool, vPool, blockTable, maxBlocks := s.prefixPoolArgs()
				return k(s.attention).Grid(uint32(kvH), uint32(ms), uint32(splits)).Block(serveAttentionThreads, 1, 1).
					Launch(s.qkv, s.kCache, s.vCache, single, slots, pos, s.attn, s.partial, int32(qH), int32(kvH), int32(hd), maxSeq, int32(i), layers, scale, kPool, vPool, blockTable, maxBlocks)
			}})
		}
		if ms > 0 && splits > 1 {
			joined := int32(splits)
			if s.combineMutant {
				joined--
			}
			ops = append(ops, serveOp{"attention-combine", func() error {
				return k(s.k.AttentionCombine).Grid(uint32(kvH), uint32(ms), 1).Block(256, 1, 1).
					Launch(s.partial, single, s.attn, int32(qH), int32(kvH), int32(hd), joined)
			}})
		}
		if sh.tiles {
			ops = append(ops, serveOp{"tile-attention", func() error {
				if s.nvfp4KV {
					return s.launchNVFP4PrefillAttention(k, kvH, m, slots, pos, tiles, ntiles, qH, i, layers, scale)
				}
				kPool, vPool, blockTable, maxBlocks := s.prefixPoolArgs()
				return k(s.k.prefillAttention(s.prefillKernel)).Grid(uint32(kvH), uint32(m/2), 1).Block(128, 1, 1).
					Launch(s.qkv, s.kCache, s.vCache, slots, pos, tiles, ntiles, s.attn, int32(qH), int32(kvH), maxSeq, int32(i), layers, scale, kPool, vPool, blockTable, maxBlocks)
			}})
		}
		if s.fp8 {
			ops = append(ops, serveOp{"attn-quant", func() error {
				return k(s.k.QuantRowsFP8).Grid(uint32(m), 1, 1).Block(256, 1, 1).
					Launch(s.attn, slots, driver.DevicePtr(0), float32(0), s.attnFP8, s.xScales, int32(qDim), float32(1))
			}})
		}
		ops = append(ops,
			serveOp{"o", func() error {
				if s.fp8 {
					return s.gemmAt(i*4+1, s.oP[m], s.attnFP8.Ptr(), l.o, s.qkv.Ptr())
				}
				return s.gemmAt(i*4+1, s.oP[gm], s.attn.Ptr(), l.o, s.x.Ptr())
			}},
			normOp("norm", m, noRows, postRes, postResW, l.postNorm, l.postMinW, s.xScales),
			serveOp{"gate-up", func() error {
				if s.fp8 {
					return s.gemmAt(i*4+2, s.guP[m], s.normXFP8.Ptr(), l.gateUp, s.gu.Ptr())
				}
				return s.gemmAt(i*4+2, s.guP[gm], s.normX.Ptr(), l.gateUp, s.gu.Ptr())
			}},
			serveOp{"swiglu", func() error {
				if !s.fp8 {
					return k(s.k.SwiGLU).Grid(uint32((inter/4+255)/256), uint32(m), 1).Block(256, 1, 1).Launch(s.gu, s.act, int32(inter))
				}
				return k(s.k.SwiGLUFP8).Grid(uint32(m), 1, 1).Block(serveSwiGLUFP8Threads(inter), 1, 1).
					Launch(s.gu, slots, s.xScales, l.gateUpScale, s.actFP8, s.xScales, int32(inter))
			}},
			serveOp{"down", func() error {
				if s.fp8 {
					return s.gemmAt(i*4+3, s.downP[m], s.actFP8.Ptr(), l.down, s.qkv.Ptr())
				}
				return s.gemmAt(i*4+3, s.downP[gm], s.act.Ptr(), l.down, s.x.Ptr())
			}},
		)
	}
	if mo == 0 || !s.hasHead() {
		return ops
	}
	var lastDown driver.DevicePtr
	if s.fp8 {
		lastDown = s.layers[len(s.layers)-1].downScale
	}
	vocab := cfg.VocabSize
	headGEMMIdx := len(s.layers) * 4
	if !s.skipFinalNormMutant {
		ops = append(ops, normOp("final-norm", mo, outIdx, s.qkv.Ptr(), lastDown, s.norm, 0, s.outScales))
	}
	ops = append(ops,
		serveOp{"lm-head", func() error {
			if !s.fp8 {
				return s.gemmAt(headGEMMIdx, s.headP[gmo], s.normX.Ptr(), s.lmHead, s.logits.Ptr())
			}
			if err := s.gemmAt(headGEMMIdx, s.headP[mo], s.normXFP8.Ptr(), s.lmHead, s.logits.Ptr()); err != nil {
				return err
			}
			if !s.scaleLogits {
				return nil
			}
			return k(s.k.ScaleLogitsFP8).Grid(uint32((vocab/4+255)/256), uint32(mo), 1).Block(256, 1, 1).
				Launch(s.logits, s.outScales, s.headScale, int32(vocab))
		}},
		serveOp{"argmax", func() error {
			var wScale driver.DevicePtr
			if s.fp8 && !s.scaleLogits {
				wScale = s.headScale
			}
			return k(s.k.Argmax).Grid(uint32(mo), 1, 1).Block(1024, 1, 1).Launch(s.logits, wScale, outTokens, int32(vocab))
		}},
	)
	if sh.sampled {
		ops = append(ops, s.sampleOps(mo, outTokens)...)
	}
	return ops
}

func (s *serveStep) gemm(p *servePlan, x, w, d driver.DevicePtr) error {
	return s.gemmAt(-1, p, x, w, d)
}

func (s *serveStep) gemmAt(gemmIdx int, p *servePlan, x, w, d driver.DevicePtr) error {
	if p == nil {
		return errors.New("missing matrix plan")
	}
	if s.trace != nil {
		s.trace.gemm(x, w, d, p.accumulate)
		return nil
	}
	beta := cublaslt.Float32Scalar(0)
	if p.accumulate {
		beta = cublaslt.Float32Scalar(1)
	}
	recordTicks := gemmIdx >= 0 && s.iket != nil && s.iket.gemmTimestampsEnabled() && (s.capturingGraph || s.runningStep)
	if recordTicks {
		if err := s.iket.stampGEMMTick(s.stream, int32(2*gemmIdx)); err != nil {
			return err
		}
	}
	var err error
	if s.runCtx != nil && s.correlating() {
		obs_cudaprof.DoOp(s.runCtx, "cublaslt_gemm", func(context.Context) {
			err = s.lt.Matmul(p.desc, cublaslt.Float32Scalar(1), w, p.w, x, p.x, beta, d, p.d, d, p.d,
				&p.algo, s.workspace.Ptr(), p.workspace, s.stream.Raw())
		})
	} else {
		err = s.lt.Matmul(p.desc, cublaslt.Float32Scalar(1), w, p.w, x, p.x, beta, d, p.d, d, p.d,
			&p.algo, s.workspace.Ptr(), p.workspace, s.stream.Raw())
	}
	if err != nil {
		return err
	}
	if recordTicks {
		if err := s.iket.stampGEMMTick(s.stream, int32(2*gemmIdx+1)); err != nil {
			return err
		}
	}
	return nil
}

// tuneHost returns the device and library part of the step's tuning
// cache keys.
func (s *serveStep) tuneHost() serveTuneHost {
	devName, _ := s.dev.Name()
	major, minor, _ := s.dev.ComputeCapability()
	cudaVer, _ := driver.DriverGetVersion()
	ltMaj, ltMin, ltPatch, _ := cublasltx.Version()
	return serveTuneHost{
		DeviceName:        devName,
		ComputeCapability: fmt.Sprintf("%d.%d", major, minor),
		DriverRelease:     nvidiaDriverRelease(),
		CUDAVersion:       cudaVer,
		CUBLASLtVersion:   ltMaj*10000 + ltMin*100 + ltPatch,
		WorkspaceBytes:    serveWorkspaceBytes,
	}
}

// cachedCandidate returns the algorithm entry names for p. If the
// heuristic proposed it this time, that result is returned. The
// heuristic's list is not stable across processes on every host, so
// otherwise cuBLASLt checks the cached algorithm against p's descriptors,
// and it is returned if it runs within p's workspace limit. The caller
// still compares its output with the default's before using it.
func (s *serveStep) cachedCandidate(p *servePlan, entry serveTuneCacheEntry) (cublaslt.MatmulHeuristicResult, bool, error) {
	if i := slices.IndexFunc(p.candidates, func(c cublaslt.MatmulHeuristicResult) bool { return c.Algo.Data == entry.AlgoData }); i >= 0 {
		return p.candidates[i], true, nil
	}
	algo := cublaslt.MatmulAlgo{Data: entry.AlgoData}
	r, err := s.lt.MatmulAlgoCheck(p.desc, p.w, p.x, p.d, p.d, &algo)
	if err != nil || r.WorkspaceSize > serveWorkspaceBytes {
		// A cached algorithm this cuBLASLt rejects is tuned again.
		return cublaslt.MatmulHeuristicResult{}, false, nil
	}
	if !p.splitK {
		if c, err := cublasltx.AlgoConfigOf(&algo); err != nil || c.SplitK > 1 {
			return cublaslt.MatmulHeuristicResult{}, false, nil
		}
	}
	r.Algo = algo
	r.State = cublaslt.Success
	return r, true, nil
}

// tuneCacheDir returns the directory tunePlans reads and writes.
func (s *serveStep) tuneCacheDir() string {
	if s.runtimeSnapshot != nil && s.runtimeSnapshot.Compiler.TuneCacheDir != "" {
		return s.runtimeSnapshot.Compiler.TuneCacheDir
	}
	return serveTuneCacheDir()
}

// tunePlans empirically benchmarks up to serveHeuristicCandidates algorithms
// for each projection plan across stepdesc.PadWidths using CUDA events
// (serveTuneWarmup untimed launches + serveTuneReps timed launches per
// candidate), caching the winning algorithms on disk keyed by
// serveTuneCacheKey.
//
// A faster candidate is chosen, and a cached choice is used, only if on a
// fixed pseudo-random input and the first layer's weights its output
// agrees with the plan's default algorithm (see serveTuneMatch): bit for
// bit, or to within serveTuneTolerance under
// serve.cublaslt_autotune_tolerance.
// Speed alone must not change what the step computes: an fp8 pick that
// splits k at one row count makes a sequence's tokens depend on what it is
// batched with. The caller holds the device context.
func (s *serveStep) tunePlans() error {
	host := s.tuneHost()
	exact := s.runtimeSnapshot == nil || !s.runtimeSnapshot.Compiler.CUBLASLtAutotuneTolerance
	match := serveTuneMatch(s.fp8, exact)
	cacheDir := s.tuneCacheDir()

	start, err := s.dev.NewEvent()
	if err != nil {
		return err
	}
	defer start.Close()
	end, err := s.dev.NewEvent()
	if err != nil {
		return err
	}
	defer end.Close()

	normX, attn, act, resD := s.normX.Ptr(), s.attn.Ptr(), s.act.Ptr(), s.x
	if s.fp8 {
		normX, attn, act, resD = s.normXFP8.Ptr(), s.attnFP8.Ptr(), s.actFP8.Ptr(), s.qkv
	}
	// writeInput writes the input candidates are compared on, the first
	// time a comparison needs it. Timing does not depend on it, so a step
	// whose cached choices are all defaults never generates it.
	wroteInput := false
	writeInput := func() error {
		if wroteInput {
			return nil
		}
		r := rand.New(rand.NewPCG(1, 2))
		if s.fp8 {
			for _, b := range []cuda.Slice[byte]{s.normXFP8, s.attnFP8, s.actFP8} {
				if err := b.CopyFromHostAsync(serveTuneInputFP8(b.Len(), r), s.stream); err != nil {
					return fmt.Errorf("write tuning input: %w", err)
				}
			}
		} else {
			for _, b := range []cuda.Slice[uint16]{s.normX, s.attn, s.act} {
				if err := b.CopyFromHostAsync(serveTuneInputBF16(b.Len(), r), s.stream); err != nil {
					return fmt.Errorf("write tuning input: %w", err)
				}
			}
		}
		if err := s.stream.Synchronize(context.Background()); err != nil {
			return err
		}
		wroteInput = true
		return nil
	}

	// output runs p with algorithm c on x and w into d and copies D into
	// dst. It reports false if the multiply does not launch.
	output := func(p *servePlan, c cublaslt.MatmulHeuristicResult, x, w driver.DevicePtr, d cuda.Slice[float32], dst []float32) (bool, error) {
		p.algo, p.workspace = c.Algo, c.WorkspaceSize
		d = d.Slice(0, p.m*p.n)
		if err := d.MemsetAsync(0, s.stream); err != nil {
			return false, err
		}
		launched := s.gemm(p, x, w, d.Ptr()) == nil
		if err := s.stream.Synchronize(context.Background()); err != nil {
			return false, err
		}
		if !launched {
			return false, nil
		}
		return true, d.CopyToHost(dst)
	}

	var ref, got []float32
	tuneOne := func(p *servePlan, x driver.DevicePtr, d cuda.Slice[float32], weights []driver.DevicePtr) error {
		if p == nil || len(p.candidates) <= 1 || len(weights) == 0 || weights[0] == 0 || x == 0 || d.Ptr() == 0 {
			return nil
		}
		def := p.candidates[0]
		haveRef := false
		// agrees reports whether c computes what the default does.
		agrees := func(c cublaslt.MatmulHeuristicResult) (bool, error) {
			ref = slices.Grow(ref[:0], p.m*p.n)[:p.m*p.n]
			got = slices.Grow(got[:0], p.m*p.n)[:p.m*p.n]
			if !haveRef {
				if err := writeInput(); err != nil {
					return false, err
				}
				ok, err := output(p, def, x, weights[0], d, ref)
				if err != nil {
					return false, err
				}
				if !ok {
					return false, fmt.Errorf("plan %dx%dx%d: default algorithm does not launch", p.m, p.n, p.k)
				}
				haveRef = true
			}
			ok, err := output(p, c, x, weights[0], d, got)
			return ok && match(ref, got), err
		}
		use := func(c cublaslt.MatmulHeuristicResult) { p.algo, p.workspace = c.Algo, c.WorkspaceSize }

		key := host.key(p.m, p.n, p.k, p.fp8, p.accumulate, p.splitK, exact)
		if entry, ok := loadServeTuneCache(cacheDir, key); ok {
			c, found, err := s.cachedCandidate(p, entry)
			if err != nil {
				return err
			}
			if found {
				ok := c.Algo.Data == p.candidates[0].Algo.Data
				if !ok {
					if ok, err = agrees(c); err != nil {
						return err
					}
				}
				if ok {
					use(c)
					return nil
				}
			}
		}

		// When tuning a per-layer projection across s.layers, each pass sweeps
		// all layers so that every layer's weights stream from device memory
		// rather than staying resident in L2 cache (48 MiB on L4).
		warmupPasses, timedPasses := serveTuneWarmup, serveTuneReps
		if len(weights) > 1 {
			warmupPasses, timedPasses = 1, 2
		}
		launchPass := func() error {
			for _, w := range weights {
				if err := s.gemm(p, x, w, d.Ptr()); err != nil {
					return err
				}
			}
			return nil
		}
		// times[i] is candidate i's time per launch, or 0 if it failed.
		times := make([]time.Duration, len(p.candidates))
		for i, c := range p.candidates {
			use(c)
			failed := false
			for range warmupPasses {
				if err := launchPass(); err != nil {
					failed = true
					break
				}
			}
			if failed {
				continue
			}
			if err := start.Record(s.stream); err != nil {
				return err
			}
			for range timedPasses {
				if err := launchPass(); err != nil {
					failed = true
					break
				}
			}
			if failed {
				_ = s.stream.Synchronize(context.Background())
				continue
			}
			if err := end.Record(s.stream); err != nil {
				return err
			}
			if err := s.stream.Synchronize(context.Background()); err != nil {
				return err
			}
			dur, err := end.ElapsedSince(start)
			if err != nil {
				return err
			}
			times[i] = max(dur/time.Duration(timedPasses*len(weights)), 1)
		}

		// Consider, fastest first, the candidates that beat the default by
		// at least 2%, so that clock and launch jitter do not perturb the
		// heuristic's choice, and take the first that computes what the
		// default does.
		var faster []int
		for i := 1; i < len(times); i++ {
			if times[i] > 0 && (times[0] == 0 || times[i]*100 < times[0]*98) {
				faster = append(faster, i)
			}
		}
		slices.SortStableFunc(faster, func(a, b int) int { return cmp.Compare(times[a], times[b]) })
		pick := 0
		for _, i := range faster {
			ok, err := agrees(p.candidates[i])
			if err != nil {
				return err
			}
			if ok {
				pick = i
				break
			}
		}
		use(p.candidates[pick])
		if cacheDir != "" {
			_ = saveServeTuneCache(cacheDir, serveTuneCacheEntry{
				Key:           key,
				AlgoData:      p.algo.Data,
				WorkspaceSize: p.workspace,
				DurationNs:    times[pick].Nanoseconds(),
			})
		}
		return nil
	}

	if len(s.layers) > 0 {
		qkvW := make([]driver.DevicePtr, len(s.layers))
		oW := make([]driver.DevicePtr, len(s.layers))
		guW := make([]driver.DevicePtr, len(s.layers))
		downW := make([]driver.DevicePtr, len(s.layers))
		for i, l := range s.layers {
			qkvW[i], oW[i], guW[i], downW[i] = l.qkv, l.o, l.gateUp, l.down
		}
		for _, m := range mega.PadWidths(servePrefillRows) {
			if err := tuneOne(s.qkvP[m], normX, s.qkv, qkvW); err != nil {
				return err
			}
			if err := tuneOne(s.oP[m], attn, resD, oW); err != nil {
				return err
			}
			if err := tuneOne(s.guP[m], normX, s.gu, guW); err != nil {
				return err
			}
			if err := tuneOne(s.downP[m], act, resD, downW); err != nil {
				return err
			}
		}
	}
	if s.hasHead() {
		headW := []driver.DevicePtr{s.lmHead}
		for _, m := range mega.PadWidths(serveOutputRows) {
			if err := tuneOne(s.headP[m], normX, s.logits, headW); err != nil {
				return err
			}
		}
	}
	return nil
}

// serveLayerWeights is one layer's concatenated query-key-value and
// gate-up projections.
type serveLayerWeights struct {
	qkv, gateUp cuda.Slice[uint16]
}

// serveProjectionsInPlace returns every layer's concatenated projections
// as views of the engine's weights when each layer's query, key and value
// weights, and its gate and up weights, are adjacent in one allocation of
// the shape the step reads (see uploadAdjacent). It returns nil if any
// layer's are not, and the step copies them.
func serveProjectionsInPlace(layers []GPULayerWeights, qDim, kvDim, inter, h int) []serveLayerWeights {
	out := make([]serveLayerWeights, len(layers))
	for i, l := range layers {
		if l.WQ.Len() != qDim*h || l.WK.Len() != kvDim*h || l.WV.Len() != kvDim*h ||
			l.WGate.Len() != inter*h || l.WUp.Len() != inter*h {
			return nil
		}
		qkv, ok := adjacentHalf(l.WQ, l.WK, l.WV)
		if !ok {
			return nil
		}
		gateUp, ok := adjacentHalf(l.WGate, l.WUp)
		if !ok {
			return nil
		}
		out[i] = serveLayerWeights{qkv, gateUp}
	}
	return out
}
