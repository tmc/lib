//go:build !darwin && !tpu

package main

import (
	"crypto/sha256"
	"encoding/hex"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
	"time"
	"unsafe"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/nvrtcx"
)

// Coarse in-kernel event IDs (1..10) and fine intra-kernel sub-stage IDs (11..27)
// matching SERVE_IKET_* in serve.cu.
const (
	serveIKETEmbedLookup       uint16 = 1
	serveIKETRMSNorm           uint16 = 2
	serveIKETRoPEKVStore       uint16 = 3
	serveIKETDecodeAttention   uint16 = 4
	serveIKETPrefillAttention  uint16 = 5
	serveIKETSwiGLU            uint16 = 6
	serveIKETArgmaxReduce      uint16 = 7
	serveIKETDecodeAttnCombine uint16 = 8
	serveIKETQuantBF16ToFP8    uint16 = 9
	serveIKETScaleLogitsFP8    uint16 = 10

	serveIKETRMSNormLoadSumSq         uint16 = 11
	serveIKETRMSNormBlockReduce       uint16 = 12
	serveIKETRMSNormScalePackStore    uint16 = 13
	serveIKETRoPEQKRotateStore        uint16 = 14
	serveIKETRoPEVCacheStore          uint16 = 15
	serveIKETDecodeAttnQSetup         uint16 = 16
	serveIKETDecodeAttnKVLoopSoftmax  uint16 = 17
	serveIKETDecodeAttnMergeWrite     uint16 = 18
	serveIKETPrefillAttnQFragSetup    uint16 = 19
	serveIKETPrefillAttnKVCPAsyncMMA  uint16 = 20
	serveIKETPrefillAttnEpilogueStore uint16 = 21
	serveIKETQuantFP8AmaxReduce       uint16 = 22
	serveIKETQuantFP8PackStore        uint16 = 23
	serveIKETSwiGLUSiLUCompute        uint16 = 24
	serveIKETSwiGLUPackStore          uint16 = 25
	serveIKETArgmaxVocabScan          uint16 = 26
	serveIKETArgmaxWarpBlockReduce    uint16 = 27
)

func serveIKETStageNames() map[uint16]string {
	return map[uint16]string{
		serveIKETEmbedLookup:              "embed_lookup",
		serveIKETRMSNorm:                  "rmsnorm",
		serveIKETRoPEKVStore:              "rope_kv_store",
		serveIKETDecodeAttention:          "decode_attention",
		serveIKETPrefillAttention:         "prefill_attention",
		serveIKETSwiGLU:                   "swiglu",
		serveIKETArgmaxReduce:             "argmax_reduce",
		serveIKETDecodeAttnCombine:        "decode_attn_combine",
		serveIKETQuantBF16ToFP8:           "quant_bf16_to_fp8",
		serveIKETScaleLogitsFP8:           "scale_logits_fp8",
		serveIKETRMSNormLoadSumSq:         "rmsnorm.load_sum_sq",
		serveIKETRMSNormBlockReduce:       "rmsnorm.block_reduce",
		serveIKETRMSNormScalePackStore:    "rmsnorm.scale_pack_store",
		serveIKETRoPEQKRotateStore:        "rope.qk_rotate_store",
		serveIKETRoPEVCacheStore:          "rope.v_cache_store",
		serveIKETDecodeAttnQSetup:         "decode_attn.q_setup",
		serveIKETDecodeAttnKVLoopSoftmax:  "decode_attn.kv_loop_softmax",
		serveIKETDecodeAttnMergeWrite:     "decode_attn.merge_write",
		serveIKETPrefillAttnQFragSetup:    "prefill_attn.q_frag_setup",
		serveIKETPrefillAttnKVCPAsyncMMA:  "prefill_attn.kv_cp_async_mma",
		serveIKETPrefillAttnEpilogueStore: "prefill_attn.epilogue_store",
		serveIKETQuantFP8AmaxReduce:       "quant_fp8.amax_reduce",
		serveIKETQuantFP8PackStore:        "quant_fp8.pack_store",
		serveIKETSwiGLUSiLUCompute:        "swiglu.silu_compute",
		serveIKETSwiGLUPackStore:          "swiglu.pack_store",
		serveIKETArgmaxVocabScan:          "argmax.vocab_scan",
		serveIKETArgmaxWarpBlockReduce:    "argmax.warp_block_reduce",
	}
}

func isServeCoarseStageName(name string) bool {
	switch name {
	case "embed_lookup",
		"rmsnorm",
		"rope_kv_store",
		"decode_attention",
		"prefill_attention",
		"swiglu",
		"argmax_reduce",
		"decode_attn_combine",
		"quant_bf16_to_fp8",
		"scale_logits_fp8":
		return true
	default:
		return false
	}
}

func defaultServeIKETConfig() iket.Config {
	maxEvents := 512
	var flags uint32
	if os.Getenv("LLAMA_SERVE_IKET_SUBSTAGES") == "1" || os.Getenv("LLAMA_SERVE_IKET_OTLP_OUT") != "" {
		maxEvents = 2048
		flags |= iket.FlagSubStages
	}
	return iket.Config{
		Grid:             [3]int{4, 2, 1},
		Block:            [3]int{1024, 1, 1},
		MaxEventsPerWarp: maxEvents,
		Flags:            flags,
	}
}

func defaultServeIKETDeepConfig() iket.Config {
	return iket.Config{
		Grid:             [3]int{4, 2, 1},
		Block:            [3]int{1024, 1, 1},
		MaxEventsPerWarp: 2048,
		Flags:            iket.FlagSubStages,
	}
}

func compileServeKernels(dev *cuda.Device, disableIKET bool) (*nvrtcx.CompiledModule, error) {
	opts := []nvrtcx.Option{
		nvrtcx.WithName("llama_serve.cu"),
		nvrtcx.WithDeviceArch(dev),
	}
	if disableIKET {
		opts = append(opts, nvrtcx.WithDefines("CUDAPROFILE_DISABLE=1"))
	} else {
		opts = append(opts, nvrtcx.WithDefines("LLAMA_SERVE_IKET=1"))
	}
	return nvrtcx.Compile(serveKernelsCUDA, opts...)
}

type serveIKET struct {
	mod            *cuda.Module
	cfg            iket.Config
	subStages      bool
	ringSize       int
	ringHead       int
	ringCount      int
	lastSlot       int
	devBuf         cudamem.Slice[byte]
	devRing        []cudamem.Slice[byte]
	hostInit       []byte
	hostDrain      []byte
	hostRing       [][]byte
	liveConsumers  []*iket.LiveConsumer
	otlpOut        string
	traceID        string
	sessionSpanID  string
	sessionEmitted bool
	stepSeq        int
	cal            *iket.ClockCalibration
}

func setServeIKETProfGlobal(mod *cuda.Module, prof driver.DevicePtr) error {
	addr := uint64(prof)
	return mod.WithGlobal("serve_iket_prof", func(d driver.DevicePtr, n uint) error {
		if n != 8 {
			return fmt.Errorf("serve_iket_prof is %d bytes, want 8", n)
		}
		return d.CopyFromHostPtr(unsafe.Pointer(&addr), n)
	})
}

func defaultServeIKETRingSize() int {
	if s := strings.TrimSpace(os.Getenv("LLAMA_SERVE_IKET_RING")); s != "" {
		if n, err := strconv.Atoi(s); err == nil && n > 0 {
			return n
		}
	}
	return 1
}

func (s *serveStep) enableIKET(cfg iket.Config) error {
	subStages := os.Getenv("LLAMA_SERVE_IKET_SUBSTAGES") == "1" || os.Getenv("LLAMA_SERVE_IKET_OTLP_OUT") != ""
	return s.enableIKETRing(cfg, subStages, defaultServeIKETRingSize())
}

func (s *serveStep) enableIKETSubStages(cfg iket.Config) error {
	return s.enableIKETRing(cfg, true, defaultServeIKETRingSize())
}

func (s *serveStep) enableIKETWithOptions(cfg iket.Config, subStages bool) error {
	return s.enableIKETRing(cfg, subStages, defaultServeIKETRingSize())
}

func (s *serveStep) enableIKETRing(cfg iket.Config, subStages bool, ringSize int) error {
	if s == nil || s.mod == nil || s.arena == nil {
		return errors.New("serve step: uninitialized step")
	}
	if ringSize <= 0 {
		ringSize = 1
	}
	if cfg.Grid == ([3]int{}) {
		cfg.Grid = [3]int{4, 2, 1}
	}
	if cfg.Block == ([3]int{}) {
		cfg.Block = [3]int{1024, 1, 1}
	}
	if cfg.MaxEventsPerWarp <= 0 {
		cfg.MaxEventsPerWarp = 512
	}
	if subStages && cfg.MaxEventsPerWarp < 2048 {
		cfg.MaxEventsPerWarp = 2048
	}
	if subStages {
		cfg.Flags |= iket.FlagSubStages
	}
	if ringSize > 1 {
		cfg.Flags |= iket.FlagRingWrap
	}
	raw, err := iket.NewBuffer(cfg)
	if err != nil {
		return fmt.Errorf("serve iket buffer: %w", err)
	}
	hostInit := make([]byte, len(raw))
	copy(hostInit, raw)

	devRing := make([]cudamem.Slice[byte], ringSize)
	hostRing := make([][]byte, ringSize)
	liveConsumers := make([]*iket.LiveConsumer, ringSize)
	info := iket.LaunchInfo{
		KernelName: "llama_serve_step",
		Grid:       cfg.Grid,
		Block:      cfg.Block,
		Names:      serveIKETStageNames(),
	}
	for i := range ringSize {
		bufName := "serve-iket-buffer"
		if ringSize > 1 {
			bufName = fmt.Sprintf("serve-iket-buffer-%d", i)
		}
		devRing[i] = cudamem.AllocIn[byte](s.arena, bufName, len(raw))
		if err := s.arena.Err(); err != nil {
			return fmt.Errorf("serve iket device alloc[%d]: %w", i, err)
		}
		if err := devRing[i].CopyFromHost(hostInit); err != nil {
			return fmt.Errorf("serve iket device init[%d]: %w", i, err)
		}
		hostRing[i] = make([]byte, len(raw))
		lc, err := iket.NewLiveConsumer(cfg, info)
		if err != nil {
			return fmt.Errorf("serve iket live consumer[%d]: %w", i, err)
		}
		liveConsumers[i] = lc
	}
	if err := setServeIKETProfGlobal(s.mod, devRing[0].Ptr()); err != nil {
		return fmt.Errorf("serve iket set global: %w", err)
	}
	nowNano := time.Now().UnixNano()
	traceID := deriveServeHexID(fmt.Sprintf("llama-infer-trace:%d:%d", os.Getpid(), nowNano), 16)
	sessionID := deriveServeHexID(fmt.Sprintf("llama-infer-session:%s", traceID), 8)
	s.iket = &serveIKET{
		mod:           s.mod,
		cfg:           cfg,
		subStages:     subStages,
		ringSize:      ringSize,
		devBuf:        devRing[0],
		devRing:       devRing,
		hostInit:      hostInit,
		hostDrain:     hostRing[0],
		hostRing:      hostRing,
		liveConsumers: liveConsumers,
		otlpOut:       strings.TrimSpace(os.Getenv("LLAMA_SERVE_IKET_OTLP_OUT")),
		traceID:       traceID,
		sessionSpanID: sessionID,
	}
	return nil
}

func (s *serveStep) disableIKET() error {
	if s == nil || s.mod == nil {
		return nil
	}
	s.iket = nil
	return setServeIKETProfGlobal(s.mod, 0)
}

func (ik *serveIKET) resetAsync(stream *cuda.Stream) error {
	if ik == nil {
		return nil
	}
	slot := 0
	if ik.ringSize > 1 {
		slot = ik.ringHead % ik.ringSize
		ik.ringHead = (slot + 1) % ik.ringSize
	}
	ik.lastSlot = slot
	ik.ringCount++
	ik.devBuf = ik.devRing[slot]
	ik.hostDrain = ik.hostRing[slot]
	if err := ik.devBuf.CopyFromHostAsync(ik.hostInit, stream); err != nil {
		return err
	}
	if ik.ringSize > 1 && ik.mod != nil {
		return setServeIKETProfGlobal(ik.mod, ik.devBuf.Ptr())
	}
	return nil
}

func (s *serveStep) drainIKET(kernelName string) (*iket.Trace, error) {
	if s == nil || s.iket == nil {
		return nil, errors.New("serve step: iket is not enabled")
	}
	slot := s.iket.lastSlot
	return s.drainIKETSlot(slot, kernelName)
}

func (s *serveStep) drainIKETSlot(slot int, kernelName string) (*iket.Trace, error) {
	if s == nil || s.iket == nil {
		return nil, errors.New("serve step: iket is not enabled")
	}
	if slot < 0 || slot >= len(s.iket.devRing) {
		return nil, fmt.Errorf("serve iket: slot %d out of range [0, %d)", slot, len(s.iket.devRing))
	}
	devBuf := s.iket.devRing[slot]
	hostDrain := s.iket.hostRing[slot]
	err := s.dev.WithContext(func() error {
		return devBuf.CopyToHost(hostDrain)
	})
	if err != nil {
		return nil, fmt.Errorf("serve iket copy to host: %w", err)
	}
	s.iket.hostDrain = hostDrain
	name := kernelName
	if name == "" {
		name = "llama_serve_step"
	}
	tr, err := iket.Decode(hostDrain, iket.LaunchInfo{
		KernelName: name,
		Grid:       s.iket.cfg.Grid,
		Block:      s.iket.cfg.Block,
		Names:      serveIKETStageNames(),
	})
	if err != nil {
		return nil, err
	}
	tr.ResolveTimerResolutionNs()
	return tr, nil
}

func (s *serveStep) drainIKETRing(kernelName string) ([]*iket.Trace, error) {
	if s == nil || s.iket == nil {
		return nil, errors.New("serve step: iket is not enabled")
	}
	n := min(s.iket.ringCount, s.iket.ringSize)
	if n == 0 {
		n = 1
	}
	startSlot := 0
	if s.iket.ringCount > s.iket.ringSize && s.iket.ringSize > 1 {
		startSlot = s.iket.ringHead % s.iket.ringSize
	}
	traces := make([]*iket.Trace, 0, n)
	for i := range n {
		slot := (startSlot + i) % max(s.iket.ringSize, 1)
		tr, err := s.drainIKETSlot(slot, kernelName)
		if err != nil {
			return nil, err
		}
		traces = append(traces, tr)
	}
	return traces, nil
}

func (s *serveStep) pollIKETSlot(slot int) ([]iket.Range, []iket.Marker, []iket.WarpLifetime, error) {
	if s == nil || s.iket == nil {
		return nil, nil, nil, errors.New("serve step: iket is not enabled")
	}
	if slot < 0 || slot >= len(s.iket.devRing) {
		return nil, nil, nil, fmt.Errorf("serve iket: slot %d out of range [0, %d)", slot, len(s.iket.devRing))
	}
	devBuf := s.iket.devRing[slot]
	hostDrain := s.iket.hostRing[slot]
	if err := s.dev.WithContext(func() error {
		return devBuf.CopyToHost(hostDrain)
	}); err != nil {
		return nil, nil, nil, fmt.Errorf("serve iket copy to host: %w", err)
	}
	return s.iket.liveConsumers[slot].Poll(hostDrain)
}

func serveIKETToOTLP(
	traceID string,
	parentKernelSpanID string,
	tr *iket.Trace,
	cal *iket.ClockCalibration,
	opts *iket.OTLPOptions,
) ([]iket.OTLPSpan, []iket.OTLPStageSummary, error) {
	return iket.TraceToOTLPSpans(traceID, parentKernelSpanID, tr, cal, opts)
}

// ServeStepOTLPOptions configures the 6-level hierarchical OTel trace emission
// for a serveStep execution.
type ServeStepOTLPOptions struct {
	TraceID         string
	SessionSpanID   string
	EmitSessionSpan bool
	StepIndex       int
	Phase           string
	BatchRows       int
	GPUName         string
	GPUArch         string
	DriverVersion   string
	HostName        string
	Calibration     *iket.ClockCalibration
}

type serveExpectedOp struct {
	layerSection string
	layerType    string
	layerIndex   int
	subsys       string // "embedding", "attn", "mlp", "lm_head"
	isGEMM       bool
	spanName     string
	kernelName   string
	opName       string
	coarseStage  string
	groupIdx     int
	grid         [3]int
	block        [3]int
	gemmM        int
	gemmN        int
	gemmK        int
	ranges       []iket.Range
	minStartTick uint64
	maxEndTick   uint64
}

func (s *serveStep) expectedStepOps(sh serveShape) []*serveExpectedOp {
	m, mo, ms := sh.rows, sh.outputs, sh.singles
	cfg := &s.cfg
	h, inter, hd := cfg.HiddenSize, cfg.IntermediateSize, cfg.HeadDim()
	qH, kvH := cfg.NumAttentionHeads, cfg.NumKeyValueHeads
	qDim := qH * hd
	kvDim := kvH * hd
	qkvDim := qDim + 2*kvDim
	normThreads := h / 8
	splits := s.attentionSplits(m)
	vocab := cfg.VocabSize

	rmsnormKernel := "ServeRMSNorm"
	if s.fp8 {
		rmsnormKernel = "ServeRMSNormFP8"
	}
	attnKernel := "ServeAttention8"
	if qH/kvH <= 4 {
		attnKernel = "ServeAttention4"
	}
	swigluKernel := "ServeSwiGLU"
	swigluGrid := [3]int{(inter/4 + 255) / 256, m, 1}
	swigluBlock := [3]int{256, 1, 1}
	if s.fp8 {
		swigluKernel = "ServeSwiGLUFP8"
		swigluGrid = [3]int{m, 1, 1}
		swigluBlock = [3]int{512, 1, 1}
	}

	var ops []*serveExpectedOp
	groupIdx := 0

	addCustom := func(section, ltype string, lidx int, subsys, kName, opName, stage string, grid, block [3]int) {
		ops = append(ops, &serveExpectedOp{
			layerSection: section,
			layerType:    ltype,
			layerIndex:   lidx,
			subsys:       subsys,
			isGEMM:       false,
			spanName:     "cuda.kernel." + kName,
			kernelName:   kName,
			opName:       opName,
			coarseStage:  stage,
			groupIdx:     groupIdx,
			grid:         grid,
			block:        block,
		})
	}
	addGEMM := func(section, ltype string, lidx int, subsys, opName string, gm, gn, gk int) {
		groupIdx++
		ops = append(ops, &serveExpectedOp{
			layerSection: section,
			layerType:    ltype,
			layerIndex:   lidx,
			subsys:       subsys,
			isGEMM:       true,
			spanName:     "cuda.kernel.cublaslt." + opName,
			kernelName:   "cublaslt." + opName,
			opName:       opName,
			groupIdx:     groupIdx,
			gemmM:        gm,
			gemmN:        gn,
			gemmK:        gk,
		})
	}

	addCustom("llama_infer.embedding", "embedding", -1, "embedding", "ServeEmbed", "embed", "embed_lookup", [3]int{m, 1, 1}, [3]int{256, 1, 1})

	for i := range s.layers {
		sec := fmt.Sprintf("llama_infer.layer.%02d", i)
		addCustom(sec, "transformer_layer", i, "attn", rmsnormKernel, "input_norm", "rmsnorm", [3]int{m, 1, 1}, [3]int{normThreads, 1, 1})
		addGEMM(sec, "transformer_layer", i, "attn", "qkv_gemm", m, qkvDim, h)
		addCustom(sec, "transformer_layer", i, "attn", "ServeRoPEStore", "rope_kv_store", "rope_kv_store", [3]int{m, 1, 1}, [3]int{256, 1, 1})
		if ms > 0 {
			addCustom(sec, "transformer_layer", i, "attn", attnKernel, "decode_attention", "decode_attention", [3]int{kvH, ms, splits}, [3]int{serveAttentionThreads, 1, 1})
		}
		if ms > 0 && splits > 1 {
			addCustom(sec, "transformer_layer", i, "attn", "ServeAttentionCombine", "decode_attn_combine", "decode_attn_combine", [3]int{kvH, ms, 1}, [3]int{256, 1, 1})
		}
		if sh.tiles {
			addCustom(sec, "transformer_layer", i, "attn", "ServePrefillAttention", "prefill_attention", "prefill_attention", [3]int{kvH, m / 2, 1}, [3]int{128, 1, 1})
		}
		if s.fp8 {
			addCustom(sec, "transformer_layer", i, "attn", "ServeQuantRowsBF16ToFP8", "attn_quant_fp8", "quant_bf16_to_fp8", [3]int{m, 1, 1}, [3]int{256, 1, 1})
		}
		addGEMM(sec, "transformer_layer", i, "attn", "o_gemm", m, h, qDim)
		addCustom(sec, "transformer_layer", i, "mlp", rmsnormKernel, "post_attention_norm", "rmsnorm", [3]int{m, 1, 1}, [3]int{normThreads, 1, 1})
		addGEMM(sec, "transformer_layer", i, "mlp", "gate_up_gemm", m, 2*inter, h)
		addCustom(sec, "transformer_layer", i, "mlp", swigluKernel, "swiglu", "swiglu", swigluGrid, swigluBlock)
		addGEMM(sec, "transformer_layer", i, "mlp", "down_gemm", m, h, inter)
	}

	if mo > 0 {
		lmIdx := len(s.layers)
		sec := "llama_infer.lm_head"
		addCustom(sec, "lm_head", lmIdx, "lm_head", rmsnormKernel, "final_norm", "rmsnorm", [3]int{mo, 1, 1}, [3]int{normThreads, 1, 1})
		addGEMM(sec, "lm_head", lmIdx, "lm_head", "lm_head_gemm", mo, vocab, h)
		if s.fp8 {
			addCustom(sec, "lm_head", lmIdx, "lm_head", "ServeScaleLogitsFP8", "scale_logits_fp8", "scale_logits_fp8", [3]int{(vocab/4 + 255) / 256, mo, 1}, [3]int{256, 1, 1})
		}
		addCustom(sec, "lm_head", lmIdx, "lm_head", "ServeArgmax", "argmax", "argmax_reduce", [3]int{mo, 1, 1}, [3]int{1024, 1, 1})
	}
	return ops
}

func rangeGridID(r iket.Range) int64 {
	if (r.PayloadType == iket.PayloadI64 || r.PayloadType == iket.PayloadUI32 || r.PayloadType == iket.PayloadI32) && !r.PayloadVal.IsZero() {
		if gid, err := strconv.ParseInt(string(r.PayloadVal), 10, 64); err == nil && gid != 0 {
			return gid
		}
	}
	return 0
}

func segmentTraceIntoExpectedOps(tr *iket.Trace, ops []*serveExpectedOp) error {
	if tr == nil || len(tr.Launches) == 0 {
		return errors.New("serve iket: empty trace")
	}
	var allRanges []iket.Range
	for _, l := range tr.Launches {
		allRanges = append(allRanges, l.Ranges...)
	}
	if len(allRanges) == 0 {
		return errors.New("serve iket: trace has no ranges")
	}

	var customOps []*serveExpectedOp
	for _, op := range ops {
		if !op.isGEMM {
			customOps = append(customOps, op)
		}
	}
	if len(customOps) == 0 {
		return errors.New("serve iket: no expected custom ops")
	}

	type indexedRange struct {
		r         iket.Range
		stageName string
		gridID    int64
	}
	var coarseRanges []indexedRange
	var subRanges []indexedRange
	for _, r := range allRanges {
		if r.EndTs < r.StartTs {
			return fmt.Errorf("%w: start=%d end=%d", cudaotlp.ErrInvertedStageSpan, r.StartTs, r.EndTs)
		}
		name := ""
		if r.RangeNameIdx >= 0 && r.RangeNameIdx < len(tr.StringTable) {
			name = tr.StringTable[r.RangeNameIdx]
		}
		ir := indexedRange{r: r, stageName: name, gridID: rangeGridID(r)}
		if isServeCoarseStageName(name) || !strings.Contains(name, ".") {
			coarseRanges = append(coarseRanges, ir)
		} else {
			subRanges = append(subRanges, ir)
		}
	}

	sort.Slice(coarseRanges, func(i, j int) bool {
		if coarseRanges[i].r.StartTs != coarseRanges[j].r.StartTs {
			return coarseRanges[i].r.StartTs < coarseRanges[j].r.StartTs
		}
		return coarseRanges[i].r.EndTs < coarseRanges[j].r.EndTs
	})

	type coarseAssignment struct {
		r     iket.Range
		opIdx int
	}
	byWarpCoarse := make(map[int][]coarseAssignment)
	opByGridID := make(map[int64]int)

	recordCoarseRange := func(matched int, cr indexedRange) {
		cop := customOps[matched]
		cop.ranges = append(cop.ranges, cr.r)
		if cop.minStartTick == 0 || cr.r.StartTs < cop.minStartTick {
			cop.minStartTick = cr.r.StartTs
		}
		if cr.r.EndTs > cop.maxEndTick {
			cop.maxEndTick = cr.r.EndTs
		}
		for _, locIdx := range cr.r.WarpLocIdxs {
			byWarpCoarse[locIdx] = append(byWarpCoarse[locIdx], coarseAssignment{
				r:     cr.r,
				opIdx: matched,
			})
		}
	}

	// Group coarse ranges that carry a hardware %gridid by (gridID, stageName)
	// so all warps/CTAs of the same kernel launch stay bundled together even when
	// tail CTAs start after a subsequent launch begins.
	type launchKey struct {
		gridID    int64
		stageName string
	}
	type launchBundle struct {
		key        launchKey
		minStartTs uint64
		ranges     []indexedRange
	}
	bundleByKey := make(map[launchKey]*launchBundle)
	var bundles []*launchBundle
	var unbundled []indexedRange

	for _, cr := range coarseRanges {
		if cr.gridID != 0 {
			lk := launchKey{gridID: cr.gridID, stageName: cr.stageName}
			b, ok := bundleByKey[lk]
			if !ok {
				b = &launchBundle{key: lk, minStartTs: cr.r.StartTs}
				bundleByKey[lk] = b
				bundles = append(bundles, b)
			} else if cr.r.StartTs < b.minStartTs {
				b.minStartTs = cr.r.StartTs
			}
			b.ranges = append(b.ranges, cr)
		} else {
			unbundled = append(unbundled, cr)
		}
	}

	if len(bundles) > 0 {
		sort.Slice(bundles, func(i, j int) bool {
			if bundles[i].minStartTs != bundles[j].minStartTs {
				return bundles[i].minStartTs < bundles[j].minStartTs
			}
			return bundles[i].key.gridID < bundles[j].key.gridID
		})
		usedOp := make([]bool, len(customOps))
		curOp := 0
		for _, b := range bundles {
			matched := -1
			curGroup := customOps[curOp].groupIdx
			for k := range customOps {
				if !usedOp[k] && customOps[k].groupIdx == curGroup && customOps[k].coarseStage == b.key.stageName {
					matched = k
					break
				}
			}
			if matched < 0 {
				for k := curOp; k < len(customOps); k++ {
					if !usedOp[k] && customOps[k].coarseStage == b.key.stageName {
						matched = k
						break
					}
				}
			}
			if matched < 0 {
				for k := range customOps {
					if customOps[k].coarseStage == b.key.stageName {
						matched = k
						break
					}
				}
			}
			if matched < 0 {
				matched = curOp
			}
			usedOp[matched] = true
			if matched > curOp {
				curOp = matched
			}
			opByGridID[b.key.gridID] = matched
			for _, cr := range b.ranges {
				recordCoarseRange(matched, cr)
			}
		}
	}

	curOp := 0
	for _, cr := range unbundled {
		matched := -1
		curGroup := customOps[curOp].groupIdx
		// First check within the current inter-GEMM group (where stage names are unique).
		for k := range customOps {
			if customOps[k].groupIdx == curGroup && customOps[k].coarseStage == cr.stageName {
				matched = k
				break
			}
		}
		// Otherwise advance into the next inter-GEMM group with a matching stage name.
		if matched < 0 {
			for k := curOp + 1; k < len(customOps); k++ {
				if customOps[k].coarseStage == cr.stageName {
					matched = k
					break
				}
			}
		}
		if matched < 0 {
			matched = curOp
		}
		if matched > curOp {
			curOp = matched
		}
		recordCoarseRange(matched, cr)
	}

	// Assign each fine sub-stage range to the custom kernel op of its launch %gridid or enclosing coarse range on the same warp.
	for _, sr := range subRanges {
		assigned := -1
		if sr.gridID != 0 {
			if opIdx, ok := opByGridID[sr.gridID]; ok {
				assigned = opIdx
			}
		}
		if assigned < 0 && len(sr.r.WarpLocIdxs) > 0 {
			locIdx := sr.r.WarpLocIdxs[0]
			var bestSpan uint64 = math.MaxUint64
			for _, cand := range byWarpCoarse[locIdx] {
				if cand.r.StartTs <= sr.r.StartTs && sr.r.EndTs <= cand.r.EndTs {
					span := cand.r.EndTs - cand.r.StartTs
					if span <= bestSpan {
						bestSpan = span
						assigned = cand.opIdx
					}
				}
			}
		}
		if assigned < 0 {
			for k, cop := range customOps {
				if cop.minStartTick <= sr.r.StartTs && sr.r.EndTs <= cop.maxEndTick {
					assigned = k
					break
				}
			}
		}
		if assigned >= 0 {
			customOps[assigned].ranges = append(customOps[assigned].ranges, sr.r)
		}
	}

	// Bracket every sandwiched cuBLASLt GEMM op using the preceding custom kernel's maxEndTick
	// and the following custom kernel's minStartTick on the same stream.
	for i, op := range ops {
		if !op.isGEMM {
			continue
		}
		var prevEnd, nextStart uint64
		for p := i - 1; p >= 0; p-- {
			if !ops[p].isGEMM && ops[p].maxEndTick > 0 {
				prevEnd = ops[p].maxEndTick
				break
			}
		}
		for n := i + 1; n < len(ops); n++ {
			if !ops[n].isGEMM && ops[n].minStartTick > 0 {
				nextStart = ops[n].minStartTick
				break
			}
		}
		if prevEnd > 0 && nextStart == 0 {
			nextStart = prevEnd + 1000
		}
		if nextStart > 0 && prevEnd == 0 {
			if nextStart > 1000 {
				prevEnd = nextStart - 1000
			} else {
				prevEnd = nextStart
			}
		}
		if nextStart < prevEnd {
			nextStart = prevEnd + 1
		}
		op.minStartTick = prevEnd
		op.maxEndTick = max(nextStart, prevEnd+1)
	}
	return nil
}

func deriveServeHexID(seed string, nBytes int) string {
	sum := sha256.Sum256([]byte(seed))
	return hex.EncodeToString(sum[:nBytes])
}

func traceTickBounds(tr *iket.Trace) (minTick, maxTick uint64) {
	if tr == nil {
		return 0, 0
	}
	for _, l := range tr.Launches {
		for _, r := range l.Ranges {
			if minTick == 0 || r.StartTs < minTick {
				minTick = r.StartTs
			}
			if r.EndTs > maxTick {
				maxTick = r.EndTs
			}
		}
	}
	return minTick, maxTick
}

func defaultStepCalibration(tr *iket.Trace) *iket.ClockCalibration {
	minTick, maxTick := traceTickBounds(tr)
	nowNs := uint64(time.Now().UnixNano())
	spanTicks := maxTick - minTick
	hostBase := nowNs
	if nowNs > spanTicks {
		hostBase = nowNs - spanTicks
	}
	return &iket.ClockCalibration{
		HostBaseNs:   hostBase,
		DeviceBaseNs: minTick,
		Scale:        1.0,
	}
}

func (s *serveStep) precisionString() string {
	if s != nil && s.fp8 {
		return "fp8"
	}
	return "bf16"
}

func (s *serveStep) buildSessionSpan(traceID, sessionSpanID string, startNs, endNs uint64, opts *ServeStepOTLPOptions) cudaotlp.Span {
	if endNs <= startNs {
		endNs = startNs + 1
	}
	host := ""
	if opts != nil && opts.HostName != "" {
		host = opts.HostName
	} else {
		host, _ = os.Hostname()
	}
	gpuName := "NVIDIA L4"
	gpuArch := "sm_89"
	driverVer := ""
	if opts != nil {
		if opts.GPUName != "" {
			gpuName = opts.GPUName
		}
		if opts.GPUArch != "" {
			gpuArch = opts.GPUArch
		}
		if opts.DriverVersion != "" {
			driverVer = opts.DriverVersion
		}
	}
	attrs := map[string]any{
		"span_kind":                 cudaotlp.SpanKindCapture,
		"engine":                    "llama-infer",
		"precision":                 s.precisionString(),
		"model.family":              "llama3",
		"model.layers":              s.cfg.NumHiddenLayers,
		"model.hidden_size":         s.cfg.HiddenSize,
		"model.intermediate_size":   s.cfg.IntermediateSize,
		"model.num_attention_heads": s.cfg.NumAttentionHeads,
		"model.num_kv_heads":        s.cfg.NumKeyValueHeads,
		"model.head_dim":            s.cfg.HeadDim(),
		"model.vocab_size":          s.cfg.VocabSize,
		"model.max_seq_len":         s.cfg.MaxSeqLen,
		"gpu.name":                  gpuName,
		"gpu.arch":                  gpuArch,
		"host.name":                 host,
		"iket.sub_stages_enabled":   s.iket != nil && s.iket.subStages,
		"iket.max_events_per_warp":  0,
	}
	if s.iket != nil {
		attrs["iket.max_events_per_warp"] = s.iket.cfg.MaxEventsPerWarp
	}
	if driverVer != "" {
		attrs["gpu.driver_version"] = driverVer
	}
	return cudaotlp.Span{
		TraceID:  traceID,
		SpanID:   sessionSpanID,
		ParentID: "",
		Name:     "llama_infer.session",
		Start:    startNs,
		End:      endNs,
		Attrs:    attrs,
	}
}

// stepHierarchyToOTLP segments tr across the chronological custom kernel and
// sandwiched cuBLASLt GEMM operations of sh and returns a 6-level OTel span hierarchy:
//   - Level 0 (capture): llama_infer.session (when opts.EmitSessionSpan is true)
//   - Level 1 (prefill / step): llama_infer.step.prefill or llama_infer.step.decode
//   - Level 2 (layer): llama_infer.embedding, llama_infer.layer.00..NN, llama_infer.lm_head
//   - Level 3 (kernel): cuda.kernel.Serve* and sandwiched cuda.kernel.cublaslt.*
//   - Level 4 (iket_stage, iket_depth=0): per-warp coarse stage spans
//   - Level 5 (iket_stage, iket_depth=1): per-warp fine intra-kernel sub-stage spans
func (s *serveStep) stepHierarchyToOTLP(
	sh serveShape,
	tr *iket.Trace,
	opts *ServeStepOTLPOptions,
) ([]cudaotlp.Span, []iket.OTLPStageSummary, error) {
	if s == nil {
		return nil, nil, errors.New("serve step: nil step")
	}
	expected := s.expectedStepOps(sh)
	if err := segmentTraceIntoExpectedOps(tr, expected); err != nil {
		return nil, nil, err
	}

	cal := defaultStepCalibration(tr)
	if opts != nil && opts.Calibration != nil {
		cal = opts.Calibration
	} else if s.iket != nil && s.iket.cal != nil {
		cal = s.iket.cal
	}

	traceID := "4bf92f3577b34da6a3ce929d0e0e4736"
	sessionSpanID := ""
	stepIdx := 0
	batchRows := sh.rows
	phase := "decode"
	if sh.tiles || sh.rows > 1 {
		phase = "prefill"
	}
	if opts != nil {
		if opts.TraceID != "" {
			traceID = opts.TraceID
		} else if s.iket != nil && s.iket.traceID != "" {
			traceID = s.iket.traceID
		}
		if opts.SessionSpanID != "" {
			sessionSpanID = opts.SessionSpanID
		} else if s.iket != nil && s.iket.sessionSpanID != "" {
			sessionSpanID = s.iket.sessionSpanID
		}
		stepIdx = opts.StepIndex
		if opts.BatchRows > 0 {
			batchRows = opts.BatchRows
		}
		if opts.Phase != "" {
			phase = opts.Phase
		}
	}
	if sessionSpanID == "" {
		sessionSpanID = deriveServeHexID("session:"+traceID, 8)
	}
	stepSpanID := deriveServeHexID(fmt.Sprintf("step:%s:%d:%s:%d", traceID, stepIdx, phase, sh.rows), 8)

	precision := s.precisionString()
	gemmDtype := "bf16"
	elemBytes := 2
	outBytes := 2
	if s.fp8 {
		gemmDtype = "fp8_e4m3"
		elemBytes = 1
		outBytes = 4
	}

	type layerGroup struct {
		section    string
		layerType  string
		layerIndex int
		ops        []*serveExpectedOp
	}
	var layers []*layerGroup
	for _, op := range expected {
		if len(layers) == 0 || layers[len(layers)-1].section != op.layerSection {
			layers = append(layers, &layerGroup{
				section:    op.layerSection,
				layerType:  op.layerType,
				layerIndex: op.layerIndex,
			})
		}
		layers[len(layers)-1].ops = append(layers[len(layers)-1].ops, op)
	}

	var (
		stepStartNs       uint64
		stepEndNs         uint64
		totalCustomNs     uint64
		totalGEMMNs       uint64
		totalGEMMFlops    int64
		customKernelCount int
		gemmCount         int
		stepMaxWarpSkewNs int64
		allSummaries      []iket.OTLPStageSummary
		bodySpans         []cudaotlp.Span
	)

	for lOrd, lg := range layers {
		layerSpanID := deriveServeHexID(fmt.Sprintf("layer:%s:%s:%d:%s", traceID, stepSpanID, lOrd, lg.section), 8)
		var (
			layerStartNs       uint64
			layerEndNs         uint64
			layerCustomNs      uint64
			layerGEMMNs        uint64
			layerAttnNs        uint64
			layerMLPNs         uint64
			layerGEMMFlops     int64
			layerMaxWarpSkewNs int64
			layerChildSpans    []cudaotlp.Span
		)

		for opOrd, op := range lg.ops {
			opStartNs := cal.MapTimestamp(op.minStartTick)
			opEndNs := cal.MapTimestamp(op.maxEndTick)
			if opEndNs <= opStartNs {
				opEndNs = opStartNs + 1
			}
			opDurNs := opEndNs - opStartNs

			if layerStartNs == 0 || opStartNs < layerStartNs {
				layerStartNs = opStartNs
			}
			if opEndNs > layerEndNs {
				layerEndNs = opEndNs
			}
			if stepStartNs == 0 || opStartNs < stepStartNs {
				stepStartNs = opStartNs
			}
			if opEndNs > stepEndNs {
				stepEndNs = opEndNs
			}

			switch op.subsys {
			case "attn":
				layerAttnNs += opDurNs
			case "mlp":
				layerMLPNs += opDurNs
			}

			kernelSpanID := deriveServeHexID(fmt.Sprintf("kernel:%s:%s:%d:%s", traceID, layerSpanID, opOrd, op.opName), 8)
			if op.isGEMM {
				gemmCount++
				totalGEMMNs += opDurNs
				layerGEMMNs += opDurNs
				flops := int64(2) * int64(op.gemmM) * int64(op.gemmN) * int64(op.gemmK)
				totalGEMMFlops += flops
				layerGEMMFlops += flops
				gemmBytes := int64(elemBytes)*(int64(op.gemmK)*int64(op.gemmN)+int64(op.gemmM)*int64(op.gemmK)) +
					int64(outBytes)*int64(op.gemmM)*int64(op.gemmN)
				tflops := float64(flops) / float64(opDurNs) / 1e3
				dramGBps := float64(gemmBytes) / float64(opDurNs)

				layerChildSpans = append(layerChildSpans, cudaotlp.Span{
					TraceID:  traceID,
					SpanID:   kernelSpanID,
					ParentID: layerSpanID,
					Name:     op.spanName,
					Start:    opStartNs,
					End:      opEndNs,
					Attrs: map[string]any{
						"span_kind":               cudaotlp.SpanKindKernel,
						"engine":                  "llama-infer",
						"phase":                   phase,
						"precision":               precision,
						"layer.index":             lg.layerIndex,
						"layer.section":           lg.section,
						"subsystem":               op.subsys,
						"kernel.category":         "cublaslt_gemm",
						"kernel.name":             op.kernelName,
						"kernel.op":               op.opName,
						"gemm.m":                  op.gemmM,
						"gemm.n":                  op.gemmN,
						"gemm.k":                  op.gemmK,
						"gemm.dtype":              gemmDtype,
						"gemm.flops":              flops,
						"gemm.bytes":              gemmBytes,
						"gemm.duration_ns":        int64(opDurNs),
						"gemm.achieved_tflops":    tflops,
						"gemm.achieved_dram_gbps": dramGBps,
						"start_tick":              int64(op.minStartTick),
						"end_tick":                int64(op.maxEndTick),
					},
				})
				continue
			}

			customKernelCount++
			totalCustomNs += opDurNs
			layerCustomNs += opDurNs

			singleTrace := &iket.Trace{
				Meta:              tr.Meta,
				StringTable:       tr.StringTable,
				LocationTable:     tr.LocationTable,
				XLib:              tr.XLib,
				TimerResolutionNs: tr.TimerResolutionNs,
				Launches: []iket.Launch{
					{
						KernelName: op.kernelName,
						GridDimX:   op.grid[0],
						GridDimY:   op.grid[1],
						GridDimZ:   op.grid[2],
						BlockDimX:  op.block[0],
						BlockDimY:  op.block[1],
						BlockDimZ:  op.block[2],
						Ranges:     op.ranges,
					},
				},
			}
			iketSpans, summaries, err := iket.TraceToOTLPSpans(
				traceID,
				kernelSpanID,
				singleTrace,
				cal,
				&iket.OTLPOptions{
					TickResolutionNs: tr.TimerResolutionNs,
					Engine:           "llama-infer",
					Concurrency:      1,
				},
			)
			if err != nil {
				return nil, nil, err
			}
			allSummaries = append(allSummaries, summaries...)

			var kernelMaxSkew int64
			for _, sum := range summaries {
				skew := int64(sum.WarpSkewNs)
				if skew > kernelMaxSkew {
					kernelMaxSkew = skew
				}
				if skew > layerMaxWarpSkewNs {
					layerMaxWarpSkewNs = skew
				}
				if skew > stepMaxWarpSkewNs {
					stepMaxWarpSkewNs = skew
				}
			}

			layerChildSpans = append(layerChildSpans, cudaotlp.Span{
				TraceID:  traceID,
				SpanID:   kernelSpanID,
				ParentID: layerSpanID,
				Name:     op.spanName,
				Start:    opStartNs,
				End:      opEndNs,
				Attrs: map[string]any{
					"span_kind":             cudaotlp.SpanKindKernel,
					"engine":                "llama-infer",
					"phase":                 phase,
					"precision":             precision,
					"layer.index":           lg.layerIndex,
					"layer.section":         lg.section,
					"subsystem":             op.subsys,
					"kernel.category":       "custom_cuda",
					"kernel.name":           op.kernelName,
					"kernel.op":             op.opName,
					"kernel.coarse_stage":   op.coarseStage,
					"grid_dim_x":            op.grid[0],
					"grid_dim_y":            op.grid[1],
					"grid_dim_z":            op.grid[2],
					"block_dim_x":           op.block[0],
					"block_dim_y":           op.block[1],
					"block_dim_z":           op.block[2],
					"iket.warp_ranges":      len(iketSpans),
					"iket.max_warp_skew_ns": kernelMaxSkew,
					"start_tick":            int64(op.minStartTick),
					"end_tick":              int64(op.maxEndTick),
				},
			})
			layerChildSpans = append(layerChildSpans, iketSpans...)
		}

		layerDurNs := max(layerEndNs-layerStartNs, 1)
		layerTFLOPS := float64(layerGEMMFlops) / float64(layerDurNs) / 1e3
		layerSpan := cudaotlp.Span{
			TraceID:  traceID,
			SpanID:   layerSpanID,
			ParentID: stepSpanID,
			Name:     lg.section,
			Start:    layerStartNs,
			End:      max(layerEndNs, layerStartNs+1),
			Attrs: map[string]any{
				"span_kind":                 cudaotlp.SpanKindLayer,
				"engine":                    "llama-infer",
				"phase":                     phase,
				"precision":                 precision,
				"layer.index":               lg.layerIndex,
				"layer.type":                lg.layerType,
				"layer.duration_ns":         int64(layerDurNs),
				"layer.custom_kernel_ns":    int64(layerCustomNs),
				"layer.gemm_ns":             int64(layerGEMMNs),
				"layer.attn_ns":             int64(layerAttnNs),
				"layer.mlp_ns":              int64(layerMLPNs),
				"layer.custom_kernel_share": float64(layerCustomNs) / float64(layerDurNs),
				"layer.gemm_share":          float64(layerGEMMNs) / float64(layerDurNs),
				"layer.max_warp_skew_ns":    layerMaxWarpSkewNs,
				"layer.gemm_flops":          layerGEMMFlops,
				"layer.achieved_tflops":     layerTFLOPS,
			},
		}
		bodySpans = append(bodySpans, layerSpan)
		bodySpans = append(bodySpans, layerChildSpans...)
	}

	stepDurNs := max(stepEndNs-stepStartNs, 1)
	stepSpanKind := cudaotlp.SpanKindStep
	stepSpanName := "llama_infer.step.decode"
	if phase == "prefill" {
		stepSpanKind = cudaotlp.SpanKindPrefill
		stepSpanName = "llama_infer.step.prefill"
	}
	stepSpan := cudaotlp.Span{
		TraceID:  traceID,
		SpanID:   stepSpanID,
		ParentID: sessionSpanID,
		Name:     stepSpanName,
		Start:    stepStartNs,
		End:      max(stepEndNs, stepStartNs+1),
		Attrs: map[string]any{
			"span_kind":                stepSpanKind,
			"engine":                   "llama-infer",
			"phase":                    phase,
			"precision":                precision,
			"step.index":               stepIdx,
			"batch_rows":               batchRows,
			"padded_rows":              sh.rows,
			"output_rows":              sh.outputs,
			"single_rows":              sh.singles,
			"tiled_prefill":            sh.tiles,
			"step.duration_ns":         int64(stepDurNs),
			"step.custom_kernel_ns":    int64(totalCustomNs),
			"step.gemm_ns":             int64(totalGEMMNs),
			"step.custom_kernel_share": float64(totalCustomNs) / float64(stepDurNs),
			"step.gemm_share":          float64(totalGEMMNs) / float64(stepDurNs),
			"step.gemm_flops":          totalGEMMFlops,
			"step.achieved_tflops":     float64(totalGEMMFlops) / float64(stepDurNs) / 1e3,
			"step.custom_kernel_count": customKernelCount,
			"step.gemm_count":          gemmCount,
			"step.max_warp_skew_ns":    stepMaxWarpSkewNs,
			"iket.locations":           len(tr.LocationTable),
		},
	}

	out := make([]cudaotlp.Span, 0, len(bodySpans)+2)
	if opts == nil || opts.EmitSessionSpan {
		out = append(out, s.buildSessionSpan(traceID, sessionSpanID, stepStartNs, stepEndNs, opts))
	}
	out = append(out, stepSpan)
	out = append(out, bodySpans...)
	return out, allSummaries, nil
}

func (s *serveStep) writeStepOTLPJSONL(
	w io.Writer,
	sh serveShape,
	tr *iket.Trace,
	opts *ServeStepOTLPOptions,
) ([]cudaotlp.Span, error) {
	spans, _, err := s.stepHierarchyToOTLP(sh, tr, opts)
	if err != nil {
		return nil, err
	}
	if err := cudaotlp.WriteSpansJSONL(w, spans); err != nil {
		return nil, err
	}
	return spans, nil
}

func (s *serveStep) writeStepOTLPTraces(
	w io.Writer,
	sh serveShape,
	tr *iket.Trace,
	opts *ServeStepOTLPOptions,
	encOpts *cudaotlp.EncodeOptions,
) ([]cudaotlp.Span, error) {
	spans, _, err := s.stepHierarchyToOTLP(sh, tr, opts)
	if err != nil {
		return nil, err
	}
	if err := cudaotlp.WriteTraces(w, spans, encOpts); err != nil {
		return nil, err
	}
	return spans, nil
}

func (s *serveStep) exportStepOTLP(sh serveShape, batchRows int) error {
	if s == nil || s.iket == nil || s.iket.otlpOut == "" {
		return nil
	}
	tr, err := s.drainIKET("llama_serve_step")
	if err != nil {
		return err
	}
	if s.iket.cal == nil {
		s.iket.cal = defaultStepCalibration(tr)
	}
	phase := "decode"
	if sh.tiles || batchRows > 1 {
		phase = "prefill"
	}
	emitSession := !s.iket.sessionEmitted
	opts := &ServeStepOTLPOptions{
		TraceID:         s.iket.traceID,
		SessionSpanID:   s.iket.sessionSpanID,
		EmitSessionSpan: emitSession,
		StepIndex:       s.iket.stepSeq,
		Phase:           phase,
		BatchRows:       batchRows,
		Calibration:     s.iket.cal,
	}
	s.iket.stepSeq++
	s.iket.sessionEmitted = true

	f, err := os.OpenFile(s.iket.otlpOut, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return err
	}
	defer f.Close()
	_, err = s.writeStepOTLPJSONL(f, sh, tr, opts)
	return err
}
