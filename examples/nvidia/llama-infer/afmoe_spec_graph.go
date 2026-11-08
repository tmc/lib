package main

import (
	"context"
	_ "embed"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cudagraph"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
	"github.com/tmc/lib/nvidia/x/safetensors"
)

//go:embed afmoe_spec_graph.cu
var afmoeSpecGraphCUDA string

// AfmoeSpecGraphCUDA returns the embedded CUDA C++ source for the whole-step
// speculative decode graph and zero-host-wait device control kernels.
func AfmoeSpecGraphCUDA() string {
	return afmoeSpecGraphCUDA
}

const (
	// AfmoeSpecDefaultVocabSize is the Trinity-Mini / AFMoE vocabulary size.
	AfmoeSpecDefaultVocabSize = 200192
	// AfmoeSpecDefaultHiddenSize is the Trinity-Mini / AFMoE hidden dimension.
	AfmoeSpecDefaultHiddenSize = 2048
	// AfmoeSpecTapLayers is the number of pre-norm hidden tap layers ([N-3..N-1])
	// concatenated for the D-Spark speculative drafter ([3 * HiddenSize]).
	AfmoeSpecTapLayers     = 3
	AfmoeSpecTapFirstLayer = 29
	AfmoeSpecTapLastLayer  = 31
	// AfmoeSpecInvalidLogitFaultBit is latched into d_sticky_fault[0] when an
	// argmax token ID is negative or out of vocabulary bounds.
	AfmoeSpecInvalidLogitFaultBit int32 = 8
)

// AfmoeSpecGraphKernels holds the resolved device function handles for the
// whole-step speculative decode and zero-host-wait control kernels in
// afmoe_spec_graph.cu.
type AfmoeSpecGraphKernels struct {
	ClearLayerFaults     driver.Function
	FaultLatchAt         driver.Function
	ArgmaxTokensF32      driver.Function
	ArgmaxTokensBF16     driver.Function
	SpecAcceptAndAdvance driver.Function
	SpecAcceptAt         driver.Function
}

// ResolveAfmoeSpecGraphKernels looks up all kernel functions defined in
// afmoe_spec_graph.cu using lookup.
func ResolveAfmoeSpecGraphKernels(lookup func(string) (driver.Function, error)) (AfmoeSpecGraphKernels, error) {
	if lookup == nil {
		return AfmoeSpecGraphKernels{}, errors.New("afmoe spec graph kernels: nil lookup callback")
	}
	var k AfmoeSpecGraphKernels
	for _, entry := range []struct {
		name string
		dst  *driver.Function
	}{
		{"afmoe_clear_layer_faults", &k.ClearLayerFaults},
		{"afmoe_device_fault_latch_at", &k.FaultLatchAt},
		{"afmoe_argmax_tokens_f32", &k.ArgmaxTokensF32},
		{"afmoe_device_argmax_bf16", &k.ArgmaxTokensBF16},
		{"afmoe_spec_accept_and_advance", &k.SpecAcceptAndAdvance},
		{"afmoe_device_spec_accept_at", &k.SpecAcceptAt},
	} {
		fn, err := lookup(entry.name)
		if err != nil {
			return AfmoeSpecGraphKernels{}, fmt.Errorf("lookup %s: %w", entry.name, err)
		}
		if fn == 0 {
			return AfmoeSpecGraphKernels{}, fmt.Errorf("lookup %s: zero function handle", entry.name)
		}
		*entry.dst = fn
	}
	return k, nil
}

// AfmoeWholeStepState holds the device buffers and shape metadata for a
// whole-step speculative (or greedy when DraftCount == 0) CUDA graph.
//
// StepMeta holds [step_token, pos] (or [step_token, pos, accepted_count,
// accepted_drafts] when length >= 4). StickyFault holds [sticky_mask] (or
// [sticky_mask, first_fault_moe_layer_plus_1, first_fault_code] when
// length >= 3). VerifyTaps has shape [DraftCount+1, 3*HiddenSize] representing
// the pre-norm hidden states of the 3 tap layers for each verify token, and
// ActiveTap has shape [3*HiddenSize] for the selected token's tap passed to
// the next D-Spark draft round.
type AfmoeWholeStepState struct {
	VocabSize        int
	HiddenSize       int
	DraftCount       int
	NumDenseLayers   int
	NumMoELayers     int
	MaxSeqLen        int
	MaxOutputTokens  int
	StepMeta         cudamem.Slice[int32]
	DraftTokens      cudamem.Slice[int32]
	VerifyLogitsF32  cudamem.Slice[float32]
	VerifyLogitsBF16 cudamem.Slice[uint16]
	TargetArgmax     cudamem.Slice[int32]
	VerifyTaps       cudamem.Slice[float32]
	ActiveTap        cudamem.Slice[float32]
	OutputTokens     cudamem.Slice[int32]
	OutputLen        cudamem.Slice[int32]
	LayerFaults      cudamem.Slice[int32]
	StickyFault      cudamem.Slice[int32]
	Halted           cudamem.Slice[int32]
	EOSTokens        cudamem.Slice[int32]
}

// VerifyTokens returns the number of tokens verified per graph replay
// (DraftCount + 1: the current step token plus DraftCount speculative drafts).
func (s *AfmoeWholeStepState) VerifyTokens() int {
	if s == nil {
		return 0
	}
	return s.DraftCount + 1
}

// TapWidth returns the number of float32 elements per token tap across the
// 3 D-Spark tap layers: 3 * HiddenSize.
func (s *AfmoeWholeStepState) TapWidth() int {
	if s == nil {
		return 0
	}
	return AfmoeSpecTapLayers * s.HiddenSize
}

// Validate checks dimensions, buffer lengths, device pointers, and memory
// disjointness for s.
func (s *AfmoeWholeStepState) Validate(useBF16Logits bool) error {
	if s == nil {
		return errors.New("afmoe whole-step state: nil state")
	}
	if s.VocabSize <= 0 || s.VocabSize > math.MaxInt32-255 {
		return fmt.Errorf("afmoe whole-step state: invalid vocab size %d", s.VocabSize)
	}
	if s.HiddenSize <= 0 || s.HiddenSize > math.MaxInt32/AfmoeSpecTapLayers {
		return fmt.Errorf("afmoe whole-step state: invalid hidden size %d", s.HiddenSize)
	}
	if s.DraftCount < 0 || s.DraftCount > 1024 {
		return fmt.Errorf("afmoe whole-step state: invalid draft count %d", s.DraftCount)
	}
	if s.NumDenseLayers < 0 || s.NumMoELayers <= 0 || s.NumMoELayers > 1024 {
		return fmt.Errorf("afmoe whole-step state: invalid layer counts dense=%d moe=%d", s.NumDenseLayers, s.NumMoELayers)
	}
	if s.MaxSeqLen <= 0 || s.MaxOutputTokens <= 0 {
		return fmt.Errorf("afmoe whole-step state: invalid maxSeqLen=%d or maxOutputTokens=%d", s.MaxSeqLen, s.MaxOutputTokens)
	}
	verifyToks := s.VerifyTokens()
	tapWidth := s.TapWidth()
	logitsLen := verifyToks * s.VocabSize
	tapsLen := verifyToks * tapWidth

	if s.StepMeta.Ptr() == 0 || (s.StepMeta.Len() != 2 && s.StepMeta.Len() != 4) {
		return fmt.Errorf("afmoe whole-step state: StepMeta len=%d, want 2 or 4", s.StepMeta.Len())
	}
	if s.DraftCount > 0 && (s.DraftTokens.Ptr() == 0 || s.DraftTokens.Len() != s.DraftCount) {
		return fmt.Errorf("afmoe whole-step state: DraftTokens len=%d, want %d", s.DraftTokens.Len(), s.DraftCount)
	}
	if useBF16Logits {
		if s.VerifyLogitsBF16.Ptr() == 0 || s.VerifyLogitsBF16.Len() != logitsLen {
			return fmt.Errorf("afmoe whole-step state: VerifyLogitsBF16 len=%d, want %d", s.VerifyLogitsBF16.Len(), logitsLen)
		}
	} else {
		if s.VerifyLogitsF32.Ptr() == 0 || s.VerifyLogitsF32.Len() != logitsLen {
			return fmt.Errorf("afmoe whole-step state: VerifyLogitsF32 len=%d, want %d", s.VerifyLogitsF32.Len(), logitsLen)
		}
	}
	if s.TargetArgmax.Ptr() == 0 || s.TargetArgmax.Len() != verifyToks {
		return fmt.Errorf("afmoe whole-step state: TargetArgmax len=%d, want %d", s.TargetArgmax.Len(), verifyToks)
	}
	if s.VerifyTaps.Ptr() == 0 || s.VerifyTaps.Len() != tapsLen {
		return fmt.Errorf("afmoe whole-step state: VerifyTaps len=%d, want %d", s.VerifyTaps.Len(), tapsLen)
	}
	if s.ActiveTap.Ptr() == 0 || s.ActiveTap.Len() != tapWidth {
		return fmt.Errorf("afmoe whole-step state: ActiveTap len=%d, want %d", s.ActiveTap.Len(), tapWidth)
	}
	if s.OutputTokens.Ptr() == 0 || s.OutputTokens.Len() != s.MaxOutputTokens {
		return fmt.Errorf("afmoe whole-step state: OutputTokens len=%d, want %d", s.OutputTokens.Len(), s.MaxOutputTokens)
	}
	if s.OutputLen.Ptr() == 0 || s.OutputLen.Len() != 1 {
		return fmt.Errorf("afmoe whole-step state: OutputLen len=%d, want 1", s.OutputLen.Len())
	}
	if s.LayerFaults.Ptr() == 0 || s.LayerFaults.Len() != s.NumMoELayers {
		return fmt.Errorf("afmoe whole-step state: LayerFaults len=%d, want %d", s.LayerFaults.Len(), s.NumMoELayers)
	}
	if s.StickyFault.Ptr() == 0 || (s.StickyFault.Len() != 1 && s.StickyFault.Len() != 3) {
		return fmt.Errorf("afmoe whole-step state: StickyFault len=%d, want 1 or 3", s.StickyFault.Len())
	}
	if s.Halted.Ptr() == 0 || s.Halted.Len() != 1 {
		return fmt.Errorf("afmoe whole-step state: Halted len=%d, want 1", s.Halted.Len())
	}

	var ranges []afmoeMemoryRange
	addRange := func(name string, ptr driver.DevicePtr, bytes uintptr) error {
		r, err := afmoeMemory(name, ptr, bytes)
		if err != nil {
			return err
		}
		ranges = append(ranges, r)
		return nil
	}
	if err := addRange("step_meta", s.StepMeta.Ptr(), uintptr(s.StepMeta.Len()*4)); err != nil {
		return err
	}
	if s.DraftCount > 0 {
		if err := addRange("draft_tokens", s.DraftTokens.Ptr(), uintptr(s.DraftTokens.Len()*4)); err != nil {
			return err
		}
	}
	if useBF16Logits {
		if err := addRange("verify_logits_bf16", s.VerifyLogitsBF16.Ptr(), uintptr(s.VerifyLogitsBF16.Len()*2)); err != nil {
			return err
		}
	} else {
		if err := addRange("verify_logits_f32", s.VerifyLogitsF32.Ptr(), uintptr(s.VerifyLogitsF32.Len()*4)); err != nil {
			return err
		}
	}
	for _, item := range []struct {
		name  string
		ptr   driver.DevicePtr
		bytes uintptr
	}{
		{"target_argmax", s.TargetArgmax.Ptr(), uintptr(s.TargetArgmax.Len() * 4)},
		{"verify_taps", s.VerifyTaps.Ptr(), uintptr(s.VerifyTaps.Len() * 4)},
		{"active_tap", s.ActiveTap.Ptr(), uintptr(s.ActiveTap.Len() * 4)},
		{"output_tokens", s.OutputTokens.Ptr(), uintptr(s.OutputTokens.Len() * 4)},
		{"output_len", s.OutputLen.Ptr(), uintptr(s.OutputLen.Len() * 4)},
		{"layer_faults", s.LayerFaults.Ptr(), uintptr(s.LayerFaults.Len() * 4)},
		{"sticky_fault", s.StickyFault.Ptr(), uintptr(s.StickyFault.Len() * 4)},
		{"halted", s.Halted.Ptr(), uintptr(s.Halted.Len() * 4)},
	} {
		if err := addRange(item.name, item.ptr, item.bytes); err != nil {
			return err
		}
	}
	if s.EOSTokens.Len() > 0 {
		if s.EOSTokens.Ptr() == 0 {
			return errors.New("afmoe whole-step state: EOSTokens has positive length with zero pointer")
		}
		if err := addRange("eos_tokens", s.EOSTokens.Ptr(), uintptr(s.EOSTokens.Len()*4)); err != nil {
			return err
		}
	}
	return afmoeDisjointMemory(ranges)
}

// AfmoeWholeStepGraphBuilder constructs and emits the whole-step speculative
// decode CUDA graph covering:
//  1. On-device per-layer MoE fault clearing (afmoe_clear_layer_faults)
//  2. Optional D-Spark draft generation stage (DraftStage)
//  3. Optional target model verification stage (VerifyStage)
//  4. On-device parallel deterministic ArgMax over (K+1) x VocabSize logits
//     (afmoe_argmax_tokens_f32 or afmoe_device_argmax_bf16)
//  5. Optional standalone fault latch node (afmoe_device_fault_latch_at)
//  6. Single-CTA speculative accept/reject, sticky fault latching, EOS check,
//     output tape commit, d_step_meta advance, and D-Spark tap selection
//     (afmoe_spec_accept_and_advance).
type AfmoeWholeStepGraphBuilder struct {
	Kernels                AfmoeSpecGraphKernels
	State                  *AfmoeWholeStepState
	UseBF16Logits          bool
	EmitSeparateFaultLatch bool
	UseSpecAcceptAtAlias   bool
	DraftStage             func(emit afmoeKernelEmitter) error
	VerifyStage            func(emit afmoeKernelEmitter) error
}

// EmitClearLayerFaults emits the afmoe_clear_layer_faults kernel node.
func (b *AfmoeWholeStepGraphBuilder) EmitClearLayerFaults(emit afmoeKernelEmitter) error {
	if b == nil || b.State == nil || emit == nil {
		return errors.New("afmoe spec graph: nil builder, state, or emitter")
	}
	if b.Kernels.ClearLayerFaults == 0 {
		return errors.New("afmoe spec graph: missing afmoe_clear_layer_faults kernel")
	}
	n := b.State.NumMoELayers
	if n <= 0 || b.State.LayerFaults.Ptr() == 0 || b.State.LayerFaults.Len() != n {
		return errors.New("afmoe spec graph: invalid LayerFaults slice")
	}
	grid := uint32((n + 255) / 256)
	return emit(
		cudalaunch.Kernel(b.Kernels.ClearLayerFaults).Grid(grid, 1, 1).Block(256, 1, 1),
		b.State.LayerFaults, int32(n),
	)
}

// EmitArgmax emits the parallel deterministic ArgMax kernel over all
// (DraftCount + 1) x VocabSize verification logits.
func (b *AfmoeWholeStepGraphBuilder) EmitArgmax(emit afmoeKernelEmitter) error {
	if b == nil || b.State == nil || emit == nil {
		return errors.New("afmoe spec graph: nil builder, state, or emitter")
	}
	s := b.State
	numTokens := s.VerifyTokens()
	if numTokens <= 0 || s.VocabSize <= 0 || s.TargetArgmax.Ptr() == 0 || s.TargetArgmax.Len() != numTokens {
		return errors.New("afmoe spec graph: invalid argmax dimensions or TargetArgmax slice")
	}
	if b.UseBF16Logits {
		if b.Kernels.ArgmaxTokensBF16 == 0 {
			return errors.New("afmoe spec graph: missing afmoe_device_argmax_bf16 kernel")
		}
		if s.VerifyLogitsBF16.Ptr() == 0 || s.VerifyLogitsBF16.Len() != numTokens*s.VocabSize {
			return errors.New("afmoe spec graph: invalid VerifyLogitsBF16 slice")
		}
		return emit(
			cudalaunch.Kernel(b.Kernels.ArgmaxTokensBF16).Grid(uint32(numTokens), 1, 1).Block(256, 1, 1),
			s.VerifyLogitsBF16, s.TargetArgmax, int32(numTokens), int32(s.VocabSize),
		)
	}
	if b.Kernels.ArgmaxTokensF32 == 0 {
		return errors.New("afmoe spec graph: missing afmoe_argmax_tokens_f32 kernel")
	}
	if s.VerifyLogitsF32.Ptr() == 0 || s.VerifyLogitsF32.Len() != numTokens*s.VocabSize {
		return errors.New("afmoe spec graph: invalid VerifyLogitsF32 slice")
	}
	return emit(
		cudalaunch.Kernel(b.Kernels.ArgmaxTokensF32).Grid(uint32(numTokens), 1, 1).Block(256, 1, 1),
		s.VerifyLogitsF32, s.TargetArgmax, int32(numTokens), int32(s.VocabSize),
	)
}

// EmitFaultLatch emits the standalone afmoe_device_fault_latch_at kernel node.
func (b *AfmoeWholeStepGraphBuilder) EmitFaultLatch(emit afmoeKernelEmitter) error {
	if b == nil || b.State == nil || emit == nil {
		return errors.New("afmoe spec graph: nil builder, state, or emitter")
	}
	if b.Kernels.FaultLatchAt == 0 {
		return errors.New("afmoe spec graph: missing afmoe_device_fault_latch_at kernel")
	}
	s := b.State
	if s.LayerFaults.Ptr() == 0 || s.StickyFault.Ptr() == 0 {
		return errors.New("afmoe spec graph: missing LayerFaults or StickyFault slice")
	}
	return emit(
		cudalaunch.Kernel(b.Kernels.FaultLatchAt).Grid(1, 1, 1).Block(256, 1, 1),
		s.LayerFaults, int32(s.NumMoELayers), s.StickyFault, int32(s.StickyFault.Len()), int32(0),
	)
}

// EmitSpecAccept emits the single-CTA afmoe_spec_accept_and_advance (or
// afmoe_device_spec_accept_at) kernel node.
func (b *AfmoeWholeStepGraphBuilder) EmitSpecAccept(emit afmoeKernelEmitter) error {
	if b == nil || b.State == nil || emit == nil {
		return errors.New("afmoe spec graph: nil builder, state, or emitter")
	}
	fn := b.Kernels.SpecAcceptAndAdvance
	if b.UseSpecAcceptAtAlias {
		fn = b.Kernels.SpecAcceptAt
	}
	if fn == 0 {
		return errors.New("afmoe spec graph: missing spec accept kernel")
	}
	s := b.State
	return emit(
		cudalaunch.Kernel(fn).Grid(1, 1, 1).Block(256, 1, 1),
		s.DraftTokens,
		s.TargetArgmax,
		int32(s.DraftCount),
		int32(s.VocabSize),
		s.VerifyTaps,
		s.ActiveTap,
		int32(s.HiddenSize),
		s.LayerFaults,
		int32(s.NumMoELayers),
		s.StickyFault,
		int32(s.StickyFault.Len()),
		s.Halted,
		s.EOSTokens,
		int32(s.EOSTokens.Len()),
		s.StepMeta,
		int32(s.StepMeta.Len()),
		int32(s.MaxSeqLen),
		s.OutputTokens,
		s.OutputLen,
		int32(s.MaxOutputTokens),
	)
}

// EmitWholeStep validates the state and emits the complete whole-step
// speculative decode sequence into emit.
func (b *AfmoeWholeStepGraphBuilder) EmitWholeStep(emit afmoeKernelEmitter) error {
	if b == nil || b.State == nil || emit == nil {
		return errors.New("afmoe spec graph: nil builder, state, or emitter")
	}
	if err := b.State.Validate(b.UseBF16Logits); err != nil {
		return err
	}
	if err := b.EmitClearLayerFaults(emit); err != nil {
		return fmt.Errorf("emit clear layer faults: %w", err)
	}
	if b.DraftStage != nil && b.State.DraftCount > 0 {
		if err := b.DraftStage(emit); err != nil {
			return fmt.Errorf("emit draft stage: %w", err)
		}
	}
	if b.VerifyStage != nil {
		if err := b.VerifyStage(emit); err != nil {
			return fmt.Errorf("emit verify stage: %w", err)
		}
	}
	if err := b.EmitArgmax(emit); err != nil {
		return fmt.Errorf("emit argmax: %w", err)
	}
	if b.EmitSeparateFaultLatch {
		if err := b.EmitFaultLatch(emit); err != nil {
			return fmt.Errorf("emit fault latch: %w", err)
		}
	}
	if err := b.EmitSpecAccept(emit); err != nil {
		return fmt.Errorf("emit spec accept: %w", err)
	}
	return nil
}

// AfmoeEpochResult holds the host-visible state read once at the end of a
// multi-step zero-host-wait epoch.
type AfmoeEpochResult struct {
	OutputTokens    []int32
	OutputLen       int
	StepMeta        [4]int32
	ActiveTap       []float32
	StickyFault     [3]int32
	Halted          bool
	StepsLaunched   int
	HostSyncCount   int
	PerStepAccepted []int
}

// StepToken returns the next step input token ID committed at the end of the epoch.
func (r AfmoeEpochResult) StepToken() int32 { return r.StepMeta[0] }

// Pos returns the KV cache position frontier committed at the end of the epoch.
func (r AfmoeEpochResult) Pos() int { return int(r.StepMeta[1]) }

// LastAcceptedCount returns the number of emitted tokens in the last active step.
func (r AfmoeEpochResult) LastAcceptedCount() int { return int(r.StepMeta[2]) }

// LastAcceptedDrafts returns the number of accepted draft tokens in the last active step.
func (r AfmoeEpochResult) LastAcceptedDrafts() int { return int(r.StepMeta[3]) }

// AfmoeWholeStepGraph is an instantiated whole-step CUDA graph for zero-host-wait
// multi-step speculative or greedy decoding.
type AfmoeWholeStepGraph struct {
	graph       *cudagraph.Graph
	exec        *cudagraph.Exec
	state       *AfmoeWholeStepState
	nodeCount   int
	stepFns     []driver.Function
	launchStep  func(stream *cuda.Stream) error
	syncEpoch   func(stream *cuda.Stream) error
	readOutcome func() (AfmoeEpochResult, error)
	destroyExec func(e *cudagraph.Exec) error
	destroyGr   func(g *cudagraph.Graph) error
}

// NodeCount returns the number of kernel nodes captured in the whole-step graph.
func (g *AfmoeWholeStepGraph) NodeCount() int {
	if g == nil {
		return 0
	}
	return g.nodeCount
}

// StepFunctions returns a copy of the ordered kernel functions in the graph.
func (g *AfmoeWholeStepGraph) StepFunctions() []driver.Function {
	if g == nil {
		return nil
	}
	return slices.Clone(g.stepFns)
}

// BuildWholeStepGraph constructs and instantiates an AfmoeWholeStepGraph on dev.
func (b *AfmoeWholeStepGraphBuilder) BuildWholeStepGraph(dev *cuda.Device) (*AfmoeWholeStepGraph, error) {
	if dev == nil {
		return nil, errors.New("afmoe whole-step graph: nil device")
	}
	return b.BuildWholeStepGraphWith(
		func() (*cudagraph.Graph, error) { return cudagraph.New(dev) },
		func(g *cudagraph.Graph, l *cudalaunch.Launcher, args []any, deps ...*cudagraph.Node) (*cudagraph.Node, error) {
			return g.AddLauncher(l, args, deps...)
		},
		(*cudagraph.Graph).Instantiate,
		func(e *cudagraph.Exec, stream *cuda.Stream) error { return e.Launch(stream) },
		func(stream *cuda.Stream) error {
			if stream != nil {
				return stream.Synchronize(context.Background())
			}
			return driver.CtxSynchronize()
		},
		nil,
		func(e *cudagraph.Exec) error { return e.Destroy() },
		func(g *cudagraph.Graph) error { return g.Destroy() },
	)
}

// BuildWholeStepGraphWith constructs and instantiates an AfmoeWholeStepGraph
// using caller-supplied graph construction, launch, sync, and readout callbacks.
func (b *AfmoeWholeStepGraphBuilder) BuildWholeStepGraphWith(
	newGraph func() (*cudagraph.Graph, error),
	addNode func(g *cudagraph.Graph, l *cudalaunch.Launcher, args []any, deps ...*cudagraph.Node) (*cudagraph.Node, error),
	instantiate func(g *cudagraph.Graph) (*cudagraph.Exec, error),
	launchExec func(e *cudagraph.Exec, stream *cuda.Stream) error,
	syncEpoch func(stream *cuda.Stream) error,
	readOutcome func() (AfmoeEpochResult, error),
	destroyExec func(e *cudagraph.Exec) error,
	destroyGr func(g *cudagraph.Graph) error,
) (res *AfmoeWholeStepGraph, err error) {
	if b == nil || b.State == nil {
		return nil, errors.New("afmoe whole-step graph: nil builder or state")
	}
	if newGraph == nil || addNode == nil || instantiate == nil || launchExec == nil || syncEpoch == nil || destroyExec == nil || destroyGr == nil {
		return nil, errors.New("afmoe whole-step graph: missing graph callback")
	}
	rawGraph, err := newGraph()
	if err != nil {
		return nil, fmt.Errorf("create afmoe whole-step graph: %w", err)
	}
	wg := &AfmoeWholeStepGraph{
		graph:       rawGraph,
		state:       b.State,
		syncEpoch:   syncEpoch,
		readOutcome: readOutcome,
		destroyExec: destroyExec,
		destroyGr:   destroyGr,
	}
	defer func() {
		if err != nil {
			if cerr := wg.Close(); cerr != nil {
				err = errors.Join(err, cerr)
				res = wg
			}
		}
	}()

	var prev []*cudagraph.Node
	if err = b.EmitWholeStep(func(l *cudalaunch.Launcher, args ...any) error {
		desc, derr := l.Describe()
		if derr != nil {
			return derr
		}
		node, nerr := addNode(rawGraph, l, args, prev...)
		if nerr != nil {
			return nerr
		}
		prev = []*cudagraph.Node{node}
		wg.nodeCount++
		wg.stepFns = append(wg.stepFns, desc.Function)
		return nil
	}); err != nil {
		return nil, fmt.Errorf("populate afmoe whole-step graph: %w", err)
	}

	exec, err := instantiate(rawGraph)
	if err != nil {
		return nil, fmt.Errorf("instantiate afmoe whole-step graph: %w", err)
	}
	wg.exec = exec
	wg.launchStep = func(stream *cuda.Stream) error {
		return launchExec(wg.exec, stream)
	}
	if wg.readOutcome == nil {
		wg.readOutcome = wg.readDeviceState
	}
	return wg, nil
}

func (g *AfmoeWholeStepGraph) readDeviceState() (AfmoeEpochResult, error) {
	s := g.state
	if s == nil {
		return AfmoeEpochResult{}, errors.New("afmoe whole-step graph: nil state")
	}
	var out AfmoeEpochResult
	stickyHost := make([]int32, s.StickyFault.Len())
	if err := s.StickyFault.CopyToHost(stickyHost); err != nil {
		return out, fmt.Errorf("read sticky fault: %w", err)
	}
	for i := 0; i < len(stickyHost) && i < len(out.StickyFault); i++ {
		out.StickyFault[i] = stickyHost[i]
	}
	var haltedHost [1]int32
	if err := s.Halted.CopyToHost(haltedHost[:]); err != nil {
		return out, fmt.Errorf("read halted flag: %w", err)
	}
	out.Halted = haltedHost[0] != 0

	metaHost := make([]int32, s.StepMeta.Len())
	if err := s.StepMeta.CopyToHost(metaHost); err != nil {
		return out, fmt.Errorf("read step meta: %w", err)
	}
	for i := 0; i < len(metaHost) && i < len(out.StepMeta); i++ {
		out.StepMeta[i] = metaHost[i]
	}

	var outLenHost [1]int32
	if err := s.OutputLen.CopyToHost(outLenHost[:]); err != nil {
		return out, fmt.Errorf("read output len: %w", err)
	}
	if outLenHost[0] < 0 || int(outLenHost[0]) > s.MaxOutputTokens {
		return out, fmt.Errorf("afmoe whole-step graph: invalid device output length %d", outLenHost[0])
	}
	out.OutputLen = int(outLenHost[0])
	if out.OutputLen > 0 {
		out.OutputTokens = make([]int32, out.OutputLen)
		if err := s.OutputTokens.Slice(0, out.OutputLen).CopyToHost(out.OutputTokens); err != nil {
			return out, fmt.Errorf("read output tokens: %w", err)
		}
	}
	out.ActiveTap = make([]float32, s.TapWidth())
	if err := s.ActiveTap.CopyToHost(out.ActiveTap); err != nil {
		return out, fmt.Errorf("read active tap: %w", err)
	}
	return out, nil
}

// Close destroys the instantiated graph executable and underlying CUDA graph,
// retaining either handle if its destruction fails so the caller can retry.
func (g *AfmoeWholeStepGraph) Close() error {
	if g == nil {
		return nil
	}
	var err error
	if g.exec != nil && g.destroyExec != nil {
		if eerr := g.destroyExec(g.exec); eerr != nil {
			err = errors.Join(err, fmt.Errorf("destroy afmoe whole-step graph exec: %w", eerr))
		} else {
			g.exec = nil
		}
	}
	if g.graph != nil && g.destroyGr != nil {
		if gerr := g.destroyGr(g.graph); gerr != nil {
			err = errors.Join(err, fmt.Errorf("destroy afmoe whole-step graph: %w", gerr))
		} else {
			g.graph = nil
		}
	}
	return err
}

func formatAfmoeStickyFaultError(sticky [3]int32, numDenseLayers, numMoELayers int) error {
	if sticky[0] == 0 {
		return nil
	}
	if sticky[1] > 0 && int(sticky[1])-1 < numMoELayers && sticky[2] != 0 {
		words := make([]int32, numMoELayers)
		words[int(sticky[1])-1] = sticky[2]
		return afmoeLayerFault(words, numDenseLayers)
	}
	if sticky[0]&AfmoeSpecInvalidLogitFaultBit != 0 {
		return fmt.Errorf("afmoe whole-step graph: device argmax invalid or non-finite logit fault %d", sticky[0])
	}
	return fmt.Errorf("afmoe layer %d: moe device fault %d", numDenseLayers, sticky[0])
}

// RunAfmoeZeroWaitEpoch replays g back-to-back steps times on stream without
// per-step host synchronization or D2H copies, synchronizes once at the end of
// the epoch, and reads the final output tokens, step metadata, active tap, and
// sticky fault state.
func RunAfmoeZeroWaitEpoch(g *AfmoeWholeStepGraph, stream *cuda.Stream, steps int) (AfmoeEpochResult, error) {
	if g == nil || g.launchStep == nil || g.syncEpoch == nil || g.readOutcome == nil {
		return AfmoeEpochResult{}, errors.New("afmoe zero-wait epoch: graph unavailable")
	}
	if steps < 1 {
		return AfmoeEpochResult{}, fmt.Errorf("afmoe zero-wait epoch: steps %d must be >= 1", steps)
	}
	for step := 0; step < steps; step++ {
		if err := g.launchStep(stream); err != nil {
			if waitErr := g.syncEpoch(stream); waitErr != nil {
				err = errors.Join(err, waitErr)
			}
			return AfmoeEpochResult{StepsLaunched: step}, fmt.Errorf("launch whole-step graph at step %d: %w", step, err)
		}
	}
	if err := g.syncEpoch(stream); err != nil {
		return AfmoeEpochResult{StepsLaunched: steps}, fmt.Errorf("synchronize whole-step epoch: %w", err)
	}
	res, err := g.readOutcome()
	if err != nil {
		return res, err
	}
	res.StepsLaunched = steps
	res.HostSyncCount = 1

	denseLayers, moeLayers, vocabSize := 2, 30, AfmoeSpecDefaultVocabSize
	if g.state != nil {
		denseLayers = g.state.NumDenseLayers
		moeLayers = g.state.NumMoELayers
		if g.state.VocabSize > 0 {
			vocabSize = g.state.VocabSize
		}
	}
	if ferr := formatAfmoeStickyFaultError(res.StickyFault, denseLayers, moeLayers); ferr != nil {
		return res, ferr
	}
	for i, tok := range res.OutputTokens {
		if tok < 0 || int(tok) >= vocabSize {
			return res, fmt.Errorf("afmoe zero-wait epoch: emitted invalid token ID %d at index %d", tok, i)
		}
	}
	return res, nil
}

// AfmoeArgmaxRowF32 computes the deterministic CPU reference ArgMax over a
// single row of FP32 logits, breaking ties by lowest vocabulary index and
// returning -1 if the slice is empty or contains any non-finite value.
func AfmoeArgmaxRowF32(logits []float32) int32 {
	if len(logits) == 0 {
		return -1
	}
	bestVal := float32(math.Inf(-1))
	bestIdx := len(logits)
	bad := false
	for i, v := range logits {
		if !afmoeFinite(v) {
			bad = true
		}
		if v > bestVal || (v == bestVal && i < bestIdx) {
			bestVal = v
			bestIdx = i
		}
	}
	if bad || bestIdx >= len(logits) {
		return -1
	}
	return int32(bestIdx)
}

// AfmoeArgmaxTokensCPU computes the deterministic ArgMax over numTokens rows of
// vocabSize FP32 logits, matching afmoe_argmax_tokens_f32 bit-for-bit.
func AfmoeArgmaxTokensCPU(logits []float32, numTokens, vocabSize int) ([]int32, error) {
	if numTokens <= 0 || vocabSize <= 0 || len(logits) != numTokens*vocabSize {
		return nil, fmt.Errorf("afmoe argmax tokens cpu: invalid shape (%d, %d) for %d logits", numTokens, vocabSize, len(logits))
	}
	out := make([]int32, numTokens)
	for t := 0; t < numTokens; t++ {
		out[t] = AfmoeArgmaxRowF32(logits[t*vocabSize : (t+1)*vocabSize])
	}
	return out, nil
}

// AfmoeArgmaxTokensBF16CPU computes the deterministic ArgMax over numTokens
// rows of vocabSize BF16 logits (encoded as uint16), matching
// afmoe_device_argmax_bf16 bit-for-bit.
func AfmoeArgmaxTokensBF16CPU(logitsBF16 []uint16, numTokens, vocabSize int) ([]int32, error) {
	if numTokens <= 0 || vocabSize <= 0 || len(logitsBF16) != numTokens*vocabSize {
		return nil, fmt.Errorf("afmoe argmax tokens bf16 cpu: invalid shape (%d, %d) for %d logits", numTokens, vocabSize, len(logitsBF16))
	}
	out := make([]int32, numTokens)
	row := make([]float32, vocabSize)
	for t := 0; t < numTokens; t++ {
		src := logitsBF16[t*vocabSize : (t+1)*vocabSize]
		for i, u := range src {
			row[i] = safetensors.BFloat16ToFloat32(u)
		}
		out[t] = AfmoeArgmaxRowF32(row)
	}
	return out, nil
}

// AfmoeSpecStepInput supplies the inputs and verification outputs for one step
// in SimulateAfmoeWholeStepSpecLoop or SimulateAfmoeEagerSpecLoop.
//
// Target predictions may be supplied as full FP32 logits (VerifyLogitsF32 of
// length (K+1)*VocabSize), full BF16 logits (VerifyLogitsBF16 of length
// (K+1)*VocabSize), or pre-reduced argmax token IDs (TargetArgmax of length K+1).
type AfmoeSpecStepInput struct {
	DraftTokens      []int32
	VerifyLogitsF32  []float32
	VerifyLogitsBF16 []uint16
	TargetArgmax     []int32
	VerifyTaps       []float32
	LayerFaults      []int32
}

// AfmoeSpecLoopSimConfig configures the CPU behavioral twin and eager reference
// loop for whole-step speculative decoding.
type AfmoeSpecLoopSimConfig struct {
	VocabSize        int
	HiddenSize       int
	DraftCount       int
	NumDenseLayers   int
	NumMoELayers     int
	MaxSeqLen        int
	MaxOutputTokens  int
	InitialStepToken int32
	InitialPos       int
	InitialActiveTap []float32
	EOSTokens        []int32
}

func (c *AfmoeSpecLoopSimConfig) withDefaults() AfmoeSpecLoopSimConfig {
	cfg := *c
	if cfg.VocabSize <= 0 {
		cfg.VocabSize = AfmoeSpecDefaultVocabSize
	}
	if cfg.HiddenSize <= 0 {
		cfg.HiddenSize = AfmoeSpecDefaultHiddenSize
	}
	if cfg.NumDenseLayers <= 0 {
		cfg.NumDenseLayers = 2
	}
	if cfg.NumMoELayers <= 0 {
		cfg.NumMoELayers = 30
	}
	if cfg.MaxSeqLen <= 0 {
		cfg.MaxSeqLen = 4096
	}
	if cfg.MaxOutputTokens <= 0 {
		cfg.MaxOutputTokens = 1024
	}
	return cfg
}

func resolveStepTargetArgmax(step AfmoeSpecStepInput, verifyTokens, vocabSize int) ([]int32, error) {
	switch {
	case len(step.VerifyLogitsF32) > 0:
		return AfmoeArgmaxTokensCPU(step.VerifyLogitsF32, verifyTokens, vocabSize)
	case len(step.VerifyLogitsBF16) > 0:
		return AfmoeArgmaxTokensBF16CPU(step.VerifyLogitsBF16, verifyTokens, vocabSize)
	case len(step.TargetArgmax) == verifyTokens:
		return slices.Clone(step.TargetArgmax), nil
	default:
		return nil, fmt.Errorf("afmoe spec step: require VerifyLogitsF32, VerifyLogitsBF16, or TargetArgmax of %d tokens", verifyTokens)
	}
}

// afmoeDeviceStepTwin holds the simulated device memory for the zero-host-wait
// whole-step CUDA graph behavioral twin.
type afmoeDeviceStepTwin struct {
	cfg             AfmoeSpecLoopSimConfig
	steps           []AfmoeSpecStepInput
	cursor          int
	stepMeta        [4]int32
	activeTap       []float32
	outputTokens    []int32
	outputLen       int
	layerFaults     []int32
	stickyFault     [3]int32
	halted          bool
	perStepAccepted []int
}

func newAfmoeDeviceStepTwin(cfg AfmoeSpecLoopSimConfig, steps []AfmoeSpecStepInput) (*afmoeDeviceStepTwin, error) {
	cfg = cfg.withDefaults()
	if cfg.DraftCount < 0 {
		return nil, fmt.Errorf("afmoe spec twin: negative DraftCount %d", cfg.DraftCount)
	}
	tapWidth := AfmoeSpecTapLayers * cfg.HiddenSize
	activeTap := make([]float32, tapWidth)
	if len(cfg.InitialActiveTap) > 0 {
		if len(cfg.InitialActiveTap) != tapWidth {
			return nil, fmt.Errorf("afmoe spec twin: InitialActiveTap len=%d, want %d", len(cfg.InitialActiveTap), tapWidth)
		}
		copy(activeTap, cfg.InitialActiveTap)
	}
	return &afmoeDeviceStepTwin{
		cfg:          cfg,
		steps:        steps,
		stepMeta:     [4]int32{cfg.InitialStepToken, int32(cfg.InitialPos), 0, 0},
		activeTap:    activeTap,
		outputTokens: make([]int32, cfg.MaxOutputTokens),
		layerFaults:  make([]int32, cfg.NumMoELayers),
	}, nil
}

func (d *afmoeDeviceStepTwin) replayOneStep() error {
	if d.cursor >= len(d.steps) {
		return fmt.Errorf("afmoe spec twin: step %d exceeds %d configured steps", d.cursor, len(d.steps))
	}
	step := d.steps[d.cursor]
	d.cursor++

	// 1. afmoe_clear_layer_faults: clear d_layer_faults at start of graph replay
	// while preserving d_sticky_fault.
	clear(d.layerFaults)
	for i := 0; i < len(step.LayerFaults) && i < len(d.layerFaults); i++ {
		d.layerFaults[i] = step.LayerFaults[i]
	}

	// 2. afmoe_argmax_tokens_f32 / afmoe_device_argmax_bf16: compute target_argmax[0..K].
	verifyTokens := d.cfg.DraftCount + 1
	targets, err := resolveStepTargetArgmax(step, verifyTokens, d.cfg.VocabSize)
	if err != nil {
		return err
	}

	// 3. afmoe_spec_accept_and_advance:
	// 3a. Latch any non-zero fault in d_layer_faults into d_sticky_fault.
	var blockFaultOr int32
	firstLayer := len(d.layerFaults)
	for i, w := range d.layerFaults {
		if w != 0 {
			blockFaultOr |= w
			if i < firstLayer {
				firstLayer = i
			}
		}
	}
	if blockFaultOr != 0 {
		prev := d.stickyFault[0]
		d.stickyFault[0] |= blockFaultOr
		if prev == 0 && d.stickyFault[1] == 0 && firstLayer < len(d.layerFaults) {
			d.stickyFault[1] = int32(firstLayer + 1)
			d.stickyFault[2] = d.layerFaults[firstLayer]
		}
	}

	// 3b. If d_sticky_fault != 0 or d_halted != 0, abort token emission.
	if d.stickyFault[0] != 0 || d.halted {
		d.stepMeta[2] = 0
		d.stepMeta[3] = 0
		d.perStepAccepted = append(d.perStepAccepted, 0)
		return nil
	}

	// 3c. Compare draft_tokens[0..K-1] against target_argmax[0..K-1].
	m := d.cfg.DraftCount
	abort := false
	for i := 0; i < d.cfg.DraftCount; i++ {
		targetTok := targets[i]
		if targetTok < 0 || int(targetTok) >= d.cfg.VocabSize {
			d.stickyFault[0] |= AfmoeSpecInvalidLogitFaultBit
			abort = true
			break
		}
		var draftTok int32 = -1
		if i < len(step.DraftTokens) {
			draftTok = step.DraftTokens[i]
		}
		if targetTok != draftTok {
			m = i
			break
		}
	}
	if !abort {
		bonusTok := targets[m]
		if bonusTok < 0 || int(bonusTok) >= d.cfg.VocabSize {
			d.stickyFault[0] |= AfmoeSpecInvalidLogitFaultBit
			abort = true
		}
	}
	if abort {
		d.stepMeta[2] = 0
		d.stepMeta[3] = 0
		d.perStepAccepted = append(d.perStepAccepted, 0)
		return nil
	}

	oldPos := int(d.stepMeta[1])
	remOut := d.cfg.MaxOutputTokens - d.outputLen
	remSeq := d.cfg.MaxSeqLen - oldPos
	if oldPos < 0 || d.outputLen < 0 || remOut <= 0 || remSeq <= 0 {
		d.halted = true
		d.stepMeta[2] = 0
		d.stepMeta[3] = 0
		d.perStepAccepted = append(d.perStepAccepted, 0)
		return nil
	}
	maxEmit := min(remOut, remSeq)
	haltAfter := false
	if m+1 >= maxEmit {
		if m+1 > maxEmit {
			m = maxEmit - 1
		}
		haltAfter = true
	}
	if len(d.cfg.EOSTokens) > 0 {
		for j := 0; j <= m; j++ {
			if slices.Contains(d.cfg.EOSTokens, targets[j]) {
				m = j
				haltAfter = true
				break
			}
		}
	}

	emitted := m + 1
	for j := 0; j < emitted; j++ {
		d.outputTokens[d.outputLen+j] = targets[j]
	}
	d.outputLen += emitted
	d.stepMeta[0] = targets[m]
	d.stepMeta[1] = int32(oldPos + emitted)
	d.stepMeta[2] = int32(emitted)
	d.stepMeta[3] = int32(m)
	if haltAfter {
		d.halted = true
	}
	d.perStepAccepted = append(d.perStepAccepted, emitted)

	// 3d. Select row m of d_verify_taps[K+1, 3*H] into d_active_tap[3*H].
	tapWidth := AfmoeSpecTapLayers * d.cfg.HiddenSize
	if len(step.VerifyTaps) >= (m+1)*tapWidth {
		copy(d.activeTap, step.VerifyTaps[m*tapWidth:(m+1)*tapWidth])
	}
	return nil
}

func (d *afmoeDeviceStepTwin) snapshot() AfmoeEpochResult {
	return AfmoeEpochResult{
		OutputTokens:    slices.Clone(d.outputTokens[:d.outputLen]),
		OutputLen:       d.outputLen,
		StepMeta:        d.stepMeta,
		ActiveTap:       slices.Clone(d.activeTap),
		StickyFault:     d.stickyFault,
		Halted:          d.halted,
		PerStepAccepted: slices.Clone(d.perStepAccepted),
	}
}

// NewAfmoeSimulatedWholeStepGraph constructs an AfmoeWholeStepGraph backed by
// the on-device behavioral twin so RunAfmoeZeroWaitEpoch can execute multi-step
// zero-host-wait epochs deterministically in CPU tests.
func NewAfmoeSimulatedWholeStepGraph(cfg AfmoeSpecLoopSimConfig, steps []AfmoeSpecStepInput) (*AfmoeWholeStepGraph, error) {
	twin, err := newAfmoeDeviceStepTwin(cfg, steps)
	if err != nil {
		return nil, err
	}
	eff := twin.cfg
	return &AfmoeWholeStepGraph{
		state: &AfmoeWholeStepState{
			VocabSize:       eff.VocabSize,
			HiddenSize:      eff.HiddenSize,
			DraftCount:      eff.DraftCount,
			NumDenseLayers:  eff.NumDenseLayers,
			NumMoELayers:    eff.NumMoELayers,
			MaxSeqLen:       eff.MaxSeqLen,
			MaxOutputTokens: eff.MaxOutputTokens,
		},
		launchStep: func(*cuda.Stream) error {
			return twin.replayOneStep()
		},
		syncEpoch: func(*cuda.Stream) error {
			return nil
		},
		readOutcome: func() (AfmoeEpochResult, error) {
			return twin.snapshot(), nil
		},
	}, nil
}

// SimulateAfmoeWholeStepSpecLoop runs the on-device behavioral twin of the
// whole-step speculative CUDA graph across all steps in a zero-host-wait epoch
// (where every step replays on device without host intervention and faults or
// EOS latch on device to suppress subsequent token emission).
func SimulateAfmoeWholeStepSpecLoop(cfg AfmoeSpecLoopSimConfig, steps []AfmoeSpecStepInput) (AfmoeEpochResult, error) {
	if len(steps) == 0 {
		return AfmoeEpochResult{}, errors.New("simulate afmoe whole-step spec loop: empty steps")
	}
	g, err := NewAfmoeSimulatedWholeStepGraph(cfg, steps)
	if err != nil {
		return AfmoeEpochResult{}, err
	}
	return RunAfmoeZeroWaitEpoch(g, nil, len(steps))
}

// SimulateAfmoeEagerSpecLoop runs the eager host-synchronized reference loop
// where the host synchronizes after every single step, checks per-layer MoE
// faults immediately via afmoeLayerFault, runs CPU argmax and greedy draft
// verification, updates (step_token, pos), selects the accepted token's
// pre-norm hidden tap [3 * HiddenSize], and halts the loop immediately on
// fault or EOS.
func SimulateAfmoeEagerSpecLoop(cfg AfmoeSpecLoopSimConfig, steps []AfmoeSpecStepInput) (AfmoeEpochResult, error) {
	if len(steps) == 0 {
		return AfmoeEpochResult{}, errors.New("simulate afmoe eager spec loop: empty steps")
	}
	cfg = cfg.withDefaults()
	tapWidth := AfmoeSpecTapLayers * cfg.HiddenSize
	activeTap := make([]float32, tapWidth)
	if len(cfg.InitialActiveTap) == tapWidth {
		copy(activeTap, cfg.InitialActiveTap)
	}
	res := AfmoeEpochResult{
		StepMeta:        [4]int32{cfg.InitialStepToken, int32(cfg.InitialPos), 0, 0},
		ActiveTap:       activeTap,
		PerStepAccepted: make([]int, 0, len(steps)),
	}
	verifyTokens := cfg.DraftCount + 1

	for stepIdx, step := range steps {
		res.StepsLaunched = stepIdx + 1
		res.HostSyncCount++

		if res.Halted {
			res.StepMeta[2] = 0
			res.StepMeta[3] = 0
			res.PerStepAccepted = append(res.PerStepAccepted, 0)
			continue
		}

		// Eager per-step MoE fault check after host sync.
		faultWords := make([]int32, cfg.NumMoELayers)
		for i := 0; i < len(step.LayerFaults) && i < len(faultWords); i++ {
			faultWords[i] = step.LayerFaults[i]
		}
		if err := afmoeLayerFault(faultWords, cfg.NumDenseLayers); err != nil {
			for i, w := range faultWords {
				if w != 0 {
					if res.StickyFault[0] == 0 {
						res.StickyFault[1] = int32(i + 1)
						res.StickyFault[2] = w
					}
					res.StickyFault[0] |= w
				}
			}
			res.StepMeta[2] = 0
			res.StepMeta[3] = 0
			for rem := stepIdx; rem < len(steps); rem++ {
				res.PerStepAccepted = append(res.PerStepAccepted, 0)
			}
			return res, err
		}

		targets, err := resolveStepTargetArgmax(step, verifyTokens, cfg.VocabSize)
		if err != nil {
			return res, err
		}

		m := cfg.DraftCount
		for i := 0; i < cfg.DraftCount; i++ {
			if targets[i] < 0 || int(targets[i]) >= cfg.VocabSize {
				res.StickyFault[0] |= AfmoeSpecInvalidLogitFaultBit
				res.StepMeta[2] = 0
				res.StepMeta[3] = 0
				for rem := stepIdx; rem < len(steps); rem++ {
					res.PerStepAccepted = append(res.PerStepAccepted, 0)
				}
				return res, formatAfmoeStickyFaultError(res.StickyFault, cfg.NumDenseLayers, cfg.NumMoELayers)
			}
			var draftTok int32 = -1
			if i < len(step.DraftTokens) {
				draftTok = step.DraftTokens[i]
			}
			if targets[i] != draftTok {
				m = i
				break
			}
		}
		if targets[m] < 0 || int(targets[m]) >= cfg.VocabSize {
			res.StickyFault[0] |= AfmoeSpecInvalidLogitFaultBit
			res.StepMeta[2] = 0
			res.StepMeta[3] = 0
			for rem := stepIdx; rem < len(steps); rem++ {
				res.PerStepAccepted = append(res.PerStepAccepted, 0)
			}
			return res, formatAfmoeStickyFaultError(res.StickyFault, cfg.NumDenseLayers, cfg.NumMoELayers)
		}

		oldPos := int(res.StepMeta[1])
		remOut := cfg.MaxOutputTokens - res.OutputLen
		remSeq := cfg.MaxSeqLen - oldPos
		if remOut <= 0 || remSeq <= 0 {
			res.Halted = true
			res.StepMeta[2] = 0
			res.StepMeta[3] = 0
			res.PerStepAccepted = append(res.PerStepAccepted, 0)
			continue
		}
		maxEmit := min(remOut, remSeq)
		haltAfter := false
		if m+1 >= maxEmit {
			if m+1 > maxEmit {
				m = maxEmit - 1
			}
			haltAfter = true
		}
		if len(cfg.EOSTokens) > 0 {
			for j := 0; j <= m; j++ {
				if slices.Contains(cfg.EOSTokens, targets[j]) {
					m = j
					haltAfter = true
					break
				}
			}
		}

		emitted := m + 1
		res.OutputTokens = append(res.OutputTokens, targets[:emitted]...)
		res.OutputLen += emitted
		res.StepMeta[0] = targets[m]
		res.StepMeta[1] = int32(oldPos + emitted)
		res.StepMeta[2] = int32(emitted)
		res.StepMeta[3] = int32(m)
		res.PerStepAccepted = append(res.PerStepAccepted, emitted)
		if len(step.VerifyTaps) >= (m+1)*tapWidth {
			copy(res.ActiveTap, step.VerifyTaps[m*tapWidth:(m+1)*tapWidth])
		}
		if haltAfter {
			res.Halted = true
		}
	}
	return res, nil
}
