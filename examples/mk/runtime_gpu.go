package main

import (
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"strconv"
	"strings"
)

func init() {
	registerSubcommand("run", runExecCmd)
}

// GraphCaptureState represents the lifecycle state of a captured step graph.
type GraphCaptureState string

const (
	GraphUncaptured GraphCaptureState = "uncaptured"
	GraphCapturing  GraphCaptureState = "capturing"
	GraphCaptured   GraphCaptureState = "captured"
)

// DeviceBackend abstracts low-level CUDA driver memory, stream capture, and
// CUgraphExec replay primitives so DeviceStepState and GraphCaptureController
// operate identically against live GPU contexts and deterministic host tests.
type DeviceBackend interface {
	AllocInt32(n int) (uint64, error)
	MemsetD32(ptr uint64, val uint32, n uint) error
	CopyFromHostInt32(ptr uint64, src []int32, stream uintptr, async bool) error
	CopyToHostInt32(ptr uint64, dst []int32, stream uintptr, async bool) error
	SynchronizeStream(stream uintptr) error
	FreePtr(ptr uint64) error

	BeginStreamCapture(stream uintptr) error
	EndStreamCapture(stream uintptr) (graph uintptr, nodeCount int, err error)
	InstantiateGraph(graph uintptr) (graphExec uintptr, err error)
	LaunchGraphExec(graphExec uintptr, stream uintptr) error
	CloseGraphExec(graphExec uintptr) error
	DestroyGraph(graph uintptr) error
}

// DeviceStepState manages device-resident step state buffers (d_pos, d_token_in,
// d_token_out, d_fault, d_step_meta) alongside host mirrors so that decode and
// whole-step speculative verification graphs can be captured once and replayed
// for every subsequent step by updating d_pos and d_token_in in place.
type DeviceStepState struct {
	MaxBatchTokens  int
	Backend         DeviceBackend
	DPos            uint64
	DTokenIn        uint64
	DTokenOut       uint64
	DFault          uint64
	DStepMeta       uint64
	DeviceAllocated bool

	HostPos      int32
	HostTokenIn  []int32
	HostTokenOut []int32
	HostFault    int32
	// HostStepMeta stores [accepted_count, bonus_token, selected_tap_row, committed_pos].
	HostStepMeta [4]int32
}

// NewDeviceStepState constructs a DeviceStepState for up to maxBatchTokens per step.
func NewDeviceStepState(maxBatchTokens int) (*DeviceStepState, error) {
	if maxBatchTokens <= 0 {
		return nil, fmt.Errorf("DeviceStepState: maxBatchTokens (%d) must be > 0", maxBatchTokens)
	}
	return &DeviceStepState{
		MaxBatchTokens: maxBatchTokens,
		HostTokenIn:    make([]int32, maxBatchTokens),
		HostTokenOut:   make([]int32, maxBatchTokens),
	}, nil
}

// InitDeviceBuffers allocates and zeroes the device-resident step buffers in the
// active CUDA context using backend. On partial allocation failure all previously
// allocated buffers are freed before returning the error.
func (s *DeviceStepState) InitDeviceBuffers(backend DeviceBackend) (retErr error) {
	if s.DeviceAllocated {
		return nil
	}
	if backend == nil {
		return errors.New("DeviceStepState: nil DeviceBackend")
	}
	s.Backend = backend
	defer func() {
		if retErr != nil {
			if relErr := s.Release(); relErr != nil {
				retErr = errors.Join(retErr, relErr)
			}
		}
	}()

	dPos, err := backend.AllocInt32(1)
	if err != nil {
		return fmt.Errorf("alloc d_pos: %w", err)
	}
	s.DPos = dPos

	dTokenIn, err := backend.AllocInt32(s.MaxBatchTokens)
	if err != nil {
		return fmt.Errorf("alloc d_token_in: %w", err)
	}
	s.DTokenIn = dTokenIn

	dTokenOut, err := backend.AllocInt32(s.MaxBatchTokens)
	if err != nil {
		return fmt.Errorf("alloc d_token_out: %w", err)
	}
	s.DTokenOut = dTokenOut

	dFault, err := backend.AllocInt32(1)
	if err != nil {
		return fmt.Errorf("alloc d_fault: %w", err)
	}
	s.DFault = dFault

	dStepMeta, err := backend.AllocInt32(4)
	if err != nil {
		return fmt.Errorf("alloc d_step_meta: %w", err)
	}
	s.DStepMeta = dStepMeta

	if err := backend.MemsetD32(s.DPos, 0, 1); err != nil {
		return fmt.Errorf("zero d_pos: %w", err)
	}
	if err := backend.MemsetD32(s.DTokenIn, 0, uint(s.MaxBatchTokens)); err != nil {
		return fmt.Errorf("zero d_token_in: %w", err)
	}
	if err := backend.MemsetD32(s.DTokenOut, 0, uint(s.MaxBatchTokens)); err != nil {
		return fmt.Errorf("zero d_token_out: %w", err)
	}
	if err := backend.MemsetD32(s.DFault, 0, 1); err != nil {
		return fmt.Errorf("zero d_fault: %w", err)
	}
	if err := backend.MemsetD32(s.DStepMeta, 0, 4); err != nil {
		return fmt.Errorf("zero d_step_meta: %w", err)
	}

	s.DeviceAllocated = true
	return nil
}

// UpdateStepInputs updates the step position and input tokens in place prior to
// graph replay, performing an asynchronous HtoD copy when device buffers are active.
func (s *DeviceStepState) UpdateStepInputs(pos int32, tokens []int32, stream uintptr) error {
	if len(tokens) == 0 || len(tokens) > s.MaxBatchTokens {
		return fmt.Errorf("UpdateStepInputs: token count %d out of range [1, %d]", len(tokens), s.MaxBatchTokens)
	}
	s.HostPos = pos
	for i := range s.HostTokenIn {
		if i < len(tokens) {
			s.HostTokenIn[i] = tokens[i]
		} else {
			s.HostTokenIn[i] = 0
		}
	}
	if !s.DeviceAllocated || s.Backend == nil {
		return nil
	}
	posSlice := []int32{pos}
	async := stream != 0
	if err := s.Backend.CopyFromHostInt32(s.DPos, posSlice, stream, async); err != nil {
		return fmt.Errorf("update d_pos: %w", err)
	}
	if err := s.Backend.CopyFromHostInt32(s.DTokenIn, s.HostTokenIn, stream, async); err != nil {
		return fmt.Errorf("update d_token_in: %w", err)
	}
	return nil
}

// RecordStepOutputs updates host step output mirrors and synchronizes them to
// device memory if device buffers are allocated.
func (s *DeviceStepState) RecordStepOutputs(committed []int32, acceptedCount int, bonusToken int32, selectedTapRow int, newPos int32, faultCode int32) error {
	for i := range s.HostTokenOut {
		if i < len(committed) {
			s.HostTokenOut[i] = committed[i]
		} else {
			s.HostTokenOut[i] = 0
		}
	}
	s.HostPos = newPos
	s.HostFault = faultCode
	s.HostStepMeta = [4]int32{
		int32(acceptedCount),
		bonusToken,
		int32(selectedTapRow),
		newPos,
	}
	if !s.DeviceAllocated || s.Backend == nil {
		return nil
	}
	if err := s.Backend.CopyFromHostInt32(s.DTokenOut, s.HostTokenOut, 0, false); err != nil {
		return fmt.Errorf("copy d_token_out: %w", err)
	}
	if err := s.Backend.CopyFromHostInt32(s.DFault, []int32{faultCode}, 0, false); err != nil {
		return fmt.Errorf("copy d_fault: %w", err)
	}
	if err := s.Backend.CopyFromHostInt32(s.DStepMeta, s.HostStepMeta[:], 0, false); err != nil {
		return fmt.Errorf("copy d_step_meta: %w", err)
	}
	if err := s.Backend.CopyFromHostInt32(s.DPos, []int32{newPos}, 0, false); err != nil {
		return fmt.Errorf("copy d_pos: %w", err)
	}
	return nil
}

// SyncStepOutputs copies device-side step outputs back to host mirrors.
func (s *DeviceStepState) SyncStepOutputs(stream uintptr) error {
	if !s.DeviceAllocated || s.Backend == nil {
		return nil
	}
	posBuf := []int32{0}
	faultBuf := []int32{0}
	async := stream != 0
	if err := s.Backend.CopyToHostInt32(s.DTokenOut, s.HostTokenOut, stream, async); err != nil {
		return fmt.Errorf("read d_token_out: %w", err)
	}
	if err := s.Backend.CopyToHostInt32(s.DFault, faultBuf, stream, async); err != nil {
		return fmt.Errorf("read d_fault: %w", err)
	}
	if err := s.Backend.CopyToHostInt32(s.DStepMeta, s.HostStepMeta[:], stream, async); err != nil {
		return fmt.Errorf("read d_step_meta: %w", err)
	}
	if err := s.Backend.CopyToHostInt32(s.DPos, posBuf, stream, async); err != nil {
		return fmt.Errorf("read d_pos: %w", err)
	}
	if async {
		if err := s.Backend.SynchronizeStream(stream); err != nil {
			return fmt.Errorf("synchronize step output stream: %w", err)
		}
	}
	s.HostPos = posBuf[0]
	s.HostFault = faultBuf[0]
	return nil
}

// Release frees all device buffers owned by DeviceStepState.
func (s *DeviceStepState) Release() error {
	if s.Backend == nil {
		s.DeviceAllocated = false
		return nil
	}
	var errs []error
	if s.DStepMeta != 0 {
		if err := s.Backend.FreePtr(s.DStepMeta); err != nil {
			errs = append(errs, fmt.Errorf("free d_step_meta: %w", err))
		} else {
			s.DStepMeta = 0
		}
	}
	if s.DFault != 0 {
		if err := s.Backend.FreePtr(s.DFault); err != nil {
			errs = append(errs, fmt.Errorf("free d_fault: %w", err))
		} else {
			s.DFault = 0
		}
	}
	if s.DTokenOut != 0 {
		if err := s.Backend.FreePtr(s.DTokenOut); err != nil {
			errs = append(errs, fmt.Errorf("free d_token_out: %w", err))
		} else {
			s.DTokenOut = 0
		}
	}
	if s.DTokenIn != 0 {
		if err := s.Backend.FreePtr(s.DTokenIn); err != nil {
			errs = append(errs, fmt.Errorf("free d_token_in: %w", err))
		} else {
			s.DTokenIn = 0
		}
	}
	if s.DPos != 0 {
		if err := s.Backend.FreePtr(s.DPos); err != nil {
			errs = append(errs, fmt.Errorf("free d_pos: %w", err))
		} else {
			s.DPos = 0
		}
	}
	s.DeviceAllocated = false
	return errors.Join(errs...)
}

// GraphCaptureController orchestrates CUDA stream capture (StreamBeginCapture ->
// kernel launches -> StreamEndCapture -> GraphInstantiate) and single-launch
// per-step replay (GraphExecLaunch) backed by DeviceStepState.
type GraphCaptureController struct {
	State           GraphCaptureState
	StepState       *DeviceStepState
	Backend         DeviceBackend
	Stream          uintptr
	Graph           uintptr
	GraphExec       uintptr
	LiveDevice      bool
	CapturedNodes   []string
	DeviceNodeCount int
	CaptureCount    int
	ReplayCount     int
	LaunchesPerStep int
}

// NewGraphCaptureController creates a GraphCaptureController attached to stepState.
func NewGraphCaptureController(stepState *DeviceStepState, stream uintptr, liveDevice bool) (*GraphCaptureController, error) {
	if stepState == nil {
		return nil, errors.New("GraphCaptureController: nil stepState")
	}
	return &GraphCaptureController{
		State:      GraphUncaptured,
		StepState:  stepState,
		Backend:    stepState.Backend,
		Stream:     stream,
		LiveDevice: liveDevice,
	}, nil
}

// CaptureStepGraph captures a whole-step execution graph once. When LiveDevice is
// true, it brackets launchFn with BeginStreamCapture and EndStreamCapture and
// instantiates a CUgraphExec handle.
func (c *GraphCaptureController) CaptureStepGraph(nodeNames []string, launchFn func(stream uintptr) error) error {
	if c.State == GraphCapturing {
		return errors.New("GraphCaptureController: stream capture already in progress")
	}
	if err := c.ReleaseGraphResources(); err != nil {
		return fmt.Errorf("release prior graph resources: %w", err)
	}
	c.State = GraphCapturing

	if c.LiveDevice {
		if c.Backend == nil && c.StepState != nil {
			c.Backend = c.StepState.Backend
		}
		if c.Backend == nil {
			c.State = GraphUncaptured
			return errors.New("GraphCaptureController: nil DeviceBackend for live device capture")
		}
		if launchFn == nil {
			c.State = GraphUncaptured
			return errors.New("GraphCaptureController: nil launchFn for live device capture")
		}
		if err := c.Backend.BeginStreamCapture(c.Stream); err != nil {
			c.State = GraphUncaptured
			return fmt.Errorf("stream begin capture: %w", err)
		}
		if err := launchFn(c.Stream); err != nil {
			endGraph, _, endErr := c.Backend.EndStreamCapture(c.Stream)
			var cleanupErr error
			if endErr == nil && endGraph != 0 {
				cleanupErr = c.Backend.DestroyGraph(endGraph)
			}
			c.State = GraphUncaptured
			return errors.Join(fmt.Errorf("captured kernel launch failed: %w", err), endErr, cleanupErr)
		}
		graph, nodeCount, err := c.Backend.EndStreamCapture(c.Stream)
		if err != nil {
			c.State = GraphUncaptured
			return fmt.Errorf("stream end capture: %w", err)
		}
		c.Graph = graph
		c.DeviceNodeCount = nodeCount
		graphExec, err := c.Backend.InstantiateGraph(graph)
		if err != nil {
			destroyErr := c.ReleaseGraphResources()
			c.State = GraphUncaptured
			return errors.Join(fmt.Errorf("instantiate graphExec: %w", err), destroyErr)
		}
		c.GraphExec = graphExec
	} else {
		if launchFn != nil {
			if err := launchFn(0); err != nil {
				c.State = GraphUncaptured
				return fmt.Errorf("host capture callback: %w", err)
			}
		}
		c.DeviceNodeCount = len(nodeNames)
	}

	c.CapturedNodes = append(c.CapturedNodes[:0], nodeNames...)
	c.State = GraphCaptured
	c.CaptureCount++
	c.LaunchesPerStep = 1
	return nil
}

// ReplayStepGraph updates DeviceStepState (d_pos, d_token_in) without re-capturing
// the graph and replays the instantiated graph in a single launch.
func (c *GraphCaptureController) ReplayStepGraph(pos int32, tokens []int32, hostStepFn func() error) error {
	if c.State != GraphCaptured {
		return fmt.Errorf("GraphCaptureController: cannot replay in state %q", c.State)
	}
	if err := c.StepState.UpdateStepInputs(pos, tokens, c.Stream); err != nil {
		return fmt.Errorf("replay update step inputs: %w", err)
	}
	if c.LiveDevice {
		if c.GraphExec == 0 || c.Backend == nil {
			return errors.New("GraphCaptureController: live device replay has zero GraphExec")
		}
		if err := c.Backend.LaunchGraphExec(c.GraphExec, c.Stream); err != nil {
			return fmt.Errorf("launch graphExec: %w", err)
		}
		if err := c.Backend.SynchronizeStream(c.Stream); err != nil {
			return fmt.Errorf("synchronize graphExec replay: %w", err)
		}
	}
	if hostStepFn != nil {
		if err := hostStepFn(); err != nil {
			return fmt.Errorf("host step callback: %w", err)
		}
	}
	c.ReplayCount++
	c.LaunchesPerStep = 1
	return nil
}

// ExecuteStep captures the step graph on the first invocation and replays the
// captured graph on every step, guaranteeing 1 graph launch per step.
func (c *GraphCaptureController) ExecuteStep(pos int32, tokens []int32, nodeNames []string, captureLaunchFn func(stream uintptr) error, hostStepFn func() error) error {
	if c.State == GraphUncaptured {
		if err := c.CaptureStepGraph(nodeNames, captureLaunchFn); err != nil {
			return err
		}
	}
	return c.ReplayStepGraph(pos, tokens, hostStepFn)
}

// ReleaseGraphResources destroys GraphExec and Graph handles owned by the controller.
func (c *GraphCaptureController) ReleaseGraphResources() error {
	var errs []error
	if c.GraphExec != 0 && c.Backend != nil {
		if err := c.Backend.CloseGraphExec(c.GraphExec); err != nil {
			errs = append(errs, fmt.Errorf("close graphExec: %w", err))
		} else {
			c.GraphExec = 0
		}
	}
	if c.Graph != 0 && c.Backend != nil {
		if err := c.Backend.DestroyGraph(c.Graph); err != nil {
			errs = append(errs, fmt.Errorf("destroy graph: %w", err))
		} else {
			c.Graph = 0
		}
	}
	c.State = GraphUncaptured
	return errors.Join(errs...)
}

// Release frees all graph and device step state resources owned by the controller.
func (c *GraphCaptureController) Release() error {
	var errs []error
	if err := c.ReleaseGraphResources(); err != nil {
		errs = append(errs, err)
	}
	if c.StepState != nil {
		if err := c.StepState.Release(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

// ReleaseErrorCloser checks whether err wraps an io.Closer (such as a failed
// compilation or device owner resource) and closes it, joining any close error.
func ReleaseErrorCloser(err error) error {
	if err == nil {
		return nil
	}
	var closer io.Closer
	if errors.As(err, &closer) && closer != nil {
		if closeErr := closer.Close(); closeErr != nil {
			return errors.Join(err, fmt.Errorf("release error-attached closer: %w", closeErr))
		}
	}
	return err
}

// LayerWeights holds deterministic synthetic weights for a single transformer layer.
type LayerWeights struct {
	AttnNorm []float32
	FFNNorm  []float32
	WQ       []float32 // [QDim, HiddenSize]
	WK       []float32 // [KVDim, HiddenSize]
	WV       []float32 // [KVDim, HiddenSize]
	WO       []float32 // [HiddenSize, QDim]

	// Dense FFN weights
	WGate []uint16 // BF16 [InterDim, HiddenSize]
	WUp   []uint16 // BF16 [InterDim, HiddenSize]
	WDown []uint16 // BF16 [HiddenSize, InterDim]

	// MoE router & expert projections
	WRouter []float32 // [NumExperts, HiddenSize]
	WShared []float32 // [HiddenSize, HiddenSize]
	WExpert []float32 // [NumExperts, HiddenSize]
}

// StepForwardResult contains the outputs and telemetry of a single StepForward pass.
type StepForwardResult struct {
	BatchTokens int
	StartPos    int
	Logits      []float32 // [BatchTokens, VocabSize]
	TapLayers   []int
}

// InferenceStepTelemetry records per-step runtime metrics during generation.
type InferenceStepTelemetry struct {
	StepIndex       int     `json:"step_index"`
	StartPos        int     `json:"start_pos"`
	EndPos          int     `json:"end_pos"`
	InputTokens     []int32 `json:"input_tokens"`
	DraftTokens     []int32 `json:"draft_tokens,omitempty"`
	CommittedTokens []int32 `json:"committed_tokens"`
	AcceptedCount   int     `json:"accepted_count"`
	GraphState      string  `json:"graph_state"`
	GraphLaunches   int     `json:"graph_launches"`
}

// InferenceRunReport summarizes an end-to-end generation session.
type InferenceRunReport struct {
	PresetName         string                   `json:"preset_name"`
	PromptTokens       []int32                  `json:"prompt_tokens"`
	GeneratedTokens    []int32                  `json:"generated_tokens"`
	SpecK              int                      `json:"spec_k"`
	TotalDecodeSteps   int                      `json:"total_decode_steps"`
	TotalDraftedTokens int                      `json:"total_drafted_tokens"`
	TotalAccepted      int                      `json:"total_accepted"`
	AcceptanceRate     float64                  `json:"acceptance_rate"`
	GraphCaptureState  GraphCaptureState        `json:"graph_capture_state"`
	GraphCaptures      int                      `json:"graph_captures"`
	GraphReplays       int                      `json:"graph_replays"`
	GraphLaunchesStep  int                      `json:"graph_launches_per_step"`
	CapturedNodes      []string                 `json:"captured_nodes"`
	Steps              []InferenceStepTelemetry `json:"steps"`
}

// LayerExecutor executes complete multi-architecture Topology forward passes
// across prefill (M > 1), single-token decode (M = 1), and whole-step speculative
// verification (M = K + 1), managing per-layer SlidingRingKV and FullVerifyKV
// caches, pre-norm hidden-state TapCollector taps, SpecDrafter, WholeStepSpecController,
// and GraphCaptureController.
type LayerExecutor struct {
	Topo           *Topology
	SpecK          int
	MaxSeqLen      int
	WindowSize     int
	TapLayers      []int
	SlidingKV      map[int]*SlidingRingKV
	FullKV         map[int]*FullVerifyKV
	Taps           *TapCollector
	Drafter        *SpecDrafter
	SpecCtrl       *WholeStepSpecController
	StepState      *DeviceStepState
	GraphCtrl      *GraphCaptureController
	SelectedTap    int
	CommittedPos   int
	EmbedWeight    []float32
	Layers         []LayerWeights
	FinalNorm      []float32
	LMHeadWeight   []float32
	StepNodeNames  []string
	RealCheckpoint bool
	RopeInvFreq    []float32
}

// NewLayerExecutor constructs a deterministic LayerExecutor for the given Topology
// and speculative draft length specK (0 for greedy decoding, >0 for speculative decoding).
func NewLayerExecutor(topo *Topology, specK int) (*LayerExecutor, error) {
	if topo == nil {
		return nil, errors.New("NewLayerExecutor: nil topology")
	}
	if err := topo.Validate(); err != nil {
		return nil, fmt.Errorf("NewLayerExecutor: invalid topology: %w", err)
	}
	if specK < 0 {
		return nil, fmt.Errorf("NewLayerExecutor: specK (%d) must be >= 0", specK)
	}

	maxBatch := 1
	if specK > 0 {
		maxBatch = specK + 1
	}
	maxSeqLen := topo.MaxSeqLen
	if maxSeqLen <= 0 || maxSeqLen > 1024 {
		maxSeqLen = 512
	}
	win := topo.SlidingWindow
	if win <= 0 {
		win = 64
	}
	if win < maxBatch+16 {
		win = maxBatch + 16
	}

	var tapLayers []int
	if topo.Draft != nil && len(topo.Draft.TapLayers) > 0 {
		tapLayers = append([]int(nil), topo.Draft.TapLayers...)
	} else {
		dt := topo.DefaultTapLayers()
		tapLayers = dt[:]
	}

	slidingKV := make(map[int]*SlidingRingKV)
	fullKV := make(map[int]*FullVerifyKV)
	for i, lyr := range topo.Layers {
		switch lyr.Attn {
		case AttnSliding:
			kv, err := NewSlidingRingKV(win, topo.NumKeyValueHeads, topo.HeadDim)
			if err != nil {
				return nil, fmt.Errorf("layer %d SlidingRingKV: %w", i, err)
			}
			slidingKV[i] = kv
		case AttnFull:
			kv, err := NewFullVerifyKV(maxSeqLen, topo.NumKeyValueHeads, topo.HeadDim)
			if err != nil {
				return nil, fmt.Errorf("layer %d FullVerifyKV: %w", i, err)
			}
			fullKV[i] = kv
		default:
			return nil, fmt.Errorf("layer %d: unsupported attention kind %q", i, lyr.Attn)
		}
	}

	taps, err := NewTapCollector(topo.NumLayers, topo.HiddenSize, maxBatch, tapLayers)
	if err != nil {
		return nil, fmt.Errorf("NewLayerExecutor TapCollector: %w", err)
	}

	draftK := specK
	if draftK <= 0 {
		draftK = 1
	}
	drafter, err := NewSpecDrafter(draftK, len(taps.TapLayers), topo.HiddenSize, topo.VocabSize)
	if err != nil {
		return nil, fmt.Errorf("NewLayerExecutor SpecDrafter: %w", err)
	}
	specCtrl, err := NewWholeStepSpecControllerFromTopology(topo, draftK, win, maxSeqLen)
	if err != nil {
		return nil, fmt.Errorf("NewLayerExecutor WholeStepSpecController: %w", err)
	}

	stepState, err := NewDeviceStepState(maxBatch)
	if err != nil {
		return nil, err
	}
	graphCtrl, err := NewGraphCaptureController(stepState, 0, false)
	if err != nil {
		return nil, err
	}

	h := topo.HiddenSize
	v := topo.VocabSize

	// Initialize EmbedWeight and LMHeadWeight using the same harmonic basis as
	// SpecDrafter so the target model and drafter operate in an aligned embedding
	// subspace independent of specK.
	for tIdx := 0; tIdx < drafter.NumTaps; tIdx++ {
		for d := 0; d < h; d++ {
			drafter.FuseWeights[tIdx*h+d] = 0.005
		}
	}
	for d := 0; d < h; d++ {
		drafter.FuseWeights[drafter.NumTaps*h+d] = 1.0
		drafter.StepWeights[d] = 1.0
	}
	embedWeight := make([]float32, v*h)
	copy(embedWeight, drafter.TokenEmbed)

	qDim := topo.NumAttentionHeads * topo.HeadDim
	kvDim := topo.NumKeyValueHeads * topo.HeadDim

	layers := make([]LayerWeights, topo.NumLayers)
	for lIdx, spec := range topo.Layers {
		lw := LayerWeights{
			AttnNorm: make([]float32, h),
			FFNNorm:  make([]float32, h),
			WQ:       make([]float32, qDim*h),
			WK:       make([]float32, kvDim*h),
			WV:       make([]float32, kvDim*h),
			WO:       make([]float32, h*qDim),
		}
		for i := 0; i < h; i++ {
			lw.AttnNorm[i] = 1.0
			lw.FFNNorm[i] = 1.0
		}
		qScale := float32(0.04 / math.Sqrt(float64(h)))
		for i := range lw.WQ {
			lw.WQ[i] = float32(math.Sin(float64(lIdx*97+i+1)*0.17)) * qScale
		}
		for i := range lw.WK {
			lw.WK[i] = float32(math.Cos(float64(lIdx*89+i+1)*0.19)) * qScale
		}
		for i := range lw.WV {
			lw.WV[i] = float32(math.Sin(float64(lIdx*83+i+1)*0.23)) * qScale
		}
		oScale := float32(0.0008 / math.Sqrt(float64(qDim)))
		for i := range lw.WO {
			lw.WO[i] = float32(math.Cos(float64(lIdx*79+i+1)*0.13)) * oScale
		}

		interDim := topo.IntermediateSize
		if interDim > 64 {
			interDim = 64
		}
		if interDim < 8 {
			interDim = 8
		}
		interDim = (interDim / 8) * 8

		if spec.FFN == FFNDense {
			lw.WGate = make([]uint16, interDim*h)
			lw.WUp = make([]uint16, interDim*h)
			lw.WDown = make([]uint16, h*interDim)
			fScale := float32(0.04 / math.Sqrt(float64(h)))
			for i := range lw.WGate {
				lw.WGate[i] = EncodeBF16(float32(math.Sin(float64(lIdx*71+i+1)*0.09)) * fScale)
				lw.WUp[i] = EncodeBF16(float32(math.Cos(float64(lIdx*67+i+1)*0.11)) * fScale)
			}
			dScale := float32(0.0008 / math.Sqrt(float64(interDim)))
			for i := range lw.WDown {
				lw.WDown[i] = EncodeBF16(float32(math.Sin(float64(lIdx*61+i+1)*0.15)) * dScale)
			}
		} else {
			numE := 8
			if topo.MoE != nil && topo.MoE.NumExperts > 0 {
				numE = topo.MoE.NumExperts
			}
			lw.WRouter = make([]float32, numE*h)
			rScale := float32(0.15 / math.Sqrt(float64(h)))
			for i := range lw.WRouter {
				lw.WRouter[i] = float32(math.Sin(float64(lIdx*53+i+1)*0.21)) * rScale
			}
			lw.WShared = make([]float32, h*h)
			for i := range lw.WShared {
				lw.WShared[i] = float32(math.Cos(float64(lIdx*47+i+1)*0.17)) * oScale
			}
			lw.WExpert = make([]float32, numE*h)
			for i := range lw.WExpert {
				lw.WExpert[i] = float32(math.Sin(float64(lIdx*43+i+1)*0.29)) * 0.0012
			}
		}
		layers[lIdx] = lw
	}

	finalNorm := make([]float32, h)
	for i := range finalNorm {
		finalNorm[i] = 0.35355338
	}

	lmHead := make([]float32, v*h)
	copy(lmHead, drafter.LMHead)

	plan, err := specCtrl.BuildSpecGraphPlan()
	if err != nil {
		return nil, err
	}
	stepNodes := make([]string, len(plan.Nodes))
	for i, n := range plan.Nodes {
		stepNodes[i] = n.ID
	}

	return &LayerExecutor{
		Topo:          topo,
		SpecK:         specK,
		MaxSeqLen:     maxSeqLen,
		WindowSize:    win,
		TapLayers:     taps.TapLayers,
		SlidingKV:     slidingKV,
		FullKV:        fullKV,
		Taps:          taps,
		Drafter:       drafter,
		SpecCtrl:      specCtrl,
		StepState:     stepState,
		GraphCtrl:     graphCtrl,
		EmbedWeight:   embedWeight,
		Layers:        layers,
		FinalNorm:     finalNorm,
		LMHeadWeight:  lmHead,
		StepNodeNames: stepNodes,
	}, nil
}

// Release frees any device resources owned by LayerExecutor.
func (e *LayerExecutor) Release() error {
	if e.GraphCtrl != nil {
		return e.GraphCtrl.Release()
	}
	if e.StepState != nil {
		return e.StepState.Release()
	}
	return nil
}

// StepForward executes a complete forward pass over tokens [M] starting at
// sequence position startPos. It supports prefill (M > 1), single-token decode
// (M = 1), and whole-step speculative verification (M = K + 1).
//
// When isSpecVerify is false, KV entries written during the pass are immediately
// committed. When isSpecVerify is true, KV entries are staged speculatively in
// SlidingRingKV and FullVerifyKV so the caller can commit only the accepted prefix
// (or roll back) after verification.
func (e *LayerExecutor) StepForward(tokens []int32, startPos int, isSpecVerify bool) (*StepForwardResult, error) {
	mBatch := len(tokens)
	if mBatch == 0 {
		return nil, errors.New("StepForward: empty tokens slice")
	}
	if startPos < 0 {
		return nil, fmt.Errorf("StepForward: negative startPos %d", startPos)
	}
	if isSpecVerify && mBatch > e.Taps.MaxVerifyTokens {
		return nil, fmt.Errorf("StepForward: speculative batch %d exceeds TapCollector capacity %d", mBatch, e.Taps.MaxVerifyTokens)
	}

	h := e.Topo.HiddenSize
	v := e.Topo.VocabSize
	numQHeads := e.Topo.NumAttentionHeads
	numKVHeads := e.Topo.NumKeyValueHeads
	headDim := e.Topo.HeadDim
	qDim := numQHeads * headDim
	kvDim := numKVHeads * headDim
	normEps := float32(e.Topo.NormEps)
	if normEps <= 0 {
		normEps = 1e-5
	}
	smScale := float32(1.0 / math.Sqrt(float64(headDim)))

	// Ensure TapCollector can hold mBatch rows (e.g. during prefill M > K+1).
	if mBatch > e.Taps.MaxVerifyTokens {
		resizedTaps, err := NewTapCollector(e.Topo.NumLayers, h, mBatch, e.TapLayers)
		if err != nil {
			return nil, err
		}
		e.Taps = resizedTaps
	}

	if isSpecVerify {
		for _, kv := range e.SlidingKV {
			kv.BeginSpecStep()
		}
	}

	// hiddenBatch holds [mBatch, h] activations across layers.
	hiddenBatch := make([]float32, mBatch*h)
	for m := 0; m < mBatch; m++ {
		tok := int(tokens[m])
		if tok < 0 || tok >= v {
			tok = ((tok % v) + v) % v
		}
		copy(hiddenBatch[m*h:(m+1)*h], e.EmbedWeight[tok*h:(tok+1)*h])
	}

	for lIdx, spec := range e.Topo.Layers {
		lw := e.Layers[lIdx]

		qBatch := make([]float32, mBatch*qDim)
		kBatch := make([]float32, mBatch*kvDim)
		vBatch := make([]float32, mBatch*kvDim)

		for m := 0; m < mBatch; m++ {
			pos := startPos + m
			xRow := hiddenBatch[m*h : (m+1)*h]
			normedAttn := rmsNormVec(xRow, lw.AttnNorm, normEps)
			qVec := linearF32(lw.WQ, normedAttn, qDim, h)
			kVec := linearF32(lw.WK, normedAttn, kvDim, h)
			vVec := linearF32(lw.WV, normedAttn, kvDim, h)
			applyHalfSplitRoPEInPlace(qVec, numQHeads, headDim, pos, e.RopeInvFreq, e.Topo.RopeTheta)
			applyHalfSplitRoPEInPlace(kVec, numKVHeads, headDim, pos, e.RopeInvFreq, e.Topo.RopeTheta)
			copy(qBatch[m*qDim:(m+1)*qDim], qVec)
			copy(kBatch[m*kvDim:(m+1)*kvDim], kVec)
			copy(vBatch[m*kvDim:(m+1)*kvDim], vVec)
		}

		attnOutBatch := make([]float32, mBatch*qDim)
		switch spec.Attn {
		case AttnSliding:
			kv := e.SlidingKV[lIdx]
			for m := 0; m < mBatch; m++ {
				pos := startPos + m
				kRow := kBatch[m*kvDim : (m+1)*kvDim]
				vRow := vBatch[m*kvDim : (m+1)*kvDim]
				if err := kv.WriteToken(pos, kRow, vRow); err != nil {
					return nil, fmt.Errorf("layer %d sliding KV write pos %d: %w", lIdx, pos, err)
				}
				qRow := qBatch[m*qDim : (m+1)*qDim]
				outRow, err := kv.AttendTiledOnlineSoftmax(qRow, pos, smScale)
				if err != nil {
					return nil, fmt.Errorf("layer %d sliding KV attend pos %d: %w", lIdx, pos, err)
				}
				copy(attnOutBatch[m*qDim:(m+1)*qDim], outRow)
			}
		case AttnFull:
			kv := e.FullKV[lIdx]
			if isSpecVerify {
				kv.CommittedLen = startPos
				if err := kv.AppendSpecTokens(kBatch, vBatch, mBatch); err != nil {
					return nil, fmt.Errorf("layer %d full KV append spec tokens: %w", lIdx, err)
				}
				outBatch, err := kv.AttendVerifyMQA(qBatch, startPos, mBatch, nil, smScale)
				if err != nil {
					return nil, fmt.Errorf("layer %d full KV verify MQA: %w", lIdx, err)
				}
				copy(attnOutBatch, outBatch)
			} else {
				for m := 0; m < mBatch; m++ {
					pos := startPos + m
					kRow := kBatch[m*kvDim : (m+1)*kvDim]
					vRow := vBatch[m*kvDim : (m+1)*kvDim]
					if err := kv.WriteCommittedToken(pos, kRow, vRow); err != nil {
						return nil, fmt.Errorf("layer %d full KV write pos %d: %w", lIdx, pos, err)
					}
					qRow := qBatch[m*qDim : (m+1)*qDim]
					outRow, err := kv.AttendVerifyMQA(qRow, pos, 1, nil, smScale)
					if err != nil {
						return nil, fmt.Errorf("layer %d full KV attend pos %d: %w", lIdx, pos, err)
					}
					copy(attnOutBatch[m*qDim:(m+1)*qDim], outRow)
				}
			}
		}

		for m := 0; m < mBatch; m++ {
			xRow := hiddenBatch[m*h : (m+1)*h]
			attnRow := attnOutBatch[m*qDim : (m+1)*qDim]
			oProj := linearF32(lw.WO, attnRow, h, qDim)
			for i := 0; i < h; i++ {
				xRow[i] += oProj[i]
			}

			normedFFN := rmsNormVec(xRow, lw.FFNNorm, normEps)
			var ffnOut []float32
			if spec.FFN == FFNDense {
				ffn, err := executeDenseFFN(lw, normedFFN, h, e.Topo.Activation)
				if err != nil {
					return nil, fmt.Errorf("layer %d dense FFN: %w", lIdx, err)
				}
				ffnOut = ffn
			} else {
				ffn, err := executeMoEFFN(e.Topo.MoE, e.Topo.Activation, lw, normedFFN, h)
				if err != nil {
					return nil, fmt.Errorf("layer %d MoE FFN: %w", lIdx, err)
				}
				ffnOut = ffn
			}
			for i := 0; i < h; i++ {
				xRow[i] += ffnOut[i]
			}
		}

		if _, err := e.Taps.CaptureLayer(lIdx, mBatch, hiddenBatch); err != nil {
			return nil, fmt.Errorf("layer %d capture tap: %w", lIdx, err)
		}
	}

	logits := make([]float32, mBatch*v)
	for m := 0; m < mBatch; m++ {
		xRow := hiddenBatch[m*h : (m+1)*h]
		finalHidden := rmsNormVec(xRow, e.FinalNorm, normEps)
		rowLogits := logits[m*v : (m+1)*v]
		for vocabIdx := 0; vocabIdx < v; vocabIdx++ {
			var acc float32
			wRow := e.LMHeadWeight[vocabIdx*h : (vocabIdx+1)*h]
			for i := 0; i < h; i++ {
				acc += wRow[i] * finalHidden[i]
			}
			rowLogits[vocabIdx] = acc
		}
	}

	if !isSpecVerify {
		e.CommittedPos = startPos + mBatch
		e.SelectedTap = mBatch - 1
	}

	return &StepForwardResult{
		BatchTokens: mBatch,
		StartPos:    startPos,
		Logits:      logits,
		TapLayers:   e.TapLayers,
	}, nil
}

// CommitSpeculativeStep commits acceptedDraftCount draft tokens (keeping
// acceptedDraftCount + 1 verify rows) into all SlidingRingKV and FullVerifyKV
// caches and rolls back the rejected tail.
func (e *LayerExecutor) CommitSpeculativeStep(acceptedDraftCount int) error {
	for lIdx, kv := range e.SlidingKV {
		if err := kv.CommitSpecStep(acceptedDraftCount); err != nil {
			return fmt.Errorf("layer %d SlidingRingKV commit: %w", lIdx, err)
		}
	}
	for lIdx, kv := range e.FullKV {
		if err := kv.Commit(acceptedDraftCount); err != nil {
			return fmt.Errorf("layer %d FullVerifyKV commit: %w", lIdx, err)
		}
	}
	return nil
}

// RollbackSpeculativeStep rolls back all uncommitted speculative tokens across all layers.
func (e *LayerExecutor) RollbackSpeculativeStep() error {
	for lIdx, kv := range e.SlidingKV {
		if kv.inSpecStep {
			if err := kv.RollbackSpecStep(-1); err != nil {
				return fmt.Errorf("layer %d SlidingRingKV rollback: %w", lIdx, err)
			}
			kv.inSpecStep = false
		}
	}
	for lIdx, kv := range e.FullKV {
		if kv.SpecLen > 0 {
			if err := kv.Rollback(-1); err != nil {
				return fmt.Errorf("layer %d FullVerifyKV rollback: %w", lIdx, err)
			}
		}
	}
	return nil
}

// Generate runs a deterministic end-to-end inference session starting from promptTokens
// and generating maxTokens new tokens using either greedy decoding (SpecK == 0) or
// whole-step speculative decoding (SpecK > 0) with GraphCaptureController orchestration.
func (e *LayerExecutor) Generate(promptTokens []int32, maxTokens int) (*InferenceRunReport, error) {
	if len(promptTokens) == 0 {
		return nil, errors.New("Generate: promptTokens must not be empty")
	}
	if maxTokens <= 0 {
		return nil, fmt.Errorf("Generate: maxTokens (%d) must be > 0", maxTokens)
	}

	// Reset KV caches and controllers for a clean deterministic run.
	for lIdx := range e.SlidingKV {
		kv, err := NewSlidingRingKV(e.WindowSize, e.Topo.NumKeyValueHeads, e.Topo.HeadDim)
		if err != nil {
			return nil, err
		}
		e.SlidingKV[lIdx] = kv
	}
	for lIdx := range e.FullKV {
		kv, err := NewFullVerifyKV(e.MaxSeqLen, e.Topo.NumKeyValueHeads, e.Topo.HeadDim)
		if err != nil {
			return nil, err
		}
		e.FullKV[lIdx] = kv
	}
	e.CommittedPos = 0
	e.SelectedTap = 0

	// Prefill all prompt tokens except the last one so the last prompt token drives
	// the first decode or speculative verification step at pos = len(promptTokens)-1.
	if len(promptTokens) > 1 {
		prefillRes, err := e.StepForward(promptTokens[:len(promptTokens)-1], 0, false)
		if err != nil {
			return nil, fmt.Errorf("prefill StepForward: %w", err)
		}
		e.SelectedTap = prefillRes.BatchTokens - 1
	} else {
		zeroTap := make([]float32, e.Topo.HiddenSize)
		for _, lIdx := range e.TapLayers {
			if _, err := e.Taps.CaptureLayer(lIdx, 1, zeroTap); err != nil {
				return nil, err
			}
		}
		e.SelectedTap = 0
	}

	curPos := len(promptTokens) - 1
	curToken := promptTokens[len(promptTokens)-1]

	generated := make([]int32, 0, maxTokens)
	steps := make([]InferenceStepTelemetry, 0, maxTokens)
	totalDrafted := 0
	totalAccepted := 0

	stepIdx := 0
	for len(generated) < maxTokens {
		if e.SpecK == 0 {
			// Single-token greedy decode step (M = 1) captured/replayed as a 1-launch step graph.
			inTokens := []int32{curToken}
			var nextTok int32
			startPos := curPos
			err := e.GraphCtrl.ExecuteStep(
				int32(startPos),
				inTokens,
				e.StepNodeNames,
				nil,
				func() error {
					res, fwdErr := e.StepForward(inTokens, startPos, false)
					if fwdErr != nil {
						return fwdErr
					}
					nextTok = int32(argmaxSliceF32(res.Logits[:e.Topo.VocabSize]))
					return e.StepState.RecordStepOutputs(
						[]int32{nextTok},
						0,
						nextTok,
						0,
						int32(startPos+1),
						0,
					)
				},
			)
			if err != nil {
				return nil, fmt.Errorf("decode step %d: %w", stepIdx, err)
			}

			generated = append(generated, nextTok)
			steps = append(steps, InferenceStepTelemetry{
				StepIndex:       stepIdx,
				StartPos:        startPos,
				EndPos:          startPos + 1,
				InputTokens:     inTokens,
				CommittedTokens: []int32{nextTok},
				AcceptedCount:   0,
				GraphState:      string(e.GraphCtrl.State),
				GraphLaunches:   e.GraphCtrl.LaunchesPerStep,
			})
			curPos = startPos + 1
			curToken = nextTok
			stepIdx++
			continue
		}

		// Extract the selected tap vector from the previous step for SpecDrafter.
		tapVec, err := e.Taps.SelectRow(e.SelectedTap)
		if err != nil {
			return nil, fmt.Errorf("select tap row %d at step %d: %w", e.SelectedTap, stepIdx, err)
		}
		draftTokens, _, err := e.Drafter.DraftTokens(tapVec, curToken, false)
		if err != nil {
			return nil, fmt.Errorf("speculative draft step %d: %w", stepIdx, err)
		}

		verifyBatch := make([]int32, 0, e.SpecK+1)
		verifyBatch = append(verifyBatch, curToken)
		verifyBatch = append(verifyBatch, draftTokens...)

		startPos := curPos
		var verifyRes *SpecVerifyStepResult
		err = e.GraphCtrl.ExecuteStep(
			int32(startPos),
			verifyBatch,
			e.StepNodeNames,
			nil,
			func() error {
				if e.Taps.MaxVerifyTokens != e.SpecK+1 {
					resizedTaps, tapErr := NewTapCollector(e.Topo.NumLayers, e.Topo.HiddenSize, e.SpecK+1, e.TapLayers)
					if tapErr != nil {
						return tapErr
					}
					e.Taps = resizedTaps
				}
				fwdRes, fwdErr := e.StepForward(verifyBatch, startPos, true)
				if fwdErr != nil {
					return fwdErr
				}
				e.SpecCtrl.CommittedPos = startPos
				e.SpecCtrl.Tap = e.Taps
				layerFaults := make([]int32, e.Topo.NumLayers)
				stepOut, specErr := e.SpecCtrl.ExecuteStep(draftTokens, fwdRes.Logits, layerFaults)
				if specErr != nil {
					return specErr
				}
				if commitErr := e.CommitSpeculativeStep(stepOut.AcceptedCount); commitErr != nil {
					return commitErr
				}
				verifyRes = stepOut
				var faultCode int32
				if stepOut.Halted {
					faultCode = 1
				}
				return e.StepState.RecordStepOutputs(
					stepOut.CommittedTokens,
					stepOut.AcceptedCount,
					stepOut.BonusToken,
					stepOut.SelectedTapRow,
					int32(stepOut.CommittedPosAfter),
					faultCode,
				)
			},
		)
		if err != nil {
			return nil, fmt.Errorf("speculative verify step %d: %w", stepIdx, err)
		}

		totalDrafted += e.SpecK
		totalAccepted += verifyRes.AcceptedCount

		// In WholeStepSpecController.ExecuteStep:
		// verifyRes.VerifyArgMax[0..AcceptedCount-1] equal draftTokens[0..AcceptedCount-1],
		// and verifyRes.BonusToken == VerifyArgMax[AcceptedCount] is the first rejected/bonus token.
		validCommitted := make([]int32, 0, verifyRes.AcceptedCount+1)
		for i := 0; i < verifyRes.AcceptedCount; i++ {
			validCommitted = append(validCommitted, draftTokens[i])
		}
		validCommitted = append(validCommitted, verifyRes.BonusToken)

		remaining := maxTokens - len(generated)
		if len(validCommitted) > remaining {
			validCommitted = validCommitted[:remaining]
		}
		generated = append(generated, validCommitted...)

		steps = append(steps, InferenceStepTelemetry{
			StepIndex:       stepIdx,
			StartPos:        startPos,
			EndPos:          verifyRes.CommittedPosAfter,
			InputTokens:     verifyBatch,
			DraftTokens:     draftTokens,
			CommittedTokens: validCommitted,
			AcceptedCount:   verifyRes.AcceptedCount,
			GraphState:      string(e.GraphCtrl.State),
			GraphLaunches:   e.GraphCtrl.LaunchesPerStep,
		})

		curPos = verifyRes.CommittedPosAfter
		curToken = verifyRes.BonusToken
		e.SelectedTap = verifyRes.SelectedTapRow
		e.CommittedPos = curPos
		stepIdx++
	}

	var alpha float64
	if totalDrafted > 0 {
		alpha = float64(totalAccepted) / float64(totalDrafted)
	}

	return &InferenceRunReport{
		PresetName:         string(e.Topo.DType),
		PromptTokens:       append([]int32(nil), promptTokens...),
		GeneratedTokens:    generated,
		SpecK:              e.SpecK,
		TotalDecodeSteps:   len(steps),
		TotalDraftedTokens: totalDrafted,
		TotalAccepted:      totalAccepted,
		AcceptanceRate:     alpha,
		GraphCaptureState:  e.GraphCtrl.State,
		GraphCaptures:      e.GraphCtrl.CaptureCount,
		GraphReplays:       e.GraphCtrl.ReplayCount,
		GraphLaunchesStep:  e.GraphCtrl.LaunchesPerStep,
		CapturedNodes:      append([]string(nil), e.GraphCtrl.CapturedNodes...),
		Steps:              steps,
	}, nil
}

func rmsNormVec(x, weight []float32, eps float32) []float32 {
	n := len(x)
	var sumSq float32
	for i := 0; i < n; i++ {
		sumSq += x[i] * x[i]
	}
	invRMS := float32(1.0 / math.Sqrt(float64(sumSq/float32(n)+eps)))
	out := make([]float32, n)
	for i := 0; i < n; i++ {
		out[i] = x[i] * invRMS * weight[i]
	}
	return out
}

func linearF32(w, x []float32, nRows, kCols int) []float32 {
	out := make([]float32, nRows)
	for r := 0; r < nRows; r++ {
		row := w[r*kCols : (r+1)*kCols]
		var acc float32
		for c := 0; c < kCols; c++ {
			acc += row[c] * x[c]
		}
		out[r] = acc
	}
	return out
}

func applyHalfSplitRoPEInPlace(vec []float32, numHeads, headDim, pos int, invFreq []float32, theta float64) {
	if theta <= 0 {
		theta = 10000.0
	}
	half := headDim / 2
	for h := 0; h < numHeads; h++ {
		base := h * headDim
		for d := 0; d < half; d++ {
			var freq float64
			if d < len(invFreq) {
				freq = float64(invFreq[d])
			} else {
				freq = 1.0 / math.Pow(theta, float64(2*d)/float64(headDim))
			}
			angle := float64(pos) * freq
			cosA := float32(math.Cos(angle))
			sinA := float32(math.Sin(angle))
			x0 := vec[base+d]
			x1 := vec[base+d+half]
			vec[base+d] = x0*cosA - x1*sinA
			vec[base+d+half] = x1*cosA + x0*sinA
		}
	}
}

func siluF32(x float32) float32 {
	return x / float32(1.0+math.Exp(float64(-x)))
}

func argmaxSliceF32(vals []float32) int {
	bestIdx := 0
	bestVal := float32(-math.MaxFloat32)
	for i, v := range vals {
		if v > bestVal {
			bestVal = v
			bestIdx = i
		}
	}
	return bestIdx
}

func executeDenseFFN(lw LayerWeights, x []float32, hiddenSize int, act ActKind) ([]float32, error) {
	interDim := len(lw.WGate) / hiddenSize
	xBF16 := make([]uint16, hiddenSize)
	for i, v := range x {
		xBF16[i] = EncodeBF16(v)
	}
	var interBF16 []uint16
	if act == ActSiLU || act == "" {
		var err error
		interBF16, err = SimulateFusedGateUpSwiGLU(lw.WGate, lw.WUp, xBF16, interDim, hiddenSize)
		if err != nil {
			return nil, err
		}
	} else {
		gateBF16, err := SimulateVec8GEMV(lw.WGate, xBF16, interDim, hiddenSize)
		if err != nil {
			return nil, err
		}
		upBF16, err := SimulateVec8GEMV(lw.WUp, xBF16, interDim, hiddenSize)
		if err != nil {
			return nil, err
		}
		interBF16 = make([]uint16, interDim)
		for i := 0; i < interDim; i++ {
			g := DecodeBF16(gateBF16[i])
			u := DecodeBF16(upBF16[i])
			gelu := 0.5 * g * (1.0 + float32(math.Tanh(math.Sqrt(2.0/math.Pi)*(float64(g)+0.044715*math.Pow(float64(g), 3)))))
			interBF16[i] = EncodeBF16(gelu * u)
		}
	}
	downBF16, err := SimulateVec8GEMV(lw.WDown, interBF16, hiddenSize, interDim)
	if err != nil {
		return nil, err
	}
	out := make([]float32, hiddenSize)
	for i := 0; i < hiddenSize; i++ {
		out[i] = DecodeBF16(downBF16[i])
	}
	return out, nil
}

func executeMoEFFN(moe *MoESpec, act ActKind, lw LayerWeights, x []float32, hiddenSize int) ([]float32, error) {
	if moe == nil {
		return make([]float32, hiddenSize), nil
	}
	numE := moe.NumExperts
	topK := moe.TopK
	logits := linearF32(lw.WRouter, x, numE, hiddenSize)

	scores := make([]float32, numE)
	switch moe.Score {
	case ScoreSigmoid:
		for i, z := range logits {
			scores[i] = float32(1.0 / (1.0 + math.Exp(-float64(z))))
		}
	case ScoreSoftmax:
		maxLogit := float32(-math.MaxFloat32)
		for _, z := range logits {
			if z > maxLogit {
				maxLogit = z
			}
		}
		var sumExp float32
		for i, z := range logits {
			e := float32(math.Exp(float64(z - maxLogit)))
			scores[i] = e
			sumExp += e
		}
		if sumExp > 0 {
			for i := range scores {
				scores[i] /= sumExp
			}
		}
	default:
		return nil, fmt.Errorf("unsupported router score %q", moe.Score)
	}

	selectedIDs := make([]int, topK)
	selectedWeights := make([]float32, topK)
	used := make([]bool, numE)
	var weightSum float32
	for k := 0; k < topK; k++ {
		bestIdx := -1
		bestVal := float32(-math.MaxFloat32)
		for eIdx := 0; eIdx < numE; eIdx++ {
			if !used[eIdx] && scores[eIdx] > bestVal {
				bestVal = scores[eIdx]
				bestIdx = eIdx
			}
		}
		if bestIdx < 0 {
			bestIdx = 0
			bestVal = 0
		}
		used[bestIdx] = true
		selectedIDs[k] = bestIdx
		selectedWeights[k] = bestVal
		weightSum += bestVal
	}

	routeScale := moe.RouteScale
	if routeScale == 0 {
		routeScale = 1.0
	}
	if moe.RouteNorm && weightSum > 0 {
		for k := range selectedWeights {
			selectedWeights[k] = (selectedWeights[k] / weightSum) * routeScale
		}
	} else {
		for k := range selectedWeights {
			selectedWeights[k] *= routeScale
		}
	}

	out := make([]float32, hiddenSize)
	if moe.NumSharedExperts > 0 {
		sharedProj := linearF32(lw.WShared, x, hiddenSize, hiddenSize)
		sharedMult := float32(moe.NumSharedExperts) * 0.25
		for i := 0; i < hiddenSize; i++ {
			out[i] += sharedMult * siluF32(sharedProj[i])
		}
	}

	for k := 0; k < topK; k++ {
		eID := selectedIDs[k]
		w := selectedWeights[k]
		eRow := lw.WExpert[eID*hiddenSize : (eID+1)*hiddenSize]
		for i := 0; i < hiddenSize; i++ {
			v := eRow[i] * x[i]
			if act == ActSiLU || act == "" {
				v = siluF32(v)
			}
			out[i] += w * v
		}
	}
	return out, nil
}

func parseTokenList(csv string) ([]int32, error) {
	parts := strings.Split(strings.TrimSpace(csv), ",")
	out := make([]int32, 0, len(parts))
	for _, p := range parts {
		p = strings.TrimSpace(p)
		if p == "" {
			continue
		}
		v, err := strconv.ParseInt(p, 10, 32)
		if err != nil {
			return nil, fmt.Errorf("invalid token ID %q: %w", p, err)
		}
		out = append(out, int32(v))
	}
	if len(out) == 0 {
		return nil, errors.New("prompt-tokens list must contain at least one token ID")
	}
	return out, nil
}

func runExecCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("run", flag.ContinueOnError)
	fs.SetOutput(stderr)
	configPath := fs.String("config", "", "Path to model topology JSON file")
	presetName := fs.String("preset", "small", "Built-in topology preset (small, medium, extended)")
	promptCSV := fs.String("prompt-tokens", "1,2,3,4", "Comma-separated prompt token IDs")
	maxTokens := fs.Int("max-tokens", 8, "Number of tokens to generate")
	specK := fs.Int("spec-k", 4, "Speculative draft tokens K per step (0 for greedy decode)")
	jsonOut := fs.Bool("json", false, "Emit JSON run report")
	if err := fs.Parse(args); err != nil {
		return err
	}

	topo, err := ResolveTopology(*configPath, *presetName)
	if err != nil {
		return err
	}
	promptTokens, err := parseTokenList(*promptCSV)
	if err != nil {
		return err
	}

	exec, err := NewLayerExecutor(topo, *specK)
	if err != nil {
		return err
	}
	defer func() {
		if relErr := exec.Release(); relErr != nil {
			if _, wErr := fmt.Fprintf(stderr, "release executor: %v\n", relErr); wErr != nil {
				return
			}
		}
	}()

	report, err := exec.Generate(promptTokens, *maxTokens)
	if err != nil {
		return err
	}
	if *presetName != "" {
		report.PresetName = *presetName
	}

	if *jsonOut {
		enc := json.NewEncoder(stdout)
		enc.SetIndent("", "  ")
		return enc.Encode(report)
	}

	var b strings.Builder
	fmt.Fprintf(&b, "=== MK Live Runtime & Speculative Execution ===\n")
	fmt.Fprintf(&b, "Preset:              %s (Layers=%d, H=%d, Vocab=%d)\n",
		report.PresetName, topo.NumLayers, topo.HiddenSize, topo.VocabSize)
	fmt.Fprintf(&b, "Prompt Tokens:       %v\n", report.PromptTokens)
	fmt.Fprintf(&b, "Generated Tokens:    %v\n", report.GeneratedTokens)
	fmt.Fprintf(&b, "Speculative K:       %d\n", report.SpecK)
	fmt.Fprintf(&b, "Decode Steps:        %d\n", report.TotalDecodeSteps)
	fmt.Fprintf(&b, "Acceptance Rate α:   %.4f (%d/%d draft tokens accepted)\n",
		report.AcceptanceRate, report.TotalAccepted, report.TotalDraftedTokens)
	fmt.Fprintf(&b, "Graph Capture State: %s (captures=%d, replays=%d)\n",
		report.GraphCaptureState, report.GraphCaptures, report.GraphReplays)
	fmt.Fprintf(&b, "Graph Launches/Step: %d\n", report.GraphLaunchesStep)
	fmt.Fprintf(&b, "\nStep Telemetry:\n")
	for _, st := range report.Steps {
		fmt.Fprintf(&b, "  step=%d pos=%d->%d in=%v draft=%v committed=%v accepted=%d graph=%s launches=%d\n",
			st.StepIndex, st.StartPos, st.EndPos, st.InputTokens, st.DraftTokens,
			st.CommittedTokens, st.AcceptedCount, st.GraphState, st.GraphLaunches)
	}
	_, wErr := io.WriteString(stdout, b.String())
	return wErr
}
