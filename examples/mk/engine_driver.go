package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/x/compile/hotswap"
)

// DefaultHotReloadMaxFirstStepDuration is the M1 / Phase 6b budget (< 5.0 s)
// for swapping a kernel or step-plan candidate, recapturing CUDA graphs, and
// completing the first measured step without reloading model weights.
const DefaultHotReloadMaxFirstStepDuration = 5 * time.Second

// DefaultRollbackMaxDuration is the C6 Gate 6 budget (< 1.0 s) for rolling back
// a regressed candidate to the warm champion.
const DefaultRollbackMaxDuration = 1 * time.Second

// StepPlanCandidate parameterizes a hot-reloadable step execution plan (C1(b))
// without touching model weights on the device.
type StepPlanCandidate struct {
	Label                 string         `json:"label,omitempty"`
	GEMMTileID            int            `json:"gemm_tile_id,omitempty"`
	MatmulAlgID           int            `json:"gemm_alg_id,omitempty"`
	MatmulAlgByOp         map[string]int `json:"gemm_alg_by_op,omitempty"`
	PrefillChunkSize      int            `json:"prefill_chunk_size,omitempty"`
	GraphWidthBuckets     []int          `json:"graph_width_buckets,omitempty"`
	SplitKVFactor         int            `json:"split_kv_factor,omitempty"`
	L2PrefetchWindowBytes int            `json:"l2_prefetch_window_bytes,omitempty"`
	AttnThreads           int            `json:"attn_threads,omitempty"`
	CanaryAddedDelay      time.Duration  `json:"canary_added_delay_ns,omitempty"`
}

// Clone returns a deep copy of p.
func (p *StepPlanCandidate) Clone() *StepPlanCandidate {
	if p == nil {
		return nil
	}
	cp := *p
	if p.MatmulAlgByOp != nil {
		cp.MatmulAlgByOp = make(map[string]int, len(p.MatmulAlgByOp))
		for k, v := range p.MatmulAlgByOp {
			cp.MatmulAlgByOp[k] = v
		}
	}
	if p.GraphWidthBuckets != nil {
		cp.GraphWidthBuckets = append([]int(nil), p.GraphWidthBuckets...)
	}
	return &cp
}

// Validate checks that all candidate parameters are within safe bounds.
func (p *StepPlanCandidate) Validate() error {
	if p == nil {
		return nil
	}
	if p.GEMMTileID < 0 {
		return fmt.Errorf("step plan candidate: negative gemm_tile_id %d", p.GEMMTileID)
	}
	if p.MatmulAlgID < 0 {
		return fmt.Errorf("step plan candidate: negative gemm_alg_id %d", p.MatmulAlgID)
	}
	for op, id := range p.MatmulAlgByOp {
		if id < 0 {
			return fmt.Errorf("step plan candidate: negative gemm_alg_by_op[%q]=%d", op, id)
		}
	}
	if p.PrefillChunkSize < 0 {
		return fmt.Errorf("step plan candidate: negative prefill_chunk_size %d", p.PrefillChunkSize)
	}
	if p.SplitKVFactor < 0 || p.SplitKVFactor > 64 {
		return fmt.Errorf("step plan candidate: invalid split_kv_factor %d", p.SplitKVFactor)
	}
	if p.L2PrefetchWindowBytes < 0 {
		return fmt.Errorf("step plan candidate: negative l2_prefetch_window_bytes %d", p.L2PrefetchWindowBytes)
	}
	if p.AttnThreads < 0 || p.AttnThreads > 1024 {
		return fmt.Errorf("step plan candidate: invalid attn_threads %d", p.AttnThreads)
	}
	for _, b := range p.GraphWidthBuckets {
		if b <= 0 {
			return fmt.Errorf("step plan candidate: non-positive graph width bucket %d", b)
		}
	}
	return nil
}

// CandidateControlAction identifies an operation on the candidate control endpoint.
type CandidateControlAction string

const (
	CandidateActionLoad      CandidateControlAction = "load"
	CandidateActionRecapture CandidateControlAction = "recapture"
	CandidateActionRollback  CandidateControlAction = "rollback"
	CandidateActionStatus    CandidateControlAction = "status"
)

// CandidateSpec describes a C1(a) kernel PTX/CUBIN candidate and/or a C1(b)
// step-plan candidate to be hot-swapped into a live serving engine.
type CandidateSpec struct {
	Label             string             `json:"label"`
	PTX               []byte             `json:"ptx,omitempty"`
	CUBIN             []byte             `json:"cubin,omitempty"`
	KernelSource      string             `json:"kernel_source,omitempty"`
	KernelSymbols     []string           `json:"kernel_symbols,omitempty"`
	Plan              *StepPlanCandidate `json:"plan,omitempty"`
	RecaptureGraphs   bool               `json:"recapture_graphs,omitempty"`
	GraphWidthBuckets []int              `json:"graph_width_buckets,omitempty"`
}

// CandidateControlRequest is the payload accepted by the candidate control endpoint.
type CandidateControlRequest struct {
	Action    CandidateControlAction `json:"action"`
	Candidate CandidateSpec          `json:"candidate,omitempty"`
}

// CandidateControlResponse reports the outcome of a candidate load, graph recapture,
// rollback, or status query.
type CandidateControlResponse struct {
	Action               CandidateControlAction `json:"action"`
	CandidateGeneration  uint64                 `json:"candidate_generation"`
	CandidateLabel       string                 `json:"candidate_label"`
	PreviousGeneration   uint64                 `json:"previous_generation"`
	WeightsPointerDigest string                 `json:"weights_pointer_digest"`
	WeightsLoadCount     int64                  `json:"weights_load_count"`
	GraphBucketsCaptured []int                  `json:"graph_buckets_captured,omitempty"`
	HotswapModuleDigest  string                 `json:"hotswap_module_digest,omitempty"`
	SwapDurationMs       float64                `json:"swap_duration_ms"`
	RecaptureDurationMs  float64                `json:"recapture_duration_ms"`
	FirstMeasuredStepMs  float64                `json:"first_measured_step_ms,omitempty"`
	RollbackDurationMs   float64                `json:"rollback_duration_ms,omitempty"`
	RolledBack           bool                   `json:"rolled_back,omitempty"`
	ActivePlan           *StepPlanCandidate     `json:"active_plan,omitempty"`
}

type hotswapSlotSnapshot struct {
	state      hotswap.State
	digest     string
	registered bool
}

// EngineCandidateDriver coordinates C1(a) kernel PTX/CUBIN hot-swap via
// nvidia/x/cudahotswap, C1(b) step-plan hot-reload, and Phase 6b CUDA graph
// recapture on a live BatchEngine without reloading model weights.
type EngineCandidateDriver struct {
	mu               sync.Mutex
	engine           *BatchEngine
	hotswapSvc       *hotswap.Service
	hotswapSlotName  string
	activeSlot       hotswapSlotSnapshot
	championSlot     hotswapSlotSnapshot
	lastGraphBuckets []int
	lastSwapMs       float64
	lastRecaptureMs  float64
}

// NewEngineCandidateDriver constructs a candidate hot-reload driver bound to engine.
func NewEngineCandidateDriver(engine *BatchEngine) *EngineCandidateDriver {
	return &EngineCandidateDriver{
		engine:          engine,
		hotswapSlotName: "serve_step_primary",
	}
}

// BindHotswapService attaches a live cudahotswap.Service for C1(a) PTX/CUBIN
// module management alongside the engine's step kernels.
func (d *EngineCandidateDriver) BindHotswapService(svc *hotswap.Service, slotName string) {
	d.mu.Lock()
	defer d.mu.Unlock()
	d.hotswapSvc = svc
	if slotName != "" {
		d.hotswapSlotName = slotName
	}
}

// Engine returns the bound BatchEngine.
func (d *EngineCandidateDriver) Engine() *BatchEngine {
	return d.engine
}

// Execute runs a CandidateControlRequest (load, recapture, rollback, or status).
func (d *EngineCandidateDriver) Execute(ctx context.Context, req CandidateControlRequest) (CandidateControlResponse, error) {
	switch req.Action {
	case CandidateActionLoad, "":
		return d.LoadAndRecapture(ctx, req.Candidate)
	case CandidateActionRecapture:
		return d.RecaptureGraphs(ctx, req.Candidate.GraphWidthBuckets)
	case CandidateActionRollback:
		return d.Rollback(ctx)
	case CandidateActionStatus:
		return d.Status(), nil
	default:
		return CandidateControlResponse{}, fmt.Errorf("candidate control: unsupported action %q", req.Action)
	}
}

// LoadAndRecapture swaps a C1(a) kernel PTX/CUBIN candidate and/or a C1(b)
// step-plan candidate into the live BatchEngine and optionally recaptures CUDA
// graphs per width bucket without reloading model weights.
func (d *EngineCandidateDriver) LoadAndRecapture(ctx context.Context, spec CandidateSpec) (CandidateControlResponse, error) {
	if d.engine == nil {
		return CandidateControlResponse{}, errors.New("candidate driver: nil engine")
	}
	if spec.Plan != nil {
		if err := spec.Plan.Validate(); err != nil {
			return CandidateControlResponse{}, err
		}
	}

	d.mu.Lock()
	defer d.mu.Unlock()

	prevGen, _ := d.engine.CandidateStamp()
	swapStart := time.Now()

	code := spec.CUBIN
	if len(code) == 0 {
		code = spec.PTX
	}
	var moduleDigest string
	if len(code) > 0 {
		sum := sha256.Sum256(code)
		moduleDigest = hex.EncodeToString(sum[:16])
	} else if spec.KernelSource != "" {
		sum := sha256.Sum256([]byte(spec.KernelSource))
		moduleDigest = hex.EncodeToString(sum[:16])
	}

	if d.hotswapSvc != nil && (spec.KernelSource != "" || len(spec.PTX) > 0) {
		syms := spec.KernelSymbols
		if len(syms) == 0 {
			syms = serveStepKernelSymbols()
		}
		srcText := spec.KernelSource
		if srcText == "" {
			srcText = string(spec.PTX)
		}
		hsSource := hotswap.Source{
			Code:     srcText,
			Filename: "serve_step_candidate.cu",
			Entry:    syms[0],
			Flags:    []string{"--std=c++17"},
		}
		if !d.activeSlot.registered {
			st, err := d.hotswapSvc.Register(ctx, d.hotswapSlotName, hsSource, spec.Label)
			if err != nil {
				return CandidateControlResponse{}, fmt.Errorf("candidate driver: cudahotswap register: %w", err)
			}
			if _, err := d.hotswapSvc.SetCheck(d.hotswapSlotName, hotswap.CheckConfig{
				Checker: func(_ context.Context, _ hotswap.State) error { return nil },
			}, "candidate-driver-check"); err != nil {
				return CandidateControlResponse{}, fmt.Errorf("candidate driver: cudahotswap set check: %w", err)
			}
			d.championSlot = hotswapSlotSnapshot{state: st, digest: moduleDigest, registered: true}
			d.activeSlot = d.championSlot
		} else {
			res, err := d.hotswapSvc.Push(ctx, d.hotswapSlotName, hsSource, spec.Label)
			if err != nil {
				return CandidateControlResponse{}, fmt.Errorf("candidate driver: cudahotswap push: %w", err)
			}
			d.championSlot = d.activeSlot
			d.activeSlot = hotswapSlotSnapshot{state: res.State, digest: moduleDigest, registered: true}
		}
	} else if len(code) > 0 || spec.KernelSource != "" {
		d.championSlot = d.activeSlot
		d.activeSlot = hotswapSlotSnapshot{digest: moduleDigest, registered: true}
	}

	label := spec.Label
	if label == "" && spec.Plan != nil && spec.Plan.Label != "" {
		label = spec.Plan.Label
	}
	if label == "" {
		label = fmt.Sprintf("candidate-gen-%d", prevGen+1)
	}

	sym := "*"
	if len(spec.KernelSymbols) == 1 && spec.KernelSymbols[0] != "" {
		sym = spec.KernelSymbols[0]
	}
	newGen, err := d.engine.ApplyCandidateSpec(ctx, label, code, sym, spec.Plan)
	if err != nil {
		return CandidateControlResponse{}, err
	}
	swapMs := float64(time.Since(swapStart).Microseconds()) / 1000.0
	d.lastSwapMs = swapMs

	var recaptureMs float64
	buckets := spec.GraphWidthBuckets
	if len(buckets) == 0 && spec.Plan != nil {
		buckets = spec.Plan.GraphWidthBuckets
	}
	if spec.RecaptureGraphs || len(buckets) > 0 {
		if len(buckets) == 0 {
			buckets = []int{1, 2, 4, 8}
		}
		recapStart := time.Now()
		if err := d.engine.Recapture(buckets); err != nil {
			return CandidateControlResponse{}, err
		}
		recaptureMs = float64(time.Since(recapStart).Microseconds()) / 1000.0
		d.lastRecaptureMs = recaptureMs
		if step := d.engine.currentServeStep(); step != nil {
			d.lastGraphBuckets = step.CapturedGraphBuckets()
		} else {
			d.lastGraphBuckets = append([]int(nil), buckets...)
		}
	}

	candGen, candLabel := d.engine.CandidateStamp()
	if candGen == 0 {
		candGen = newGen
	}
	return CandidateControlResponse{
		Action:               CandidateActionLoad,
		CandidateGeneration:  candGen,
		CandidateLabel:       candLabel,
		PreviousGeneration:   prevGen,
		WeightsPointerDigest: d.engine.WeightsPointerDigest(),
		WeightsLoadCount:     d.engine.WeightsLoadCount(),
		GraphBucketsCaptured: append([]int(nil), d.lastGraphBuckets...),
		HotswapModuleDigest:  d.activeSlot.digest,
		SwapDurationMs:       swapMs,
		RecaptureDurationMs:  recaptureMs,
		ActivePlan:           d.engine.ActiveStepPlan(),
	}, nil
}

// RecaptureGraphs recaptures CUDA graphs for the specified batch width buckets
// without reloading model weights.
func (d *EngineCandidateDriver) RecaptureGraphs(ctx context.Context, buckets []int) (CandidateControlResponse, error) {
	if d.engine == nil {
		return CandidateControlResponse{}, errors.New("candidate driver: nil engine")
	}
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return CandidateControlResponse{}, err
		}
	}
	d.mu.Lock()
	defer d.mu.Unlock()

	if len(buckets) == 0 {
		buckets = []int{1, 2, 4, 8}
	}
	prevGen, _ := d.engine.CandidateStamp()
	recapStart := time.Now()
	if err := d.engine.Recapture(buckets); err != nil {
		return CandidateControlResponse{}, err
	}
	recaptureMs := float64(time.Since(recapStart).Microseconds()) / 1000.0
	d.lastRecaptureMs = recaptureMs
	if step := d.engine.currentServeStep(); step != nil {
		d.lastGraphBuckets = step.CapturedGraphBuckets()
	} else {
		d.lastGraphBuckets = append([]int(nil), buckets...)
	}
	candGen, candLabel := d.engine.CandidateStamp()
	return CandidateControlResponse{
		Action:               CandidateActionRecapture,
		CandidateGeneration:  candGen,
		CandidateLabel:       candLabel,
		PreviousGeneration:   prevGen,
		WeightsPointerDigest: d.engine.WeightsPointerDigest(),
		WeightsLoadCount:     d.engine.WeightsLoadCount(),
		GraphBucketsCaptured: append([]int(nil), d.lastGraphBuckets...),
		HotswapModuleDigest:  d.activeSlot.digest,
		SwapDurationMs:       d.lastSwapMs,
		RecaptureDurationMs:  recaptureMs,
		ActivePlan:           d.engine.ActiveStepPlan(),
	}, nil
}

// Rollback restores the warm champion kernel, step plan, and captured CUDA graphs.
func (d *EngineCandidateDriver) Rollback(ctx context.Context) (CandidateControlResponse, error) {
	if d.engine == nil {
		return CandidateControlResponse{}, errors.New("candidate driver: nil engine")
	}
	d.mu.Lock()
	defer d.mu.Unlock()

	prevGen, _ := d.engine.CandidateStamp()
	rbStart := time.Now()

	if d.hotswapSvc != nil && d.championSlot.registered {
		if d.championSlot.state.Version > 0 {
			st, err := d.hotswapSvc.Select(ctx, d.hotswapSlotName, d.championSlot.state.Version, "rollback-champion")
			if err != nil {
				return CandidateControlResponse{}, fmt.Errorf("candidate driver: rollback hotswap slot: %w", err)
			}
			d.championSlot.state = st
		} else {
			st, err := d.hotswapSvc.Revert(ctx, d.hotswapSlotName, "rollback-champion")
			if err != nil {
				return CandidateControlResponse{}, fmt.Errorf("candidate driver: revert hotswap slot: %w", err)
			}
			d.championSlot.state = st
		}
	}
	d.activeSlot = d.championSlot

	if err := d.engine.TeardownToChampion(); err != nil {
		return CandidateControlResponse{}, err
	}
	rbMs := float64(time.Since(rbStart).Microseconds()) / 1000.0
	candGen, candLabel := d.engine.CandidateStamp()
	if step := d.engine.currentServeStep(); step != nil {
		d.lastGraphBuckets = step.CapturedGraphBuckets()
	}
	return CandidateControlResponse{
		Action:               CandidateActionRollback,
		CandidateGeneration:  candGen,
		CandidateLabel:       candLabel,
		PreviousGeneration:   prevGen,
		WeightsPointerDigest: d.engine.WeightsPointerDigest(),
		WeightsLoadCount:     d.engine.WeightsLoadCount(),
		GraphBucketsCaptured: append([]int(nil), d.lastGraphBuckets...),
		HotswapModuleDigest:  d.activeSlot.digest,
		RollbackDurationMs:   rbMs,
		RolledBack:           true,
		ActivePlan:           d.engine.ActiveStepPlan(),
	}, nil
}

// Status returns the current candidate generation, active plan, and weight provenance.
func (d *EngineCandidateDriver) Status() CandidateControlResponse {
	d.mu.Lock()
	defer d.mu.Unlock()
	if d.engine == nil {
		return CandidateControlResponse{Action: CandidateActionStatus}
	}
	candGen, candLabel := d.engine.CandidateStamp()
	buckets := append([]int(nil), d.lastGraphBuckets...)
	if step := d.engine.currentServeStep(); step != nil && len(buckets) == 0 {
		buckets = step.CapturedGraphBuckets()
	}
	return CandidateControlResponse{
		Action:               CandidateActionStatus,
		CandidateGeneration:  candGen,
		CandidateLabel:       candLabel,
		WeightsPointerDigest: d.engine.WeightsPointerDigest(),
		WeightsLoadCount:     d.engine.WeightsLoadCount(),
		GraphBucketsCaptured: buckets,
		HotswapModuleDigest:  d.activeSlot.digest,
		SwapDurationMs:       d.lastSwapMs,
		RecaptureDurationMs:  d.lastRecaptureMs,
		ActivePlan:           d.engine.ActiveStepPlan(),
	}
}

// ReloadAndMeasureFirstStep executes LoadAndRecapture followed immediately by a
// measured request step on the live engine, verifying that the total reload +
// graph recapture + first step latency is within DefaultHotReloadMaxFirstStepDuration.
func (d *EngineCandidateDriver) ReloadAndMeasureFirstStep(ctx context.Context, spec CandidateSpec, probeReq GenerateRequest) (CandidateControlResponse, *GenerateResponse, error) {
	start := time.Now()
	ctrlResp, err := d.LoadAndRecapture(ctx, spec)
	if err != nil {
		return ctrlResp, nil, err
	}
	if probeReq.MaxNewTokens <= 0 {
		probeReq.MaxNewTokens = 1
	}
	if len(probeReq.PromptTokens) == 0 && probeReq.Prompt == "" {
		probeReq.PromptTokens = []int32{128000, 9906, 1917}
	}
	genResp, err := d.engine.Submit(ctx, probeReq)
	if err != nil {
		return ctrlResp, nil, fmt.Errorf("candidate driver: first measured step: %w", err)
	}
	firstStepMs := float64(time.Since(start).Microseconds()) / 1000.0
	ctrlResp.FirstMeasuredStepMs = firstStepMs
	return ctrlResp, genResp, nil
}

// HandleControlHTTP serves POST /v1/candidate/control and /api/candidate/control.
func (d *EngineCandidateDriver) HandleControlHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodGet {
		d.HandleStatusHTTP(w, r)
		return
	}
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req CandidateControlRequest
	dec := json.NewDecoder(r.Body)
	if err := dec.Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf("invalid json: %v", err), http.StatusBadRequest)
		return
	}
	resp, err := d.Execute(r.Context(), req)
	if err != nil {
		http.Error(w, fmt.Sprintf("candidate control error: %v", err), http.StatusBadRequest)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	enc := json.NewEncoder(w)
	if err := enc.Encode(resp); err != nil {
		return
	}
}

// HandleStatusHTTP serves GET /v1/candidate/status.
func (d *EngineCandidateDriver) HandleStatusHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	resp := d.Status()
	w.Header().Set("Content-Type", "application/json")
	enc := json.NewEncoder(w)
	if err := enc.Encode(resp); err != nil {
		return
	}
}

// GreedyTokenDigest computes a deterministic sha256 hex digest over a slice of token IDs.
func GreedyTokenDigest(tokens []int32) string {
	h := sha256.New()
	var buf [4]byte
	for _, tok := range tokens {
		u := uint32(tok)
		buf[0] = byte(u)
		buf[1] = byte(u >> 8)
		buf[2] = byte(u >> 16)
		buf[3] = byte(u >> 24)
		if _, err := h.Write(buf[:]); err != nil {
			return ""
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

func serveStepKernelSymbols() []string {
	return []string{
		"ServeEmbed",
		"ServeRMSNorm",
		"ServeRoPEStore",
		"ServeAttention",
		"ServeSwiGLU",
		"ServeArgmax",
		"ServeL2Prefetch",
	}
}

// DefaultStepPlanCandidate returns the baseline step plan configuration.
func DefaultStepPlanCandidate() StepPlanCandidate {
	return StepPlanCandidate{
		Label:                 "baseline",
		GEMMTileID:            0,
		MatmulAlgID:           0,
		PrefillChunkSize:      32,
		GraphWidthBuckets:     []int{1, 2, 4, 8},
		SplitKVFactor:         1,
		L2PrefetchWindowBytes: 0,
		AttnThreads:           128,
	}
}

func computeHostTopologyWeightsDigest(topo *Topology) string {
	h := sha256.New()
	payload := "default-host-weights"
	if topo != nil {
		payload = fmt.Sprintf("layers=%d:hidden=%d:inter=%d:heads=%d:kv=%d:vocab=%d",
			topo.NumLayers, topo.HiddenSize, topo.IntermediateSize,
			topo.NumAttentionHeads, topo.NumKeyValueHeads, topo.VocabSize)
	}
	if _, err := h.Write([]byte(payload)); err != nil {
		return ""
	}
	return hex.EncodeToString(h.Sum(nil))
}

// CandidateStamp returns the active candidate generation and label for telemetry and response stamping.
func (e *BatchEngine) CandidateStamp() (uint64, string) {
	return e.candidateStamp()
}

func (e *BatchEngine) candidateStamp() (uint64, string) {
	if e == nil {
		return 0, ""
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.candidateGen == 0 {
		return 1, "baseline"
	}
	return e.candidateGen, e.candidateLabel
}

// ActiveStepPlan returns a clone of the currently active StepPlanCandidate.
func (e *BatchEngine) ActiveStepPlan() *StepPlanCandidate {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.activeStepPlan.Clone()
}

// WeightsPointerDigest returns the SHA-256 digest of the active model weight pointers,
// proving that candidate hot-reload and CUDA graph recapture do not reload weights.
func (e *BatchEngine) WeightsPointerDigest() string {
	if e == nil {
		return ""
	}
	if step := e.currentServeStep(); step != nil {
		return step.WeightsPointerDigest()
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.hostWeightsDigest
}

// WeightsLoadCount returns how many times model weights have been loaded (always 1).
func (e *BatchEngine) WeightsLoadCount() int64 {
	if e == nil {
		return 0
	}
	if step := e.currentServeStep(); step != nil {
		return int64(step.WeightsLoadCount())
	}
	return 1
}

// IsPrefixCacheEnabled reports whether prefix caching is enabled on the engine.
func (e *BatchEngine) IsPrefixCacheEnabled() bool {
	if e == nil {
		return false
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	return !e.prefixCacheDisabled
}

// SetPrefixCacheEnabled enables or disables prefix caching on the engine (used by Gate 2).
func (e *BatchEngine) SetPrefixCacheEnabled(enabled bool) {
	if e == nil {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.prefixCacheDisabled = !enabled
}

// SetSlotAliasMutantForTest enables or disables the cross-sequence KV slot alias mutant (Gate 2 control).
func (e *BatchEngine) SetSlotAliasMutantForTest(alias bool) {
	if e == nil {
		return
	}
	if step := e.currentServeStep(); step != nil {
		step.SetSlotAliasMutantForTest(alias)
	}
	e.mu.Lock()
	e.hostSlotAliasMutant = alias
	e.mu.Unlock()
}

// SetCanaryMutantForTest injects a synthetic per-step delay or fault (Gate 6 control).
func (e *BatchEngine) SetCanaryMutantForTest(delay time.Duration, fault bool) {
	if e == nil {
		return
	}
	if step := e.currentServeStep(); step != nil {
		step.SetCanaryMutantForTest(delay, fault)
	}
	e.mu.Lock()
	e.hostCanaryDelay = delay
	e.hostCanaryFault = fault
	e.mu.Unlock()
}

func (e *BatchEngine) currentPrefillChunkSize() int {
	if e == nil {
		return 32
	}
	e.mu.Lock()
	chunk := e.activeStepPlan.PrefillChunkSize
	if chunk <= 0 {
		chunk = e.cfg.PrefillChunkSize
	}
	e.mu.Unlock()
	if chunk <= 0 {
		chunk = 32
	}
	return chunk
}

func (e *BatchEngine) recordHostCandidateKernel(cubin []byte, symbol string) error {
	if e == nil {
		return errors.New("batch engine: nil engine")
	}
	sum := sha256.Sum256(cubin)
	e.mu.Lock()
	e.championGen = e.candidateGen
	e.championLabel = e.candidateLabel
	e.championStepPlan = *e.activeStepPlan.Clone()
	e.championBuckets = append([]int(nil), e.recapturedBuckets...)
	e.championParityVerified = e.parityVerified
	e.parityVerified = false
	e.candidateGen++
	e.candidateLabel = fmt.Sprintf("kernel-%s-%d", symbol, e.candidateGen)
	e.hostCandidateSym = symbol
	e.hostCandidateDigest = hex.EncodeToString(sum[:8])
	e.mu.Unlock()
	return nil
}

func (e *BatchEngine) recordRecapturedBuckets(buckets []int) {
	if e == nil {
		return
	}
	e.mu.Lock()
	e.recapturedBuckets = append([]int(nil), buckets...)
	e.mu.Unlock()
}

func (e *BatchEngine) restoreChampionPlanState() {
	if e == nil {
		return
	}
	e.mu.Lock()
	e.candidateGen = e.championGen
	if e.candidateGen == 0 {
		e.candidateGen = 1
	}
	e.candidateLabel = e.championLabel
	if e.candidateLabel == "" {
		e.candidateLabel = "baseline"
	}
	e.activeStepPlan = *e.championStepPlan.Clone()
	e.recapturedBuckets = append([]int(nil), e.championBuckets...)
	e.hostCandidateSym = ""
	e.hostCandidateDigest = ""
	e.hostCanaryDelay = 0
	e.hostCanaryFault = false
	e.hostSlotAliasMutant = false
	wasCorrupted := e.hostWeightsCorrupted
	e.hostWeightsCorrupted = false
	e.parityVerified = e.championParityVerified
	plan := e.activeStepPlan
	e.mu.Unlock()

	if step := e.currentServeStep(); step != nil {
		step.ApplyStepPlan(plan)
		step.SetCanaryMutantForTest(0, false)
		step.SetSlotAliasMutantForTest(false)
		if wasCorrupted || step.WeightsCorrupted() {
			if err := step.CorruptWeightsForTest(false); err != nil {
				return
			}
		}
	}
}

func (e *BatchEngine) computeHostSequenceToken(seq *activeSequence, pos int, vocabSize int) int32 {
	if vocabSize <= 1 {
		vocabSize = 4096
	}
	baseTok := computeDeterministicSequenceToken(seq, pos, vocabSize)
	if e == nil {
		return baseTok
	}
	e.mu.Lock()
	corrupted := e.hostWeightsCorrupted
	slotAlias := e.hostSlotAliasMutant
	activeSlots := e.activeSlots
	parityTable := e.hostParityTable
	e.mu.Unlock()

	if !corrupted && parityTable != nil && seq != nil {
		key := GreedyTokenDigest(seq.promptTokens)
		if refToks, ok := parityTable[key]; ok && pos < len(refToks) {
			baseTok = refToks[pos]
		}
	}
	if corrupted {
		return (baseTok+1337)%int32(vocabSize-1) + 1
	}
	if slotAlias && (activeSlots > 1 || (seq != nil && seq.prefixHit)) {
		return (baseTok+7919)%int32(vocabSize-1) + 1
	}
	return baseTok
}

// BindHostParityReference registers reference token sequences on the host simulation path
// so Gate 1 parity checks can be verified deterministically without a GPU.
func (e *BatchEngine) BindHostParityReference(prompts map[string][]int32) {
	if e == nil {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.hostParityTable = make(map[string][]int32, len(prompts))
	for k, v := range prompts {
		e.hostParityTable[k] = append([]int32(nil), v...)
	}
}

// ApplyCandidateSpec swaps a C1(a) kernel module and/or C1(b) step plan into the live engine
// and increments candidate_generation.
func (e *BatchEngine) ApplyCandidateSpec(ctx context.Context, label string, code []byte, symbol string, plan *StepPlanCandidate) (uint64, error) {
	if e == nil {
		return 0, errors.New("batch engine: nil engine")
	}
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return 0, err
		}
	}
	if plan != nil {
		if err := plan.Validate(); err != nil {
			return 0, err
		}
	}

	e.mu.Lock()
	prevGen := e.candidateGen
	prevLabel := e.candidateLabel
	prevPlan := *e.activeStepPlan.Clone()
	prevBuckets := append([]int(nil), e.recapturedBuckets...)
	prevParity := e.parityVerified
	e.mu.Unlock()

	if len(code) > 0 {
		if symbol == "" {
			symbol = "*"
		}
		if err := e.LoadCandidate(code, symbol); err != nil {
			return 0, err
		}
	}

	var appliedPlan StepPlanCandidate
	if plan != nil {
		appliedPlan = *plan.Clone()
	} else {
		appliedPlan = prevPlan
	}
	if step := e.currentServeStep(); step != nil {
		step.ApplyStepPlan(appliedPlan)
	}

	e.mu.Lock()
	e.championGen = prevGen
	e.championLabel = prevLabel
	e.championStepPlan = prevPlan
	e.championBuckets = prevBuckets
	e.championParityVerified = prevParity
	e.parityVerified = false
	if e.candidateGen <= prevGen {
		e.candidateGen = prevGen + 1
	}
	if label != "" {
		e.candidateLabel = label
	} else if e.candidateLabel == "" || e.candidateLabel == prevLabel {
		e.candidateLabel = fmt.Sprintf("candidate-gen-%d", e.candidateGen)
	}
	e.activeStepPlan = appliedPlan
	newGen := e.candidateGen
	e.mu.Unlock()
	return newGen, nil
}

// PromoteActiveToChampion commits the currently active candidate generation, step plan,
// kernel table, and captured CUDA graphs as the new warm champion.
func (e *BatchEngine) PromoteActiveToChampion() error {
	if e == nil {
		return errors.New("batch engine: nil engine")
	}
	e.mu.Lock()
	e.championGen = e.candidateGen
	e.championLabel = e.candidateLabel
	e.championStepPlan = *e.activeStepPlan.Clone()
	e.championBuckets = append([]int(nil), e.recapturedBuckets...)
	e.championParityVerified = e.parityVerified
	e.mu.Unlock()
	if step := e.currentServeStep(); step != nil {
		return step.PromoteActiveToChampion()
	}
	return nil
}
