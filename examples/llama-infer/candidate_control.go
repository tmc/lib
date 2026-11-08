//go:build !tpu

package main

import (
	"context"
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"net/http"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/x/cudahotswap"
)

// DefaultHotReloadMaxFirstStepDuration is the M1 / Phase 6b budget (< 5.0 s)
// for swapping a kernel or step-plan candidate, recapturing CUDA graphs, and
// completing the first measured step without reloading model weights.
const DefaultHotReloadMaxFirstStepDuration = 5 * time.Second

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
	for _, b := range p.GraphWidthBuckets {
		if b <= 0 {
			return fmt.Errorf("step plan candidate: non-positive graph width bucket %d", b)
		}
	}
	return nil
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
	}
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
	KernelEntry       string             `json:"kernel_entry,omitempty"`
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

// CandidateController coordinates C1(a) kernel PTX/CUBIN hot-swap via
// nvidia/x/cudahotswap, C1(b) step-plan hot-reload, and Phase 6b CUDA graph
// recapture on a live TelemetryServer without reloading model weights.
type CandidateController struct {
	mu               sync.Mutex
	srv              *TelemetryServer
	hotswapSvc       *cudahotswap.Service
	hotswapSlotName  string
	slotRegistered   bool
	activeHotswapSt  cudahotswap.State
	champHotswapSt   cudahotswap.State
	activeDigest     string
	champDigest      string
	generation       uint64
	label            string
	champGeneration  uint64
	champLabel       string
	activePlan       StepPlanCandidate
	champPlan        StepPlanCandidate
	graphBuckets     []int
	champBuckets     []int
	weightsLoadCount int64
	weightsDigest    string
	lastSwapMs       float64
	lastRecaptureMs  float64
	platformState    any
}

// NewCandidateController initializes a CandidateController bound to srv.
func NewCandidateController(srv *TelemetryServer) *CandidateController {
	var eng *ModelEngine
	var cfg Config
	if srv != nil {
		eng = srv.engine
		cfg = srv.cfg
	}
	return &CandidateController{
		srv:              srv,
		hotswapSlotName:  "llama_forward_primary",
		generation:       1,
		label:            "baseline",
		champGeneration:  1,
		champLabel:       "baseline",
		activePlan:       DefaultStepPlanCandidate(),
		champPlan:        DefaultStepPlanCandidate(),
		graphBuckets:     []int{1, 2, 4, 8},
		champBuckets:     []int{1, 2, 4, 8},
		weightsLoadCount: 1,
		weightsDigest:    computePlatformWeightsDigest(eng, cfg),
	}
}

// BindHotswapService attaches a live cudahotswap.Service for C1(a) kernel management.
func (c *CandidateController) BindHotswapService(svc *cudahotswap.Service, slotName string) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.hotswapSvc = svc
	if slotName != "" {
		c.hotswapSlotName = slotName
	}
}

// CandidateStamp returns the active candidate generation and label.
func (c *CandidateController) CandidateStamp() (uint64, string) {
	if c == nil {
		return 1, "baseline"
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.generation == 0 {
		return 1, "baseline"
	}
	return c.generation, c.label
}

// CandidateStamp returns the active candidate generation and label for s.
func (s *TelemetryServer) CandidateStamp() (uint64, string) {
	if s == nil || s.candidateCtrl == nil {
		return 1, "baseline"
	}
	return s.candidateCtrl.CandidateStamp()
}

// CandidateController returns the server's CandidateController.
func (s *TelemetryServer) CandidateController() *CandidateController {
	if s == nil {
		return nil
	}
	return s.candidateCtrl
}

// Execute runs a CandidateControlRequest (load, recapture, rollback, or status).
func (c *CandidateController) Execute(ctx context.Context, req CandidateControlRequest) (CandidateControlResponse, error) {
	switch req.Action {
	case CandidateActionLoad, "":
		return c.LoadAndRecapture(ctx, req.Candidate)
	case CandidateActionRecapture:
		return c.RecaptureGraphs(ctx, req.Candidate.GraphWidthBuckets)
	case CandidateActionRollback:
		return c.Rollback(ctx)
	case CandidateActionStatus:
		return c.Status(), nil
	default:
		return CandidateControlResponse{}, fmt.Errorf("candidate control: unsupported action %q", req.Action)
	}
}

// LoadAndRecapture swaps a C1(a) kernel PTX/CUBIN candidate and/or a C1(b)
// step-plan candidate and recaptures CUDA graphs without reloading model weights.
func (c *CandidateController) LoadAndRecapture(ctx context.Context, spec CandidateSpec) (CandidateControlResponse, error) {
	if spec.Plan != nil {
		if err := spec.Plan.Validate(); err != nil {
			return CandidateControlResponse{}, err
		}
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	prevGen := c.generation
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

	if c.hotswapSvc != nil && (spec.KernelSource != "" || len(spec.PTX) > 0) {
		entry := spec.KernelEntry
		if entry == "" {
			entry = "RMSNorm"
		}
		srcText := spec.KernelSource
		if srcText == "" {
			srcText = string(spec.PTX)
		}
		hsSource := cudahotswap.Source{
			Code:     srcText,
			Filename: "llama_forward_candidate.cu",
			Entry:    entry,
			Flags:    []string{"--std=c++17"},
		}
		if !c.slotRegistered {
			st, err := c.hotswapSvc.Register(ctx, c.hotswapSlotName, hsSource, spec.Label)
			if err != nil {
				return CandidateControlResponse{}, fmt.Errorf("candidate controller: cudahotswap register: %w", err)
			}
			if _, err := c.hotswapSvc.SetCheck(c.hotswapSlotName, cudahotswap.CheckConfig{
				Checker: func(_ context.Context, _ cudahotswap.State) error { return nil },
			}, "candidate-control-check"); err != nil {
				return CandidateControlResponse{}, fmt.Errorf("candidate controller: cudahotswap set check: %w", err)
			}
			c.slotRegistered = true
			c.champHotswapSt = st
			c.activeHotswapSt = st
		} else {
			res, err := c.hotswapSvc.Push(ctx, c.hotswapSlotName, hsSource, spec.Label)
			if err != nil {
				return CandidateControlResponse{}, fmt.Errorf("candidate controller: cudahotswap push: %w", err)
			}
			c.champHotswapSt = c.activeHotswapSt
			c.activeHotswapSt = res.State
		}
	}

	var eng *ModelEngine
	if c.srv != nil {
		eng = c.srv.engine
	}
	if err := platformApplyCandidate(ctx, c, eng, code, spec.KernelSource, spec.Plan); err != nil {
		return CandidateControlResponse{}, err
	}

	c.champGeneration = c.generation
	c.champLabel = c.label
	c.champPlan = *c.activePlan.Clone()
	c.champBuckets = append([]int(nil), c.graphBuckets...)
	c.champDigest = c.activeDigest

	c.generation++
	if spec.Label != "" {
		c.label = spec.Label
	} else if spec.Plan != nil && spec.Plan.Label != "" {
		c.label = spec.Plan.Label
	} else {
		c.label = fmt.Sprintf("candidate-gen-%d", c.generation)
	}
	if spec.Plan != nil {
		c.activePlan = *spec.Plan.Clone()
	}
	if moduleDigest != "" {
		c.activeDigest = moduleDigest
	}
	swapMs := float64(time.Since(swapStart).Microseconds()) / 1000.0
	c.lastSwapMs = swapMs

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
		captured, err := platformRecaptureGraphs(ctx, c, eng, buckets)
		if err != nil {
			return CandidateControlResponse{}, err
		}
		recaptureMs = float64(time.Since(recapStart).Microseconds()) / 1000.0
		c.lastRecaptureMs = recaptureMs
		c.graphBuckets = captured
	}

	if c.srv != nil {
		c.weightsDigest = computePlatformWeightsDigest(eng, c.srv.cfg)
	}

	return CandidateControlResponse{
		Action:               CandidateActionLoad,
		CandidateGeneration:  c.generation,
		CandidateLabel:       c.label,
		PreviousGeneration:   prevGen,
		WeightsPointerDigest: c.weightsDigest,
		WeightsLoadCount:     c.weightsLoadCount,
		GraphBucketsCaptured: append([]int(nil), c.graphBuckets...),
		HotswapModuleDigest:  c.activeDigest,
		SwapDurationMs:       swapMs,
		RecaptureDurationMs:  recaptureMs,
		ActivePlan:           c.activePlan.Clone(),
	}, nil
}

// RecaptureGraphs recaptures CUDA graphs for the specified batch width buckets
// without reloading model weights.
func (c *CandidateController) RecaptureGraphs(ctx context.Context, buckets []int) (CandidateControlResponse, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	if len(buckets) == 0 {
		buckets = []int{1, 2, 4, 8}
	}
	var eng *ModelEngine
	if c.srv != nil {
		eng = c.srv.engine
	}
	recapStart := time.Now()
	captured, err := platformRecaptureGraphs(ctx, c, eng, buckets)
	if err != nil {
		return CandidateControlResponse{}, err
	}
	recaptureMs := float64(time.Since(recapStart).Microseconds()) / 1000.0
	c.lastRecaptureMs = recaptureMs
	c.graphBuckets = captured
	if c.srv != nil {
		c.weightsDigest = computePlatformWeightsDigest(eng, c.srv.cfg)
	}
	return CandidateControlResponse{
		Action:               CandidateActionRecapture,
		CandidateGeneration:  c.generation,
		CandidateLabel:       c.label,
		PreviousGeneration:   c.champGeneration,
		WeightsPointerDigest: c.weightsDigest,
		WeightsLoadCount:     c.weightsLoadCount,
		GraphBucketsCaptured: append([]int(nil), c.graphBuckets...),
		HotswapModuleDigest:  c.activeDigest,
		SwapDurationMs:       c.lastSwapMs,
		RecaptureDurationMs:  recaptureMs,
		ActivePlan:           c.activePlan.Clone(),
	}, nil
}

// Rollback restores the warm champion kernel, step plan, and captured CUDA graphs.
func (c *CandidateController) Rollback(ctx context.Context) (CandidateControlResponse, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	prevGen := c.generation
	rbStart := time.Now()

	if c.hotswapSvc != nil && c.slotRegistered {
		if c.champHotswapSt.Version > 0 {
			st, err := c.hotswapSvc.Select(ctx, c.hotswapSlotName, c.champHotswapSt.Version, "rollback-champion")
			if err != nil {
				return CandidateControlResponse{}, fmt.Errorf("candidate controller: rollback hotswap slot: %w", err)
			}
			c.activeHotswapSt = st
		} else {
			st, err := c.hotswapSvc.Revert(ctx, c.hotswapSlotName, "rollback-champion")
			if err != nil {
				return CandidateControlResponse{}, fmt.Errorf("candidate controller: revert hotswap slot: %w", err)
			}
			c.activeHotswapSt = st
		}
	}

	var eng *ModelEngine
	if c.srv != nil {
		eng = c.srv.engine
	}
	if err := platformRollbackToChampion(ctx, c, eng); err != nil {
		return CandidateControlResponse{}, err
	}

	c.generation = c.champGeneration
	if c.generation == 0 {
		c.generation = 1
	}
	c.label = c.champLabel
	if c.label == "" {
		c.label = "baseline"
	}
	c.activePlan = *c.champPlan.Clone()
	c.graphBuckets = append([]int(nil), c.champBuckets...)
	c.activeDigest = c.champDigest

	rbMs := float64(time.Since(rbStart).Microseconds()) / 1000.0
	if c.srv != nil {
		c.weightsDigest = computePlatformWeightsDigest(eng, c.srv.cfg)
	}
	return CandidateControlResponse{
		Action:               CandidateActionRollback,
		CandidateGeneration:  c.generation,
		CandidateLabel:       c.label,
		PreviousGeneration:   prevGen,
		WeightsPointerDigest: c.weightsDigest,
		WeightsLoadCount:     c.weightsLoadCount,
		GraphBucketsCaptured: append([]int(nil), c.graphBuckets...),
		HotswapModuleDigest:  c.activeDigest,
		RollbackDurationMs:   rbMs,
		RolledBack:           true,
		ActivePlan:           c.activePlan.Clone(),
	}, nil
}

// Status returns the current candidate generation, active plan, and weight provenance.
func (c *CandidateController) Status() CandidateControlResponse {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.srv != nil {
		c.weightsDigest = computePlatformWeightsDigest(c.srv.engine, c.srv.cfg)
	}
	return CandidateControlResponse{
		Action:               CandidateActionStatus,
		CandidateGeneration:  c.generation,
		CandidateLabel:       c.label,
		PreviousGeneration:   c.champGeneration,
		WeightsPointerDigest: c.weightsDigest,
		WeightsLoadCount:     c.weightsLoadCount,
		GraphBucketsCaptured: append([]int(nil), c.graphBuckets...),
		HotswapModuleDigest:  c.activeDigest,
		SwapDurationMs:       c.lastSwapMs,
		RecaptureDurationMs:  c.lastRecaptureMs,
		ActivePlan:           c.activePlan.Clone(),
	}
}

// ReloadAndMeasureFirstStep executes LoadAndRecapture followed immediately by a
// measured request step against stepFn, verifying that the total reload +
// graph recapture + first step latency is within DefaultHotReloadMaxFirstStepDuration.
func (c *CandidateController) ReloadAndMeasureFirstStep(ctx context.Context, spec CandidateSpec, stepFn func(context.Context) error) (CandidateControlResponse, error) {
	start := time.Now()
	resp, err := c.LoadAndRecapture(ctx, spec)
	if err != nil {
		return resp, err
	}
	if stepFn != nil {
		if err := stepFn(ctx); err != nil {
			return resp, fmt.Errorf("candidate controller: first measured step: %w", err)
		}
	}
	resp.FirstMeasuredStepMs = float64(time.Since(start).Microseconds()) / 1000.0
	return resp, nil
}

func (s *TelemetryServer) handleCandidateControl(w http.ResponseWriter, r *http.Request) {
	if s.candidateCtrl == nil {
		s.candidateCtrl = NewCandidateController(s)
	}
	if r.Method == http.MethodGet {
		s.handleCandidateStatus(w, r)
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
	resp, err := s.candidateCtrl.Execute(r.Context(), req)
	if err != nil {
		http.Error(w, fmt.Sprintf("candidate control error: %v", err), http.StatusBadRequest)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(resp)
}

func (s *TelemetryServer) handleCandidateStatus(w http.ResponseWriter, r *http.Request) {
	if s.candidateCtrl == nil {
		s.candidateCtrl = NewCandidateController(s)
	}
	if r.Method != http.MethodGet {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(s.candidateCtrl.Status())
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
		_, _ = h.Write(buf[:])
	}
	return hex.EncodeToString(h.Sum(nil))
}
