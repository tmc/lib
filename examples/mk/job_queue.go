package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"sort"
	"sync"
	"time"
)

// CandidateKind classifies how a candidate optimization is packaged and launched.
// Per the M0 architectural decision, C1(c) (separate VMM shareable-handle worker)
// is dropped; a Go host-code candidate is simply a rebuilt process whose warm
// start is bounded by DefaultMaxWarmStartDuration (15s).
type CandidateKind string

const (
	// CandidateKindKernelCUBIN represents an in-process compiled kernel or
	// fused graph schedule candidate.
	CandidateKindKernelCUBIN CandidateKind = "kernel_cubin"

	// CandidateKindRebuiltProcess represents a Go host-code or scheduler
	// candidate executed as a rebuilt server binary (e.g., 3.2s warm start on
	// GB10, 6.4s on L4).
	CandidateKindRebuiltProcess CandidateKind = "rebuilt_process"
)

// DefaultMaxWarmStartDuration is the M3 gate ceiling for a rebuilt process
// candidate warm start (15 seconds).
const DefaultMaxWarmStartDuration = 15 * time.Second

// GateID identifies one of the four promotion gates in the continual-serving pipeline.
type GateID string

const (
	Gate1FastTier       GateID = "gate1_fast_tier_k_layer"
	Gate2SlowTierABBA   GateID = "gate2_slow_tier_abba"
	Gate3QualityPPL     GateID = "gate3_heldout_perplexity"
	Gate4SoakZeroMemory GateID = "gate4_soak_zero_mem_growth"
)

// HeldOutTokenEval captures baseline and candidate logit evaluation on a single
// held-out validation token position for Gate 3.
type HeldOutTokenEval struct {
	TokenPos            int
	TargetTokenID       int
	BaselineTop1ID      int
	CandidateTop1ID     int
	BaselineTop2Margin  float32 // top1_logit - top2_logit in float32
	CandidateLogProb    float64 // log P_candidate(target_token)
	BaselineLogProb     float64 // log P_baseline(target_token)
	MaxAbsLogitDiffF32  float32
}

// Gate3Config specifies tolerances for Gate 3 (held-out perplexity and top-1
// stability under the float32 top-2 logit margin rule).
type Gate3Config struct {
	// MaxPerplexityDelta is the maximum allowed increase in held-out perplexity
	// relative to the baseline champion (default: 0.02).
	MaxPerplexityDelta float64

	// ProtectedTop2MarginF32 is the float32 top-2 logit margin threshold (default: 0.10)
	// above which top-1 token identity flips are forbidden.
	ProtectedTop2MarginF32 float32

	// MaxAbsLogitDiffF32 bounds worst-case float32 logit deviation (default: 0.25).
	MaxAbsLogitDiffF32 float32
}

// DefaultGate3Config returns the standard Gate 3 quality tolerances.
func DefaultGate3Config() Gate3Config {
	return Gate3Config{
		MaxPerplexityDelta:     0.02,
		ProtectedTop2MarginF32: 0.10,
		MaxAbsLogitDiffF32:     0.25,
	}
}

// Gate3Result summarizes the held-out quality and perplexity verification.
type Gate3Result struct {
	Passed             bool    `json:"passed"`
	BaselinePerplexity float64 `json:"baseline_perplexity"`
	CandidatePerplexity float64 `json:"candidate_perplexity"`
	PerplexityDelta    float64 `json:"perplexity_delta"`
	ProtectedFlips     int     `json:"protected_flips"`
	WorstAbsLogitDiff  float32 `json:"worst_abs_logit_diff"`
	Reason             string  `json:"reason,omitempty"`
}

// CheckHeldOutPerplexityGate evaluates Gate 3 on a sequence of held-out tokens.
func CheckHeldOutPerplexityGate(tokens []HeldOutTokenEval, cfg Gate3Config) (Gate3Result, error) {
	if len(tokens) == 0 {
		return Gate3Result{}, errors.New("mk: gate3 requires at least one held-out token evaluation")
	}
	if cfg.MaxPerplexityDelta <= 0 {
		cfg.MaxPerplexityDelta = 0.02
	}
	if cfg.ProtectedTop2MarginF32 <= 0 {
		cfg.ProtectedTop2MarginF32 = 0.10
	}
	if cfg.MaxAbsLogitDiffF32 <= 0 {
		cfg.MaxAbsLogitDiffF32 = 0.25
	}

	var sumBaseLogProb, sumCandLogProb float64
	var protectedFlips int
	var worstDiff float32

	for _, tok := range tokens {
		if math.IsNaN(tok.BaselineLogProb) || math.IsNaN(tok.CandidateLogProb) ||
			math.IsInf(tok.BaselineLogProb, 0) || math.IsInf(tok.CandidateLogProb, 0) {
			return Gate3Result{
				Passed: false,
				Reason: fmt.Sprintf("non-finite logprob at token pos %d", tok.TokenPos),
			}, nil
		}
		sumBaseLogProb += tok.BaselineLogProb
		sumCandLogProb += tok.CandidateLogProb
		if tok.MaxAbsLogitDiffF32 > worstDiff {
			worstDiff = tok.MaxAbsLogitDiffF32
		}
		if tok.BaselineTop2Margin >= cfg.ProtectedTop2MarginF32 && tok.CandidateTop1ID != tok.BaselineTop1ID {
			protectedFlips++
		}
	}

	n := float64(len(tokens))
	basePPL := math.Exp(-sumBaseLogProb / n)
	candPPL := math.Exp(-sumCandLogProb / n)
	deltaPPL := candPPL - basePPL

	res := Gate3Result{
		Passed:              true,
		BaselinePerplexity:  basePPL,
		CandidatePerplexity: candPPL,
		PerplexityDelta:     deltaPPL,
		ProtectedFlips:      protectedFlips,
		WorstAbsLogitDiff:   worstDiff,
	}

	if protectedFlips > 0 {
		res.Passed = false
		res.Reason = fmt.Sprintf("top-1 token flipped on %d positions with float32 top-2 margin >= %.2f",
			protectedFlips, cfg.ProtectedTop2MarginF32)
		return res, nil
	}
	if deltaPPL > cfg.MaxPerplexityDelta {
		res.Passed = false
		res.Reason = fmt.Sprintf("held-out perplexity degraded by +%.4f (candidate %.4f vs baseline %.4f, max delta %.4f)",
			deltaPPL, candPPL, basePPL, cfg.MaxPerplexityDelta)
		return res, nil
	}
	if worstDiff > cfg.MaxAbsLogitDiffF32 {
		res.Passed = false
		res.Reason = fmt.Sprintf("max float32 logit diff %.4f exceeds limit %.4f",
			worstDiff, cfg.MaxAbsLogitDiffF32)
		return res, nil
	}
	return res, nil
}

// SoakStepSample records telemetry from a single post-warmup soak step for Gate 4.
type SoakStepSample struct {
	StepIndex          int
	AllocatedBytes     int64
	ReservedPoolBytes  int64
	StepLatencyMS      float64
	UnhandledStepError string
}

// Gate4Config defines the stability criteria for Gate 4 (soak test with zero
// post-warmup device-memory growth).
type Gate4Config struct {
	// MinSoakSteps is the minimum number of post-warmup soak steps required.
	MinSoakSteps int

	// MaxAllowedPostWarmupLeakBytes is the maximum permitted net growth in
	// AllocatedBytes between step 0 (immediately post-warmup) and the end of soak.
	// Default is 0 (strictly zero memory growth after warmup pool reservation).
	MaxAllowedPostWarmupLeakBytes int64

	// MaxStepLatencySpikeRatio bounds max_step_latency / median_step_latency (default: 2.5).
	MaxStepLatencySpikeRatio float64
}

// DefaultGate4Config returns the standard Gate 4 soak stability configuration.
func DefaultGate4Config() Gate4Config {
	return Gate4Config{
		MinSoakSteps:                  8,
		MaxAllowedPostWarmupLeakBytes: 0,
		MaxStepLatencySpikeRatio:      2.5,
	}
}

// Gate4Result summarizes the soak stability and memory leak verification.
type Gate4Result struct {
	Passed                bool    `json:"passed"`
	SoakSteps             int     `json:"soak_steps"`
	PostWarmupStartBytes  int64   `json:"post_warmup_start_bytes"`
	PostWarmupEndBytes    int64   `json:"post_warmup_end_bytes"`
	NetMemoryGrowthBytes  int64   `json:"net_memory_growth_bytes"`
	PeakMemoryGrowthBytes int64   `json:"peak_memory_growth_bytes"`
	MedianStepLatencyMS   float64 `json:"median_step_latency_ms"`
	MaxStepLatencyMS      float64 `json:"max_step_latency_ms"`
	Reason                string  `json:"reason,omitempty"`
}

// CheckSoakStabilityGate evaluates Gate 4 on a post-warmup soak trace.
func CheckSoakStabilityGate(samples []SoakStepSample, cfg Gate4Config) (Gate4Result, error) {
	if cfg.MinSoakSteps <= 0 {
		cfg.MinSoakSteps = 8
	}
	if cfg.MaxStepLatencySpikeRatio <= 0 {
		cfg.MaxStepLatencySpikeRatio = 2.5
	}
	if len(samples) < cfg.MinSoakSteps {
		return Gate4Result{}, fmt.Errorf("mk: gate4 requires at least %d post-warmup soak samples, got %d",
			cfg.MinSoakSteps, len(samples))
	}

	startBytes := samples[0].AllocatedBytes
	endBytes := samples[len(samples)-1].AllocatedBytes
	var peakGrowth int64
	latencies := make([]float64, 0, len(samples))
	var maxLat float64

	for _, s := range samples {
		if s.UnhandledStepError != "" {
			return Gate4Result{
				Passed:    false,
				SoakSteps: len(samples),
				Reason:    fmt.Sprintf("soak step %d failed with error: %s", s.StepIndex, s.UnhandledStepError),
			}, nil
		}
		growth := s.AllocatedBytes - startBytes
		if growth > peakGrowth {
			peakGrowth = growth
		}
		latencies = append(latencies, s.StepLatencyMS)
		if s.StepLatencyMS > maxLat {
			maxLat = s.StepLatencyMS
		}
	}

	sort.Float64s(latencies)
	medianLat := latencies[len(latencies)/2]
	netGrowth := endBytes - startBytes

	res := Gate4Result{
		Passed:                true,
		SoakSteps:             len(samples),
		PostWarmupStartBytes:  startBytes,
		PostWarmupEndBytes:    endBytes,
		NetMemoryGrowthBytes:  netGrowth,
		PeakMemoryGrowthBytes: peakGrowth,
		MedianStepLatencyMS:   medianLat,
		MaxStepLatencyMS:      maxLat,
	}

	if netGrowth > cfg.MaxAllowedPostWarmupLeakBytes || peakGrowth > cfg.MaxAllowedPostWarmupLeakBytes {
		res.Passed = false
		res.Reason = fmt.Sprintf("post-warmup device memory grew by net %d bytes (peak +%d bytes, allowed %d bytes)",
			netGrowth, peakGrowth, cfg.MaxAllowedPostWarmupLeakBytes)
		return res, nil
	}
	if medianLat > 0 && maxLat/medianLat > cfg.MaxStepLatencySpikeRatio {
		res.Passed = false
		res.Reason = fmt.Sprintf("soak tail latency spike %.2fms exceeds %.2fx median (%.2fms)",
			maxLat, cfg.MaxStepLatencySpikeRatio, medianLat)
		return res, nil
	}
	return res, nil
}

// CandidateJob represents a candidate submitted by an optimization agent to the
// continual-serving evaluation queue.
type CandidateJob struct {
	CandidateID       string
	AgentID           string
	Kind              CandidateKind
	Priority          int
	SubmittedAt       time.Time
	WarmStartDuration time.Duration

	// Schedule is the candidate's execution parameters for Tier 1 / Tier 2 evaluation.
	Schedule TierCandidateSpec

	// SlowTierSpeedupOverChampion is the paired ABBA speedup ratio measured in Gate 2
	// (if 0, computed from simulated/measured 16-layer step latency vs champion).
	SlowTierSpeedupOverChampion float64

	// HeldOutTokens supplies the Gate 3 token evaluation trace.
	HeldOutTokens []HeldOutTokenEval

	// SoakSamples supplies the Gate 4 post-warmup soak trace.
	SoakSamples []SoakStepSample
}

// CandidateEvaluationRecord captures the full outcome of evaluating one CandidateJob
// through Gates 1-4.
type CandidateEvaluationRecord struct {
	CandidateID          string        `json:"candidate_id"`
	AgentID              string        `json:"agent_id"`
	Kind                 CandidateKind `json:"kind"`
	WarmStartDurationMS  float64       `json:"warm_start_duration_ms"`
	Gate1Passed          bool          `json:"gate1_passed"`
	Gate1FastScoreUs     float64       `json:"gate1_fast_score_us"`
	Gate2Passed          bool          `json:"gate2_passed"`
	Gate2ABBASpeedup     float64       `json:"gate2_abba_speedup"`
	Gate3                Gate3Result   `json:"gate3"`
	Gate4                Gate4Result   `json:"gate4"`
	Promoted             bool          `json:"promoted"`
	RolledBackToChampion string        `json:"rolled_back_to_champion,omitempty"`
	FailedGate           GateID        `json:"failed_gate,omitempty"`
	FailureReason        string        `json:"failure_reason,omitempty"`
}

// CandidateJobQueueStatus summarizes queue depth, active champion, and gate telemetry.
type CandidateJobQueueStatus struct {
	ChampionCandidateID string                      `json:"champion_candidate_id"`
	ChampionScoreUs     float64                     `json:"champion_score_us"`
	PendingCount        int                         `json:"pending_count"`
	CompletedCount      int                         `json:"completed_count"`
	PromotedCount       int                         `json:"promoted_count"`
	RollbackCount       int                         `json:"rollback_count"`
	GateRejections      map[GateID]int              `json:"gate_rejections"`
	History             []CandidateEvaluationRecord `json:"history"`
}

// CandidateJobQueue coordinates multi-agent candidate submissions and serializes GPU
// promotion through Gates 1-4 with automatic rollback on failure.
type CandidateJobQueue struct {
	mu                  sync.Mutex
	fastKLayers         int
	fullLayers          int
	maxWarmStart        time.Duration
	fastTierMaxSlowdown float64
	minABBASpeedup      float64
	gate3Cfg            Gate3Config
	gate4Cfg            Gate4Config

	championID      string
	championFastUs  float64
	championFullUs  float64
	pending         []CandidateJob
	history         []CandidateEvaluationRecord
	gateRejections  map[GateID]int
	promotedCount   int
	rollbackCount   int
}

// NewCandidateJobQueue constructs a multi-agent candidate evaluation queue initialized
// with a baseline champion schedule.
func NewCandidateJobQueue(baseline TierCandidateSpec) (*CandidateJobQueue, error) {
	q := &CandidateJobQueue{
		fastKLayers:         4,
		fullLayers:          16,
		maxWarmStart:        DefaultMaxWarmStartDuration,
		fastTierMaxSlowdown: 1.05,
		minABBASpeedup:      1.01,
		gate3Cfg:            DefaultGate3Config(),
		gate4Cfg:            DefaultGate4Config(),
		championID:          baseline.ID,
		gateRejections:      make(map[GateID]int),
	}
	fastEval, err := EvaluateFastTierCandidate(context.Background(), FastTierConfig{
		LayersK:          q.fastKLayers,
		FullLayers:       q.fullLayers,
		MaxSlowdownRatio: 10.0,
	}, baseline, 0)
	if err != nil {
		return nil, fmt.Errorf("mk: baseline fast tier evaluation: %w", err)
	}
	fullEval, err := EvaluateFastTierCandidate(context.Background(), FastTierConfig{
		LayersK:          q.fullLayers,
		FullLayers:       q.fullLayers,
		MaxSlowdownRatio: 10.0,
	}, baseline, 0)
	if err != nil {
		return nil, fmt.Errorf("mk: baseline full tier evaluation: %w", err)
	}
	q.championFastUs = fastEval.CombinedScoreUs
	q.championFullUs = fullEval.CombinedScoreUs
	return q, nil
}

// Submit enqueues a candidate job from an optimization agent.
// Pending jobs are ordered by descending Priority, then FIFO by submission order.
func (q *CandidateJobQueue) Submit(job CandidateJob) error {
	if job.CandidateID == "" {
		return errors.New("mk: candidate job requires non-empty CandidateID")
	}
	if job.AgentID == "" {
		return errors.New("mk: candidate job requires non-empty AgentID")
	}
	if job.Kind != CandidateKindKernelCUBIN && job.Kind != CandidateKindRebuiltProcess {
		return fmt.Errorf("mk: unsupported candidate kind %q", job.Kind)
	}
	if job.Schedule.ID == "" {
		job.Schedule.ID = job.CandidateID
	}
	if job.SubmittedAt.IsZero() {
		job.SubmittedAt = time.Now()
	}

	q.mu.Lock()
	defer q.mu.Unlock()
	q.pending = append(q.pending, job)
	sort.SliceStable(q.pending, func(i, j int) bool {
		return q.pending[i].Priority > q.pending[j].Priority
	})
	return nil
}

// ProcessNext pops the highest-priority pending candidate and evaluates it through
// Gates 1-4. If any gate fails, the queue records a rollback to the active champion.
func (q *CandidateJobQueue) ProcessNext() (CandidateEvaluationRecord, bool, error) {
	q.mu.Lock()
	if len(q.pending) == 0 {
		q.mu.Unlock()
		return CandidateEvaluationRecord{}, false, nil
	}
	job := q.pending[0]
	q.pending = q.pending[1:]
	champID := q.championID
	champFastUs := q.championFastUs
	champFullUs := q.championFullUs
	q.mu.Unlock()

	rec := CandidateEvaluationRecord{
		CandidateID:         job.CandidateID,
		AgentID:             job.AgentID,
		Kind:                job.Kind,
		WarmStartDurationMS: float64(job.WarmStartDuration) / float64(time.Millisecond),
	}

	// Gate 1: M3 warm-start ceiling (for rebuilt process or kernel reload) + k-layer fast tier.
	if job.WarmStartDuration > q.maxWarmStart {
		return q.recordFailure(rec, champID, Gate1FastTier,
			fmt.Sprintf("warm start %v exceeds M3 gate ceiling %v", job.WarmStartDuration, q.maxWarmStart)), true, nil
	}

	fastRes, err := EvaluateFastTierCandidate(context.Background(), FastTierConfig{
		LayersK:          q.fastKLayers,
		FullLayers:       q.fullLayers,
		MaxSlowdownRatio: q.fastTierMaxSlowdown,
	}, job.Schedule, champFastUs)
	if err != nil {
		return q.recordFailure(rec, champID, Gate1FastTier,
			fmt.Sprintf("fast tier execution failed: %v", err)), true, nil
	}
	rec.Gate1FastScoreUs = fastRes.CombinedScoreUs
	if fastRes.Status != Tier1StatusPass {
		return q.recordFailure(rec, champID, Gate1FastTier,
			fmt.Sprintf("fast tier k=%d rejected (%s): %s",
				q.fastKLayers, fastRes.Status, fastRes.RejectReason)), true, nil
	}
	rec.Gate1Passed = true

	// Gate 2: Slow-tier 16-layer ABBA paired comparison.
	fullRes, err := EvaluateFastTierCandidate(context.Background(), FastTierConfig{
		LayersK:          q.fullLayers,
		FullLayers:       q.fullLayers,
		MaxSlowdownRatio: 10.0,
	}, job.Schedule, champFullUs)
	if err != nil {
		return q.recordFailure(rec, champID, Gate2SlowTierABBA,
			fmt.Sprintf("slow tier 16-layer execution failed: %v", err)), true, nil
	}
	speedup := job.SlowTierSpeedupOverChampion
	if speedup <= 0 && fullRes.CombinedScoreUs > 0 {
		speedup = champFullUs / fullRes.CombinedScoreUs
	}
	rec.Gate2ABBASpeedup = speedup
	if speedup < q.minABBASpeedup {
		return q.recordFailure(rec, champID, Gate2SlowTierABBA,
			fmt.Sprintf("slow tier ABBA speedup %.4fx below promotion threshold %.4fx",
				speedup, q.minABBASpeedup)), true, nil
	}
	rec.Gate2Passed = true

	// Gate 3: Held-out perplexity and top-2 float32 logit margin invariance.
	g3, err := CheckHeldOutPerplexityGate(job.HeldOutTokens, q.gate3Cfg)
	if err != nil {
		return q.recordFailure(rec, champID, Gate3QualityPPL, err.Error()), true, nil
	}
	rec.Gate3 = g3
	if !g3.Passed {
		return q.recordFailure(rec, champID, Gate3QualityPPL, g3.Reason), true, nil
	}

	// Gate 4: Multi-step soak stability and zero post-warmup device-memory growth.
	g4, err := CheckSoakStabilityGate(job.SoakSamples, q.gate4Cfg)
	if err != nil {
		return q.recordFailure(rec, champID, Gate4SoakZeroMemory, err.Error()), true, nil
	}
	rec.Gate4 = g4
	if !g4.Passed {
		return q.recordFailure(rec, champID, Gate4SoakZeroMemory, g4.Reason), true, nil
	}

	// All 4 gates passed: promote candidate to new champion.
	q.mu.Lock()
	q.championID = job.CandidateID
	q.championFastUs = fastRes.CombinedScoreUs
	q.championFullUs = fullRes.CombinedScoreUs
	q.promotedCount++
	rec.Promoted = true
	q.history = append(q.history, rec)
	q.mu.Unlock()

	return rec, true, nil
}

// ProcessAll drains the pending queue in priority order and returns all evaluation records.
func (q *CandidateJobQueue) ProcessAll() ([]CandidateEvaluationRecord, error) {
	var out []CandidateEvaluationRecord
	for {
		rec, ok, err := q.ProcessNext()
		if err != nil {
			return out, err
		}
		if !ok {
			return out, nil
		}
		out = append(out, rec)
	}
}

func (q *CandidateJobQueue) recordFailure(rec CandidateEvaluationRecord, champID string, gate GateID, reason string) CandidateEvaluationRecord {
	q.mu.Lock()
	defer q.mu.Unlock()
	rec.Promoted = false
	rec.RolledBackToChampion = champID
	rec.FailedGate = gate
	rec.FailureReason = reason
	q.gateRejections[gate]++
	q.rollbackCount++
	q.history = append(q.history, rec)
	return rec
}

// Status returns a snapshot of the queue state, active champion, and evaluation history.
func (q *CandidateJobQueue) Status() CandidateJobQueueStatus {
	q.mu.Lock()
	defer q.mu.Unlock()

	rejects := make(map[GateID]int, len(q.gateRejections))
	for k, v := range q.gateRejections {
		rejects[k] = v
	}
	hist := make([]CandidateEvaluationRecord, len(q.history))
	copy(hist, q.history)

	return CandidateJobQueueStatus{
		ChampionCandidateID: q.championID,
		ChampionScoreUs:     q.championFullUs,
		PendingCount:        len(q.pending),
		CompletedCount:      len(q.history),
		PromotedCount:       q.promotedCount,
		RollbackCount:       q.rollbackCount,
		GateRejections:      rejects,
		History:             hist,
	}
}
