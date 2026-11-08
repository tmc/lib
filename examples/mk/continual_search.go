package main

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"time"
)

// ContinualSearchEntry records one candidate evaluated during an M1 continual-serving search run.
type ContinualSearchEntry struct {
	Index           int                       `json:"index"`
	CandidateLabel  string                    `json:"candidate_label"`
	HasKernelPTX    bool                      `json:"has_kernel_ptx"`
	EvaluationMs    float64                   `json:"evaluation_ms"`
	Evaluation      PromotionEvaluationReport `json:"evaluation"`
	ChampionAfter   string                    `json:"champion_after"`
	BaselineStepUs  float64                   `json:"baseline_step_us"`
	CandidateStepUs float64                   `json:"candidate_step_us"`
	RelativeSpeedup float64                   `json:"relative_speedup"`
}

// ContinualSearchSummary summarizes an M1 single-agent continual-serving search loop run.
type ContinualSearchSummary struct {
	InitialChampionLabel string                 `json:"initial_champion_label"`
	FinalChampionLabel   string                 `json:"final_champion_label"`
	FinalGeneration      uint64                 `json:"final_generation"`
	CandidatesEvaluated  int                    `json:"candidates_evaluated"`
	CandidatesPromoted   int                    `json:"candidates_promoted"`
	CandidatesRolledBack int                    `json:"candidates_rolled_back"`
	WallClockMs          float64                `json:"wall_clock_ms"`
	CandidatesPerHour    float64                `json:"candidates_per_hour"`
	InitialBaselineUs    float64                `json:"initial_baseline_us"`
	FinalChampionUs      float64                `json:"final_champion_us"`
	TotalSpeedup         float64                `json:"total_speedup"`
	EffectiveNoiseFloor  float64                `json:"effective_noise_floor"`
	WeightsLoadCount     int64                  `json:"weights_load_count"`
	Entries              []ContinualSearchEntry `json:"entries"`
}

// DefaultM1CandidateCatalog returns the M1 single-agent search catalog of real C1(a)/C1(b)
// step-plan and kernel candidates (loose baseline vs CUDA graph bucket tuning, L2 weight
// prefetch window sizing, cuBLASLt algorithm selection, attention thread block sizing, and
// split-KV factor). When kernelCode is non-empty, the winning candidate combines a C1(a) PTX
// module hot-swap with the C1(b) step plan and Phase 6b CUDA graph recapture.
func DefaultM1CandidateCatalog(kernelCode []byte) []CandidateSpec {
	cand1Plan := DefaultStepPlanCandidate()
	cand1Plan.Label = "m1-cand1-noop-baseline-control"

	cand2Plan := StepPlanCandidate{
		Label:                 "m1-cand2-ungraphed-overprefetch-4m",
		GEMMTileID:            1,
		MatmulAlgID:           0,
		PrefillChunkSize:      32,
		GraphWidthBuckets:     nil,
		SplitKVFactor:         1,
		L2PrefetchWindowBytes: 4 * 1024 * 1024,
		AttnThreads:           64,
	}

	cand3Plan := StepPlanCandidate{
		Label:                 "m1-cand3-c1ab-graphs-1-2-4-8-l2prefetch256k-alg1",
		GEMMTileID:            2,
		MatmulAlgID:           1,
		MatmulAlgByOp:         map[string]int{"qkv": 1, "o": 1, "gate_up": 1, "down": 1, "lm_head": 0},
		PrefillChunkSize:      64,
		GraphWidthBuckets:     []int{1, 2, 4, 8},
		SplitKVFactor:         2,
		L2PrefetchWindowBytes: 256 * 1024,
		AttnThreads:           128,
	}

	cand4Plan := *cand3Plan.Clone()
	cand4Plan.Label = "m1-cand4-post-promotion-parity-control"

	cand3Spec := CandidateSpec{
		Label:             cand3Plan.Label,
		Plan:              &cand3Plan,
		RecaptureGraphs:   true,
		GraphWidthBuckets: []int{1, 2, 4, 8},
	}
	if len(kernelCode) > 0 {
		cand3Spec.PTX = append([]byte(nil), kernelCode...)
		cand3Spec.KernelSymbols = serveStepKernelSymbols()
	}

	return []CandidateSpec{
		{
			Label:           cand1Plan.Label,
			Plan:            &cand1Plan,
			RecaptureGraphs: false,
		},
		{
			Label:           cand2Plan.Label,
			Plan:            &cand2Plan,
			RecaptureGraphs: false,
		},
		cand3Spec,
		{
			Label:             cand4Plan.Label,
			Plan:              &cand4Plan,
			RecaptureGraphs:   true,
			GraphWidthBuckets: []int{1, 2, 4, 8},
		},
	}
}

// RunM1ContinualSearchLoop executes the M1 single-agent continual-serving search loop
// over candidates using PromotionPipeline, promoting verified winners that beat the current
// champion beyond the A/A noise floor while passing Gates 1, 2, 5, and 6.
func RunM1ContinualSearchLoop(ctx context.Context, driver *EngineCandidateDriver, gateCfg PromotionGateConfig, candidates []CandidateSpec) (ContinualSearchSummary, error) {
	if driver == nil || driver.Engine() == nil {
		return ContinualSearchSummary{}, errors.New("m1 continual search: nil driver or engine")
	}
	if len(candidates) == 0 {
		return ContinualSearchSummary{}, errors.New("m1 continual search: empty candidate catalog")
	}
	engine := driver.Engine()
	pipeline := NewPromotionPipeline(driver, gateCfg)

	_, initChampLabel := engine.CandidateStamp()
	if strings.TrimSpace(initChampLabel) == "" {
		initChampLabel = "baseline"
	}

	bucket := gateCfg.ABBABucket
	if bucket <= 0 {
		bucket = 1
	}
	warmup := gateCfg.ABBAWarmup
	if warmup <= 0 {
		warmup = 1
	}
	iters := gateCfg.ABBAItersPerTrial
	if iters <= 0 {
		iters = 6
	}

	initBaseUs, err := engine.MeasureProfile(bucket, warmup, iters)
	if err != nil {
		return ContinualSearchSummary{}, fmt.Errorf("m1 initial baseline profile: %w", err)
	}

	tStart := time.Now()
	summary := ContinualSearchSummary{
		InitialChampionLabel: initChampLabel,
		InitialBaselineUs:    initBaseUs,
		EffectiveNoiseFloor:  gateCfg.AANoiseFloor,
		Entries:              make([]ContinualSearchEntry, 0, len(candidates)),
	}
	if summary.EffectiveNoiseFloor <= 0 {
		summary.EffectiveNoiseFloor = DefaultM0AANoiseFloor
	}

	finalChampionUs := initBaseUs
	for i, cand := range candidates {
		candStart := time.Now()
		rep, err := pipeline.EvaluateAndPromote(ctx, cand)
		if err != nil {
			return summary, fmt.Errorf("m1 candidate %d (%s): %w", i, cand.Label, err)
		}
		evalMs := float64(time.Since(candStart).Microseconds()) / 1000.0
		_, champAfter := engine.CandidateStamp()
		if rep.Gate5.EffectiveNoiseFloor > summary.EffectiveNoiseFloor {
			summary.EffectiveNoiseFloor = rep.Gate5.EffectiveNoiseFloor
		}
		if rep.Promoted {
			summary.CandidatesPromoted++
			if rep.Gate5.CandidateMedianUs > 0 {
				finalChampionUs = rep.Gate5.CandidateMedianUs
			}
			if rep.Gate5.BaselineMedianUs > 0 {
				summary.InitialBaselineUs = rep.Gate5.BaselineMedianUs
			}
		} else if rep.RolledBack {
			summary.CandidatesRolledBack++
		}
		summary.Entries = append(summary.Entries, ContinualSearchEntry{
			Index:           i + 1,
			CandidateLabel:  cand.Label,
			HasKernelPTX:    len(cand.PTX) > 0 || len(cand.CUBIN) > 0 || cand.KernelSource != "",
			EvaluationMs:    evalMs,
			Evaluation:      rep,
			ChampionAfter:   champAfter,
			BaselineStepUs:  rep.Gate5.BaselineMedianUs,
			CandidateStepUs: rep.Gate5.CandidateMedianUs,
			RelativeSpeedup: rep.Gate5.RelativeSpeedup,
		})
	}

	wallMs := float64(time.Since(tStart).Microseconds()) / 1000.0
	if wallMs <= 0 {
		wallMs = 0.001
	}
	finalGen, finalLabel := engine.CandidateStamp()
	summary.FinalChampionLabel = finalLabel
	summary.FinalGeneration = finalGen
	summary.CandidatesEvaluated = len(candidates)
	summary.WallClockMs = wallMs
	summary.CandidatesPerHour = float64(len(candidates)) * (3600000.0 / wallMs)
	summary.FinalChampionUs = finalChampionUs
	if summary.InitialBaselineUs > 0 && finalChampionUs > 0 {
		summary.TotalSpeedup = (summary.InitialBaselineUs - finalChampionUs) / summary.InitialBaselineUs
	}
	summary.WeightsLoadCount = engine.WeightsLoadCount()
	return summary, nil
}
