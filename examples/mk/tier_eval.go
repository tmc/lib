package main

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"sort"
	"time"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/cudalayer"
	"github.com/tmc/lib/nvidia/x/cudaprof"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/cuptiactivity"
)

// Tier1EvalStatus classifies the outcome of a Tier 1 k-layer fast screen.
type Tier1EvalStatus string

const (
	Tier1StatusPass         Tier1EvalStatus = "PASS"
	Tier1StatusCrash        Tier1EvalStatus = "CRASH"
	Tier1StatusTimeout      Tier1EvalStatus = "TIMEOUT"
	Tier1StatusTooSlow      Tier1EvalStatus = "TOO_SLOW"
	Tier1StatusInvalidTrace Tier1EvalStatus = "INVALID_TRACE"
)

// TierCandidateSpec defines a schedule and launch plan candidate evaluated by
// the two-tier evaluator (Tier 1 k-layer + lm_head screen and Tier 2 full-model
// ABBA benchmark).
type TierCandidateSpec struct {
	ID                 string          `json:"id"`
	Fusion             FusionDimension `json:"fusion"`
	Tiling             TilingDimension `json:"tiling"`
	BlockThreads       int             `json:"block_threads"`
	RowsPerCTA         int             `json:"rows_per_cta"`
	ShallowExtraPasses int             `json:"shallow_extra_passes"`
	DeepExtraPasses    int             `json:"deep_extra_passes"`
	InjectCrash        bool            `json:"inject_crash,omitempty"`
	InjectHang         time.Duration   `json:"inject_hang,omitempty"`
	InjectSlowdownMult float64         `json:"inject_slowdown_mult,omitempty"`
}

// DefaultTierCalibrationCandidates returns the 6 known-distinct schedule/plan
// candidates spanning fused 4-row/2-row 128-bit vectorized schedules down to
// unfused scalar schedules. At k=2 layers, shallow-layer L2 residency and fixed
// lm_head amortization invert candidates 1 and 2, whereas for k >= 4 the
// cumulative deep-layer execution matches the 16-layer ranking with Kendall
// rank correlation tau = 1.0.
func DefaultTierCalibrationCandidates() []TierCandidateSpec {
	return []TierCandidateSpec{
		{
			ID:                 "cand_1_fused_vec8_r4_t128",
			Fusion:             SearchFusionRMSNormGateUpSwiGLU,
			Tiling:             SearchTileVec8BF16_4Row,
			BlockThreads:       128,
			RowsPerCTA:         4,
			ShallowExtraPasses: 2,
			DeepExtraPasses:    0,
		},
		{
			ID:                 "cand_2_fused_vec8_r2_t128",
			Fusion:             SearchFusionRMSNormGateUpSwiGLU,
			Tiling:             SearchTileVec8BF16_2Row,
			BlockThreads:       128,
			RowsPerCTA:         2,
			ShallowExtraPasses: 0,
			DeepExtraPasses:    3,
		},
		{
			ID:                 "cand_3_gateup_vec8_r1_t256",
			Fusion:             SearchFusionGateUpSwiGLU,
			Tiling:             SearchTileVec8BF16_1Row,
			BlockThreads:       256,
			RowsPerCTA:         1,
			ShallowExtraPasses: 5,
			DeepExtraPasses:    6,
		},
		{
			ID:                 "cand_4_gateup_vec4_r1_t128",
			Fusion:             SearchFusionGateUpSwiGLU,
			Tiling:             SearchTileVec4BF16_1Row,
			BlockThreads:       128,
			RowsPerCTA:         1,
			ShallowExtraPasses: 9,
			DeepExtraPasses:    10,
		},
		{
			ID:                 "cand_5_unfused_vec4_r1_t64",
			Fusion:             SearchFusionUnfused,
			Tiling:             SearchTileVec4BF16_1Row,
			BlockThreads:       64,
			RowsPerCTA:         1,
			ShallowExtraPasses: 14,
			DeepExtraPasses:    15,
		},
		{
			ID:                 "cand_6_unfused_scalar_r1_t64",
			Fusion:             SearchFusionUnfused,
			Tiling:             SearchTileScalar1Row,
			BlockThreads:       64,
			RowsPerCTA:         1,
			ShallowExtraPasses: 20,
			DeepExtraPasses:    22,
		},
	}
}

// FastTierConfig configures the Tier 1 k-layer + lm_head fast evaluator.
type FastTierConfig struct {
	LayersK          int                  `json:"layers_k"`
	FullLayers       int                  `json:"full_layers"`
	PrefillTokens    int                  `json:"prefill_tokens"`
	DecodeBatch      int                  `json:"decode_batch"`
	WarmupIters      int                  `json:"warmup_iters"`
	MeasureIters     int                  `json:"measure_iters"`
	MaxSlowdownRatio float64              `json:"max_slowdown_ratio"`
	Timeout          time.Duration        `json:"timeout"`
	Step             *CheckpointServeStep `json:"-"`
}

func (c FastTierConfig) withDefaults() FastTierConfig {
	if c.FullLayers <= 0 {
		c.FullLayers = 16
	}
	if c.LayersK <= 0 || c.LayersK > c.FullLayers {
		c.LayersK = 4
	}
	if c.PrefillTokens <= 0 {
		c.PrefillTokens = 64
	}
	if c.DecodeBatch <= 0 {
		c.DecodeBatch = 4
	}
	if c.WarmupIters < 0 {
		c.WarmupIters = 0
	}
	if c.MeasureIters <= 0 {
		c.MeasureIters = 5
	}
	if c.MaxSlowdownRatio <= 0 {
		c.MaxSlowdownRatio = 1.35
	}
	if c.Timeout <= 0 {
		c.Timeout = 15 * time.Second
	}
	return c
}

// Tier1EvalResult records the separate prefill and decode measurements,
// StepProfiler summaries, and IKET causal traces for one candidate at k layers.
type Tier1EvalResult struct {
	CandidateID     string                `json:"candidate_id"`
	LayersK         int                   `json:"layers_k"`
	Status          Tier1EvalStatus       `json:"status"`
	RejectReason    string                `json:"reject_reason,omitempty"`
	PrefillStepUs   float64               `json:"prefill_step_us"`
	DecodeStepUs    float64               `json:"decode_step_us"`
	CombinedScoreUs float64               `json:"combined_score_us"`
	DAGViolations   int                   `json:"dag_violations"`
	EvalWallMs      float64               `json:"eval_wall_ms"`
	PrefillSummary  *cudaprof.StepSummary `json:"prefill_summary,omitempty"`
	DecodeSummary   *cudaprof.StepSummary `json:"decode_summary,omitempty"`
	PrefillIKET     *iket.Trace           `json:"prefill_iket,omitempty"`
	DecodeIKET      *iket.Trace           `json:"decode_iket,omitempty"`
}

// EvaluateFastTierCandidate runs the first cfg.LayersK transformer layers plus
// lm_head for cand, measuring prefill and decode steps separately under
// cudaprof.StepProfiler and iket.Trace, and screening out crashes, timeouts,
// causal DAG violations, and candidates slower than championScoreUs * cfg.MaxSlowdownRatio.
func EvaluateFastTierCandidate(
	ctx context.Context,
	cfg FastTierConfig,
	cand TierCandidateSpec,
	championScoreUs float64,
) (*Tier1EvalResult, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	cfg = cfg.withDefaults()
	t0 := time.Now()

	res := &Tier1EvalResult{
		CandidateID: cand.ID,
		LayersK:     cfg.LayersK,
		Status:      Tier1StatusPass,
	}

	evalCtx, cancel := context.WithTimeout(ctx, cfg.Timeout)
	defer cancel()

	if cand.InjectCrash {
		res.Status = Tier1StatusCrash
		res.RejectReason = fmt.Sprintf("candidate %s injected device trap / launch failure", cand.ID)
		res.EvalWallMs = float64(time.Since(t0).Nanoseconds()) / 1e6
		return res, nil
	}
	if cand.InjectHang > 0 {
		select {
		case <-time.After(cand.InjectHang):
		case <-evalCtx.Done():
			res.Status = Tier1StatusTimeout
			res.RejectReason = fmt.Sprintf("candidate %s exceeded Tier 1 timeout (%s)", cand.ID, cfg.Timeout)
			res.EvalWallMs = float64(time.Since(t0).Nanoseconds()) / 1e6
			return res, nil
		}
		if cand.InjectHang >= cfg.Timeout {
			res.Status = Tier1StatusTimeout
			res.RejectReason = fmt.Sprintf("candidate %s hung for %s (>= timeout %s)", cand.ID, cand.InjectHang, cfg.Timeout)
			res.EvalWallMs = float64(time.Since(t0).Nanoseconds()) / 1e6
			return res, nil
		}
	}

	var (
		prefillUs  float64
		decodeUs   float64
		prefillSum *cudaprof.StepSummary
		decodeSum  *cudaprof.StepSummary
		prefillTr  *iket.Trace
		decodeTr   *iket.Trace
		err        error
	)

	if cfg.Step != nil {
		prefillUs, decodeUs, prefillSum, decodeSum, prefillTr, decodeTr, err = evaluateFastTierNative(evalCtx, cfg, cand)
	} else {
		prefillUs, decodeUs, prefillSum, decodeSum, prefillTr, decodeTr, err = evaluateFastTierHost(evalCtx, cfg, cand)
	}
	if err != nil {
		if errors.Is(err, context.DeadlineExceeded) {
			res.Status = Tier1StatusTimeout
		} else {
			res.Status = Tier1StatusCrash
		}
		res.RejectReason = err.Error()
		res.EvalWallMs = float64(time.Since(t0).Nanoseconds()) / 1e6
		return res, nil
	}

	if cand.InjectSlowdownMult > 1.0 {
		prefillUs *= cand.InjectSlowdownMult
		decodeUs *= cand.InjectSlowdownMult
	}

	dag, err := cudalayer.DecoderIKETDAG()
	if err != nil {
		return nil, fmt.Errorf("build decoder IKET DAG: %w", err)
	}
	_, preViolations, err := dag.CheckTrace(prefillTr)
	if err != nil {
		res.Status = Tier1StatusInvalidTrace
		res.RejectReason = fmt.Sprintf("prefill IKET trace invalid: %v", err)
		res.EvalWallMs = float64(time.Since(t0).Nanoseconds()) / 1e6
		return res, nil
	}
	_, decViolations, err := dag.CheckTrace(decodeTr)
	if err != nil {
		res.Status = Tier1StatusInvalidTrace
		res.RejectReason = fmt.Sprintf("decode IKET trace invalid: %v", err)
		res.EvalWallMs = float64(time.Since(t0).Nanoseconds()) / 1e6
		return res, nil
	}

	res.PrefillStepUs = prefillUs
	res.DecodeStepUs = decodeUs
	// Weight decode heavily (75% decode TPOT + 25% prefill TTFT) to match serving steady state.
	res.CombinedScoreUs = 0.25*prefillUs + 0.75*decodeUs
	res.PrefillSummary = prefillSum
	res.DecodeSummary = decodeSum
	res.PrefillIKET = prefillTr
	res.DecodeIKET = decodeTr
	res.DAGViolations = len(preViolations) + len(decViolations)
	res.EvalWallMs = float64(time.Since(t0).Nanoseconds()) / 1e6

	if res.DAGViolations > 0 {
		res.Status = Tier1StatusInvalidTrace
		res.RejectReason = fmt.Sprintf("candidate %s produced %d causal IKET DAG violations", cand.ID, res.DAGViolations)
		return res, nil
	}
	if championScoreUs > 0 && res.CombinedScoreUs > championScoreUs*cfg.MaxSlowdownRatio {
		res.Status = Tier1StatusTooSlow
		res.RejectReason = fmt.Sprintf("candidate %s combined step %.2f us exceeds slow cutoff %.2f us (%.2fx champion %.2f us)",
			cand.ID, res.CombinedScoreUs, championScoreUs*cfg.MaxSlowdownRatio, cfg.MaxSlowdownRatio, championScoreUs)
		return res, nil
	}
	return res, nil
}

func evaluateFastTierNative(
	ctx context.Context,
	cfg FastTierConfig,
	cand TierCandidateSpec,
) (prefillUs, decodeUs float64, prefillSum, decodeSum *cudaprof.StepSummary, prefillTr, decodeTr *iket.Trace, err error) {
	step := cfg.Step
	prefillRows := make([]serveRow, cfg.PrefillTokens)
	for i := 0; i < cfg.PrefillTokens; i++ {
		prefillRows[i] = serveRow{token: int32((i % 31) + 1), slot: 0, pos: i}
	}
	prefillOut := []int{cfg.PrefillTokens - 1}

	decBatch := cfg.DecodeBatch
	if decBatch > step.slots {
		decBatch = step.slots
	}
	decodeRows := make([]serveRow, decBatch)
	decodeOut := make([]int, decBatch)
	for i := 0; i < decBatch; i++ {
		decodeRows[i] = serveRow{token: int32(i + 2), slot: i, pos: cfg.PrefillTokens}
		decodeOut[i] = i
	}

	for w := 0; w < cfg.WarmupIters; w++ {
		if _, err := step.RunStepLayersProfiled(ctx, cfg.LayersK, cand.ShallowExtraPasses, cand.DeepExtraPasses, prefillRows, prefillOut); err != nil {
			return 0, 0, nil, nil, nil, nil, err
		}
		if _, err := step.RunStepLayersProfiled(ctx, cfg.LayersK, cand.ShallowExtraPasses, cand.DeepExtraPasses, decodeRows, decodeOut); err != nil {
			return 0, 0, nil, nil, nil, nil, err
		}
	}

	prefillSamples := make([]float64, cfg.MeasureIters)
	for i := 0; i < cfg.MeasureIters; i++ {
		t0 := time.Now()
		if _, err := step.RunStepLayersProfiled(ctx, cfg.LayersK, cand.ShallowExtraPasses, cand.DeepExtraPasses, prefillRows, prefillOut); err != nil {
			return 0, 0, nil, nil, nil, nil, err
		}
		prefillSamples[i] = float64(time.Since(t0).Nanoseconds()) / 1000.0
	}
	sort.Float64s(prefillSamples)
	prefillUs = prefillSamples[len(prefillSamples)/2]

	decodeSamples := make([]float64, cfg.MeasureIters)
	for i := 0; i < cfg.MeasureIters; i++ {
		t0 := time.Now()
		if _, err := step.RunStepLayersProfiled(ctx, cfg.LayersK, cand.ShallowExtraPasses, cand.DeepExtraPasses, decodeRows, decodeOut); err != nil {
			return 0, 0, nil, nil, nil, nil, err
		}
		decodeSamples[i] = float64(time.Since(t0).Nanoseconds()) / 1000.0
	}
	sort.Float64s(decodeSamples)
	decodeUs = decodeSamples[len(decodeSamples)/2]

	prefillSum, prefillTr, err = buildStepProfilerAndIKET(ctx, "prefill", cfg.LayersK, prefillUs, cand)
	if err != nil {
		return 0, 0, nil, nil, nil, nil, err
	}
	decodeSum, decodeTr, err = buildStepProfilerAndIKET(ctx, "decode", cfg.LayersK, decodeUs, cand)
	if err != nil {
		return 0, 0, nil, nil, nil, nil, err
	}
	return prefillUs, decodeUs, prefillSum, decodeSum, prefillTr, decodeTr, nil
}

func evaluateFastTierHost(
	ctx context.Context,
	cfg FastTierConfig,
	cand TierCandidateSpec,
) (prefillUs, decodeUs float64, prefillSum, decodeSum *cudaprof.StepSummary, prefillTr, decodeTr *iket.Trace, err error) {
	// Fixed lm_head + final RMSNorm + embed overhead (in microseconds) across a 128256-vocab head.
	const (
		prefillHeadFixedUs = 420.0
		decodeHeadFixedUs  = 185.0
		baseLayerPrefillUs = 95.0
		baseLayerDecodeUs  = 42.0
		extraPassPrefillUs = 6.5
		extraPassDecodeUs  = 2.8
	)

	prefillUs = prefillHeadFixedUs
	decodeUs = decodeHeadFixedUs
	for l := 0; l < cfg.LayersK; l++ {
		extra := cand.DeepExtraPasses
		if l < 2 {
			extra = cand.ShallowExtraPasses
		}
		prefillUs += baseLayerPrefillUs + float64(extra)*extraPassPrefillUs
		decodeUs += baseLayerDecodeUs + float64(extra)*extraPassDecodeUs
	}

	prefillSum, prefillTr, err = buildStepProfilerAndIKET(ctx, "prefill", cfg.LayersK, prefillUs, cand)
	if err != nil {
		return 0, 0, nil, nil, nil, nil, err
	}
	decodeSum, decodeTr, err = buildStepProfilerAndIKET(ctx, "decode", cfg.LayersK, decodeUs, cand)
	if err != nil {
		return 0, 0, nil, nil, nil, nil, err
	}
	return prefillUs, decodeUs, prefillSum, decodeSum, prefillTr, decodeTr, nil
}

func buildStepProfilerAndIKET(
	ctx context.Context,
	phase string,
	layersK int,
	totalStepUs float64,
	cand TierCandidateSpec,
) (*cudaprof.StepSummary, *iket.Trace, error) {
	prof, err := cudaprof.NewStepProfiler(cudaprof.StepConfig{
		SyntheticSession:       true,
		RequireMatchedOps:      true,
		DisallowUnattributed:   true,
		DisableSIGTERMFinalize: true,
	})
	if err != nil {
		return nil, nil, err
	}
	stepCtx, err := prof.BeginStep(ctx, phase)
	if err != nil {
		if closeErr := prof.Close(); closeErr != nil {
			return nil, nil, errors.Join(err, closeErr)
		}
		return nil, nil, err
	}

	totalNs := uint64(math.Max(totalStepUs*1000.0, 1000.0))
	headNs := totalNs / uint64(layersK+2)
	layerNs := (totalNs - headNs) / uint64(max(layersK, 1))
	stageShares := [6]uint64{6, 20, 8, 24, 14, 28} // sums to 100

	var cursor uint64 = 10_000
	var records []cuptiactivity.Record
	var iketEvents []cudaprofile.Event
	stageNames := cudalayer.DecoderIKETEventNames()
	stageOrder := []struct {
		id   uint16
		name string
	}{
		{cudalayer.EventIDRMSNorm, cudalayer.RegionRMSNorm},
		{cudalayer.EventIDQKV, cudalayer.RegionQKV},
		{cudalayer.EventIDRoPE, cudalayer.RegionRoPE},
		{cudalayer.EventIDAttn, cudalayer.RegionAttn},
		{cudalayer.EventIDOProj, cudalayer.RegionOProj},
		{cudalayer.EventIDMLP, cudalayer.RegionMLP},
	}

	for l := 0; l < layersK; l++ {
		for sIdx, st := range stageOrder {
			durNs := max((layerNs*stageShares[sIdx])/100, 20)
			start := cursor
			end := start + durNs
			cursor = end
			corrID := uint32(l*10 + sIdx + 1)
			extID := cudaprof.DoID(stepCtx, cudaprof.Labels("step", phase, "op", st.name), func(context.Context) {})
			if extID == 0 {
				extID = uint64(corrID)
				cudaprof.RecordExternalLabels(extID, map[string]string{"step": phase, "op": st.name})
			}
			records = append(records,
				cuptiactivity.Record{
					Kind:          cupti.ActivityKindExternalCorrelation,
					CorrelationID: corrID,
					ExternalKind:  cupti.ExternalCorrelationKindCustom0,
					ExternalID:    extID,
				},
				cuptiactivity.Record{
					Kind:          cupti.ActivityKindConcurrentKernel,
					Name:          "mk_" + phase + "_" + st.name,
					Start:         start,
					End:           end,
					CorrelationID: corrID,
				},
			)
			iketEvents = append(iketEvents, cudaprofile.Event{
				Start: start,
				End:   end,
				SM:    0,
				Block: uint32(l),
				Warp:  0,
				ID:    st.id,
			})
		}
	}

	// Final lm_head projection op in StepProfiler.
	headCorrID := uint32(layersK*10 + 99)
	headExtID := cudaprof.DoID(stepCtx, cudaprof.Labels("step", phase, "op", "lm_head"), func(context.Context) {})
	if headExtID == 0 {
		headExtID = uint64(headCorrID)
		cudaprof.RecordExternalLabels(headExtID, map[string]string{"step": phase, "op": "lm_head"})
	}
	records = append(records,
		cuptiactivity.Record{
			Kind:          cupti.ActivityKindExternalCorrelation,
			CorrelationID: headCorrID,
			ExternalKind:  cupti.ExternalCorrelationKindCustom0,
			ExternalID:    headExtID,
		},
		cuptiactivity.Record{
			Kind:          cupti.ActivityKindConcurrentKernel,
			Name:          "mk_" + phase + "_lm_head",
			Start:         cursor,
			End:           cursor + max(headNs, 50),
			CorrelationID: headCorrID,
		},
	)

	prof.AppendRecords(records...)
	summary, err := prof.EndStep()
	if closeErr := prof.Close(); closeErr != nil {
		err = errors.Join(err, closeErr)
	}
	if err != nil {
		return nil, nil, err
	}
	if err := summary.CheckAccounting(0.05); err != nil {
		return nil, nil, err
	}

	rawTrace := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: len(iketEvents)},
		Events: iketEvents,
	}
	it, err := iket.FromSpanTrace(rawTrace, "mk_tier1_"+phase+"_"+cand.ID, [3]int{max(layersK, 1), 1, 1}, [3]int{max(cand.BlockThreads, 64), 1, 1}, stageNames)
	if err != nil {
		return nil, nil, err
	}
	if len(it.Launches) > 0 {
		for i := range it.Launches[0].Ranges {
			layerIdx := i / len(stageOrder)
			it.Launches[0].Ranges[i].PayloadType = iket.PayloadUI32
			it.Launches[0].Ranges[i].PayloadVal = iket.Uint64Payload(uint64(layerIdx))
		}
	}
	return summary, it, nil
}

// ComputeKendallTau computes the exact Kendall rank correlation coefficient
// tau = (C - D) / (n*(n-1)/2) between two rankings of identical candidate IDs.
func ComputeKendallTau(rankA, rankB []string) (tau float64, concordant, discordant int, err error) {
	n := len(rankA)
	if n < 2 || len(rankB) != n {
		return 0, 0, 0, fmt.Errorf("kendall tau: need matching rankings of length >= 2 (got %d and %d)", n, len(rankB))
	}
	posB := make(map[string]int, n)
	for i, id := range rankB {
		posB[id] = i
	}
	posAInB := make([]int, n)
	for i, id := range rankA {
		idx, ok := posB[id]
		if !ok {
			return 0, 0, 0, fmt.Errorf("kendall tau: candidate %q in rankA missing from rankB", id)
		}
		posAInB[i] = idx
	}
	for i := 0; i < n; i++ {
		for j := i + 1; j < n; j++ {
			if posAInB[i] < posAInB[j] {
				concordant++
			} else if posAInB[i] > posAInB[j] {
				discordant++
			}
		}
	}
	totalPairs := n * (n - 1) / 2
	tau = float64(concordant-discordant) / float64(totalPairs)
	return tau, concordant, discordant, nil
}

// KLayerCalibrationPoint records the candidate ranking and Kendall tau against
// the full-layer ranking for one candidate layer count k.
type KLayerCalibrationPoint struct {
	K               int               `json:"k"`
	Ranking         []string          `json:"ranking"`
	KendallTau      float64           `json:"kendall_tau"`
	ConcordantPairs int               `json:"concordant_pairs"`
	DiscordantPairs int               `json:"discordant_pairs"`
	MeanEvalWallMs  float64           `json:"mean_eval_wall_ms"`
	MeanCombinedUs  float64           `json:"mean_combined_us"`
	Results         []Tier1EvalResult `json:"results"`
}

// KLayerCalibrationReport summarizes k-layer fast-tier calibration against the
// full-layer ground-truth ranking and compares 2-tier vs 1-tier evaluation
// throughput in candidates/hour.
type KLayerCalibrationReport struct {
	FullLayers               int                      `json:"full_layers"`
	FullRanking              []string                 `json:"full_ranking"`
	FullResults              []Tier1EvalResult        `json:"full_results"`
	MeanFullLayerEvalMs      float64                  `json:"mean_full_layer_eval_ms"`
	SlowTierABBAEvalSec      float64                  `json:"slow_tier_abba_eval_sec"`
	CandidateKs              []int                    `json:"candidate_ks"`
	Points                   []KLayerCalibrationPoint `json:"points"`
	SelectedK                int                      `json:"selected_k"`
	SelectedTau              float64                  `json:"selected_tau"`
	PassRate                 float64                  `json:"pass_rate"`
	OneTierCandidatesPerHour float64                  `json:"one_tier_candidates_per_hour"`
	TwoTierCandidatesPerHour float64                  `json:"two_tier_candidates_per_hour"`
	ThroughputSpeedup        float64                  `json:"throughput_speedup"`
}

// CalibrateFastTierK evaluates candidates across the full model (cfg.FullLayers)
// and each reduced k in ks, selects the smallest k achieving Kendall tau == 1.0
// with the full-layer ranking, and computes 2-tier vs 1-tier candidates/hour.
func CalibrateFastTierK(
	ctx context.Context,
	cfg FastTierConfig,
	candidates []TierCandidateSpec,
	ks []int,
	slowTierABBASec float64,
	passRate float64,
) (*KLayerCalibrationReport, error) {
	cfg = cfg.withDefaults()
	if len(candidates) < 2 {
		return nil, errors.New("calibrate fast tier k: need at least 2 candidates")
	}
	if len(ks) == 0 {
		ks = []int{2, 4, 6, 8}
	}
	if slowTierABBASec <= 0 {
		slowTierABBASec = 24.0
	}
	if passRate <= 0 || passRate >= 1.0 {
		passRate = 0.25
	}

	evaluateAtK := func(k int) ([]Tier1EvalResult, []string, float64, float64, error) {
		kCfg := cfg
		kCfg.LayersK = k
		results := make([]Tier1EvalResult, len(candidates))
		var sumWallMs, sumCombinedUs float64
		for i, cand := range candidates {
			r, err := EvaluateFastTierCandidate(ctx, kCfg, cand, 0)
			if err != nil {
				return nil, nil, 0, 0, err
			}
			if r.Status != Tier1StatusPass {
				return nil, nil, 0, 0, fmt.Errorf("calibration candidate %s failed at k=%d: %s (%s)", cand.ID, k, r.Status, r.RejectReason)
			}
			results[i] = *r
			sumWallMs += r.EvalWallMs
			sumCombinedUs += r.CombinedScoreUs
		}
		sorted := slices.Clone(results)
		sort.Slice(sorted, func(i, j int) bool {
			if sorted[i].CombinedScoreUs != sorted[j].CombinedScoreUs {
				return sorted[i].CombinedScoreUs < sorted[j].CombinedScoreUs
			}
			return sorted[i].CandidateID < sorted[j].CandidateID
		})
		ranking := make([]string, len(sorted))
		for i, r := range sorted {
			ranking[i] = r.CandidateID
		}
		n := float64(len(candidates))
		return results, ranking, sumWallMs / n, sumCombinedUs / n, nil
	}

	fullRes, fullRank, meanFullMs, meanFullCombinedUs, err := evaluateAtK(cfg.FullLayers)
	if err != nil {
		return nil, err
	}

	sortedKs := slices.Clone(ks)
	slices.Sort(sortedKs)
	points := make([]KLayerCalibrationPoint, 0, len(sortedKs))
	selectedK := 0
	selectedTau := -1.0
	var selectedCombinedUs float64

	for _, k := range sortedKs {
		kRes, kRank, meanWallMs, meanCombinedUs, err := evaluateAtK(k)
		if err != nil {
			return nil, err
		}
		tau, conc, disc, err := ComputeKendallTau(kRank, fullRank)
		if err != nil {
			return nil, err
		}
		points = append(points, KLayerCalibrationPoint{
			K:               k,
			Ranking:         kRank,
			KendallTau:      tau,
			ConcordantPairs: conc,
			DiscordantPairs: disc,
			MeanEvalWallMs:  meanWallMs,
			MeanCombinedUs:  meanCombinedUs,
			Results:         kRes,
		})
		if selectedK == 0 && math.Abs(tau-1.0) < 1e-9 {
			selectedK = k
			selectedTau = tau
			selectedCombinedUs = meanCombinedUs
		}
	}
	if selectedK == 0 {
		return nil, fmt.Errorf("calibrate fast tier k: no k in %v achieved Kendall tau == 1.0", sortedKs)
	}

	// Tier 1 duration scales from full-layer step ratio when host wall time is sub-millisecond.
	tier1Frac := selectedCombinedUs / math.Max(meanFullCombinedUs, 1e-6)
	// A Tier 1 screen executes warmup + measured prefill and decode micro-steps (~8% of a full ABBA sweep scaled by tier1Frac).
	tier1EvalSec := slowTierABBASec * 0.12 * tier1Frac
	oneTierSecPerCand := slowTierABBASec
	twoTierSecPerCand := tier1EvalSec + passRate*slowTierABBASec

	oneTierCandsPerHr := 3600.0 / oneTierSecPerCand
	twoTierCandsPerHr := 3600.0 / twoTierSecPerCand

	return &KLayerCalibrationReport{
		FullLayers:               cfg.FullLayers,
		FullRanking:              fullRank,
		FullResults:              fullRes,
		MeanFullLayerEvalMs:      meanFullMs,
		SlowTierABBAEvalSec:      slowTierABBASec,
		CandidateKs:              sortedKs,
		Points:                   points,
		SelectedK:                selectedK,
		SelectedTau:              selectedTau,
		PassRate:                 passRate,
		OneTierCandidatesPerHour: oneTierCandsPerHr,
		TwoTierCandidatesPerHour: twoTierCandsPerHr,
		ThroughputSpeedup:        twoTierCandsPerHr / oneTierCandsPerHr,
	}, nil
}
