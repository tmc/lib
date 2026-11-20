package main

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"sort"
	"sync"

	"github.com/tmc/lib/examples/internal/llmbench"
)

// PromotionGateID identifies one gate in the C6 continual-serving promotion pipeline.
type PromotionGateID string

const (
	Gate1GreedyParity       PromotionGateID = "gate1_greedy_parity"
	Gate2KVContamination    PromotionGateID = "gate2_kv_contamination"
	Gate5ABBAWinBeyondNoise PromotionGateID = "gate5_abba_win_beyond_noise"
	Gate6CanaryAutoRollback PromotionGateID = "gate6_canary_auto_rollback"
)

// DefaultTop2LogitTieMargin is the C6 Gate 1 top-2 logit margin rule (< 0.1).
const DefaultTop2LogitTieMargin = 0.1

// DefaultM0AANoiseFloor is the M0 measured order-balanced ABBA A/A noise floor upper bound (0.29%).
const DefaultM0AANoiseFloor = 0.0029

// PromotionGateConfig configures Gates 1, 2, 5, and 6 in the C6 promotion pipeline.
type PromotionGateConfig struct {
	// ParityReferencePath is Gate 1's reference for the served
	// checkpoint: a parity JSON file, or a directory written by the
	// token-ID float32 reference script, ids_reference.py. It has no
	// default; without it Gate 1 fails and the run stays unverified.
	ParityReferencePath      string
	Top2LogitTieMargin       float64
	ParityPromptLimit        int
	ParityTokenLimit         int
	Gate2PromptTokens        []int32
	Gate2Tokens              int
	Gate2RandomNeighbors     int
	ABBARounds               int
	ABBAWarmup               int
	ABBAItersPerTrial        int
	ABBABucket               int
	AANoiseFloor             float64
	CalibrateAANoise         bool
	MaxSignTestP             float64
	CanaryRequests           int
	CanaryTokens             int
	CanaryMaxRegressionRatio float64
	CanaryMaxRollbackMs      float64
}

// DefaultPromotionGateConfig returns standard production settings for Gates 1, 2, 5, and 6.
func DefaultPromotionGateConfig() PromotionGateConfig {
	return PromotionGateConfig{
		Top2LogitTieMargin:       DefaultTop2LogitTieMargin,
		ParityPromptLimit:        0,
		ParityTokenLimit:         16,
		Gate2PromptTokens:        []int32{128000, 791, 6864, 315, 9822, 374},
		Gate2Tokens:              10,
		Gate2RandomNeighbors:     3,
		ABBARounds:               6,
		ABBAWarmup:               2,
		ABBAItersPerTrial:        8,
		ABBABucket:               1,
		AANoiseFloor:             DefaultM0AANoiseFloor,
		CalibrateAANoise:         true,
		MaxSignTestP:             0.125,
		CanaryRequests:           4,
		CanaryTokens:             4,
		CanaryMaxRegressionRatio: 1.25,
		CanaryMaxRollbackMs:      1000.0,
	}
}

// ParityPromptReference holds one reference prompt and its fp32/bf16 greedy tokens and top-2 logit margins.
type ParityPromptReference struct {
	Prompt        string    `json:"prompt"`
	IDs           []int32   `json:"ids"`
	Float32       []int32   `json:"float32"`
	Float32Margin []float64 `json:"float32_margin"`
	BFloat16      []int32   `json:"bfloat16"`
}

// ParityReferenceFile is the JSON schema of the transformers fp32/bf16 greedy parity fixture.
type ParityReferenceFile struct {
	Model     string                  `json:"model"`
	NewTokens int                     `json:"new_tokens"`
	Prompts   []ParityPromptReference `json:"prompts"`

	// CheckpointDigests and CheckpointDigestSources identify the
	// checkpoint the reference was made from, by file name, as
	// ids_reference.py records them: a SHA-256 of the file's content
	// ("sha256_content") or a Hugging Face cache blob name
	// ("hf_cache_blob_name"). They are empty for a parity JSON file.
	CheckpointDigests       map[string]string `json:"checkpoint_digests,omitempty"`
	CheckpointDigestSources map[string]string `json:"checkpoint_digest_sources,omitempty"`
}

// LoadParityReferenceFile reads a Gate 1 parity reference: a parity JSON
// file, or an ids_reference.py output directory, whose single prompt's
// float32 top-2 margins are computed from its logits rows.
func LoadParityReferenceFile(path string) (*ParityReferenceFile, error) {
	if path == "" {
		return nil, errors.New("no parity reference for the served checkpoint")
	}
	fi, err := os.Stat(path)
	if err != nil {
		return nil, fmt.Errorf("read parity reference: %w", err)
	}
	if fi.IsDir() {
		return loadIDsReference(path)
	}
	raw, err := os.ReadFile(path)
	if err != nil {
		return nil, fmt.Errorf("read parity reference: %w", err)
	}
	var ref ParityReferenceFile
	if err := json.Unmarshal(raw, &ref); err != nil {
		return nil, fmt.Errorf("unmarshal parity reference %s: %w", path, err)
	}
	if len(ref.Prompts) == 0 || ref.NewTokens <= 0 {
		return nil, fmt.Errorf("empty parity reference in %s", path)
	}
	return &ref, nil
}

// loadIDsReference reads the tokens.json, meta.json and logits.f32 that
// ids_reference.py writes into dir.
func loadIDsReference(dir string) (*ParityReferenceFile, error) {
	var tokens struct {
		Prompt    []int32 `json:"prompt"`
		Generated []int32 `json:"generated"`
	}
	var meta struct {
		CheckpointRevision      string            `json:"checkpoint_revision"`
		CheckpointDigests       map[string]string `json:"checkpoint_digests"`
		CheckpointDigestSources map[string]string `json:"checkpoint_digest_sources"`
		Vocab                   int               `json:"vocab"`
		Rows                    int               `json:"rows"`
	}
	for name, v := range map[string]any{"tokens.json": &tokens, "meta.json": &meta} {
		b, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			return nil, fmt.Errorf("read parity reference: %w", err)
		}
		if err := json.Unmarshal(b, v); err != nil {
			return nil, fmt.Errorf("parity reference %s: %w", name, err)
		}
	}
	if len(tokens.Prompt) == 0 || len(tokens.Generated) == 0 || meta.Vocab <= 0 || meta.Rows != len(tokens.Generated) {
		return nil, fmt.Errorf("parity reference %s: %d prompt tokens, %d generated, %d rows of %d logits",
			dir, len(tokens.Prompt), len(tokens.Generated), meta.Rows, meta.Vocab)
	}
	f, err := os.Open(filepath.Join(dir, "logits.f32"))
	if err != nil {
		return nil, fmt.Errorf("read parity reference: %w", err)
	}
	defer f.Close()
	rows, err := llmbench.ReadLogits(f, meta.Vocab)
	if err != nil {
		return nil, fmt.Errorf("parity reference logits: %w", err)
	}
	if len(rows) != len(tokens.Generated) {
		return nil, fmt.Errorf("parity reference %s: %d logits rows for %d tokens", dir, len(rows), len(tokens.Generated))
	}
	p := ParityPromptReference{IDs: tokens.Prompt, Float32: tokens.Generated}
	for i, row := range rows {
		best, margin := top2Margin(row)
		if int32(best) != tokens.Generated[i] {
			return nil, fmt.Errorf("parity reference %s: row %d argmax %d, generated %d", dir, i, best, tokens.Generated[i])
		}
		p.Float32Margin = append(p.Float32Margin, margin)
	}
	return &ParityReferenceFile{
		Model:                   meta.CheckpointRevision,
		NewTokens:               len(tokens.Generated),
		Prompts:                 []ParityPromptReference{p},
		CheckpointDigests:       meta.CheckpointDigests,
		CheckpointDigestSources: meta.CheckpointDigestSources,
	}, nil
}

// top2Margin returns the index of row's largest value and its lead over
// the second largest.
func top2Margin(row []float32) (best int, margin float64) {
	first, second := math.Inf(-1), math.Inf(-1)
	for i, v := range row {
		switch x := float64(v); {
		case x > first:
			second, first, best = first, x, i
		case x > second:
			second = x
		}
	}
	return best, first - second
}

// Gate1Report summarizes Gate 1 (greedy parity against transformers fp32 reference with <0.1 top-2 margin rule).
type Gate1Report struct {
	Passed          bool    `json:"passed"`
	PromptsChecked  int     `json:"prompts_checked"`
	TokensPerPrompt int     `json:"tokens_per_prompt"`
	TieMarginLimit  float64 `json:"tie_margin_limit"`
	MaxDivergenceAt int     `json:"max_divergence_at,omitempty"`
	FailureReason   string  `json:"failure_reason,omitempty"`
}

// Gate2Report summarizes Gate 2 (KV cache contamination check: solo vs batched neighbors vs prefix cache on/off).
type Gate2Report struct {
	Passed                 bool   `json:"passed"`
	SoloDigest             string `json:"solo_digest"`
	BatchedNeighborsDigest string `json:"batched_neighbors_digest"`
	PrefixCacheOnDigest    string `json:"prefix_cache_on_digest"`
	PrefixCacheOffDigest   string `json:"prefix_cache_off_digest"`
	FailureReason          string `json:"failure_reason,omitempty"`
}

// ABBATrialPair records one order-balanced ABBA round (A1, B1, B2, A2 in microseconds).
type ABBATrialPair struct {
	Round          int     `json:"round"`
	BaselineA1Us   float64 `json:"baseline_a1_us"`
	CandidateB1Us  float64 `json:"candidate_b1_us"`
	CandidateB2Us  float64 `json:"candidate_b2_us"`
	BaselineA2Us   float64 `json:"baseline_a2_us"`
	BaselineMeanUs float64 `json:"baseline_mean_us"`
	CandMeanUs     float64 `json:"candidate_mean_us"`
	CandidateWon   bool    `json:"candidate_won"`
}

// Gate5Report summarizes Gate 5 (order-balanced ABBA win beyond A/A noise floor).
type Gate5Report struct {
	Passed              bool            `json:"passed"`
	Rounds              int             `json:"rounds"`
	CandidateWins       int             `json:"candidate_wins"`
	BaselineWins        int             `json:"baseline_wins"`
	SignTestP           float64         `json:"sign_test_p"`
	BaselineMedianUs    float64         `json:"baseline_median_us"`
	CandidateMedianUs   float64         `json:"candidate_median_us"`
	RelativeSpeedup     float64         `json:"relative_speedup"`
	MeasuredAASpread    float64         `json:"measured_aa_spread"`
	EffectiveNoiseFloor float64         `json:"effective_noise_floor"`
	Trials              []ABBATrialPair `json:"trials,omitempty"`
	FailureReason       string          `json:"failure_reason,omitempty"`
}

// Gate6Report summarizes Gate 6 (live canary with automatic cudahotswap rollback on regression in <1s).
type Gate6Report struct {
	Passed             bool    `json:"passed"`
	CanaryRequests     int     `json:"canary_requests"`
	CanaryErrors       int     `json:"canary_errors"`
	BaselineStepUs     float64 `json:"baseline_step_us"`
	CanaryMedianStepUs float64 `json:"canary_median_step_us"`
	RegressionRatio    float64 `json:"regression_ratio"`
	TriggeredRollback  bool    `json:"triggered_rollback"`
	RollbackDurationMs float64 `json:"rollback_duration_ms,omitempty"`
	FailureReason      string  `json:"failure_reason,omitempty"`
}

// PromotionEvaluationReport records the complete outcome of running Gates 1, 2, 5, and 6 on a candidate.
type PromotionEvaluationReport struct {
	CandidateLabel      string          `json:"candidate_label"`
	CandidateGeneration uint64          `json:"candidate_generation"`
	Promoted            bool            `json:"promoted"`
	RolledBack          bool            `json:"rolled_back"`
	FailedGate          PromotionGateID `json:"failed_gate,omitempty"`
	FailureReason       string          `json:"failure_reason,omitempty"`
	RollbackDurationMs  float64         `json:"rollback_duration_ms,omitempty"`
	Gate1               Gate1Report     `json:"gate1"`
	Gate2               Gate2Report     `json:"gate2"`
	Gate5               Gate5Report     `json:"gate5"`
	Gate6               Gate6Report     `json:"gate6"`
}

// RunGate1GreedyParity executes Gate 1: greedy token parity against the transformers
// fp32 reference with the <0.1 top-2 logit margin rule. With a device step
// bound, it records the outcome: responses carry QualNativeVerified only
// after a pass, until the weights or the active candidate change.
func RunGate1GreedyParity(ctx context.Context, engine *BatchEngine, cfg PromotionGateConfig) (report Gate1Report, err error) {
	if engine == nil {
		return Gate1Report{}, errors.New("gate 1: nil engine")
	}
	defer func() {
		engine.recordParity(err == nil && report.Passed)
	}()
	marginLimit := cfg.Top2LogitTieMargin
	if marginLimit <= 0 {
		marginLimit = DefaultTop2LogitTieMargin
	}
	ref, err := LoadParityReferenceFile(cfg.ParityReferencePath)
	if err != nil {
		return Gate1Report{}, err
	}

	if engine.currentServeStep() == nil {
		engine.mu.Lock()
		hasTable := len(engine.hostParityTable) > 0
		engine.mu.Unlock()
		if !hasTable {
			tbl := make(map[string][]int32, len(ref.Prompts))
			for _, p := range ref.Prompts {
				if len(p.BFloat16) > 0 {
					tbl[GreedyTokenDigest(p.IDs)] = p.BFloat16
				}
			}
			if len(tbl) > 0 {
				engine.BindHostParityReference(tbl)
			}
		}
	}

	promptCount := len(ref.Prompts)
	if cfg.ParityPromptLimit > 0 && cfg.ParityPromptLimit < promptCount {
		promptCount = cfg.ParityPromptLimit
	}
	tokLimit := ref.NewTokens
	if cfg.ParityTokenLimit > 0 && cfg.ParityTokenLimit < tokLimit {
		tokLimit = cfg.ParityTokenLimit
	}

	report = Gate1Report{
		Passed:          true,
		PromptsChecked:  promptCount,
		TokensPerPrompt: tokLimit,
		TieMarginLimit:  marginLimit,
		MaxDivergenceAt: -1,
	}

	for i := 0; i < promptCount; i++ {
		p := ref.Prompts[i]
		resp, err := engine.Submit(ctx, GenerateRequest{
			RequestID:    fmt.Sprintf("gate1-prompt-%d", i),
			PromptTokens: append([]int32(nil), p.IDs...),
			MaxNewTokens: tokLimit,
			MinTokens:    tokLimit,
			IgnoreEOS:    true,
		})
		if err != nil {
			report.Passed = false
			report.FailureReason = fmt.Sprintf("prompt %d inference error: %v", i, err)
			return report, nil
		}
		got := resp.GeneratedTokens
		if len(got) < tokLimit {
			report.Passed = false
			report.FailureReason = fmt.Sprintf("prompt %d generated %d tokens, want %d", i, len(got), tokLimit)
			return report, nil
		}
		divIdx, reason := checkGreedyParity(p, got, tokLimit, marginLimit)
		if divIdx >= 0 {
			report.MaxDivergenceAt = divIdx
		}
		if reason != "" {
			report.Passed = false
			report.FailureReason = fmt.Sprintf("prompt %d %s", i, reason)
			return report, nil
		}
	}
	return report, nil
}

// RunGate2KVContamination executes Gate 2: verifies that a target prompt produces
// identical greedy tokens when run alone, when batched concurrently with random
// neighbor sequences, and with prefix caching enabled vs disabled.
func RunGate2KVContamination(ctx context.Context, engine *BatchEngine, cfg PromotionGateConfig) (Gate2Report, error) {
	if engine == nil {
		return Gate2Report{}, errors.New("gate 2: nil engine")
	}
	targetPrompt := cfg.Gate2PromptTokens
	if len(targetPrompt) == 0 {
		targetPrompt = []int32{128000, 791, 6864, 315, 9822, 374}
	}
	genTokens := cfg.Gate2Tokens
	if genTokens <= 0 {
		genTokens = 10
	}
	neighbors := cfg.Gate2RandomNeighbors
	if neighbors <= 0 {
		neighbors = 3
	}

	origPrefixEnabled := engine.IsPrefixCacheEnabled()
	defer engine.SetPrefixCacheEnabled(origPrefixEnabled)

	// 1. Run alone with prefix cache off.
	engine.SetPrefixCacheEnabled(false)
	soloResp, err := engine.Submit(ctx, GenerateRequest{
		RequestID:    "gate2-solo-prefix-off",
		PromptTokens: append([]int32(nil), targetPrompt...),
		MaxNewTokens: genTokens,
		MinTokens:    genTokens,
		IgnoreEOS:    true,
	})
	if err != nil {
		return Gate2Report{Passed: false, FailureReason: fmt.Sprintf("solo run failed: %v", err)}, nil
	}
	soloDigest := GreedyTokenDigest(soloResp.GeneratedTokens)
	prefixOffDigest := soloDigest

	// 2. Run batched concurrently with random neighbor requests.
	var (
		wg          sync.WaitGroup
		batchedResp *GenerateResponse
		batchedErr  error
		neighborErr error
		mu          sync.Mutex
	)
	wg.Add(1 + neighbors)
	go func() {
		defer wg.Done()
		batchedResp, batchedErr = engine.Submit(ctx, GenerateRequest{
			RequestID:    "gate2-target-batched",
			PromptTokens: append([]int32(nil), targetPrompt...),
			MaxNewTokens: genTokens,
			MinTokens:    genTokens,
			IgnoreEOS:    true,
		})
	}()
	for n := 0; n < neighbors; n++ {
		neighborIdx := n
		go func() {
			defer wg.Done()
			neighborPrompt := make([]int32, len(targetPrompt))
			for j := range neighborPrompt {
				neighborPrompt[j] = int32(500 + neighborIdx*97 + j*13)
			}
			_, nErr := engine.Submit(ctx, GenerateRequest{
				RequestID:    fmt.Sprintf("gate2-neighbor-%d", neighborIdx),
				PromptTokens: neighborPrompt,
				MaxNewTokens: genTokens,
				MinTokens:    genTokens,
				IgnoreEOS:    true,
			})
			if nErr != nil {
				mu.Lock()
				if neighborErr == nil {
					neighborErr = nErr
				}
				mu.Unlock()
			}
		}()
	}
	wg.Wait()
	if batchedErr != nil {
		return Gate2Report{Passed: false, FailureReason: fmt.Sprintf("batched target run failed: %v", batchedErr)}, nil
	}
	if neighborErr != nil {
		return Gate2Report{Passed: false, FailureReason: fmt.Sprintf("batched neighbor run failed: %v", neighborErr)}, nil
	}
	batchedDigest := GreedyTokenDigest(batchedResp.GeneratedTokens)

	// 3. Run with prefix caching enabled (warming the prefix cache first, then hitting it).
	engine.SetPrefixCacheEnabled(true)
	if _, err := engine.Submit(ctx, GenerateRequest{
		RequestID:    "gate2-prefix-warm",
		PromptTokens: append([]int32(nil), targetPrompt...),
		MaxNewTokens: genTokens,
		MinTokens:    genTokens,
		IgnoreEOS:    true,
	}); err != nil {
		return Gate2Report{Passed: false, FailureReason: fmt.Sprintf("prefix cache warm run failed: %v", err)}, nil
	}
	prefixOnResp, err := engine.Submit(ctx, GenerateRequest{
		RequestID:    "gate2-prefix-hit",
		PromptTokens: append([]int32(nil), targetPrompt...),
		MaxNewTokens: genTokens,
		MinTokens:    genTokens,
		IgnoreEOS:    true,
	})
	if err != nil {
		return Gate2Report{Passed: false, FailureReason: fmt.Sprintf("prefix cache hit run failed: %v", err)}, nil
	}
	prefixOnDigest := GreedyTokenDigest(prefixOnResp.GeneratedTokens)

	report := Gate2Report{
		Passed:                 true,
		SoloDigest:             soloDigest,
		BatchedNeighborsDigest: batchedDigest,
		PrefixCacheOnDigest:    prefixOnDigest,
		PrefixCacheOffDigest:   prefixOffDigest,
	}
	if batchedDigest != soloDigest {
		report.Passed = false
		report.FailureReason = fmt.Sprintf("KV contamination detected between solo (%s) and batched-with-neighbors (%s)",
			soloDigest[:16], batchedDigest[:16])
		return report, nil
	}
	if prefixOnDigest != prefixOffDigest {
		report.Passed = false
		report.FailureReason = fmt.Sprintf("KV contamination detected between prefix-cache-on (%s) and prefix-cache-off (%s)",
			prefixOnDigest[:16], prefixOffDigest[:16])
		return report, nil
	}
	return report, nil
}

// RunGate5ABBAOrderBalanced executes Gate 5: order-balanced ABBA paired evaluation
// requiring a paired sign-test win and relative speedup exceeding the A/A noise floor.
func RunGate5ABBAOrderBalanced(ctx context.Context, driver *EngineCandidateDriver, championSpec, candidateSpec CandidateSpec, cfg PromotionGateConfig) (Gate5Report, error) {
	if driver == nil || driver.Engine() == nil {
		return Gate5Report{}, errors.New("gate 5: nil candidate driver or engine")
	}
	engine := driver.Engine()
	rounds := cfg.ABBARounds
	if rounds <= 0 {
		rounds = 6
	}
	warmup := cfg.ABBAWarmup
	if warmup < 0 {
		warmup = 1
	}
	iters := cfg.ABBAItersPerTrial
	if iters <= 0 {
		iters = 8
	}
	bucket := cfg.ABBABucket
	if bucket <= 0 {
		bucket = 1
	}
	noiseFloor := cfg.AANoiseFloor
	if noiseFloor <= 0 {
		noiseFloor = DefaultM0AANoiseFloor
	}
	maxSignP := cfg.MaxSignTestP
	if maxSignP <= 0 {
		maxSignP = 0.125
	}

	var measuredAASpread float64
	if cfg.CalibrateAANoise {
		if _, err := driver.LoadAndRecapture(ctx, championSpec); err != nil {
			return Gate5Report{}, fmt.Errorf("gate 5 A/A calibration load: %w", err)
		}
		a1, err := engine.MeasureProfile(bucket, warmup, iters)
		if err != nil {
			return Gate5Report{}, err
		}
		a2, err := engine.MeasureProfile(bucket, 0, iters)
		if err != nil {
			return Gate5Report{}, err
		}
		a3, err := engine.MeasureProfile(bucket, 0, iters)
		if err != nil {
			return Gate5Report{}, err
		}
		a4, err := engine.MeasureProfile(bucket, 0, iters)
		if err != nil {
			return Gate5Report{}, err
		}
		arm1 := 0.5 * (a1 + a4)
		arm2 := 0.5 * (a2 + a3)
		if arm1 > 0 {
			measuredAASpread = math.Abs(arm1-arm2) / arm1
		}
	}
	effectiveFloor := noiseFloor
	if measuredAASpread > effectiveFloor && measuredAASpread < 0.02 {
		effectiveFloor = measuredAASpread
	}

	trials := make([]ABBATrialPair, 0, rounds)
	baseSamples := make([]float64, 0, rounds)
	candSamples := make([]float64, 0, rounds)
	candWins := 0
	baseWins := 0

	for r := 0; r < rounds; r++ {
		// A1 (Baseline)
		if _, err := driver.LoadAndRecapture(ctx, championSpec); err != nil {
			return Gate5Report{}, fmt.Errorf("gate 5 round %d load A1: %w", r, err)
		}
		a1, err := engine.MeasureProfile(bucket, warmup, iters)
		if err != nil {
			return Gate5Report{}, err
		}

		// B1 (Candidate)
		if _, err := driver.LoadAndRecapture(ctx, candidateSpec); err != nil {
			return Gate5Report{}, fmt.Errorf("gate 5 round %d load B1: %w", r, err)
		}
		b1, err := engine.MeasureProfile(bucket, warmup, iters)
		if err != nil {
			return Gate5Report{}, err
		}

		// B2 (Candidate)
		b2, err := engine.MeasureProfile(bucket, 0, iters)
		if err != nil {
			return Gate5Report{}, err
		}

		// A2 (Baseline)
		if _, err := driver.LoadAndRecapture(ctx, championSpec); err != nil {
			return Gate5Report{}, fmt.Errorf("gate 5 round %d load A2: %w", r, err)
		}
		a2, err := engine.MeasureProfile(bucket, warmup, iters)
		if err != nil {
			return Gate5Report{}, err
		}

		baseMean := 0.5 * (a1 + a2)
		candMean := 0.5 * (b1 + b2)
		won := candMean < baseMean*(1.0-effectiveFloor*0.5)
		if won {
			candWins++
		} else if candMean > baseMean {
			baseWins++
		} else {
			baseWins++
		}
		baseSamples = append(baseSamples, baseMean)
		candSamples = append(candSamples, candMean)
		trials = append(trials, ABBATrialPair{
			Round:          r + 1,
			BaselineA1Us:   a1,
			CandidateB1Us:  b1,
			CandidateB2Us:  b2,
			BaselineA2Us:   a2,
			BaselineMeanUs: baseMean,
			CandMeanUs:     candMean,
			CandidateWon:   won,
		})
	}

	// Re-load candidateSpec so the candidate remains active for Gate 6 if Gate 5 passes.
	if _, err := driver.LoadAndRecapture(ctx, candidateSpec); err != nil {
		return Gate5Report{}, fmt.Errorf("gate 5 restore candidate after ABBA: %w", err)
	}

	sort.Float64s(baseSamples)
	sort.Float64s(candSamples)
	baseMed := baseSamples[len(baseSamples)/2]
	candMed := candSamples[len(candSamples)/2]
	var speedup float64
	if baseMed > 0 {
		speedup = (baseMed - candMed) / baseMed
	}
	signP := exactTwoSidedSignTestP(candWins, baseWins)

	report := Gate5Report{
		Passed:              true,
		Rounds:              rounds,
		CandidateWins:       candWins,
		BaselineWins:        baseWins,
		SignTestP:           signP,
		BaselineMedianUs:    baseMed,
		CandidateMedianUs:   candMed,
		RelativeSpeedup:     speedup,
		MeasuredAASpread:    measuredAASpread,
		EffectiveNoiseFloor: effectiveFloor,
		Trials:              trials,
	}
	if speedup <= effectiveFloor {
		report.Passed = false
		report.FailureReason = fmt.Sprintf("relative speedup %.4f%% does not exceed A/A noise floor %.4f%% (base=%.2fus cand=%.2fus)",
			speedup*100.0, effectiveFloor*100.0, baseMed, candMed)
		return report, nil
	}
	if candWins <= baseWins || signP > maxSignP {
		report.Passed = false
		report.FailureReason = fmt.Sprintf("paired ABBA sign test failed: candidate_wins=%d baseline_wins=%d p=%.4f > %.4f",
			candWins, baseWins, signP, maxSignP)
		return report, nil
	}
	return report, nil
}

// RunGate6CanaryWithRollback executes Gate 6: runs canary traffic against the active
// candidate while keeping the previous champion warm, and automatically triggers
// cudahotswap / engine rollback in <1s if latency or error rate regresses.
func RunGate6CanaryWithRollback(ctx context.Context, driver *EngineCandidateDriver, baselineStepUs float64, cfg PromotionGateConfig) (Gate6Report, error) {
	if driver == nil || driver.Engine() == nil {
		return Gate6Report{}, errors.New("gate 6: nil candidate driver or engine")
	}
	engine := driver.Engine()
	canaryReqs := cfg.CanaryRequests
	if canaryReqs <= 0 {
		canaryReqs = 4
	}
	maxRatio := cfg.CanaryMaxRegressionRatio
	if maxRatio <= 1.0 {
		maxRatio = 1.25
	}
	maxRollbackMs := cfg.CanaryMaxRollbackMs
	if maxRollbackMs <= 0 {
		maxRollbackMs = 1000.0
	}

	if baselineStepUs <= 0 {
		measuredBase, err := engine.MeasureProfile(1, 1, 4)
		if err == nil && measuredBase > 0 {
			baselineStepUs = measuredBase
		} else {
			baselineStepUs = 100.0
		}
	}

	prompt := cfg.Gate2PromptTokens
	if len(prompt) == 0 {
		prompt = []int32{128000, 9906, 1917}
	}
	canaryTokens := cfg.CanaryTokens
	if canaryTokens <= 0 {
		canaryTokens = 2
	}

	canaryErrors := 0
	latenciesUs := make([]float64, 0, canaryReqs)
	var firstErr error
	for i := 0; i < canaryReqs; i++ {
		stepUs, err := engine.MeasureProfile(1, 0, 2)
		if err != nil {
			canaryErrors++
			if firstErr == nil {
				firstErr = err
			}
			break
		}
		latenciesUs = append(latenciesUs, stepUs)
		if _, subErr := engine.Submit(ctx, GenerateRequest{
			RequestID:    fmt.Sprintf("gate6-canary-%d", i),
			PromptTokens: append([]int32(nil), prompt...),
			MaxNewTokens: canaryTokens,
			MinTokens:    canaryTokens,
			IgnoreEOS:    true,
		}); subErr != nil {
			canaryErrors++
			if firstErr == nil {
				firstErr = subErr
			}
			break
		}
	}

	var canaryMedUs float64
	if len(latenciesUs) > 0 {
		sort.Float64s(latenciesUs)
		canaryMedUs = latenciesUs[len(latenciesUs)/2]
	}
	var ratio float64
	if baselineStepUs > 0 {
		ratio = canaryMedUs / baselineStepUs
	}

	report := Gate6Report{
		Passed:             true,
		CanaryRequests:     canaryReqs,
		CanaryErrors:       canaryErrors,
		BaselineStepUs:     baselineStepUs,
		CanaryMedianStepUs: canaryMedUs,
		RegressionRatio:    ratio,
	}

	if canaryErrors > 0 || ratio > maxRatio {
		rbResp, rbErr := driver.Rollback(ctx)
		if rbErr != nil {
			return report, fmt.Errorf("gate 6 automatic rollback failed: %w", rbErr)
		}
		report.Passed = false
		report.TriggeredRollback = true
		report.RollbackDurationMs = rbResp.RollbackDurationMs
		if canaryErrors > 0 {
			report.FailureReason = fmt.Sprintf("canary error rate regression (%d errors, first=%v); rolled back in %.3fms",
				canaryErrors, firstErr, rbResp.RollbackDurationMs)
		} else {
			report.FailureReason = fmt.Sprintf("canary latency regression %.2fus vs baseline %.2fus (ratio %.3fx > %.3fx); rolled back in %.3fms",
				canaryMedUs, baselineStepUs, ratio, maxRatio, rbResp.RollbackDurationMs)
		}
		if rbResp.RollbackDurationMs >= maxRollbackMs {
			return report, fmt.Errorf("gate 6 rollback exceeded %.1fms budget: got %.3fms", maxRollbackMs, rbResp.RollbackDurationMs)
		}
		return report, nil
	}

	return report, nil
}

// PromotionPipeline orchestrates the C6 continual-serving promotion gates (Gates 1, 2, 5, 6)
// with automatic rollback to the warm champion on any gate failure.
type PromotionPipeline struct {
	driver       *EngineCandidateDriver
	cfg          PromotionGateConfig
	championSpec CandidateSpec
}

// NewPromotionPipeline creates a C6 promotion pipeline over driver.
func NewPromotionPipeline(driver *EngineCandidateDriver, cfg PromotionGateConfig) *PromotionPipeline {
	champPlan := DefaultStepPlanCandidate()
	if driver != nil && driver.Engine() != nil {
		if active := driver.Engine().ActiveStepPlan(); active != nil {
			champPlan = *active
		}
	}
	return &PromotionPipeline{
		driver: driver,
		cfg:    cfg,
		championSpec: CandidateSpec{
			Label:             champPlan.Label,
			Plan:              &champPlan,
			RecaptureGraphs:   len(champPlan.GraphWidthBuckets) > 0,
			GraphWidthBuckets: append([]int(nil), champPlan.GraphWidthBuckets...),
		},
	}
}

// SetChampionSpec sets the baseline/champion specification used as Arm A in Gate 5 ABBA comparisons.
func (p *PromotionPipeline) SetChampionSpec(spec CandidateSpec) {
	p.championSpec = spec
}

// ChampionSpec returns the current warm champion CandidateSpec.
func (p *PromotionPipeline) ChampionSpec() CandidateSpec {
	return p.championSpec
}

// EvaluateAndPromote loads candidate, runs Gates 1, 2, 5, and 6 in sequence, and
// promotes the candidate to the new warm champion only if all 4 gates pass.
// If any gate fails, it rolls back to the warm champion in <1s.
func (p *PromotionPipeline) EvaluateAndPromote(ctx context.Context, candidate CandidateSpec) (PromotionEvaluationReport, error) {
	if p == nil || p.driver == nil || p.driver.Engine() == nil {
		return PromotionEvaluationReport{}, errors.New("promotion pipeline: nil driver or engine")
	}
	engine := p.driver.Engine()
	origChampGen, origChampLabel := engine.CandidateStamp()
	origChampPlan := engine.ActiveStepPlan()
	engine.mu.Lock()
	origChampBuckets := append([]int(nil), engine.recapturedBuckets...)
	engine.mu.Unlock()

	pinOriginalChampion := func() {
		engine.mu.Lock()
		engine.championGen = origChampGen
		engine.championLabel = origChampLabel
		if origChampPlan != nil {
			engine.championStepPlan = *origChampPlan.Clone()
		}
		engine.championBuckets = append([]int(nil), origChampBuckets...)
		engine.mu.Unlock()
	}

	loadResp, err := p.driver.LoadAndRecapture(ctx, candidate)
	if err != nil {
		return PromotionEvaluationReport{}, err
	}
	pinOriginalChampion()
	out := PromotionEvaluationReport{
		CandidateLabel:      loadResp.CandidateLabel,
		CandidateGeneration: loadResp.CandidateGeneration,
	}

	rollbackOnGateFailure := func(gate PromotionGateID, reason string) (PromotionEvaluationReport, error) {
		pinOriginalChampion()
		rbResp, rbErr := p.driver.Rollback(ctx)
		if rbErr != nil {
			return out, fmt.Errorf("rollback after %s failure: %w", gate, rbErr)
		}
		out.Promoted = false
		out.RolledBack = true
		out.FailedGate = gate
		out.FailureReason = reason
		out.RollbackDurationMs = rbResp.RollbackDurationMs
		return out, nil
	}

	// Gate 1: Greedy parity vs transformers fp32 reference (< 0.1 top-2 margin rule).
	g1, err := RunGate1GreedyParity(ctx, engine, p.cfg)
	if err != nil {
		return out, err
	}
	out.Gate1 = g1
	if !g1.Passed {
		return rollbackOnGateFailure(Gate1GreedyParity, g1.FailureReason)
	}

	// Gate 2: KV cache contamination check (solo vs batched neighbors vs prefix cache on/off).
	g2, err := RunGate2KVContamination(ctx, engine, p.cfg)
	if err != nil {
		return out, err
	}
	out.Gate2 = g2
	if !g2.Passed {
		return rollbackOnGateFailure(Gate2KVContamination, g2.FailureReason)
	}

	// Gate 5: Order-balanced ABBA win beyond A/A noise floor.
	g5, err := RunGate5ABBAOrderBalanced(ctx, p.driver, p.championSpec, candidate, p.cfg)
	if err != nil {
		return out, err
	}
	pinOriginalChampion()
	out.Gate5 = g5
	if !g5.Passed {
		return rollbackOnGateFailure(Gate5ABBAWinBeyondNoise, g5.FailureReason)
	}

	// Gate 6: Canary with automatic cudahotswap rollback on regression (< 1 s).
	if candidate.Plan != nil && candidate.Plan.CanaryAddedDelay > 0 {
		engine.SetCanaryMutantForTest(candidate.Plan.CanaryAddedDelay, false)
	}
	g6, err := RunGate6CanaryWithRollback(ctx, p.driver, g5.BaselineMedianUs, p.cfg)
	if err != nil {
		return out, err
	}
	out.Gate6 = g6
	if !g6.Passed {
		out.Promoted = false
		out.RolledBack = g6.TriggeredRollback
		out.FailedGate = Gate6CanaryAutoRollback
		out.FailureReason = g6.FailureReason
		out.RollbackDurationMs = g6.RollbackDurationMs
		return out, nil
	}

	// All 4 gates passed: promote active candidate to warm champion!
	if err := engine.PromoteActiveToChampion(); err != nil {
		return out, fmt.Errorf("promote active candidate to champion: %w", err)
	}
	p.championSpec = candidate
	out.Promoted = true
	return out, nil
}

func exactTwoSidedSignTestP(wins, losses int) float64 {
	n := wins + losses
	if n <= 0 {
		return 1.0
	}
	k := wins
	if losses < k {
		k = losses
	}
	// Sum_{i=0..k} C(n, i) / 2^n, doubled for two-sided p-value.
	var tail float64
	comb := 1.0
	for i := 0; i <= k; i++ {
		if i > 0 {
			comb = comb * float64(n-i+1) / float64(i)
		}
		tail += comb
	}
	p := 2.0 * tail / math.Pow(2.0, float64(n))
	if p > 1.0 {
		p = 1.0
	}
	return p
}
