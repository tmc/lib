package dsv4bench

import (
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"slices"
	"sort"
	"strings"
)

// ParitySchemaVersion identifies the structured per-phase parity receipt schema.
const ParitySchemaVersion = "ds4-parity/v1"

// Phase names a measured inference stage in the C-vs-Go parity gate.
type Phase string

const (
	PhasePrefill   Phase = "prefill"
	PhaseDecode    Phase = "decode"
	PhaseAttention Phase = "attention"
	PhaseMLPMoE    Phase = "mlp/moe"
	PhaseNorm      Phase = "norm"
	PhaseSampling  Phase = "sampling"
	PhaseE2E       Phase = "e2e"
)

// CanonicalParityPhases lists the six core phases required by the Phase 0-1
// C-vs-Go performance parity gate.
var CanonicalParityPhases = []Phase{
	PhasePrefill,
	PhaseDecode,
	PhaseAttention,
	PhaseMLPMoE,
	PhaseNorm,
	PhaseSampling,
}

// ReceiptStatus reports whether a timing receipt was validly measured.
type ReceiptStatus string

const (
	ReceiptMeasured   ReceiptStatus = "MEASURED"
	ReceiptVoid       ReceiptStatus = "VOID"
	ReceiptUnmeasured ReceiptStatus = "UNMEASURED"
)

// ParityVerdict is the outcome of a per-phase or overall parity gate check.
type ParityVerdict string

const (
	ParityPass         ParityVerdict = "PASS"
	ParityFail         ParityVerdict = "FAIL"
	ParityInconclusive ParityVerdict = "INCONCLUSIVE"
)

// ParityReceipt captures the custody metadata and paired per-phase block
// latencies (in milliseconds) for one implementation (C baseline or Go).
type ParityReceipt struct {
	SchemaVersion  string              `json:"schema_version"`
	Implementation string              `json:"implementation"` // "c" or "go"
	GitRev         string              `json:"git_rev"`
	BinarySHA256   string              `json:"binary_sha256"`
	PatchSHA256    string              `json:"patch_sha256,omitempty"` // 64-hex or "none"
	ModelSHA256    string              `json:"model_sha256,omitempty"`
	PromptSHA256   string              `json:"prompt_sha256"`
	Seed           int64               `json:"seed"`
	KVLen          int                 `json:"kv_len"`
	PromptTokens   int                 `json:"prompt_tokens"`
	DecodeTokens   int                 `json:"decode_tokens"`
	Device         string              `json:"device,omitempty"`
	DriverVersion  string              `json:"driver_version,omitempty"`
	CUDAVersion    string              `json:"cuda_version,omitempty"`
	Status         ReceiptStatus       `json:"status"`
	Phases         map[Phase][]float64 `json:"phases"`
}

// ParityGateConfig parameterizes the statistical parity gate.
type ParityGateConfig struct {
	// MaxSlowdown is the maximum permitted Go slowdown fraction relative to C
	// (default 0.05, i.e., 5% slower than C).
	MaxSlowdown float64
	// MinBlocks is the minimum number of paired ABBA blocks required per phase
	// (default 5; Plan 011 recommends K >= 8 after an A/A noise pilot).
	MinBlocks int
	// RequiredPhases overrides CanonicalParityPhases when non-empty.
	RequiredPhases []Phase
	// OpsFile and StagesFile pin the cudaprof compare mapping files emitted in
	// automatic advise triage actions.
	OpsFile    string
	StagesFile string
}

// DefaultParityGateConfig returns the Phase 0-1 parity gate defaults.
func DefaultParityGateConfig() ParityGateConfig {
	return ParityGateConfig{
		MaxSlowdown:    0.05,
		MinBlocks:      5,
		RequiredPhases: slices.Clone(CanonicalParityPhases),
		OpsFile:        "examples/ds4-min/bench/ds4-c-go.ops",
		StagesFile:     "examples/ds4-min/bench/ds4.stages",
	}
}

// RobustStats summarizes a sample distribution using median, MAD, and IQR.
type RobustStats struct {
	Count  int     `json:"count"`
	Min    float64 `json:"min"`
	Q1     float64 `json:"q1"`
	Median float64 `json:"median"`
	Q3     float64 `json:"q3"`
	Max    float64 `json:"max"`
	IQR    float64 `json:"iqr"`
	MAD    float64 `json:"mad"`
}

// PhaseParityResult records the paired statistical evaluation for one phase.
type PhaseParityResult struct {
	Phase             Phase         `json:"phase"`
	Blocks            int           `json:"blocks"`
	BaseMS            RobustStats   `json:"base_ms"`
	CandidateMS       RobustStats   `json:"candidate_ms"`
	PairedRatio       RobustStats   `json:"paired_ratio"`
	MedianSlowdownPct float64       `json:"median_slowdown_pct"`
	UpperBound95Ratio float64       `json:"upper_bound_95_ratio"`
	UpperBound95Pct   float64       `json:"upper_bound_95_pct"`
	LogRatioMean      float64       `json:"log_ratio_mean"`
	LogRatioSD        float64       `json:"log_ratio_sd"`
	Verdict           ParityVerdict `json:"verdict"`
}

// AdviseTriageAction is emitted automatically for any phase that regresses
// beyond the configured slowdown gate so operators can launch matched
// cudaprof compare + advise triage immediately.
type AdviseTriageAction struct {
	Phase             Phase    `json:"phase"`
	MedianSlowdownPct float64  `json:"median_slowdown_pct"`
	UpperBound95Pct   float64  `json:"upper_bound_95_pct"`
	OpsFile           string   `json:"ops_file"`
	StagesFile        string   `json:"stages_file"`
	CaptureFlags      []string `json:"capture_flags"`
	CompareCommand    string   `json:"compare_command"`
	AdviseCommand     string   `json:"advise_command"`
	Reason            string   `json:"reason"`
}

// ParityGateReport is the full structured outcome of a C-vs-Go parity gate run.
type ParityGateReport struct {
	SchemaVersion string               `json:"schema_version"`
	MaxSlowdown   float64              `json:"max_slowdown"`
	BaseGitRev    string               `json:"base_git_rev"`
	BaseBinary    string               `json:"base_binary_sha256"`
	GoGitRev      string               `json:"go_git_rev"`
	GoBinary      string               `json:"go_binary_sha256"`
	PromptSHA256  string               `json:"prompt_sha256"`
	Seed          int64                `json:"seed"`
	KVLen         int                  `json:"kv_len"`
	Verdict       ParityVerdict        `json:"verdict"`
	Phases        []PhaseParityResult  `json:"phases"`
	AdviseActions []AdviseTriageAction `json:"advise_actions,omitempty"`
}

// ValidateParityCustody verifies that baseC and candidateGo are valid,
// measured, and custody-matched receipts for the same workload.
func ValidateParityCustody(baseC, candidateGo ParityReceipt) error {
	if err := validateSingleReceipt("base", "c", baseC); err != nil {
		return err
	}
	if err := validateSingleReceipt("candidate", "go", candidateGo); err != nil {
		return err
	}
	if baseC.BinarySHA256 == candidateGo.BinarySHA256 {
		return fmt.Errorf("parity custody: c and go binary_sha256 must differ")
	}
	if baseC.PromptSHA256 != candidateGo.PromptSHA256 {
		return fmt.Errorf("parity custody: prompt_sha256 mismatch (%s vs %s)", baseC.PromptSHA256, candidateGo.PromptSHA256)
	}
	if baseC.Seed != candidateGo.Seed {
		return fmt.Errorf("parity custody: seed mismatch (%d vs %d)", baseC.Seed, candidateGo.Seed)
	}
	if baseC.KVLen != candidateGo.KVLen {
		return fmt.Errorf("parity custody: kv_len mismatch (%d vs %d)", baseC.KVLen, candidateGo.KVLen)
	}
	if baseC.PromptTokens != candidateGo.PromptTokens {
		return fmt.Errorf("parity custody: prompt_tokens mismatch (%d vs %d)", baseC.PromptTokens, candidateGo.PromptTokens)
	}
	if baseC.DecodeTokens != candidateGo.DecodeTokens {
		return fmt.Errorf("parity custody: decode_tokens mismatch (%d vs %d)", baseC.DecodeTokens, candidateGo.DecodeTokens)
	}
	if baseC.ModelSHA256 != candidateGo.ModelSHA256 {
		return fmt.Errorf("parity custody: model_sha256 mismatch (%q vs %q)", baseC.ModelSHA256, candidateGo.ModelSHA256)
	}
	if baseC.Device != candidateGo.Device {
		return fmt.Errorf("parity custody: device mismatch (%q vs %q)", baseC.Device, candidateGo.Device)
	}
	if baseC.DriverVersion != candidateGo.DriverVersion {
		return fmt.Errorf("parity custody: driver_version mismatch (%q vs %q)", baseC.DriverVersion, candidateGo.DriverVersion)
	}
	return nil
}

func validateSingleReceipt(role, wantImpl string, r ParityReceipt) error {
	if r.SchemaVersion != ParitySchemaVersion {
		return fmt.Errorf("parity custody %s: unsupported schema_version %q", role, r.SchemaVersion)
	}
	if r.Implementation != wantImpl {
		return fmt.Errorf("parity custody %s: implementation %q, want %q", role, r.Implementation, wantImpl)
	}
	if r.Status != ReceiptMeasured {
		return fmt.Errorf("parity custody %s: status %q is not MEASURED", role, r.Status)
	}
	if strings.TrimSpace(r.GitRev) == "" {
		return fmt.Errorf("parity custody %s: missing git_rev", role)
	}
	if !isSHA256Hex(r.BinarySHA256) {
		return fmt.Errorf("parity custody %s: invalid binary_sha256 %q", role, r.BinarySHA256)
	}
	if r.PatchSHA256 != "" && r.PatchSHA256 != "none" && !isSHA256Hex(r.PatchSHA256) {
		return fmt.Errorf("parity custody %s: invalid patch_sha256 %q", role, r.PatchSHA256)
	}
	if r.ModelSHA256 != "" && !isSHA256Hex(r.ModelSHA256) {
		return fmt.Errorf("parity custody %s: invalid model_sha256 %q", role, r.ModelSHA256)
	}
	if !isSHA256Hex(r.PromptSHA256) {
		return fmt.Errorf("parity custody %s: invalid prompt_sha256 %q", role, r.PromptSHA256)
	}
	if r.KVLen <= 0 {
		return fmt.Errorf("parity custody %s: kv_len must be positive", role)
	}
	if r.PromptTokens <= 0 {
		return fmt.Errorf("parity custody %s: prompt_tokens must be positive", role)
	}
	if r.DecodeTokens < 0 {
		return fmt.Errorf("parity custody %s: decode_tokens must be non-negative", role)
	}
	if len(r.Phases) == 0 {
		return fmt.Errorf("parity custody %s: no phase timings", role)
	}
	return nil
}

// EvaluateParityGate validates custody and evaluates the per-phase 5% slowdown
// parity gate (median + MAD/IQR + one-sided 95% upper bound on paired log
// ratios). Any phase exceeding the gate emits a structured AdviseTriageAction.
func EvaluateParityGate(baseC, candidateGo ParityReceipt, cfg ParityGateConfig) (ParityGateReport, error) {
	if err := ValidateParityCustody(baseC, candidateGo); err != nil {
		return ParityGateReport{}, err
	}
	def := DefaultParityGateConfig()
	if cfg.MaxSlowdown <= 0 {
		cfg.MaxSlowdown = def.MaxSlowdown
	}
	if cfg.MinBlocks <= 0 {
		cfg.MinBlocks = def.MinBlocks
	}
	if cfg.MinBlocks < 2 {
		return ParityGateReport{}, fmt.Errorf("parity gate: min_blocks must be >= 2")
	}
	phases := cfg.RequiredPhases
	if len(phases) == 0 {
		phases = def.RequiredPhases
	}
	if cfg.OpsFile == "" {
		cfg.OpsFile = def.OpsFile
	}
	if cfg.StagesFile == "" {
		cfg.StagesFile = def.StagesFile
	}

	limit := 1.0 + cfg.MaxSlowdown
	report := ParityGateReport{
		SchemaVersion: ParitySchemaVersion,
		MaxSlowdown:   cfg.MaxSlowdown,
		BaseGitRev:    baseC.GitRev,
		BaseBinary:    baseC.BinarySHA256,
		GoGitRev:      candidateGo.GitRev,
		GoBinary:      candidateGo.BinarySHA256,
		PromptSHA256:  baseC.PromptSHA256,
		Seed:          baseC.Seed,
		KVLen:         baseC.KVLen,
		Verdict:       ParityPass,
		Phases:        make([]PhaseParityResult, 0, len(phases)),
	}

	// Include optional E2E wall guard automatically if present in both receipts.
	evalPhases := slices.Clone(phases)
	if _, okBase := baseC.Phases[PhaseE2E]; okBase {
		if _, okGo := candidateGo.Phases[PhaseE2E]; okGo && !slices.Contains(evalPhases, PhaseE2E) {
			evalPhases = append(evalPhases, PhaseE2E)
		}
	}

	hasFail := false
	hasInconclusive := false
	for _, phase := range evalPhases {
		cVals, okC := baseC.Phases[phase]
		gVals, okG := candidateGo.Phases[phase]
		if !okC || !okG {
			return ParityGateReport{}, fmt.Errorf("parity gate: missing required phase %q", phase)
		}
		if len(cVals) != len(gVals) {
			return ParityGateReport{}, fmt.Errorf("parity gate phase %q: mismatched block counts (%d vs %d)", phase, len(cVals), len(gVals))
		}
		if len(cVals) < cfg.MinBlocks {
			return ParityGateReport{}, fmt.Errorf("parity gate phase %q: need at least %d blocks, got %d", phase, cfg.MinBlocks, len(cVals))
		}
		ratios := make([]float64, len(cVals))
		logRatios := make([]float64, len(cVals))
		for i := range cVals {
			if !finite(cVals[i]) || cVals[i] <= 0 || !finite(gVals[i]) || gVals[i] <= 0 {
				return ParityGateReport{}, fmt.Errorf("parity gate phase %q block %d: non-positive or non-finite latency", phase, i)
			}
			r := gVals[i] / cVals[i]
			ratios[i] = r
			logRatios[i] = math.Log(r)
		}

		baseStats := computeRobustStats(cVals)
		candStats := computeRobustStats(gVals)
		ratioStats := computeRobustStats(ratios)
		meanLog, sdLog := meanAndSampleSD(logRatios)
		tCrit := tQuantile95(len(logRatios) - 1)
		upperRatio := math.Exp(meanLog + tCrit*sdLog/math.Sqrt(float64(len(logRatios))))
		medianSlowdownPct := (ratioStats.Median - 1.0) * 100.0
		upperPct := (upperRatio - 1.0) * 100.0

		res := PhaseParityResult{
			Phase:             phase,
			Blocks:            len(cVals),
			BaseMS:            baseStats,
			CandidateMS:       candStats,
			PairedRatio:       ratioStats,
			MedianSlowdownPct: medianSlowdownPct,
			UpperBound95Ratio: upperRatio,
			UpperBound95Pct:   upperPct,
			LogRatioMean:      meanLog,
			LogRatioSD:        sdLog,
			Verdict:           ParityPass,
		}

		switch {
		case ratioStats.Median > limit:
			res.Verdict = ParityFail
			hasFail = true
			report.AdviseActions = append(report.AdviseActions, buildAdviseAction(res, cfg))
		case upperRatio > limit:
			res.Verdict = ParityInconclusive
			hasInconclusive = true
		}
		report.Phases = append(report.Phases, res)
	}

	switch {
	case hasFail:
		report.Verdict = ParityFail
	case hasInconclusive:
		report.Verdict = ParityInconclusive
	default:
		report.Verdict = ParityPass
	}
	return report, nil
}

// EstimateRequiredBlocks selects the smallest K >= minK for which the
// one-sided 95% upper bound on log-ratios stays below 1+maxSlowdown assuming
// true slowdown designSlowdown and block log-ratio SD max(pilotSD, sdFloor).
func EstimateRequiredBlocks(pilotLogRatioSD, sdFloor, designSlowdown, maxSlowdown float64, minK, maxK int) (int, error) {
	if !finite(pilotLogRatioSD) || pilotLogRatioSD < 0 || !finite(sdFloor) || sdFloor < 0 {
		return 0, fmt.Errorf("estimate blocks: invalid SD inputs")
	}
	if designSlowdown < 0 || maxSlowdown <= designSlowdown {
		return 0, fmt.Errorf("estimate blocks: maxSlowdown must exceed designSlowdown")
	}
	if minK < 2 {
		minK = 8
	}
	if maxK < minK {
		maxK = 256
	}
	sd := math.Max(pilotLogRatioSD, sdFloor)
	margin := math.Log(1.0+maxSlowdown) - math.Log(1.0+designSlowdown)
	for k := minK; k <= maxK; k++ {
		halfWidth := tQuantile95(k-1) * sd / math.Sqrt(float64(k))
		if halfWidth <= margin {
			return k, nil
		}
	}
	return 0, fmt.Errorf("estimate blocks: noise SD %.6f exceeds budget up to K=%d", sd, maxK)
}

// WriteParityGateReportJSON encodes a ParityGateReport as indented JSON.
func WriteParityGateReportJSON(w io.Writer, report ParityGateReport) error {
	if w == nil {
		return fmt.Errorf("write parity report: nil writer")
	}
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	if err := enc.Encode(report); err != nil {
		return fmt.Errorf("write parity report: %w", err)
	}
	return nil
}

func buildAdviseAction(res PhaseParityResult, cfg ParityGateConfig) AdviseTriageAction {
	flags := []string{
		"--metrics=off",
		"--api-records=referenced",
		"--graph-trace=node",
		"--require-complete",
	}
	return AdviseTriageAction{
		Phase:             res.Phase,
		MedianSlowdownPct: res.MedianSlowdownPct,
		UpperBound95Pct:   res.UpperBound95Pct,
		OpsFile:           cfg.OpsFile,
		StagesFile:        cfg.StagesFile,
		CaptureFlags:      flags,
		CompareCommand:    fmt.Sprintf("cudaprof compare -phase 0 -ops %s -stages %s <c-%s.pprof> <go-%s.pprof>", cfg.OpsFile, cfg.StagesFile, res.Phase, res.Phase),
		AdviseCommand:     fmt.Sprintf("cudaprof advise -format=json <go-%s.pprof>", res.Phase),
		Reason:            fmt.Sprintf("phase %s median %+.2f%% (95%% upper %+.2f%%) exceeds %.2f%% gate", res.Phase, res.MedianSlowdownPct, res.UpperBound95Pct, cfg.MaxSlowdown*100),
	}
}

func computeRobustStats(values []float64) RobustStats {
	ordered := slices.Clone(values)
	sort.Float64s(ordered)
	med := percentileSorted(ordered, 0.50)
	q1 := percentileSorted(ordered, 0.25)
	q3 := percentileSorted(ordered, 0.75)
	absDev := make([]float64, len(ordered))
	for i, v := range ordered {
		absDev[i] = math.Abs(v - med)
	}
	sort.Float64s(absDev)
	mad := percentileSorted(absDev, 0.50)
	return RobustStats{
		Count:  len(ordered),
		Min:    ordered[0],
		Q1:     q1,
		Median: med,
		Q3:     q3,
		Max:    ordered[len(ordered)-1],
		IQR:    q3 - q1,
		MAD:    mad,
	}
}

func percentileSorted(sorted []float64, p float64) float64 {
	n := len(sorted)
	if n == 0 {
		return 0
	}
	if n == 1 {
		return sorted[0]
	}
	pos := p * float64(n-1)
	lo := int(math.Floor(pos))
	hi := int(math.Ceil(pos))
	if lo == hi {
		return sorted[lo]
	}
	frac := pos - float64(lo)
	return sorted[lo]*(1-frac) + sorted[hi]*frac
}

func meanAndSampleSD(xs []float64) (float64, float64) {
	var sum float64
	for _, x := range xs {
		sum += x
	}
	mean := sum / float64(len(xs))
	if len(xs) < 2 {
		return mean, 0
	}
	var sq float64
	for _, x := range xs {
		d := x - mean
		sq += d * d
	}
	return mean, math.Sqrt(sq / float64(len(xs)-1))
}

// tQuantile95 returns the one-sided 95% Student-t critical value t_{0.95, df}.
func tQuantile95(df int) float64 {
	// Exact values for df = 1..30 (one-sided alpha = 0.05).
	table := [...]float64{
		0,
		6.3137515, 2.9199856, 2.3533634, 2.1318468, 2.0150484,
		1.9431803, 1.8945786, 1.8595480, 1.8331129, 1.8124611,
		1.7958848, 1.7822876, 1.7709334, 1.7613101, 1.7530504,
		1.7458837, 1.7396067, 1.7340636, 1.7291328, 1.7247182,
		1.7207429, 1.7171444, 1.7138715, 1.7108821, 1.7081408,
		1.7056179, 1.7032884, 1.7011309, 1.6991270, 1.6972609,
	}
	if df >= 1 && df < len(table) {
		return table[df]
	}
	// Cornish-Fisher expansion for df > 30 around z = 1.6448536269514722.
	const z = 1.6448536269514722
	v := float64(df)
	z2 := z * z
	g1 := (z*z2 + z) / 4.0
	g2 := (5*z*z2*z2 + 16*z*z2 + 3*z) / 96.0
	return z + g1/v + g2/(v*v)
}

func isSHA256Hex(s string) bool {
	if len(s) != 64 || s != strings.ToLower(s) {
		return false
	}
	_, err := hex.DecodeString(s)
	return err == nil
}
