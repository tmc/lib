package paretobench

import (
	"crypto/sha256"
	"crypto/subtle"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
)

// Supported hypothesis metrics and comparison directions.
const (
	MetricCostPer1MTok  = "cost_per_1m_tok"
	MetricTTFTP99MS     = "ttft_p99_ms"
	MetricOutputTokPerS = "output_tok_per_s"

	DirectionLower  = "lower"
	DirectionHigher = "higher"
)

// Hypothesis is a preregistered directional claim comparing EngineA against
// EngineB on Metric under an optional per-hypothesis TTFT p99 ceiling.
//
// MinRatio is the minimum required improvement factor (>= 1.0):
//   - when Direction is "lower", ValueB / ValueA >= MinRatio (strictly ValueA < ValueB if MinRatio == 1.0);
//   - when Direction is "higher", ValueA / ValueB >= MinRatio (strictly ValueA > ValueB if MinRatio == 1.0).
type Hypothesis struct {
	ID           string  `json:"id"`
	Claim        string  `json:"claim"`
	EngineA      string  `json:"engine_a"`
	EngineB      string  `json:"engine_b"`
	Metric       string  `json:"metric"`
	Direction    string  `json:"direction"`
	MinRatio     float64 `json:"min_ratio"`
	MaxTTFTP99MS float64 `json:"max_ttft_p99_ms,omitempty"`
}

// CampaignPlan defines the comparability contract, hardware rate, optional
// SLO, and preregistered hypotheses for a benchmark teardown campaign.
type CampaignPlan struct {
	Title        string       `json:"title"`
	Model        string       `json:"model"`
	DType        string       `json:"dtype"`
	GPU          string       `json:"gpu"`
	WorkloadHash string       `json:"workload_hash"`
	Rate         HardwareRate `json:"rate"`
	SLO          *SLO         `json:"slo,omitempty"`
	Hypotheses   []Hypothesis `json:"hypotheses"`
	PlanSHA256   string       `json:"plan_sha256"`
}

// Verdict records the outcome of evaluating a preregistered hypothesis.
type Verdict string

const (
	VerdictSupported    Verdict = "SUPPORTED"
	VerdictFalsified    Verdict = "FALSIFIED"
	VerdictInconclusive Verdict = "INCONCLUSIVE"
	VerdictInvalid      Verdict = "INVALID"
)

// HypothesisResult records the evaluation of one preregistered Hypothesis.
type HypothesisResult struct {
	Hypothesis    Hypothesis `json:"hypothesis"`
	Verdict       Verdict    `json:"verdict"`
	ValueA        float64    `json:"value_a,omitempty"`
	ValueB        float64    `json:"value_b,omitempty"`
	ObservedRatio float64    `json:"observed_ratio,omitempty"`
	PointA        *Point     `json:"point_a,omitempty"`
	PointB        *Point     `json:"point_b,omitempty"`
	Reason        string     `json:"reason"`
}

// Report is the complete output of evaluating a sealed CampaignPlan against
// normalized benchmark points.
type Report struct {
	Plan                CampaignPlan       `json:"plan"`
	CampaignValid       bool               `json:"campaign_valid"`
	ComparabilityErrors []string           `json:"comparability_errors,omitempty"`
	ContentionErrors    []string           `json:"contention_errors,omitempty"`
	Analysis            Analysis           `json:"analysis"`
	Results             []HypothesisResult `json:"results"`
}

// SealPlan validates plan, clones mutable fields, and stamps the canonical
// SHA-256 digest of plan (with PlanSHA256 cleared) into PlanSHA256.
func SealPlan(plan CampaignPlan) (CampaignPlan, error) {
	if err := validatePlan(plan); err != nil {
		return CampaignPlan{}, err
	}
	sealed := clonePlan(plan)
	digest, err := planDigest(sealed)
	if err != nil {
		return CampaignPlan{}, err
	}
	sealed.PlanSHA256 = digest
	return sealed, nil
}

// VerifyPlan checks that plan is valid, carries a non-empty PlanSHA256, and
// matches its recomputed canonical SHA-256 digest. It fails closed on any
// post-hoc modification.
func VerifyPlan(plan CampaignPlan) error {
	got := strings.TrimSpace(plan.PlanSHA256)
	if got == "" {
		return errors.New("verify plan: empty plan_sha256 (plan is not sealed)")
	}
	if err := validatePlan(plan); err != nil {
		return fmt.Errorf("verify plan: %w", err)
	}
	want, err := planDigest(plan)
	if err != nil {
		return fmt.Errorf("verify plan: %w", err)
	}
	if subtle.ConstantTimeCompare([]byte(strings.ToLower(got)), []byte(want)) != 1 {
		return fmt.Errorf("verify plan: plan_sha256 mismatch (got %s, want %s): plan modified after sealing", got, want)
	}
	return nil
}

// Evaluate verifies plan, enforces strict apples-to-apples comparability and
// non-contention on every point, computes the Pareto analysis, and scores each
// preregistered hypothesis.
func Evaluate(plan CampaignPlan, points []Point) (Report, error) {
	if err := VerifyPlan(plan); err != nil {
		return Report{}, err
	}

	rep := Report{
		Plan:          clonePlan(plan),
		CampaignValid: true,
	}

	engineComparabilityErr := make(map[string][]string)
	engineContentionErr := make(map[string][]string)
	engineInvalidErr := make(map[string][]string)

	checked := make([]Point, len(points))
	for i, p := range points {
		cp := p
		var compMismatches []string
		if cp.Model != plan.Model {
			compMismatches = append(compMismatches, fmt.Sprintf("model %q != plan %q", cp.Model, plan.Model))
		}
		if cp.DType != plan.DType {
			compMismatches = append(compMismatches, fmt.Sprintf("dtype %q != plan %q", cp.DType, plan.DType))
		}
		if cp.GPU != plan.GPU {
			compMismatches = append(compMismatches, fmt.Sprintf("gpu %q != plan %q", cp.GPU, plan.GPU))
		}
		if cp.WorkloadHash != plan.WorkloadHash {
			compMismatches = append(compMismatches, fmt.Sprintf("workload_hash %q != plan %q", cp.WorkloadHash, plan.WorkloadHash))
		}

		if len(compMismatches) > 0 {
			msg := fmt.Sprintf("engine %s c=%d: comparability mismatch: %s", cp.Engine, cp.Concurrency, strings.Join(compMismatches, "; "))
			rep.ComparabilityErrors = append(rep.ComparabilityErrors, msg)
			engineComparabilityErr[cp.Engine] = append(engineComparabilityErr[cp.Engine], msg)
			rep.CampaignValid = false
			cp.Valid = false
			if cp.InvalidReason == "" {
				cp.InvalidReason = msg
			} else {
				cp.InvalidReason += "; " + msg
			}
		}

		if cp.Contended {
			msg := fmt.Sprintf("engine %s c=%d: contended GPU/host measurement", cp.Engine, cp.Concurrency)
			rep.ContentionErrors = append(rep.ContentionErrors, msg)
			engineContentionErr[cp.Engine] = append(engineContentionErr[cp.Engine], msg)
			rep.CampaignValid = false
		}

		if ok, reason := checkPointUsable(cp); !ok && !cp.Contended && len(compMismatches) == 0 {
			msg := fmt.Sprintf("engine %s c=%d: %s", cp.Engine, cp.Concurrency, reason)
			engineInvalidErr[cp.Engine] = append(engineInvalidErr[cp.Engine], msg)
		}

		checked[i] = cp
	}

	analysis, err := Analyze(checked, plan.SLO)
	if err != nil {
		return Report{}, fmt.Errorf("evaluate: %w", err)
	}
	rep.Analysis = analysis

	byEngine := make(map[string][]Point)
	for _, p := range analysis.ValidPoints {
		byEngine[p.Engine] = append(byEngine[p.Engine], p)
	}

	rep.Results = make([]HypothesisResult, 0, len(plan.Hypotheses))
	for _, h := range plan.Hypotheses {
		rep.Results = append(rep.Results, scoreHypothesis(
			h,
			plan.SLO,
			byEngine,
			engineComparabilityErr,
			engineContentionErr,
			engineInvalidErr,
		))
	}
	return rep, nil
}

func scoreHypothesis(
	h Hypothesis,
	planSLO *SLO,
	byEngine map[string][]Point,
	compErr map[string][]string,
	contErr map[string][]string,
	invErr map[string][]string,
) HypothesisResult {
	res := HypothesisResult{Hypothesis: h}

	var invalidReasons []string
	invalidReasons = append(invalidReasons, compErr[h.EngineA]...)
	invalidReasons = append(invalidReasons, compErr[h.EngineB]...)
	invalidReasons = append(invalidReasons, contErr[h.EngineA]...)
	invalidReasons = append(invalidReasons, contErr[h.EngineB]...)
	if len(invalidReasons) > 0 {
		res.Verdict = VerdictInvalid
		res.Reason = strings.Join(invalidReasons, "; ")
		return res
	}

	effSLO := mergeSLO(planSLO, h.MaxTTFTP99MS)
	bestA, okA := bestEnginePoint(byEngine[h.EngineA], h.Metric, effSLO)
	bestB, okB := bestEnginePoint(byEngine[h.EngineB], h.Metric, effSLO)

	if !okA || !okB {
		var missing []string
		var hadInvalid []string
		if !okA {
			if len(invErr[h.EngineA]) > 0 && len(byEngine[h.EngineA]) == 0 {
				hadInvalid = append(hadInvalid, invErr[h.EngineA]...)
			} else {
				missing = append(missing, fmt.Sprintf("no SLO-compliant valid point for %s", h.EngineA))
			}
		}
		if !okB {
			if len(invErr[h.EngineB]) > 0 && len(byEngine[h.EngineB]) == 0 {
				hadInvalid = append(hadInvalid, invErr[h.EngineB]...)
			} else {
				missing = append(missing, fmt.Sprintf("no SLO-compliant valid point for %s", h.EngineB))
			}
		}
		if len(hadInvalid) > 0 {
			res.Verdict = VerdictInvalid
			res.Reason = strings.Join(append(hadInvalid, missing...), "; ")
			return res
		}
		res.Verdict = VerdictInconclusive
		res.Reason = strings.Join(missing, "; ")
		return res
	}

	valA := metricValue(bestA, h.Metric)
	valB := metricValue(bestB, h.Metric)
	if !isFinitePositive(valA) || !isFinitePositive(valB) {
		res.Verdict = VerdictInvalid
		res.Reason = fmt.Sprintf("non-positive metric value for %s (%v vs %v)", h.Metric, valA, valB)
		return res
	}

	pa := bestA
	pb := bestB
	res.PointA = &pa
	res.PointB = &pb
	res.ValueA = valA
	res.ValueB = valB

	var ratio float64
	var passed bool
	switch h.Direction {
	case DirectionLower:
		ratio = valB / valA
		if h.MinRatio == 1.0 {
			passed = valA < valB
		} else {
			passed = ratio >= h.MinRatio
		}
	case DirectionHigher:
		ratio = valA / valB
		if h.MinRatio == 1.0 {
			passed = valA > valB
		} else {
			passed = ratio >= h.MinRatio
		}
	}
	res.ObservedRatio = ratio

	if passed {
		res.Verdict = VerdictSupported
		res.Reason = fmt.Sprintf("%s %.4g vs %s %.4g on %s: observed %s ratio %.3fx >= %.3fx",
			h.EngineA, valA, h.EngineB, valB, h.Metric, h.Direction, ratio, h.MinRatio)
	} else {
		res.Verdict = VerdictFalsified
		res.Reason = fmt.Sprintf("%s %.4g vs %s %.4g on %s: observed %s ratio %.3fx < required %.3fx",
			h.EngineA, valA, h.EngineB, valB, h.Metric, h.Direction, ratio, h.MinRatio)
	}
	return res
}

func mergeSLO(base *SLO, maxTTFT float64) *SLO {
	if base == nil && maxTTFT <= 0 {
		return nil
	}
	var out SLO
	if base != nil {
		out = *base
	}
	if maxTTFT > 0 && (out.MaxTTFTP99MS <= 0 || maxTTFT < out.MaxTTFTP99MS) {
		out.MaxTTFTP99MS = maxTTFT
	}
	return &out
}

func bestEnginePoint(points []Point, metric string, slo *SLO) (Point, bool) {
	var best Point
	found := false
	for _, p := range points {
		if !slo.Satisfied(p) {
			continue
		}
		v := metricValue(p, metric)
		if !isFinitePositive(v) {
			continue
		}
		if !found || isBetterMetric(metric, v, metricValue(best, metric)) {
			best = p
			found = true
		}
	}
	return best, found
}

func metricValue(p Point, metric string) float64 {
	switch metric {
	case MetricCostPer1MTok:
		return p.CostPer1MTokUSD
	case MetricTTFTP99MS:
		return p.TTFTP99MS
	case MetricOutputTokPerS:
		return p.OutputTokPerS
	default:
		return math.NaN()
	}
}

func isBetterMetric(metric string, a, b float64) bool {
	switch metric {
	case MetricCostPer1MTok, MetricTTFTP99MS:
		return a < b
	case MetricOutputTokPerS:
		return a > b
	default:
		return false
	}
}

func validatePlan(plan CampaignPlan) error {
	if strings.TrimSpace(plan.Title) == "" {
		return errors.New("campaign plan: empty title")
	}
	if strings.TrimSpace(plan.Model) == "" {
		return errors.New("campaign plan: empty model")
	}
	if strings.TrimSpace(plan.DType) == "" {
		return errors.New("campaign plan: empty dtype")
	}
	if strings.TrimSpace(plan.GPU) == "" {
		return errors.New("campaign plan: empty gpu")
	}
	if strings.TrimSpace(plan.WorkloadHash) == "" {
		return errors.New("campaign plan: empty workload_hash")
	}
	if err := plan.Rate.Validate(); err != nil {
		return fmt.Errorf("campaign plan: %w", err)
	}
	if err := plan.SLO.Validate(); err != nil {
		return fmt.Errorf("campaign plan: %w", err)
	}
	if len(plan.Hypotheses) == 0 {
		return errors.New("campaign plan: at least one hypothesis is required")
	}
	seen := make(map[string]bool, len(plan.Hypotheses))
	for i, h := range plan.Hypotheses {
		if strings.TrimSpace(h.ID) == "" {
			return fmt.Errorf("campaign plan: hypothesis %d: empty id", i)
		}
		if seen[h.ID] {
			return fmt.Errorf("campaign plan: duplicate hypothesis id %q", h.ID)
		}
		seen[h.ID] = true
		if strings.TrimSpace(h.Claim) == "" {
			return fmt.Errorf("campaign plan: hypothesis %q: empty claim", h.ID)
		}
		if strings.TrimSpace(h.EngineA) == "" || strings.TrimSpace(h.EngineB) == "" {
			return fmt.Errorf("campaign plan: hypothesis %q: engine_a and engine_b must be non-empty", h.ID)
		}
		if h.EngineA == h.EngineB {
			return fmt.Errorf("campaign plan: hypothesis %q: engine_a and engine_b must differ (%q)", h.ID, h.EngineA)
		}
		switch h.Metric {
		case MetricCostPer1MTok, MetricTTFTP99MS, MetricOutputTokPerS:
		default:
			return fmt.Errorf("campaign plan: hypothesis %q: unsupported metric %q", h.ID, h.Metric)
		}
		switch h.Direction {
		case DirectionLower, DirectionHigher:
		default:
			return fmt.Errorf("campaign plan: hypothesis %q: unsupported direction %q", h.ID, h.Direction)
		}
		if math.IsNaN(h.MinRatio) || math.IsInf(h.MinRatio, 0) || h.MinRatio < 1.0 {
			return fmt.Errorf("campaign plan: hypothesis %q: min_ratio must be finite and >= 1.0, got %v", h.ID, h.MinRatio)
		}
		if !isFiniteNonNeg(h.MaxTTFTP99MS) {
			return fmt.Errorf("campaign plan: hypothesis %q: max_ttft_p99_ms must be finite and non-negative, got %v", h.ID, h.MaxTTFTP99MS)
		}
	}
	return nil
}

func clonePlan(plan CampaignPlan) CampaignPlan {
	out := plan
	out.Rate.HourlyUSD = normalizeZero(out.Rate.HourlyUSD)
	out.Rate.TDPWatts = normalizeZero(out.Rate.TDPWatts)
	if plan.SLO != nil {
		s := *plan.SLO
		s.MaxTTFTP99MS = normalizeZero(s.MaxTTFTP99MS)
		s.MaxTPOTP99MS = normalizeZero(s.MaxTPOTP99MS)
		s.MinOutputTokPerS = normalizeZero(s.MinOutputTokPerS)
		out.SLO = &s
	}
	if plan.Hypotheses != nil {
		out.Hypotheses = make([]Hypothesis, len(plan.Hypotheses))
		for i, h := range plan.Hypotheses {
			h.MinRatio = normalizeZero(h.MinRatio)
			h.MaxTTFTP99MS = normalizeZero(h.MaxTTFTP99MS)
			out.Hypotheses[i] = h
		}
	}
	return out
}

func planDigest(plan CampaignPlan) (string, error) {
	canonical := clonePlan(plan)
	canonical.PlanSHA256 = ""
	b, err := json.Marshal(canonical)
	if err != nil {
		return "", fmt.Errorf("marshal canonical plan: %w", err)
	}
	sum := sha256.Sum256(b)
	return hex.EncodeToString(sum[:]), nil
}

func normalizeZero(x float64) float64 {
	if x == 0 {
		return 0
	}
	return x
}
