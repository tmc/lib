package advise

import (
	"bufio"
	"bytes"
	_ "embed"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"path/filepath"
	"sort"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

//go:embed calibration_seed.jsonl
var calibrationSeedJSONL []byte

const (
	// CalibrationMinSamples is the minimum number of single-cause verdicts
	// required before a rule's calibration damps its ranking score or selects
	// arch-specific aggregation over global fallback.
	CalibrationMinSamples = 3

	// CalibrationDampingFloor is the minimum multiplicative damping factor
	// applied to an over-promising rule's ranking score. Bounded damping
	// reduces priority without silencing findings.
	CalibrationDampingFloor = 0.25

	// CalibrationDampingCeiling is the maximum multiplicative boost factor
	// applied to a consistently under-predicting rule's ranking score once it
	// meets both CalibrationBoostMinSamples and CalibrationBoostMinKernels.
	CalibrationDampingCeiling = 2.0

	// CalibrationBoostMinSamples is the minimum number of single-cause verdicts
	// required before an under-predicting rule (median_ratio > 1.0) may receive
	// a bounded upward ranking correction (> 1.0).
	CalibrationBoostMinSamples = 5

	// CalibrationBoostMinKernels is the minimum number of distinct non-empty
	// kernels among single-cause verdicts required before an under-predicting
	// rule may receive a bounded upward ranking correction (> 1.0).
	CalibrationBoostMinKernels = 2

	// CalibrationMinHitGainPct is the minimum measured latency reduction
	// percentage for a verdict to count as a hit.
	CalibrationMinHitGainPct = 2.0

	// CalibrationMinHitRatio is the minimum fraction of predicted gain
	// required for a verdict to count as a hit.
	CalibrationMinHitRatio = 0.25

	// CalibrationOverpromisePriorityShift is the priority penalty added to
	// chronically over-promising rules (samples >= 3, hit_rate < 0.25, and
	// median_ratio < 0.25), demoting them below generic tier-20 findings.
	CalibrationOverpromisePriorityShift = 25

	// CalibrationServingGapMinKernelPct is the minimum kernel microbench gain
	// percentage at which a severe gap against end-to-end serving gain triggers
	// a calibration guard warning.
	CalibrationServingGapMinKernelPct = 20.0

	// CalibrationServingGapMaxRatio is the maximum serving-to-kernel gain ratio
	// below which a microbench verdict warns that kernel wins do not predict
	// serving throughput.
	CalibrationServingGapMaxRatio = 0.25
)

// CalibrationGuard describes one calibration hygiene guard triggered by a
// CalibrationEntry. Guards with Void=true exclude the entry from per-rule
// scoring and damping while retaining it in the ledger audit trail.
type CalibrationGuard struct {
	Code    string `json:"code"`
	Void    bool   `json:"void,omitempty"`
	Message string `json:"message"`
}

// CalibrationEntry records one before/after optimization verdict against
// one advice rule (single-cause) or several rules fixed together (joint).
//
// Gain is expressed as latency reduction percentage:
//
//	gain_pct = (before_us - after_us) / before_us * 100
//
// Joint entries (len(RuleIDs) > 1) are tracked separately from single-cause
// entries and never credit individual rules or drive down-ranking.
// Voided entries (Voided == true, either explicitly or via calibration guards)
// are preserved in the ledger audit trail but never enter single-cause or
// joint scoring.
type CalibrationEntry struct {
	RuleID           string             `json:"rule_id,omitempty"`
	RuleIDs          []string           `json:"rule_ids,omitempty"`
	VerdictID        string             `json:"verdict_id"`
	Kernel           string             `json:"kernel"`
	TargetArch       string             `json:"target_arch"`
	PredictedGainPct float64            `json:"predicted_gain_pct"`
	MeasuredGainPct  float64            `json:"measured_gain_pct"`
	MeasuredSpeedup  float64            `json:"measured_speedup,omitempty"`
	Ratio            float64            `json:"ratio"`
	Timestamp        time.Time          `json:"timestamp"`
	Source           string             `json:"source,omitempty"`
	Note             string             `json:"note,omitempty"`
	Voided           bool               `json:"voided,omitempty"`
	VoidReason       string             `json:"void_reason,omitempty"`
	Routing          string             `json:"routing,omitempty"`
	BaselineImpl     string             `json:"baseline_impl,omitempty"`
	ProductionImpl   string             `json:"production_impl,omitempty"`
	BaselineDtype    string             `json:"baseline_dtype,omitempty"`
	ProductionDtype  string             `json:"production_dtype,omitempty"`
	BaselineShape    string             `json:"baseline_shape,omitempty"`
	ProductionShape  string             `json:"production_shape,omitempty"`
	ServingGainPct   *float64           `json:"serving_gain_pct,omitempty"`
	FastMath1ULP     bool               `json:"fast_math_1ulp,omitempty"`
	Lossy            bool               `json:"lossy,omitempty"`
	Guards           []CalibrationGuard `json:"guards,omitempty"`
}

// CheckCalibrationGuards evaluates the four campaign calibration guards against e:
//
//  1. moe-uniform-routing (void): MoE microbench verdicts scored on uniform
//     routing overstate latency (~2.9x; real C32 decode activates ~37 experts vs
//     ~115 under uniform routing) and must be scored on real routing only.
//  2. baseline-mismatch (void): baseline implementation (e.g. PyTorch SDPA vs
//     FlashInfer), dtype (e.g. MXFP8 vs BF16), or shape (e.g. D=1920 vs D=960)
//     must match production.
//  3. kernel-serving-gap (warn): large microbench kernel wins (>=20%) with
//     small end-to-end serving gains (<25% of kernel gain) do not predict
//     serving throughput.
//  4. fastmath-1ulp-drift (warn): 1-ULP rsqrtf/div fast-math choices or lossy
//     precision can flip greedy decoding tokens and require parity checks.
func CheckCalibrationGuards(e CalibrationEntry) []CalibrationGuard {
	var guards []CalibrationGuard

	// Guard (a): MoE uniform routing overstates latency ~2.9x.
	if isMoEVerdictKernel(e.Kernel) && strings.EqualFold(strings.TrimSpace(e.Routing), "uniform") {
		guards = append(guards, CalibrationGuard{
			Code:    "moe-uniform-routing",
			Void:    true,
			Message: "MoE verdict scored on uniform routing (overstates latency ~2.9x; real C32 decode activates ~37 experts vs ~115); score MoE on real routing only",
		})
	}

	// Guard (b): Baseline implementation, dtype, and shape must match production.
	baseImpl := strings.TrimSpace(e.BaselineImpl)
	prodImpl := strings.TrimSpace(e.ProductionImpl)
	if baseImpl != "" && prodImpl != "" && !strings.EqualFold(baseImpl, prodImpl) {
		guards = append(guards, CalibrationGuard{
			Code:    "baseline-mismatch",
			Void:    true,
			Message: fmt.Sprintf("baseline implementation %q does not match production %q", baseImpl, prodImpl),
		})
	} else if baseImpl != "" && prodImpl == "" && isWeakSDPABaseline(baseImpl) {
		guards = append(guards, CalibrationGuard{
			Code:    "baseline-mismatch",
			Void:    true,
			Message: fmt.Sprintf("baseline implementation %q is a weak SDPA baseline; compare against production FlashInfer", baseImpl),
		})
	}

	baseDtype := strings.TrimSpace(e.BaselineDtype)
	prodDtype := strings.TrimSpace(e.ProductionDtype)
	if baseDtype != "" && prodDtype != "" && !strings.EqualFold(baseDtype, prodDtype) {
		guards = append(guards, CalibrationGuard{
			Code:    "baseline-mismatch",
			Void:    true,
			Message: fmt.Sprintf("baseline dtype %q does not match production %q", baseDtype, prodDtype),
		})
	}

	baseShape := strings.TrimSpace(e.BaselineShape)
	prodShape := strings.TrimSpace(e.ProductionShape)
	if baseShape != "" && prodShape != "" && !strings.EqualFold(baseShape, prodShape) {
		guards = append(guards, CalibrationGuard{
			Code:    "baseline-mismatch",
			Void:    true,
			Message: fmt.Sprintf("baseline shape %q does not match production %q", baseShape, prodShape),
		})
	}

	// Guard (c): Kernel win does not predict serving throughput.
	if e.scoredGainPct() < e.MeasuredGainPct {
		guards = append(guards, CalibrationGuard{
			Code:    "kernel-serving-gap",
			Void:    false,
			Message: fmt.Sprintf("kernel gain +%.2f%% does not predict serving gain (%+.2f%%); validate end-to-end serving before promoting", e.MeasuredGainPct, *e.ServingGainPct),
		})
	}

	// Guard (d): 1-ULP fast-math or lossy precision can flip greedy tokens.
	if e.FastMath1ULP || e.Lossy {
		reason := "1-ULP rsqrtf/div fast-math choices can flip greedy tokens"
		if e.Lossy && !e.FastMath1ULP {
			reason = "lossy precision change is not bit-exact and can flip greedy tokens"
		}
		guards = append(guards, CalibrationGuard{
			Code:    "fastmath-1ulp-drift",
			Void:    false,
			Message: reason + "; verify greedy token parity / dNLL",
		})
	}

	return guards
}

func isMoEVerdictKernel(name string) bool {
	lower := strings.ToLower(strings.TrimSpace(name))
	return strings.Contains(lower, "moe") || strings.Contains(lower, "expert")
}

func isWeakSDPABaseline(impl string) bool {
	lower := strings.ToLower(strings.TrimSpace(impl))
	return lower == "sdpa" || lower == "pytorch_sdpa" || strings.Contains(lower, "pytorch sdpa")
}

// IsJoint reports whether e attributes a measured result to multiple rules
// addressed together rather than a single isolated cause.
func (e CalibrationEntry) IsJoint() bool {
	return len(e.RuleIDs) > 1
}

// IsHit reports whether e's measured latency reduction meets the hit criterion:
// at least 2% wall-time reduction and at least 25% of the predicted gain.
func (e CalibrationEntry) IsHit() bool {
	threshold := max(CalibrationMinHitGainPct, CalibrationMinHitRatio*e.PredictedGainPct)
	return e.scoredGainPct() >= threshold
}

// A large kernel gain with a small measured serving gain supports only
// the serving gain when scoring the rule.
func (e CalibrationEntry) scoredGainPct() float64 {
	if e.ServingGainPct != nil &&
		e.MeasuredGainPct >= CalibrationServingGapMinKernelPct &&
		*e.ServingGainPct < CalibrationServingGapMaxRatio*e.MeasuredGainPct {
		return *e.ServingGainPct
	}
	return e.MeasuredGainPct
}

// normalizeCalibrationEntry validates and canonicalizes e before recording or
// serializing it.
func normalizeCalibrationEntry(e CalibrationEntry) (CalibrationEntry, error) {
	seen := make(map[string]bool)
	var rules []string
	addRule := func(r string) {
		r = strings.TrimSpace(r)
		if r == "" || seen[r] {
			return
		}
		seen[r] = true
		rules = append(rules, r)
	}
	if e.RuleID != "" {
		addRule(e.RuleID)
	}
	for _, r := range e.RuleIDs {
		addRule(r)
	}
	if len(rules) == 0 {
		return CalibrationEntry{}, errors.New("calibration entry requires rule_id or rule_ids")
	}
	if len(rules) == 1 {
		e.RuleID = rules[0]
		e.RuleIDs = nil
	} else {
		e.RuleID = ""
		e.RuleIDs = rules
	}

	e.VerdictID = strings.TrimSpace(e.VerdictID)
	e.Kernel = strings.TrimSpace(e.Kernel)
	if arch := strings.TrimSpace(e.TargetArch); arch != "" {
		if norm := devicetable.Normalize(arch); norm != "" {
			e.TargetArch = norm
		} else {
			e.TargetArch = strings.ToLower(arch)
		}
	}

	if math.IsNaN(e.PredictedGainPct) || math.IsInf(e.PredictedGainPct, 0) || e.PredictedGainPct <= 0 {
		return CalibrationEntry{}, fmt.Errorf("calibration entry predicted_gain_pct must be > 0, got %v", e.PredictedGainPct)
	}
	if math.IsNaN(e.MeasuredGainPct) || math.IsInf(e.MeasuredGainPct, 0) || e.MeasuredGainPct >= 100 {
		return CalibrationEntry{}, fmt.Errorf("calibration entry measured_gain_pct must be finite and < 100, got %v", e.MeasuredGainPct)
	}
	if e.MeasuredSpeedup < 0 || math.IsNaN(e.MeasuredSpeedup) || math.IsInf(e.MeasuredSpeedup, 0) {
		return CalibrationEntry{}, fmt.Errorf("calibration entry measured_speedup must be finite and >= 0, got %v", e.MeasuredSpeedup)
	}
	if e.MeasuredGainPct == 0 && e.MeasuredSpeedup > 0 {
		e.MeasuredGainPct = (1.0 - 1.0/e.MeasuredSpeedup) * 100.0
	} else if e.MeasuredSpeedup == 0 && e.MeasuredGainPct != 0 && e.MeasuredGainPct < 100 {
		e.MeasuredSpeedup = 100.0 / (100.0 - e.MeasuredGainPct)
	}
	if math.IsNaN(e.Ratio) || math.IsInf(e.Ratio, 0) || e.Ratio == 0 {
		e.Ratio = e.MeasuredGainPct / e.PredictedGainPct
	}

	e.Guards = CheckCalibrationGuards(e)
	var voidReasons []string
	if r := strings.TrimSpace(e.VoidReason); r != "" {
		voidReasons = append(voidReasons, r)
	}
	for _, g := range e.Guards {
		if g.Void {
			e.Voided = true
			if !strings.Contains(e.VoidReason, g.Message) {
				voidReasons = append(voidReasons, g.Message)
			}
		}
	}
	if len(voidReasons) > 0 {
		e.VoidReason = strings.Join(voidReasons, "; ")
	}
	return e, nil
}

// RuleCalibration summarizes historical verdict accuracy for one rule_id.
//
// Samples, DistinctKernels, Hits, HitRate, MedianRatio, and DampingFactor
// reflect only non-voided single-cause verdicts. Joint verdicts involving this
// rule are reported separately in JointSamples and JointVerdicts, and voided
// verdicts are reported separately in VoidedSamples and VoidedVerdicts; neither
// ever credits or damps individual rules.
type RuleCalibration struct {
	RuleID          string   `json:"rule_id"`
	Samples         int      `json:"samples"`
	DistinctKernels int      `json:"distinct_kernels"`
	Hits            int      `json:"hits"`
	HitRate         float64  `json:"hit_rate"`
	MedianRatio     float64  `json:"median_ratio"`
	DampingFactor   float64  `json:"damping_factor"`
	ArchUsed        string   `json:"arch_used,omitempty"`
	JointSamples    int      `json:"joint_samples,omitempty"`
	JointVerdicts   []string `json:"joint_verdicts,omitempty"`
	VoidedSamples   int      `json:"voided_samples,omitempty"`
	VoidedVerdicts  []string `json:"voided_verdicts,omitempty"`
}

// CalibrationLedger holds single-cause, joint, and voided calibration entries
// indexed by rule_id.
type CalibrationLedger struct {
	entries  []CalibrationEntry
	byRule   map[string][]CalibrationEntry
	jointBy  map[string][]CalibrationEntry
	voidedBy map[string][]CalibrationEntry
	allRules map[string]bool
}

// NewCalibrationLedger returns an empty CalibrationLedger.
func NewCalibrationLedger() *CalibrationLedger {
	return &CalibrationLedger{
		byRule:   make(map[string][]CalibrationEntry),
		jointBy:  make(map[string][]CalibrationEntry),
		voidedBy: make(map[string][]CalibrationEntry),
		allRules: make(map[string]bool),
	}
}

// DefaultCalibrationLedger returns a fresh CalibrationLedger populated with
// the embedded seed verdicts.
func DefaultCalibrationLedger() *CalibrationLedger {
	l := NewCalibrationLedger()
	if err := l.readJSONL(bytes.NewReader(calibrationSeedJSONL)); err != nil {
		panic(fmt.Sprintf("advise: invalid embedded calibration_seed.jsonl: %v", err))
	}
	for i, e := range l.entries {
		if err := validateSeedEntryPrior(e); err != nil {
			panic(fmt.Sprintf("advise: embedded calibration_seed.jsonl entry %d (%s): %v", i+1, e.VerdictID, err))
		}
	}
	return l
}

// validateSeedEntryPrior verifies that an embedded seed verdict's
// PredictedGainPct matches the Go static prior table (single source of truth).
func validateSeedEntryPrior(e CalibrationEntry) error {
	want, ok := expectedSeedPriorGainPct(e)
	if !ok {
		return fmt.Errorf("no static prior for rule(s) %q %v", e.RuleID, e.RuleIDs)
	}
	if e.PredictedGainPct != want {
		return fmt.Errorf("predicted_gain_pct=%.2f disagrees with static prior %.2f", e.PredictedGainPct, want)
	}
	return nil
}

// expectedSeedPriorGainPct returns the static prior expected gain for e from
// defaultRuleExpectedGainPct: the rule's prior for single-cause entries, or
// the highest constituent prior for joint entries.
func expectedSeedPriorGainPct(e CalibrationEntry) (float64, bool) {
	if !e.IsJoint() {
		return RuleExpectedGainPct(e.RuleID)
	}
	var best float64
	found := false
	for _, r := range e.RuleIDs {
		p, ok := RuleExpectedGainPct(r)
		if !ok {
			continue
		}
		if !found || p > best {
			best = p
			found = true
		}
	}
	return best, found
}

// LoadCalibrationJSONL loads entries from a single JSONL file without the
// embedded seed.
func LoadCalibrationJSONL(path string) (*CalibrationLedger, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("load calibration ledger %s: %w", path, err)
	}
	defer f.Close()
	l := NewCalibrationLedger()
	if err := l.readJSONL(f); err != nil {
		return nil, fmt.Errorf("load calibration ledger %s: %w", path, err)
	}
	return l, nil
}

// LoadCalibrationLedger loads the embedded seed ledger and, when path is
// non-empty, merges entries from the JSONL file at path on top of it.
func LoadCalibrationLedger(path string) (*CalibrationLedger, error) {
	l := DefaultCalibrationLedger()
	if strings.TrimSpace(path) == "" {
		return l, nil
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, fmt.Errorf("load calibration ledger %s: %w", path, err)
	}
	defer f.Close()
	if err := l.readJSONL(f); err != nil {
		return nil, fmt.Errorf("load calibration ledger %s: %w", path, err)
	}
	return l, nil
}

func (l *CalibrationLedger) readJSONL(r io.Reader) error {
	sc := bufio.NewScanner(r)
	sc.Buffer(make([]byte, 0, 64*1024), 1024*1024)
	lineNo := 0
	for sc.Scan() {
		lineNo++
		line := strings.TrimSpace(sc.Text())
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		var e CalibrationEntry
		if err := json.Unmarshal([]byte(line), &e); err != nil {
			return fmt.Errorf("line %d: %w", lineNo, err)
		}
		if err := l.Record(e); err != nil {
			return fmt.Errorf("line %d: %w", lineNo, err)
		}
	}
	if err := sc.Err(); err != nil {
		return err
	}
	return nil
}

// Record validates and inserts e into l.
func (l *CalibrationLedger) Record(e CalibrationEntry) error {
	norm, err := normalizeCalibrationEntry(e)
	if err != nil {
		return err
	}
	l.entries = append(l.entries, norm)
	if norm.Voided {
		if norm.IsJoint() {
			for _, r := range norm.RuleIDs {
				l.voidedBy[r] = append(l.voidedBy[r], norm)
				l.allRules[r] = true
			}
		} else {
			l.voidedBy[norm.RuleID] = append(l.voidedBy[norm.RuleID], norm)
			l.allRules[norm.RuleID] = true
		}
		return nil
	}
	if norm.IsJoint() {
		for _, r := range norm.RuleIDs {
			l.jointBy[r] = append(l.jointBy[r], norm)
			l.allRules[r] = true
		}
		return nil
	}
	l.byRule[norm.RuleID] = append(l.byRule[norm.RuleID], norm)
	l.allRules[norm.RuleID] = true
	return nil
}

// AppendCalibrationEntry validates e and appends it as one JSONL line to path,
// creating parent directories and the file if needed.
func AppendCalibrationEntry(path string, e CalibrationEntry) error {
	norm, err := normalizeCalibrationEntry(e)
	if err != nil {
		return err
	}
	f, err := openCalibrationLedgerForAppend(path)
	if err != nil {
		return err
	}
	defer f.Close()
	return writeCalibrationEntry(f, norm)
}

func openCalibrationLedgerForAppend(path string) (*os.File, error) {
	if dir := filepath.Dir(path); dir != "" && dir != "." {
		if err := os.MkdirAll(dir, 0o755); err != nil {
			return nil, fmt.Errorf("create calibration ledger directory: %w", err)
		}
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_APPEND|os.O_RDWR, 0o644)
	if err != nil {
		return nil, fmt.Errorf("open calibration ledger %s: %w", path, err)
	}
	return f, nil
}

func writeCalibrationEntry(f *os.File, e CalibrationEntry) error {
	data, err := json.Marshal(e)
	if err != nil {
		return fmt.Errorf("marshal calibration entry: %w", err)
	}
	if _, err := f.Write(append(data, '\n')); err != nil {
		return fmt.Errorf("write calibration ledger %s: %w", f.Name(), err)
	}
	return nil
}

// AppendJSONL records e in l and appends it to path.
func (l *CalibrationLedger) AppendJSONL(path string, e CalibrationEntry) error {
	if err := AppendCalibrationEntry(path, e); err != nil {
		return err
	}
	return l.Record(e)
}

// Entries returns a copy of all entries recorded in l.
func (l *CalibrationLedger) Entries() []CalibrationEntry {
	if l == nil {
		return nil
	}
	out := make([]CalibrationEntry, len(l.entries))
	copy(out, l.entries)
	return out
}

// Summary computes the calibration summary for ruleID. When targetArch is
// non-empty and at least CalibrationMinSamples single-cause samples exist for
// that normalized architecture, Summary aggregates those arch-specific samples;
// otherwise it falls back to all global single-cause samples for ruleID.
//
// Joint verdicts mentioning ruleID are reported separately in JointSamples and
// JointVerdicts and never affect Samples, Hits, HitRate, MedianRatio, or
// DampingFactor.
func (l *CalibrationLedger) Summary(ruleID, targetArch string) (RuleCalibration, bool) {
	if l == nil || !l.allRules[ruleID] {
		return RuleCalibration{}, false
	}
	single := l.byRule[ruleID]
	joint := l.jointBy[ruleID]
	voided := l.voidedBy[ruleID]

	normArch := devicetable.Normalize(targetArch)
	selected := single
	archUsed := ""
	if len(single) > 0 {
		archUsed = "global"
		if normArch != "" {
			var archSamples []CalibrationEntry
			for _, e := range single {
				if e.TargetArch == normArch {
					archSamples = append(archSamples, e)
				}
			}
			if len(archSamples) >= CalibrationMinSamples {
				selected = archSamples
				archUsed = normArch
			}
		}
	}

	summary := RuleCalibration{
		RuleID:        ruleID,
		Samples:       len(selected),
		DampingFactor: 1.0,
		ArchUsed:      archUsed,
		JointSamples:  len(joint),
		VoidedSamples: len(voided),
	}
	if len(joint) > 0 {
		summary.JointVerdicts = make([]string, 0, len(joint))
		for _, j := range joint {
			if j.VerdictID != "" {
				summary.JointVerdicts = append(summary.JointVerdicts, j.VerdictID)
			}
		}
	}
	if len(voided) > 0 {
		summary.VoidedVerdicts = make([]string, 0, len(voided))
		for _, v := range voided {
			if v.VerdictID != "" {
				summary.VoidedVerdicts = append(summary.VoidedVerdicts, v.VerdictID)
			}
		}
	}
	if len(selected) == 0 {
		return summary, true
	}

	ratios := make([]float64, 0, len(selected))
	kernels := make(map[string]bool)
	hits := 0
	for _, e := range selected {
		if e.IsHit() {
			hits++
		}
		if k := strings.TrimSpace(e.Kernel); k != "" {
			kernels[k] = true
		}
		ratio := e.Ratio
		if gain := e.scoredGainPct(); gain < e.MeasuredGainPct {
			ratio = gain / e.PredictedGainPct
		}
		ratios = append(ratios, ratio)
	}
	summary.DistinctKernels = len(kernels)
	summary.Hits = hits
	summary.HitRate = float64(hits) / float64(len(selected))
	summary.MedianRatio = calibrationMedian(ratios)
	if summary.Samples >= CalibrationMinSamples {
		if summary.MedianRatio < 1.0 {
			summary.DampingFactor = clampFloat64(summary.MedianRatio, CalibrationDampingFloor, 1.0)
		} else if summary.MedianRatio > 1.0 &&
			summary.Samples >= CalibrationBoostMinSamples &&
			summary.DistinctKernels >= CalibrationBoostMinKernels {
			summary.DampingFactor = clampFloat64(summary.MedianRatio, 1.0, CalibrationDampingCeiling)
		}
	}
	return summary, true
}

// AllSummaries returns calibration summaries for all rules present in l, sorted
// by rule_id.
func (l *CalibrationLedger) AllSummaries(targetArch string) []RuleCalibration {
	if l == nil || len(l.allRules) == 0 {
		return nil
	}
	rules := make([]string, 0, len(l.allRules))
	for r := range l.allRules {
		rules = append(rules, r)
	}
	sort.Strings(rules)
	out := make([]RuleCalibration, 0, len(rules))
	for _, r := range rules {
		if s, ok := l.Summary(r, targetArch); ok {
			out = append(out, s)
		}
	}
	return out
}

func calibrationMedian(vals []float64) float64 {
	if len(vals) == 0 {
		return 0
	}
	cp := make([]float64, len(vals))
	copy(cp, vals)
	sort.Float64s(cp)
	mid := len(cp) / 2
	if len(cp)%2 == 1 {
		return cp[mid]
	}
	return (cp[mid-1] + cp[mid]) / 2.0
}

func clampFloat64(v, lo, hi float64) float64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

// defaultRuleExpectedGainPct maps each actionable audit rule to its static
// prior expected kernel latency reduction percentage (0..100) when fixing the
// diagnosed bottleneck on that kernel.
var defaultRuleExpectedGainPct = map[string]float64{
	"no-tma-utmaldg":              50.0,
	"narrow-ldg-loads":            35.0,
	"tensor-pipe-starved":         50.0,
	"no-tcgen05-mma":              50.0,
	"warp-mma-tcgen05":            30.0,
	"warp-mma-wgmma":              25.0,
	"wave-quantization":           40.0,
	"latency-bound":               15.0,
	"spill":                       25.0,
	"gpr-limit":                   20.0,
	"gpr-cliff":                   10.0,
	"occupancy":                   10.0,
	"tileir-occupancy-overcommit": 15.0,
	"fp4-dequant":                 20.0,
	"tma-remark":                  40.0,
	"mma-remark":                  mmaRemarkTileShapeGainPct,
	"mma-remark-missing-tc":       mmaRemarkMissingTCGainPct,
	"mma-remark-tile-shape":       mmaRemarkTileShapeGainPct,
	"uncoalesced-label":           25.0,
	"uncoalesced-remark":          25.0,
	"stall-mem":                   25.0,
	"stall-mem-region":            25.0,
	"stall-scoreboard":            15.0,
	"stall-scoreboard-region":     15.0,
	"stall-wait":                  15.0,
	"stall-branch":                15.0,
	"stall-branch-region":         15.0,
	"stall-fixed-latency":         15.0,
	"stall-membar":                15.0,
	"chain-fusion":                15.0,
	"short-sequence":              15.0,
	"host-loop":                   15.0,
	"host-dispatch":               15.0,
	"host-cost":                   15.0,
	"single-warp":                 30.0,
	"sub-warp-grid":               30.0,
	"grid-starvation":             30.0,
	"single-thread":               50.0,
	"fastmath":                    15.0,
	"round-trip":                  10.0,
	"shared-activation":           10.0,
	"exposed-comm":                15.0,
	"rank-skew":                   15.0,
	"ep-skew":                     15.0,
	"late-start-comm-kernel":      15.0,
	"reduction-block":             15.0,
	"maxreg":                      10.0,
	"ugpr":                        10.0,
	"ptx-scalar-load":             15.0,
	"ptx-mad-wide":                5.0,
	"imad-wide":                   5.0,
	"frame-size":                  10.0,
	"clc-misconfigured-grid":      15.0,
	"clc-wave-tail-candidate":     10.0,
	"elected-bulk-copy":           10.0,
	"kv-hicache-exposed":          15.0,
	"iket-sm-wave-imbalance":      25.0,
	"iket-warp-skew":              15.0,
	"iket-collective-spin":        15.0,
	"cpasync-decode-no-tma":       30.0,
	"moe-1cta-gather":             15.0,
	"short-context-splitkv":       10.0,
}

const (
	// mmaRemarkMissingTCGainPct is the static prior when an mma-remark finding
	// indicates missing Tensor Core MMA (e.g. FMA fallback or no tcgen05/HMMA).
	mmaRemarkMissingTCGainPct = 45.0

	// mmaRemarkTileShapeGainPct is the static prior when an mma-remark finding
	// indicates tile-shape tuning against an already Tensor-Core-accelerated or
	// tuned-library kernel.
	mmaRemarkTileShapeGainPct = 20.0
)

// RuleExpectedGainPct returns the static prior expected kernel latency
// reduction percentage for ruleID.
func RuleExpectedGainPct(ruleID string) (float64, bool) {
	v, ok := defaultRuleExpectedGainPct[ruleID]
	return v, ok
}

// itemExpectedGainPct returns the static prior expected kernel latency
// reduction percentage for item, splitting mma-remark between missing Tensor
// Core MMA (45%) and tile-shape tuning against a tuned library (20%).
func itemExpectedGainPct(item Item) (float64, bool) {
	if item.Rule == "mma-remark" {
		return mmaRemarkPriorGainPct(item.Finding), true
	}
	return RuleExpectedGainPct(item.Rule)
}

func mmaRemarkPriorGainPct(finding string) float64 {
	// Strip the "[shape: ...]" metadata suffix appended by analyze.go so a
	// shape annotation on an FMA-fallback remark does not look like tile-shape
	// tuning.
	text := finding
	if idx := strings.Index(text, "[shape:"); idx >= 0 {
		text = text[:idx]
	}
	lower := strings.ToLower(text)
	for _, tok := range []string{
		"fma",
		"fell back",
		"fallback",
		"failed to use tensor core",
		"failed to optimize to use tensor core",
		"instruction selection failed",
		"missing tensor",
		"no tensor core",
		"without tensor core",
		"no tcgen05",
		"missing tcgen05",
	} {
		if strings.Contains(lower, tok) {
			return mmaRemarkMissingTCGainPct
		}
	}
	for _, tok := range []string{
		"tile",
		"tuned",
		"library",
		"cublas",
		"cutlass",
		"suboptimal",
		"shape",
	} {
		if strings.Contains(lower, tok) {
			return mmaRemarkTileShapeGainPct
		}
	}
	return mmaRemarkTileShapeGainPct
}

// predictedGainForItem computes emit-time PredictedGainPct for item:
// kernel time share * rule expected gain when ShareOfProfile > 0, falling
// back to the static per-rule prior when time share is unavailable.
func predictedGainForItem(item Item) float64 {
	if item.PredictedGainPct > 0 {
		return item.PredictedGainPct
	}
	if item.Rule == "kernel-patterns" && len(item.Patterns) > 0 {
		var best float64
		for _, p := range item.Patterns {
			g := p.PredictedGainPct
			if g <= 0 {
				prior, ok := itemExpectedGainPct(p)
				if !ok {
					continue
				}
				if item.ShareOfProfile > 0 {
					g = (item.ShareOfProfile / 100.0) * prior
				} else {
					g = prior
				}
			}
			if g > best {
				best = g
			}
		}
		return best
	}
	prior, ok := itemExpectedGainPct(item)
	if !ok {
		return 0
	}
	if item.ShareOfProfile > 0 {
		return (item.ShareOfProfile / 100.0) * prior
	}
	return prior
}

// populatePredictedGains sets PredictedGainPct on each item and its nested
// patterns if not already populated.
func populatePredictedGains(items []Item) {
	for i := range items {
		item := &items[i]
		if len(item.Patterns) > 0 {
			for j := range item.Patterns {
				p := &item.Patterns[j]
				if p.PredictedGainPct <= 0 {
					share := p.ShareOfProfile
					if share <= 0 {
						share = item.ShareOfProfile
					}
					if prior, ok := itemExpectedGainPct(*p); ok {
						if share > 0 {
							p.PredictedGainPct = (share / 100.0) * prior
						} else {
							p.PredictedGainPct = prior
						}
					}
				}
			}
		}
		if item.PredictedGainPct <= 0 {
			item.PredictedGainPct = predictedGainForItem(*item)
		}
	}
}

// attachCalibration attaches per-rule calibration summaries from ledger to
// report.RuleCalibration and to each matching item (and its patterns).
func attachCalibration(report *Report, ledger *CalibrationLedger, targetArch string) {
	if report == nil || ledger == nil {
		return
	}
	var summaries map[string]RuleCalibration
	attachOne := func(item *Item) {
		if item.Rule == "" {
			return
		}
		if s, ok := ledger.Summary(item.Rule, targetArch); ok {
			cp := s
			item.Calibration = &cp
			if summaries == nil {
				summaries = make(map[string]RuleCalibration)
			}
			summaries[item.Rule] = s
		}
	}
	for i := range report.Items {
		item := &report.Items[i]
		attachOne(item)
		for j := range item.Patterns {
			attachOne(&item.Patterns[j])
		}
	}
	if len(summaries) > 0 {
		report.RuleCalibration = summaries
	}
}

// itemCalibrationExempt reports whether item is exempt from calibration
// damping and priority demotion.
func itemCalibrationExempt(item Item) bool {
	return item.Severity == SeverityReadFirst || item.Rule == "missing-work"
}

// itemDamping returns the bounded multiplicative ranking multiplier for item,
// in [CalibrationDampingFloor, CalibrationDampingCeiling]. SeverityReadFirst
// and missing-work findings are always exempt (1.0). Single-cause
// samples < CalibrationMinSamples yield 1.0; upward boosts (> 1.0, capped at
// CalibrationDampingCeiling) require both CalibrationBoostMinSamples and
// CalibrationBoostMinKernels. Joint samples never trigger damping or boosting.
func itemDamping(item Item) float64 {
	if itemCalibrationExempt(item) {
		return 1.0
	}
	if item.Calibration != nil && item.Calibration.Samples >= CalibrationMinSamples {
		return item.Calibration.DampingFactor
	}
	if item.Rule == "kernel-patterns" && len(item.Patterns) > 0 {
		best := 0.0
		found := false
		for _, p := range item.Patterns {
			d := itemDamping(p)
			if !found || d > best {
				best = d
				found = true
			}
		}
		if found {
			return best
		}
	}
	return 1.0
}

// effectiveItemPriority returns itemPriority(item) plus the chronic
// over-promise penalty (+25) when single-cause calibration shows
// Samples >= CalibrationMinSamples, HitRate < 0.25, and MedianRatio < 0.25.
func effectiveItemPriority(item Item) int {
	p := itemPriority(item)
	if itemCalibrationExempt(item) {
		return p
	}
	if item.Calibration != nil &&
		item.Calibration.Samples >= CalibrationMinSamples &&
		item.Calibration.HitRate < CalibrationDampingFloor &&
		item.Calibration.MedianRatio < CalibrationDampingFloor {
		p += CalibrationOverpromisePriorityShift
	}
	return p
}
