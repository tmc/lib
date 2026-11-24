package tracedb

import (
	"fmt"
	"math"
	"sort"
	"strings"
)

// ValidateFeedback checks that fb has a supported kind (correction, suggestion,
// or confusing) and carries non-empty evidence when kind is correction.
func ValidateFeedback(fb AdviseFeedbackRow) error {
	switch fb.Kind {
	case "correction":
		if strings.TrimSpace(fb.EvidenceRef) == "" {
			return fmt.Errorf("validate feedback: correction requires non-empty evidence")
		}
		return nil
	case "suggestion", "confusing":
		return nil
	default:
		return fmt.Errorf("validate feedback: invalid kind %q (want correction, suggestion, or confusing)", fb.Kind)
	}
}

// AdviseRuleStats summarizes empirical performance of an advice rule scoped by
// rule version, device, and kernel class.
type AdviseRuleStats struct {
	RuleID             string  `json:"rule_id"`
	RuleVersion        string  `json:"rule_version"`
	Device             string  `json:"device"`
	KernelClass        string  `json:"kernel_class"`
	Surfaced           int     `json:"surfaced"`
	Acted              int     `json:"acted"`
	Helped             int     `json:"helped"`
	NoEffect           int     `json:"no_effect"`
	Hurt               int     `json:"hurt"`
	Invalid            int     `json:"invalid"`
	Corrections        int     `json:"corrections"`
	MedianVerifiedGain float64 `json:"median_verified_gain"`
	HelpLCB            float64 `json:"help_lcb"`
	ExpectedGain       float64 `json:"expected_gain"`
}

type ruleStatsKey struct {
	ruleID      string
	ruleVersion string
	device      string
	kernelClass string
}

// NewRulePriorLCB is the exploration lower-confidence-bound prior assigned to
// rules with zero valid acted outcomes so newly introduced rules can be tried.
const NewRulePriorLCB = 0.25

const wilsonZ = 1.96 // 95% confidence

// ComputeRuleStats aggregates findings, verified outcomes, and feedback into
// per-(rule, version, device, kernel_class) statistics with Wilson lower
// confidence bounds and an exploration prior for unmeasured rules.
func ComputeRuleStats(
	findings []AdviseFindingRow,
	outcomes []AdviseOutcomeRow,
	feedback []AdviseFeedbackRow,
) []AdviseRuleStats {
	type accum struct {
		stats AdviseRuleStats
		gains []float64
	}
	groups := make(map[ruleStatsKey]*accum)
	get := func(k ruleStatsKey) *accum {
		a, ok := groups[k]
		if !ok {
			a = &accum{
				stats: AdviseRuleStats{
					RuleID:      k.ruleID,
					RuleVersion: k.ruleVersion,
					Device:      k.device,
					KernelClass: k.kernelClass,
				},
			}
			groups[k] = a
		}
		return a
	}

	findingKey := make(map[string]ruleStatsKey, len(findings))
	for _, f := range findings {
		k := ruleStatsKey{
			ruleID:      f.RuleID,
			ruleVersion: f.RuleVersion,
			device:      f.Device,
			kernelClass: f.KernelClass,
		}
		if f.FindingID != "" {
			findingKey[f.FindingID] = k
		}
		get(k).stats.Surfaced++
	}

	for _, o := range outcomes {
		k := ruleStatsKey{
			ruleID:      o.RuleID,
			ruleVersion: o.RuleVersion,
			device:      o.Device,
			kernelClass: o.KernelClass,
		}
		if k.ruleID == "" && o.FindingID != "" {
			if fk, ok := findingKey[o.FindingID]; ok {
				k = fk
			}
		}
		a := get(k)
		a.stats.Acted++
		switch o.Verdict {
		case "helped":
			a.stats.Helped++
			a.gains = append(a.gains, o.Gain)
		case "no_effect":
			a.stats.NoEffect++
			a.gains = append(a.gains, o.Gain)
		case "hurt":
			a.stats.Hurt++
			a.gains = append(a.gains, o.Gain)
		case "invalid":
			a.stats.Invalid++
		}
	}

	for _, fb := range feedback {
		if fb.Kind != "correction" {
			continue
		}
		if fk, ok := findingKey[fb.FindingID]; ok {
			get(fk).stats.Corrections++
			continue
		}
		if fb.RuleID != "" {
			k := ruleStatsKey{ruleID: fb.RuleID}
			get(k).stats.Corrections++
		}
	}

	out := make([]AdviseRuleStats, 0, len(groups))
	for _, a := range groups {
		s := a.stats
		valid := s.Helped + s.NoEffect + s.Hurt
		s.MedianVerifiedGain = medianFloat64(a.gains)
		if valid == 0 {
			s.HelpLCB = NewRulePriorLCB
			s.ExpectedGain = 0
		} else {
			s.HelpLCB = wilsonLowerBound(s.Helped, valid, wilsonZ)
			if s.MedianVerifiedGain >= 0 {
				s.ExpectedGain = s.HelpLCB * s.MedianVerifiedGain
			} else {
				hurtRate := float64(s.Hurt) / float64(valid)
				s.ExpectedGain = hurtRate * s.MedianVerifiedGain
			}
		}
		out = append(out, s)
	}

	sort.Slice(out, func(i, j int) bool {
		if out[i].RuleID != out[j].RuleID {
			return out[i].RuleID < out[j].RuleID
		}
		if out[i].RuleVersion != out[j].RuleVersion {
			return out[i].RuleVersion < out[j].RuleVersion
		}
		if out[i].Device != out[j].Device {
			return out[i].Device < out[j].Device
		}
		return out[i].KernelClass < out[j].KernelClass
	})
	return out
}

func wilsonLowerBound(successes, total int, z float64) float64 {
	if total <= 0 || successes <= 0 {
		return 0
	}
	n := float64(total)
	p := float64(successes) / n
	z2 := z * z
	denom := 1 + z2/n
	center := p + z2/(2*n)
	margin := z * math.Sqrt((p*(1-p)+z2/(4*n))/n)
	lcb := (center - margin) / denom
	if lcb < 0 {
		return 0
	}
	return lcb
}

func medianFloat64(vals []float64) float64 {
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
	return (cp[mid-1] + cp[mid]) / 2
}

// ReviewQueueItem represents a rule or feedback candidate requiring maintainer
// review in the closed-loop advise workflow.
type ReviewQueueItem struct {
	Kind           string  `json:"kind"` // "high_hurt", "high_correction", or "suggestion"
	RuleID         string  `json:"rule_id"`
	RuleVersion    string  `json:"rule_version,omitempty"`
	Device         string  `json:"device,omitempty"`
	KernelClass    string  `json:"kernel_class,omitempty"`
	HurtRate       float64 `json:"hurt_rate,omitempty"`
	CorrectionRate float64 `json:"correction_rate,omitempty"`
	FeedbackID     string  `json:"feedback_id,omitempty"`
	Note           string  `json:"note,omitempty"`
	Reason         string  `json:"reason"`
}

const (
	reviewHurtRateThreshold       = 0.25
	reviewCorrectionRateThreshold = 0.20
	reviewMinCorrections          = 2
)

// BuildReviewQueue returns rules with high hurt or correction rates along with
// operator suggestion candidates, ordered by review priority.
func BuildReviewQueue(stats []AdviseRuleStats, feedback []AdviseFeedbackRow) []ReviewQueueItem {
	var queue []ReviewQueueItem

	for _, s := range stats {
		valid := s.Helped + s.NoEffect + s.Hurt
		if valid > 0 {
			hurtRate := float64(s.Hurt) / float64(valid)
			if s.Hurt > 0 && hurtRate >= reviewHurtRateThreshold {
				queue = append(queue, ReviewQueueItem{
					Kind:        "high_hurt",
					RuleID:      s.RuleID,
					RuleVersion: s.RuleVersion,
					Device:      s.Device,
					KernelClass: s.KernelClass,
					HurtRate:    hurtRate,
					Reason:      fmt.Sprintf("hurt rate %.0f%% (%d/%d valid outcomes)", hurtRate*100, s.Hurt, valid),
				})
			}
		}
		if s.Corrections > 0 {
			denom := s.Surfaced
			if denom < s.Corrections {
				denom = s.Corrections
			}
			corrRate := float64(s.Corrections) / float64(denom)
			if s.Corrections >= reviewMinCorrections || (s.Surfaced > 0 && corrRate >= reviewCorrectionRateThreshold) {
				queue = append(queue, ReviewQueueItem{
					Kind:           "high_correction",
					RuleID:         s.RuleID,
					RuleVersion:    s.RuleVersion,
					Device:         s.Device,
					KernelClass:    s.KernelClass,
					CorrectionRate: corrRate,
					Reason:         fmt.Sprintf("%d corrections (%.0f%% of surfaced)", s.Corrections, corrRate*100),
				})
			}
		}
	}

	for _, fb := range feedback {
		if fb.Kind != "suggestion" {
			continue
		}
		queue = append(queue, ReviewQueueItem{
			Kind:       "suggestion",
			RuleID:     fb.RuleID,
			FeedbackID: fb.FeedbackID,
			Note:       fb.Note,
			Reason:     "operator suggestion candidate",
		})
	}

	kindPriority := func(k string) int {
		switch k {
		case "high_hurt":
			return 0
		case "high_correction":
			return 1
		default:
			return 2
		}
	}
	sort.Slice(queue, func(i, j int) bool {
		pi, pj := kindPriority(queue[i].Kind), kindPriority(queue[j].Kind)
		if pi != pj {
			return pi < pj
		}
		if queue[i].HurtRate != queue[j].HurtRate {
			return queue[i].HurtRate > queue[j].HurtRate
		}
		if queue[i].CorrectionRate != queue[j].CorrectionRate {
			return queue[i].CorrectionRate > queue[j].CorrectionRate
		}
		if queue[i].RuleID != queue[j].RuleID {
			return queue[i].RuleID < queue[j].RuleID
		}
		return queue[i].FeedbackID < queue[j].FeedbackID
	})
	return queue
}
