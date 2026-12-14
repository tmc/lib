// Copyright 2026 The Authors. All rights reserved.

package ceilingcmd

import (
	"cmp"
	"fmt"
	"slices"
	"strings"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/sasslint"
	"github.com/tmc/lib/nvidia/x/obs/diag/obsmodel"
)

// StallEvidence records one dynamic CUPTI PC-sampling stall reason that
// corroborated a static sasslint finding.
type StallEvidence struct {
	Reason  string  `json:"reason"`
	Pct     float64 `json:"pct"`
	Samples uint64  `json:"samples,omitempty"`
}

// CorrelatedHint joins a static [sasslint.Finding] with dynamic PC-sampling
// stall evidence from a [limiter.Verdict] to explain why a kernel is stalled
// and what ISA or pipeline change relieves it.
type CorrelatedHint struct {
	Kernel        string            `json:"kernel"`
	Rule          sasslint.RuleID   `json:"rule"`
	Severity      sasslint.Severity `json:"severity"`
	MatchedStalls []StallEvidence   `json:"matched_stalls,omitempty"`
	CombinedPct   float64           `json:"combined_stall_pct"`
	Corroborated  bool              `json:"corroborated"`
	Explanation   string            `json:"explanation"`
	Suggestion    string            `json:"suggestion"`
	Finding       sasslint.Finding  `json:"finding"`
}

const minCorroboratedStallPct = 5.0

// CorrelateSASSAndStalls joins static findings from report against dynamic
// PC-sampling stall evidence in limiterDiag. When limiterDiag is nil, static
// findings are still returned with Corroborated=false so callers always get
// actionable hints.
func CorrelateSASSAndStalls(report sasslint.Report, limiterDiag *limiter.Verdict) []CorrelatedHint {
	if len(report.Findings) == 0 {
		return nil
	}
	stalls := extractStallEvidence(limiterDiag)
	out := make([]CorrelatedHint, 0, len(report.Findings))

	for _, f := range report.Findings {
		kernel := f.Kernel
		if kernel == "" {
			kernel = report.Kernel
		}
		if kernel == "" && limiterDiag != nil {
			kernel = limiterDiag.Kernel
		}

		var matched []StallEvidence
		var combined float64
		for _, reason := range f.StallHints {
			key := normalizeStallReason(reason)
			if ev, ok := stalls[key]; ok && ev.Pct > 0 {
				matched = append(matched, ev)
				combined += ev.Pct
			}
		}
		slices.SortFunc(matched, func(a, b StallEvidence) int {
			if c := cmp.Compare(b.Pct, a.Pct); c != 0 {
				return c
			}
			return cmp.Compare(a.Reason, b.Reason)
		})

		corroborated := combined >= minCorroboratedStallPct
		suggestion := conciseSuggestion(f, report.Profile)
		explanation := formatCorrelationExplanation(f, matched)

		out = append(out, CorrelatedHint{
			Kernel:        kernel,
			Rule:          f.Rule,
			Severity:      f.Severity,
			MatchedStalls: matched,
			CombinedPct:   combined,
			Corroborated:  corroborated,
			Explanation:   explanation,
			Suggestion:    suggestion,
			Finding:       f,
		})
	}

	slices.SortFunc(out, func(a, b CorrelatedHint) int {
		if a.Corroborated != b.Corroborated {
			if a.Corroborated {
				return -1
			}
			return 1
		}
		if c := cmp.Compare(b.CombinedPct, a.CombinedPct); c != 0 {
			return c
		}
		if c := cmp.Compare(severityRank(b.Severity), severityRank(a.Severity)); c != 0 {
			return c
		}
		return cmp.Compare(a.Rule, b.Rule)
	})
	return out
}

// ToPhaseHints converts correlated SASS+stall diagnostics into [obsmodel.PhaseHint]
// entries for rendering per-kernel badges and drawers in HTML roofline reports.
func ToPhaseHints(hints []CorrelatedHint) []obsmodel.PhaseHint {
	if len(hints) == 0 {
		return nil
	}
	out := make([]obsmodel.PhaseHint, 0, len(hints))
	for _, h := range hints {
		var reasonParts []string
		for _, s := range h.MatchedStalls {
			reasonParts = append(reasonParts, s.Reason)
		}
		sev := string(h.Severity)
		if sev == string(sasslint.SeverityWarn) {
			sev = "warning"
		}
		out = append(out, obsmodel.PhaseHint{
			Kernel:      h.Kernel,
			RuleID:      string(h.Rule),
			Severity:    sev,
			StallReason: strings.Join(reasonParts, "+"),
			StallPct:    h.CombinedPct,
			Summary:     h.Explanation,
			Suggestion:  h.Suggestion,
		})
	}
	return out
}

func extractStallEvidence(v *limiter.Verdict) map[string]StallEvidence {
	if v == nil {
		return nil
	}
	out := make(map[string]StallEvidence)
	for _, ev := range v.Evidence {
		if !strings.HasPrefix(ev.Name, "stall.") {
			continue
		}
		reason := normalizeStallReason(ev.Name)
		if reason == "" {
			continue
		}
		pct := ev.Fraction * 100.0
		var samples uint64
		if ev.Value > 0 {
			samples = uint64(ev.Value)
		}
		prev, exists := out[reason]
		if !exists || pct > prev.Pct {
			out[reason] = StallEvidence{
				Reason:  reason,
				Pct:     pct,
				Samples: samples,
			}
		}
	}
	return out
}

func normalizeStallReason(s string) string {
	s = strings.TrimSpace(s)
	s = strings.TrimPrefix(s, "stall.")
	s = strings.TrimPrefix(s, "smsp__pcsamp_warps_issue_stalled_")
	s = strings.TrimSuffix(s, "_not_issued")
	return s
}

func severityRank(s sasslint.Severity) int {
	switch s {
	case sasslint.SeverityError:
		return 3
	case sasslint.SeverityWarn:
		return 2
	case sasslint.SeverityInfo:
		return 1
	default:
		return 0
	}
}

func conciseSuggestion(f sasslint.Finding, profile sasslint.ArchProfile) string {
	switch f.Rule {
	case sasslint.RuleScalarSmemStoreNearMMA:
		if profile.SupportsSTSM || profile.Arch == "" {
			return "use stmatrix.x4.trans (STSM)"
		}
	case sasslint.RuleExcessiveBarriers:
		return "use cp.async.wait_group 1"
	case sasslint.RuleHotCallSlowpath:
		return "use rcp.approx.ftz.f32 / ex2.approx.ftz.f32 or --prec-div=false"
	case sasslint.RuleScalarGlobalReduction:
		if profile.SupportsREDGVec || profile.Arch == "" {
			return "use red.global.v2.f32.add / red.global.v4.f32.add"
		}
	}
	return f.Hint
}

func formatCorrelationExplanation(f sasslint.Finding, matched []StallEvidence) string {
	if len(matched) == 0 {
		return f.Message
	}
	parts := make([]string, 0, len(matched))
	for _, s := range matched {
		parts = append(parts, fmt.Sprintf("%s %.1f%%", s.Reason, s.Pct))
	}
	return fmt.Sprintf("%s + %s", strings.Join(parts, " + "), f.Message)
}
