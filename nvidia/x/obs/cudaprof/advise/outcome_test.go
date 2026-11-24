package advise

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/tracedb"
)

func TestFindingIDDeterministic(t *testing.T) {
	id1 := FindingID("vectorize-ld", "decode_attn", "attn.cu:42", "sha256:abc")
	id2 := FindingID("vectorize-ld", "decode_attn", "attn.cu:42", "sha256:abc")
	id3 := FindingID("vectorize-ld", "decode_attn", "attn.cu:43", "sha256:abc")

	if len(id1) != 16 {
		t.Fatalf("FindingID length = %d, want 16 (%q)", len(id1), id1)
	}
	if id1 != id2 {
		t.Errorf("FindingID not deterministic: %q != %q", id1, id2)
	}
	if id1 == id3 {
		t.Errorf("FindingID collision on different source_loc: %q", id1)
	}
}

func TestComputeOutcome(t *testing.T) {
	tests := []struct {
		name    string
		verdict ScorerVerdict
		want    Outcome
	}{
		{
			name:    "verified helped",
			verdict: ScorerVerdict{Valid: true, ParityMatched: true, VerifiedGain: 0.08},
			want:    OutcomeHelped,
		},
		{
			name:    "verified hurt",
			verdict: ScorerVerdict{Valid: true, ParityMatched: true, VerifiedGain: -0.05},
			want:    OutcomeHurt,
		},
		{
			name:    "within noise floor",
			verdict: ScorerVerdict{Valid: true, ParityMatched: true, VerifiedGain: 0.004},
			want:    OutcomeNoEffect,
		},
		{
			name:    "self-reported helped rejected when parity failed",
			verdict: ScorerVerdict{Valid: true, ParityMatched: false, VerifiedGain: 0.25, SelfReported: "helped"},
			want:    OutcomeInvalid,
		},
		{
			name:    "self-reported helped rejected when invalid",
			verdict: ScorerVerdict{Valid: false, ParityMatched: true, VerifiedGain: 0.25, SelfReported: "helped"},
			want:    OutcomeInvalid,
		},
		{
			name:    "self-reported helped ignored when scorer measured regression",
			verdict: ScorerVerdict{Valid: true, ParityMatched: true, VerifiedGain: -0.04, SelfReported: "helped"},
			want:    OutcomeHurt,
		},
		{
			name:    "NaN gain is invalid",
			verdict: ScorerVerdict{Valid: true, ParityMatched: true, VerifiedGain: math.NaN()},
			want:    OutcomeInvalid,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := ComputeOutcome(tc.verdict); got != tc.want {
				t.Errorf("ComputeOutcome(%+v) = %q, want %q", tc.verdict, got, tc.want)
			}
		})
	}
}

func TestRankFindings(t *testing.T) {
	items := []Item{
		{Rule: "drop-smem", RuleVersion: "v1", Severity: SeverityCost, DeviceTimeNanos: 50_000_000},
		{Rule: "new-rule", RuleVersion: "v1", Severity: SeverityCost, DeviceTimeNanos: 10_000_000},
		{Rule: "vectorize-ld", RuleVersion: "v1", Severity: SeverityCost, DeviceTimeNanos: 20_000_000},
		{Rule: "capture-incomplete", Severity: SeverityReadFirst, DeviceTimeNanos: 0},
	}
	stats := []tracedb.AdviseRuleStats{
		{RuleID: "vectorize-ld", RuleVersion: "v1", HelpLCB: 0.65, ExpectedGain: 0.08},
		{RuleID: "drop-smem", RuleVersion: "v1", HelpLCB: 0.0, ExpectedGain: -0.04},
	}

	ranked := RankFindings(items, stats)
	want := []string{"capture-incomplete", "vectorize-ld", "new-rule", "drop-smem"}
	if len(ranked) != len(want) {
		t.Fatalf("len(ranked) = %d, want %d", len(ranked), len(want))
	}
	for i, w := range want {
		if ranked[i].Rule != w {
			t.Errorf("ranked[%d].Rule = %q, want %q", i, ranked[i].Rule, w)
		}
	}
	// Original slice must not be mutated.
	if items[0].Rule != "drop-smem" {
		t.Errorf("RankFindings mutated input slice")
	}
}
