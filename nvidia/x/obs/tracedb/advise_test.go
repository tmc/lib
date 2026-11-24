package tracedb_test

import (
	"context"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/tracedb"
)

func TestValidateFeedback(t *testing.T) {
	tests := []struct {
		name    string
		fb      tracedb.AdviseFeedbackRow
		wantErr bool
	}{
		{
			name:    "correction with evidence",
			fb:      tracedb.AdviseFeedbackRow{Kind: "correction", EvidenceRef: "receipt-42 showed -3% regression"},
			wantErr: false,
		},
		{
			name:    "correction missing evidence",
			fb:      tracedb.AdviseFeedbackRow{Kind: "correction", EvidenceRef: "   "},
			wantErr: true,
		},
		{
			name:    "suggestion without evidence",
			fb:      tracedb.AdviseFeedbackRow{Kind: "suggestion", Note: "detect warp divergence"},
			wantErr: false,
		},
		{
			name:    "confusing without evidence",
			fb:      tracedb.AdviseFeedbackRow{Kind: "confusing", Note: "unclear unit"},
			wantErr: false,
		},
		{
			name:    "invalid kind",
			fb:      tracedb.AdviseFeedbackRow{Kind: "praise"},
			wantErr: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tracedb.ValidateFeedback(tc.fb)
			if (err != nil) != tc.wantErr {
				t.Fatalf("ValidateFeedback(%+v) err = %v, wantErr %v", tc.fb, err, tc.wantErr)
			}
		})
	}
}

func TestLoadAdviseTables(t *testing.T) {
	ctx := context.Background()
	eng := &fakeEngine{}
	now := time.Date(2026, 11, 24, 12, 0, 0, 0, time.UTC)

	findings := []tracedb.AdviseFindingRow{{
		FindingID:     "f-1",
		RuleID:        "single-warp",
		RuleVersion:   "v1",
		Kernel:        "decode_attn",
		SourceLoc:     "attn.cu:42",
		CaptureDigest: "abc123",
		Device:        "sm_121a",
		KernelClass:   "attention",
		MetricsJSON:   `{"warps":1}`,
		SurfacedAt:    now,
	}}
	if err := tracedb.LoadAdviseFindings(ctx, eng, findings); err != nil {
		t.Fatalf("LoadAdviseFindings: %v", err)
	}

	outcomes := []tracedb.AdviseOutcomeRow{{
		OutcomeID:    "o-1",
		FindingID:    "f-1",
		RuleID:       "single-warp",
		RuleVersion:  "v1",
		Device:       "sm_121a",
		KernelClass:  "attention",
		AttemptID:    "001",
		ReceiptID:    "rcpt-1",
		GenerationID: 1,
		Verdict:      "helped",
		Gain:         0.12,
		ParityPassed: true,
		RecordedAt:   now,
	}}
	if err := tracedb.LoadAdviseOutcomes(ctx, eng, outcomes); err != nil {
		t.Fatalf("LoadAdviseOutcomes: %v", err)
	}

	feedback := []tracedb.AdviseFeedbackRow{{
		FeedbackID:  "fb-1",
		FindingID:   "f-1",
		RuleID:      "single-warp",
		Kind:        "correction",
		Note:        "bandwidth bound on small batch",
		EvidenceRef: "rcpt-2: -2.1% wall time",
		Actor:       "agent-1",
		CreatedAt:   now,
	}}
	if err := tracedb.LoadAdviseFeedback(ctx, eng, feedback); err != nil {
		t.Fatalf("LoadAdviseFeedback: %v", err)
	}

	if len(eng.execs) != 3 {
		t.Fatalf("executed %d SQL statements, want 3", len(eng.execs))
	}
	if !strings.HasPrefix(eng.execs[0], "INSERT INTO advise_findings") {
		t.Errorf("exec[0] = %q", eng.execs[0])
	}
	if !strings.HasPrefix(eng.execs[1], "INSERT INTO advise_outcomes") {
		t.Errorf("exec[1] = %q", eng.execs[1])
	}
	if !strings.HasPrefix(eng.execs[2], "INSERT INTO advise_feedback") {
		t.Errorf("exec[2] = %q", eng.execs[2])
	}

	// Reject invalid verdict and invalid feedback.
	if err := tracedb.LoadAdviseOutcomes(ctx, eng, []tracedb.AdviseOutcomeRow{{Verdict: "bogus"}}); err == nil {
		t.Errorf("LoadAdviseOutcomes accepted invalid verdict")
	}
	if err := tracedb.LoadAdviseFeedback(ctx, eng, []tracedb.AdviseFeedbackRow{{Kind: "correction"}}); err == nil {
		t.Errorf("LoadAdviseFeedback accepted correction without evidence")
	}
}

func TestComputeRuleStatsAndReviewQueue(t *testing.T) {
	findings := []tracedb.AdviseFindingRow{
		{FindingID: "f-good-1", RuleID: "vectorize-ld", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv"},
		{FindingID: "f-good-2", RuleID: "vectorize-ld", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv"},
		{FindingID: "f-bad-1", RuleID: "drop-smem", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv"},
		{FindingID: "f-bad-2", RuleID: "drop-smem", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv"},
		{FindingID: "f-new-1", RuleID: "new-rule", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv"},
	}
	outcomes := []tracedb.AdviseOutcomeRow{
		// vectorize-ld: 8 helped, 2 no_effect, 1 invalid -> high LCB and positive median gain.
		{FindingID: "f-good-1", RuleID: "vectorize-ld", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv", Verdict: "helped", Gain: 0.10},
		{FindingID: "f-good-1", RuleID: "vectorize-ld", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv", Verdict: "helped", Gain: 0.14},
		{FindingID: "f-good-1", RuleID: "vectorize-ld", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv", Verdict: "helped", Gain: 0.12},
		{FindingID: "f-good-1", RuleID: "vectorize-ld", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv", Verdict: "helped", Gain: 0.11},
		{FindingID: "f-good-1", RuleID: "vectorize-ld", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv", Verdict: "helped", Gain: 0.13},
		{FindingID: "f-good-2", RuleID: "vectorize-ld", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv", Verdict: "helped", Gain: 0.09},
		{FindingID: "f-good-2", RuleID: "vectorize-ld", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv", Verdict: "helped", Gain: 0.15},
		{FindingID: "f-good-2", RuleID: "vectorize-ld", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv", Verdict: "helped", Gain: 0.16},
		{FindingID: "f-good-2", RuleID: "vectorize-ld", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv", Verdict: "no_effect", Gain: 0.00},
		{FindingID: "f-good-2", RuleID: "vectorize-ld", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv", Verdict: "no_effect", Gain: 0.00},
		{FindingID: "f-good-2", RuleID: "vectorize-ld", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv", Verdict: "invalid", Gain: 0.99},

		// drop-smem: 2 hurt, 1 no_effect -> 66% hurt rate, negative median gain.
		{FindingID: "f-bad-1", RuleID: "drop-smem", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv", Verdict: "hurt", Gain: -0.05},
		{FindingID: "f-bad-1", RuleID: "drop-smem", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv", Verdict: "hurt", Gain: -0.03},
		{FindingID: "f-bad-2", RuleID: "drop-smem", RuleVersion: "v1", Device: "sm_121a", KernelClass: "gemv", Verdict: "no_effect", Gain: 0.00},
	}
	feedback := []tracedb.AdviseFeedbackRow{
		{FeedbackID: "fb-1", FindingID: "f-bad-1", RuleID: "drop-smem", Kind: "correction", EvidenceRef: "loses coalescing"},
		{FeedbackID: "fb-2", FindingID: "f-bad-2", RuleID: "drop-smem", Kind: "correction", EvidenceRef: "repro rcpt-9"},
		{FeedbackID: "fb-3", RuleID: "tma-prefetch", Kind: "suggestion", Note: "suggest TMA async copy for large tiles"},
	}

	stats := tracedb.ComputeRuleStats(findings, outcomes, feedback)
	if len(stats) != 3 {
		t.Fatalf("got %d stats groups, want 3", len(stats))
	}

	byRule := make(map[string]tracedb.AdviseRuleStats)
	for _, s := range stats {
		byRule[s.RuleID] = s
	}

	good := byRule["vectorize-ld"]
	if good.Surfaced != 2 || good.Acted != 11 || good.Helped != 8 || good.NoEffect != 2 || good.Invalid != 1 {
		t.Fatalf("unexpected vectorize-ld counts: %+v", good)
	}
	// Median of [0, 0, 0.09, 0.10, 0.11, 0.12, 0.13, 0.14, 0.15, 0.16] = 0.115
	if math.Abs(good.MedianVerifiedGain-0.115) > 1e-9 {
		t.Errorf("vectorize-ld MedianVerifiedGain = %v, want 0.115", good.MedianVerifiedGain)
	}
	if good.HelpLCB <= 0.45 || good.HelpLCB >= 0.80 {
		t.Errorf("vectorize-ld HelpLCB = %v, want in (0.45, 0.80)", good.HelpLCB)
	}
	if good.ExpectedGain <= 0 {
		t.Errorf("vectorize-ld ExpectedGain = %v, want > 0", good.ExpectedGain)
	}

	newRule := byRule["new-rule"]
	if newRule.HelpLCB != tracedb.NewRulePriorLCB {
		t.Errorf("new-rule HelpLCB = %v, want exploration prior %v", newRule.HelpLCB, tracedb.NewRulePriorLCB)
	}

	bad := byRule["drop-smem"]
	if bad.Corrections != 2 || bad.Hurt != 2 || bad.HelpLCB != 0 || bad.ExpectedGain >= 0 {
		t.Errorf("unexpected drop-smem stats: %+v", bad)
	}

	queue := tracedb.BuildReviewQueue(stats, feedback)
	if len(queue) != 3 {
		t.Fatalf("review queue len = %d, want 3: %+v", len(queue), queue)
	}
	if queue[0].Kind != "high_hurt" || queue[0].RuleID != "drop-smem" {
		t.Errorf("queue[0] = %+v, want high_hurt for drop-smem", queue[0])
	}
	if queue[1].Kind != "high_correction" || queue[1].RuleID != "drop-smem" {
		t.Errorf("queue[1] = %+v, want high_correction for drop-smem", queue[1])
	}
	if queue[2].Kind != "suggestion" || queue[2].FeedbackID != "fb-3" {
		t.Errorf("queue[2] = %+v, want suggestion fb-3", queue[2])
	}
}
