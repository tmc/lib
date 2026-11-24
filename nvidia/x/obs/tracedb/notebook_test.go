package tracedb_test

import (
	"context"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/tracedb"
)

type fakeReplayRunner struct {
	resets    []tracedb.BaseEnv
	applied   []int
	override  map[int]tracedb.AttemptResult
}

func (r *fakeReplayRunner) ResetBase(_ context.Context, base tracedb.BaseEnv) error {
	r.resets = append(r.resets, base)
	return nil
}

func (r *fakeReplayRunner) ApplyAndCheck(_ context.Context, att tracedb.NotebookAttempt) (tracedb.AttemptResult, error) {
	r.applied = append(r.applied, att.Number)
	if res, ok := r.override[att.Number]; ok {
		return res, nil
	}
	return att.Result, nil
}

func TestNotebookRoundTripAndImmutability(t *testing.T) {
	meta := tracedb.SessionMeta{
		SessionID: "sess-001",
		RunID:     "run-42",
		Actor:     "opt-agent",
		Goal:      "reduce decode attention latency by 10%",
		Base: tracedb.BaseEnv{
			Commit:      "959d31d53b",
			ImageDigest: "sha256:deadbeef",
			Profile:     "profiles/de/deadbeef.pb.gz",
			CUDACompat:  "12.8",
		},
		Tier: "steady",
	}
	nb := tracedb.NewNotebook(meta)

	h1, err := nb.AddHypothesis(tracedb.HypothesisEntry{
		Claim:      "Vectorizing global loads cuts memory stall cycles",
		Prediction: "decode_attn drops from 1.20ms to 1.05ms",
		Falsifier:  "no reduction in l1tex stall cycles",
		Status:     "open",
	})
	if err != nil || h1 != "H1" {
		t.Fatalf("AddHypothesis = (%q, %v), want (H1, nil)", h1, err)
	}

	// Attempt 1: patch.diff
	a1, err := nb.BeginAttempt(
		"Use float4 vectorized load in decode_attn",
		"--- a/attn.cu\n+++ b/attn.cu\n@@ -1 +1 @@\n-float v = x[i];\n+float4 v = reinterpret_cast<float4*>(x)[i];",
		"",
	)
	if err != nil || a1 != 1 {
		t.Fatalf("BeginAttempt 1 = (%d, %v), want (1, nil)", a1, err)
	}

	// Starting attempt 2 before ending attempt 1 must fail.
	if _, err := nb.BeginAttempt("retry", "diff", ""); err == nil {
		t.Fatalf("BeginAttempt allowed overlapping open attempt")
	}

	// End attempt 1 with ANSI/control chars and oversized log to verify sanitization & capping.
	hugeLog := "\x1b[31mcompile ok\x1b[0m\x00\n" + strings.Repeat("A", tracedb.MaxNotebookLogBytes+1024)
	res1 := tracedb.AttemptResult{
		GenerationID:    "gen-1",
		Status:          "ok",
		ParityMatched:   true,
		ParityAttempted: true,
		Timings:         map[string]float64{"decode_ms": 1.04},
		Stages:          map[string]int64{"compile_ns": 500000, "bench_ns": 1200000},
		ReceiptID:       "rcpt-001",
		ActsOn:          []string{"H1", "f-vec-1"},
		Outcomes: []tracedb.AttemptOutcome{{
			FindingID:    "f-vec-1",
			RuleID:       "vectorize-ld",
			Outcome:      "helped",
			VerifiedGain: 0.133,
		}},
	}
	profs1 := []tracedb.ProfileRef{{
		Ref:    "profiles/ab/abcdef0123456789.pb.gz",
		SHA256: "abcdef0123456789",
		Bytes:  4096,
	}}
	if err := nb.EndAttempt(a1, res1, "decode_attn: 1.04ms (-13.3%)", profs1, hugeLog); err != nil {
		t.Fatalf("EndAttempt 1: %v", err)
	}

	// Rewriting attempt 1 must fail (immutable).
	if err := nb.EndAttempt(a1, res1, "overwrite", profs1, "log"); err == nil {
		t.Fatalf("EndAttempt allowed rewriting finalized attempt 1")
	}

	// UpdateHypothesis appends a revision without modifying rev 1.
	if err := nb.UpdateHypothesis(h1, tracedb.HypothesisEntry{
		Evidence: []string{"001"},
		Verdict:  "Confirmed: -13.3% wall time with parity match",
		Status:   "supported",
	}); err != nil {
		t.Fatalf("UpdateHypothesis: %v", err)
	}
	if len(nb.Hypotheses) != 2 || nb.Hypotheses[0].Status != "open" || nb.Hypotheses[1].Revision != 2 || nb.Hypotheses[1].Status != "supported" {
		t.Fatalf("hypotheses not append-only: %+v", nb.Hypotheses)
	}

	// Attempt 2: source.cu with test_failed.
	a2, err := nb.BeginAttempt("Try unrolling inner loop", "", "__global__ void decode_attn() {}")
	if err != nil || a2 != 2 {
		t.Fatalf("BeginAttempt 2 = (%d, %v), want (2, nil)", a2, err)
	}
	res2 := tracedb.AttemptResult{
		GenerationID:    "gen-2",
		Status:          "test_failed",
		ParityMatched:   false,
		ParityAttempted: true,
		ReceiptID:       "rcpt-002",
	}
	if err := nb.EndAttempt(a2, res2, "parity mismatch on tile 3", nil, "FAIL: max_err=0.5"); err != nil {
		t.Fatalf("EndAttempt 2: %v", err)
	}

	// Feedback validation and append.
	if err := nb.AddFeedback(tracedb.AdviseFeedbackRow{Kind: "correction"}); err == nil {
		t.Fatalf("AddFeedback accepted correction without evidence")
	}
	if err := nb.AddFeedback(tracedb.AdviseFeedbackRow{
		FeedbackID: "fb-1",
		FindingID:  "f-vec-1",
		RuleID:     "vectorize-ld",
		Kind:       "suggestion",
		Note:       "also check float4 alignment",
		Actor:      "opt-agent",
	}); err != nil {
		t.Fatalf("AddFeedback: %v", err)
	}
	nb.Conclude("Kept attempt 001 (+13.3% speedup); reverted attempt 002 due to parity failure.")

	raw, err := nb.ExportTxtar()
	if err != nil {
		t.Fatalf("ExportTxtar: %v", err)
	}
	txt := string(raw)
	for _, wantSection := range []string{
		"-- session.json --",
		"-- hypotheses.md --",
		"-- attempts/001/intent.md --",
		"-- attempts/001/patch.diff --",
		"-- attempts/001/result.json --",
		"-- attempts/001/profile-summary.txt --",
		"-- attempts/001/profiles.json --",
		"-- attempts/001/log.txt --",
		"-- attempts/002/source.cu --",
		"-- feedback.jsonl --",
		"-- conclusion.md --",
	} {
		if !strings.Contains(txt, wantSection) {
			t.Errorf("ExportTxtar missing section %q", wantSection)
		}
	}
	if strings.Contains(txt, "\x1b[31m") || strings.Contains(txt, "\x00") {
		t.Errorf("ExportTxtar log was not sanitized")
	}

	parsed, err := tracedb.ParseTxtar(raw)
	if err != nil {
		t.Fatalf("ParseTxtar: %v", err)
	}
	if !reflect.DeepEqual(parsed.Meta, nb.Meta) {
		t.Errorf("Meta mismatch:\ngot  %+v\nwant %+v", parsed.Meta, nb.Meta)
	}
	if !reflect.DeepEqual(parsed.Hypotheses, nb.Hypotheses) {
		t.Errorf("Hypotheses mismatch:\ngot  %+v\nwant %+v", parsed.Hypotheses, nb.Hypotheses)
	}
	if len(parsed.Attempts) != 2 {
		t.Fatalf("parsed %d attempts, want 2", len(parsed.Attempts))
	}
	if len(parsed.Attempts[0].Log) > tracedb.MaxNotebookLogBytes {
		t.Errorf("attempt 1 log length %d exceeds cap %d", len(parsed.Attempts[0].Log), tracedb.MaxNotebookLogBytes)
	}
	if !reflect.DeepEqual(parsed.Attempts[0].Result, nb.Attempts[0].Result) {
		t.Errorf("attempt 1 result mismatch:\ngot  %+v\nwant %+v", parsed.Attempts[0].Result, nb.Attempts[0].Result)
	}
	if !reflect.DeepEqual(parsed.Feedback, nb.Feedback) {
		t.Errorf("Feedback mismatch:\ngot  %+v\nwant %+v", parsed.Feedback, nb.Feedback)
	}
	if parsed.Conclusion != nb.Conclusion {
		t.Errorf("Conclusion = %q, want %q", parsed.Conclusion, nb.Conclusion)
	}

	// Replay: exact match case.
	runner := &fakeReplayRunner{}
	rep, err := tracedb.Replay(context.Background(), raw, runner)
	if err != nil {
		t.Fatalf("Replay: %v", err)
	}
	if !rep.Matched || len(rep.Attempts) != 2 {
		t.Fatalf("Replay matched=%v attempts=%d, want true, 2", rep.Matched, len(rep.Attempts))
	}
	if len(runner.resets) != 2 || !reflect.DeepEqual(runner.applied, []int{1, 2}) {
		t.Errorf("Replay resets=%d applied=%v, want 2 and [1 2]", len(runner.resets), runner.applied)
	}

	// Replay: divergence detection case.
	driftRunner := &fakeReplayRunner{
		override: map[int]tracedb.AttemptResult{
			1: {Status: "test_failed", ParityAttempted: true, ParityMatched: false},
		},
	}
	driftRep, err := tracedb.Replay(context.Background(), raw, driftRunner)
	if err != nil {
		t.Fatalf("Replay drift: %v", err)
	}
	if driftRep.Matched || driftRep.Attempts[0].Matched || driftRep.Attempts[0].Diff == "" {
		t.Errorf("expected replay divergence on attempt 1, got %+v", driftRep)
	}
}
