package advisefeedback_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"reflect"
	"strings"
	"sync"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/advisefeedback"
)

const (
	testRuleAlloc  = "synth.alloc_staging"
	testRuleLaunch = "synth.launch_graph"
	testRuleMem    = "synth.mem_coalesce"
	testRuleSync   = "synth.sync_barrier"
	testRuleRouter = "synth.router_cast"
)

func syntheticRuleCatalog() []advisefeedback.RuleDefinition {
	return []advisefeedback.RuleDefinition{
		{
			RuleID:          testRuleAlloc,
			Version:         "v1",
			KernelClass:     "alloc",
			DefaultSeverity: "high",
			Title:           "Synthetic staging copy rule",
			Remedy:          "Reuse persistent device arena",
			Thresholds:      map[string]float64{"staging_count": 1},
		},
		{
			RuleID:          testRuleLaunch,
			Version:         "v1",
			KernelClass:     "launch",
			DefaultSeverity: "high",
			Title:           "Synthetic eager launch rule",
			Remedy:          "Capture steady-state step in graph",
			Thresholds:      map[string]float64{"eager_ratio": 0.15},
		},
		{
			RuleID:          testRuleMem,
			Version:         "v1",
			KernelClass:     "memory",
			DefaultSeverity: "warn",
			Title:           "Synthetic uncoalesced memory rule",
			Remedy:          "Vectorize 16-byte aligned loads",
			Thresholds:      map[string]float64{"unmatched_ops": 1, "p50_ms": 5.0},
		},
		{
			RuleID:          testRuleSync,
			Version:         "v1",
			KernelClass:     "sync",
			DefaultSeverity: "warn",
			Title:           "Synthetic barrier stall rule",
			Remedy:          "Defer barrier past prologue loads",
			Thresholds:      map[string]float64{"p50_ms": 12.0},
		},
		{
			RuleID:          testRuleRouter,
			Version:         "v1",
			KernelClass:     "router",
			DefaultSeverity: "warn",
			Title:           "Synthetic precision cast rule",
			Remedy:          "Keep logits in FP32 through softmax",
			Thresholds:      map[string]float64{"p50_ms": 8.0},
		},
	}
}

// memorySink records rows ingested by advisefeedback.Store for unit tests.
type memorySink struct {
	mu     sync.Mutex
	tables map[string][]map[string]any
	err    error
}

func newMemorySink() *memorySink {
	return &memorySink{tables: make(map[string][]map[string]any)}
}

func (m *memorySink) IngestRows(_ context.Context, table string, rows []map[string]any) error {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.err != nil {
		return m.err
	}
	for _, r := range rows {
		cp := make(map[string]any, len(r))
		for k, v := range r {
			cp[k] = v
		}
		m.tables[table] = append(m.tables[table], cp)
	}
	return nil
}

func (m *memorySink) count(table string) int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.tables[table])
}

func (m *memorySink) rows(table string) []map[string]any {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]map[string]any, len(m.tables[table]))
	copy(out, m.tables[table])
	return out
}

func TestDeterministicFindingIDAndGenericStore(t *testing.T) {
	id1 := advisefeedback.ComputeFindingID(testRuleAlloc, "synthetic_decode_step", "decode.go:42", "sha256:synth001")
	id2 := advisefeedback.ComputeFindingID(testRuleAlloc, "synthetic_decode_step", "decode.go:42", "sha256:synth001")
	id3 := advisefeedback.ComputeFindingID(testRuleAlloc, "synthetic_decode_step", "decode.go:43", "sha256:synth001")

	if len(id1) != 16 {
		t.Fatalf("finding_id len = %d, want 16 (%q)", len(id1), id1)
	}
	if id1 != id2 {
		t.Fatalf("finding_id not deterministic: %q != %q", id1, id2)
	}
	if id1 == id3 {
		t.Fatalf("different source_loc collided on finding_id %q", id1)
	}

	idCompat := advisefeedback.ComputeFindingIDForModel(testRuleAlloc, "", "synthetic_decode_step", "decode.go:42", "sha256:synth001")
	idModelA := advisefeedback.ComputeFindingIDForModel(testRuleAlloc, "synthetic_model_a", "synthetic_decode_step", "decode.go:42", "sha256:synth001")
	idModelB := advisefeedback.ComputeFindingIDForModel(testRuleAlloc, "synthetic_model_b", "synthetic_decode_step", "decode.go:42", "sha256:synth001")
	if idCompat != id1 {
		t.Fatalf("empty model finding_id = %q, want backward-compatible %q", idCompat, id1)
	}
	if idModelA == id1 || idModelA == idModelB {
		t.Fatalf("model-keyed finding_ids collided: noModel=%q modelA=%q modelB=%q", id1, idModelA, idModelB)
	}

	// Store starts with zero hardcoded rules unless registered via WithRules.
	emptyStore := advisefeedback.NewStore(nil)
	if got := len(emptyStore.Rules()); got != 0 {
		t.Fatalf("default store Rules() len = %d, want 0 (no hardcoded rules)", got)
	}

	sink := newMemorySink()
	store := advisefeedback.NewStore(sink, advisefeedback.WithRules(syntheticRuleCatalog()...))
	if got := len(store.Rules()); got != 5 {
		t.Fatalf("registered Rules() len = %d, want 5", got)
	}

	ctx := context.Background()
	f, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID:        testRuleAlloc,
		Model:         "synthetic_model_a",
		Device:        "gpu_arch_a",
		Kernel:        "synthetic_decode_step",
		SourceLoc:     "decode.go:42",
		CaptureDigest: "sha256:synth001",
		Summary:       "synthetic finding",
		Metrics:       map[string]float64{"staging_count": 3},
		Thresholds:    map[string]float64{"staging_count": 1},
	})
	if err != nil {
		t.Fatalf("SurfaceFinding: %v", err)
	}
	if f.FindingID != idModelA || f.RuleVersion != "v1" || f.KernelClass != "alloc" || f.Severity != "high" {
		t.Fatalf("unexpected surfaced finding defaults: %+v", f)
	}
	got, ok := store.GetFinding(f.FindingID)
	if !ok || got.FindingID != f.FindingID {
		t.Fatalf("GetFinding(%s) = (%+v, %v)", f.FindingID, got, ok)
	}
	if sink.count(advisefeedback.TableFindings) != 1 {
		t.Fatalf("sink findings count = %d, want 1", sink.count(advisefeedback.TableFindings))
	}
}

func TestClassifyVerdictBoundaries(t *testing.T) {
	tests := []struct {
		name          string
		parityPassed  bool
		compileFailed bool
		gain          float64
		noise         float64
		want          advisefeedback.Verdict
	}{
		{"compile_fail", true, true, 0.10, 0.02, advisefeedback.VerdictInvalid},
		{"parity_fail", false, false, 0.10, 0.02, advisefeedback.VerdictInvalid},
		{"helped_exact_boundary", true, false, 0.02, 0.02, advisefeedback.VerdictHelped},
		{"helped_default_noise", true, false, 0.025, 0, advisefeedback.VerdictHelped},
		{"no_effect_positive", true, false, 0.019, 0.02, advisefeedback.VerdictNoEffect},
		{"no_effect_negative", true, false, -0.019, 0.02, advisefeedback.VerdictNoEffect},
		{"hurt_exact_boundary", true, false, -0.02, 0.02, advisefeedback.VerdictHurt},
		{"custom_noise_threshold", true, false, 0.025, 0.03, advisefeedback.VerdictNoEffect},
		{"nan_gain", true, false, math.NaN(), 0.02, advisefeedback.VerdictInvalid},
		{"pos_inf_gain", true, false, math.Inf(1), 0.02, advisefeedback.VerdictInvalid},
		{"neg_inf_gain", true, false, math.Inf(-1), 0.02, advisefeedback.VerdictInvalid},
		{"nan_noise", true, false, 0.05, math.NaN(), advisefeedback.VerdictInvalid},
		{"pos_inf_noise", true, false, 0.05, math.Inf(1), advisefeedback.VerdictInvalid},
		{"neg_inf_noise", true, false, 0.05, math.Inf(-1), advisefeedback.VerdictInvalid},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := advisefeedback.ClassifyVerdict(tc.parityPassed, tc.compileFailed, tc.gain, tc.noise); got != tc.want {
				t.Fatalf("ClassifyVerdict = %s, want %s", got, tc.want)
			}
		})
	}
}

func TestScorerOnlyGuardAndVerdicts(t *testing.T) {
	sink := newMemorySink()
	store := advisefeedback.NewStore(sink, advisefeedback.WithRules(syntheticRuleCatalog()...))
	ctx := context.Background()

	f, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID:        testRuleAlloc,
		Device:        "gpu_arch_a",
		Kernel:        "synthetic_decode_step",
		SourceLoc:     "decode.go:101",
		CaptureDigest: "cap-synth-01",
		GenerationID:  10,
		Summary:       "staging memcpy in hot loop",
		Metrics:       map[string]float64{"staging_count": 3},
		Thresholds:    map[string]float64{"staging_count": 1},
	})
	if err != nil {
		t.Fatalf("SurfaceFinding: %v", err)
	}

	// Reject self-reported outcome.
	if _, err := store.RecordScorerOutcome(ctx, f.FindingID, advisefeedback.ScorerContext{
		ScorerUID:    "scorer-uid-999",
		WorkerUID:    "worker-uid-100",
		SelfReported: true,
		ReceiptID:    "rcpt-1",
		ParityPassed: true,
		Gain:         0.08,
	}); !errors.Is(err, advisefeedback.ErrSelfReportForbidden) {
		t.Fatalf("self-reported outcome err = %v, want ErrSelfReportForbidden", err)
	}

	// Reject worker-UID attribution (scorer_uid == worker_uid).
	if _, err := store.RecordScorerOutcome(ctx, f.FindingID, advisefeedback.ScorerContext{
		ScorerUID:    "worker-uid-100",
		WorkerUID:    "worker-uid-100",
		ReceiptID:    "rcpt-1",
		ParityPassed: true,
		Gain:         0.08,
	}); !errors.Is(err, advisefeedback.ErrWorkerUIDForbidden) {
		t.Fatalf("same UID outcome err = %v, want ErrWorkerUIDForbidden", err)
	}

	// Reject empty scorer_uid or worker_uid.
	if _, err := store.RecordScorerOutcome(ctx, f.FindingID, advisefeedback.ScorerContext{
		ScorerUID:    "",
		WorkerUID:    "worker-uid-100",
		ReceiptID:    "rcpt-1",
		ParityPassed: true,
		Gain:         0.08,
	}); !errors.Is(err, advisefeedback.ErrWorkerUIDForbidden) {
		t.Fatalf("empty scorer_uid err = %v, want ErrWorkerUIDForbidden", err)
	}

	// Reject actor matching worker_uid.
	if _, err := store.RecordScorerOutcome(ctx, f.FindingID, advisefeedback.ScorerContext{
		ScorerUID:    "scorer-uid-999",
		WorkerUID:    "worker-uid-100",
		Actor:        "worker-uid-100",
		ReceiptID:    "rcpt-1",
		ParityPassed: true,
		Gain:         0.08,
	}); !errors.Is(err, advisefeedback.ErrSelfReportForbidden) {
		t.Fatalf("worker actor outcome err = %v, want ErrSelfReportForbidden", err)
	}

	// Reject missing receipt_id.
	if _, err := store.RecordScorerOutcome(ctx, f.FindingID, advisefeedback.ScorerContext{
		ScorerUID:    "scorer-uid-999",
		WorkerUID:    "worker-uid-100",
		ParityPassed: true,
		Gain:         0.08,
	}); !errors.Is(err, advisefeedback.ErrMissingReceipt) {
		t.Fatalf("missing receipt err = %v, want ErrMissingReceipt", err)
	}

	// Reject unknown finding_id.
	if _, err := store.RecordScorerOutcome(ctx, "deadbeef00000000", advisefeedback.ScorerContext{
		ScorerUID:    "scorer-uid-999",
		WorkerUID:    "worker-uid-100",
		ReceiptID:    "rcpt-1",
		ParityPassed: true,
		Gain:         0.08,
	}); !errors.Is(err, advisefeedback.ErrFindingNotFound) {
		t.Fatalf("unknown finding err = %v, want ErrFindingNotFound", err)
	}

	// Record all 4 trusted scorer verdicts: helped, no_effect, hurt, invalid.
	verdictCases := []struct {
		name     string
		sc       advisefeedback.ScorerContext
		wantVerd advisefeedback.Verdict
	}{
		{
			name: "helped",
			sc: advisefeedback.ScorerContext{
				ScorerUID: "scorer-999", WorkerUID: "worker-100",
				SessionID: "sess-1", AttemptID: "att-1", GenerationID: 11, ReceiptID: "rcpt-11",
				ParityPassed: true, Gain: 0.062,
			},
			wantVerd: advisefeedback.VerdictHelped,
		},
		{
			name: "no_effect",
			sc: advisefeedback.ScorerContext{
				ScorerUID: "scorer-999", WorkerUID: "worker-100",
				SessionID: "sess-1", AttemptID: "att-2", GenerationID: 12, ReceiptID: "rcpt-12",
				ParityPassed: true, Gain: 0.004,
			},
			wantVerd: advisefeedback.VerdictNoEffect,
		},
		{
			name: "hurt",
			sc: advisefeedback.ScorerContext{
				ScorerUID: "scorer-999", WorkerUID: "worker-100",
				SessionID: "sess-1", AttemptID: "att-3", GenerationID: 13, ReceiptID: "rcpt-13",
				ParityPassed: true, Gain: -0.041,
			},
			wantVerd: advisefeedback.VerdictHurt,
		},
		{
			name: "invalid_parity_fail",
			sc: advisefeedback.ScorerContext{
				ScorerUID: "scorer-999", WorkerUID: "worker-100",
				SessionID: "sess-1", AttemptID: "att-4", GenerationID: 14, ReceiptID: "rcpt-14",
				ParityPassed: false, Gain: 0.12,
			},
			wantVerd: advisefeedback.VerdictInvalid,
		},
	}

	for _, tc := range verdictCases {
		out, err := store.RecordScorerOutcome(ctx, f.FindingID, tc.sc)
		if err != nil {
			t.Fatalf("%s: RecordScorerOutcome: %v", tc.name, err)
		}
		if out.Verdict != tc.wantVerd {
			t.Fatalf("%s: verdict = %s, want %s", tc.name, out.Verdict, tc.wantVerd)
		}
	}

	stats := store.Stats(testRuleAlloc, "gpu_arch_a")
	if len(stats) != 1 {
		t.Fatalf("expected 1 rule stats bucket, got %d", len(stats))
	}
	st := stats[0]
	if st.ActedOn != 4 || st.Evaluated != 3 || st.Helped != 1 || st.NoEffect != 1 || st.Hurt != 1 || st.Invalid != 1 {
		t.Fatalf("unexpected outcome counts: %+v", st)
	}
	if st.MedianVerifiedGain != 0.062 {
		t.Fatalf("MedianVerifiedGain = %v, want 0.062", st.MedianVerifiedGain)
	}
	if math.Abs(st.WilsonLCB-advisefeedback.WilsonLCB(1, 3)) > 1e-9 {
		t.Fatalf("WilsonLCB = %v, want WilsonLCB(1, 3) = %v", st.WilsonLCB, advisefeedback.WilsonLCB(1, 3))
	}
	if !strings.Contains(st.TrackRecord, "helped 1/3 on gpu_arch_a, median -6.2%") {
		t.Fatalf("unexpected TrackRecord: %q", st.TrackRecord)
	}
	if got := sink.count(advisefeedback.TableOutcomes); got != 4 {
		t.Fatalf("sink outcomes count = %d, want 4", got)
	}
	// Verify sink uses unified "gain" column name (not "gain_pct").
	outcomeRows := sink.rows(advisefeedback.TableOutcomes)
	if v, ok := outcomeRows[0]["gain"]; !ok || v != 0.062 {
		t.Fatalf("sink outcome row gain = (%v, %v), want (0.062, true)", v, ok)
	}
	if _, hasOld := outcomeRows[0]["gain_pct"]; hasOld {
		t.Fatalf("sink outcome row still contains deprecated gain_pct column")
	}
}

func TestFeedbackEvidenceGateReviewQueueWilsonRankingAndJSONLExport(t *testing.T) {
	sink := newMemorySink()
	store := advisefeedback.NewStore(sink, advisefeedback.WithRules(syntheticRuleCatalog()...))
	ctx := context.Background()

	rulesBefore := store.Rules()

	// Surface 4 synthetic findings across rules on gpu_arch_a:
	// 1. Proven strong rule (7/11 helped, median +0.062 -> latency delta -6.2%)
	fProven, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: testRuleAlloc, Device: "gpu_arch_a", Kernel: "synthetic_kernel_a",
		SourceLoc: "decode.cu:12", CaptureDigest: "cap-synth-rank", GenerationID: 20,
		Summary: "Remove staging memcpy", Metrics: map[string]float64{"staging_count": 2},
	})
	if err != nil {
		t.Fatalf("surface fProven: %v", err)
	}

	// 2. Small-sample lucky rule (1/1 helped = 100% raw rate, tiny n -> Wilson LCB penalizes vs proven)
	fLucky, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: testRuleLaunch, Device: "gpu_arch_a", Kernel: "synthetic_kernel_a",
		SourceLoc: "graph.cu:20", CaptureDigest: "cap-synth-rank", GenerationID: 20,
		Summary: "Capture CUDA Graph", Metrics: map[string]float64{"eager_ratio": 0.4},
	})
	if err != nil {
		t.Fatalf("surface fLucky: %v", err)
	}

	// 3. Brand-new rule (0/0 evaluated -> Bayesian exploration prior prevents starvation vs failed rule)
	fNew, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: testRuleRouter, Device: "gpu_arch_a", Kernel: "synthetic_kernel_a",
		SourceLoc: "router.cu:55", CaptureDigest: "cap-synth-rank", GenerationID: 20,
		Summary: "Defer BF16 router cast", Metrics: map[string]float64{"p50_ms": 9.1},
	})
	if err != nil {
		t.Fatalf("surface fNew: %v", err)
	}

	// 4. Harmful rule (0/4 helped, 3/4 hurt -> FlaggedForReview + RankScore == 0)
	fBad, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: testRuleSync, Device: "gpu_arch_a", Kernel: "synthetic_kernel_a",
		SourceLoc: "pdl.cu:80", CaptureDigest: "cap-synth-rank", GenerationID: 20,
		Summary: "Aggressive barrier", Metrics: map[string]float64{"p50_ms": 14.0},
	})
	if err != nil {
		t.Fatalf("surface fBad: %v", err)
	}

	// Record 7/11 helped for fProven with median +0.062 (6.2% speedup).
	provenGains := []float64{0.050, 0.055, 0.060, 0.062, 0.065, 0.070, 0.080, 0.005, -0.002, 0.0, 0.003}
	for i, g := range provenGains {
		if _, err := store.RecordScorerOutcome(ctx, fProven.FindingID, advisefeedback.ScorerContext{
			ScorerUID: "scorer-1", WorkerUID: "worker-1",
			SessionID: "sess-rank", AttemptID: "att-p", GenerationID: int64(100 + i),
			ReceiptID: fmt.Sprintf("rcpt-proven-%02d", i), ParityPassed: true, Gain: g,
		}); err != nil {
			t.Fatalf("proven outcome %d: %v", i, err)
		}
	}

	// Record 1/1 helped for fLucky (+0.062 same gain, tiny sample).
	if _, err := store.RecordScorerOutcome(ctx, fLucky.FindingID, advisefeedback.ScorerContext{
		ScorerUID: "scorer-1", WorkerUID: "worker-1",
		SessionID: "sess-rank", AttemptID: "att-l", GenerationID: 201,
		ReceiptID: "rcpt-lucky-1", ParityPassed: true, Gain: 0.062,
	}); err != nil {
		t.Fatalf("lucky outcome: %v", err)
	}

	// Record 3/4 hurt + 1/4 no_effect for fBad -> triggers FlaggedForReview.
	for i, g := range []float64{-0.032, -0.045, -0.051, -0.002} {
		if _, err := store.RecordScorerOutcome(ctx, fBad.FindingID, advisefeedback.ScorerContext{
			ScorerUID: "scorer-1", WorkerUID: "worker-1",
			SessionID: "sess-rank", AttemptID: "att-b", GenerationID: int64(300 + i),
			ReceiptID: fmt.Sprintf("rcpt-bad-%02d", i), ParityPassed: true, Gain: g,
		}); err != nil {
			t.Fatalf("bad outcome %d: %v", i, err)
		}
	}

	// Wilson LCB anti-gaming property: 7/11 (63.6% raw) > 1/1 (100% raw).
	lcb7of11 := advisefeedback.WilsonLCB(7, 11)
	lcb1of1 := advisefeedback.WilsonLCB(1, 1)
	if lcb7of11 <= lcb1of1 {
		t.Fatalf("expected WilsonLCB(7,11)=%.4f > WilsonLCB(1,1)=%.4f", lcb7of11, lcb1of1)
	}
	if advisefeedback.WilsonLCB(0, 0) != 0 || advisefeedback.WilsonLCB(0, 5) != 0 || advisefeedback.WilsonLCB(-1, 5) != 0 {
		t.Fatalf("expected WilsonLCB zero edge cases to return 0")
	}

	// Explicit feedback validation tests:
	if _, err := store.RecordFeedback(ctx, advisefeedback.FeedbackInput{
		FindingID: fBad.FindingID, Kind: "unknown_kind", Note: "bad kind",
	}); !errors.Is(err, advisefeedback.ErrInvalidFeedbackKind) {
		t.Fatalf("invalid kind err = %v, want ErrInvalidFeedbackKind", err)
	}
	if _, err := store.RecordFeedback(ctx, advisefeedback.FeedbackInput{
		FindingID: fBad.FindingID, Kind: advisefeedback.FeedbackConfusing, Note: "   ",
	}); !errors.Is(err, advisefeedback.ErrMissingNote) {
		t.Fatalf("missing note err = %v, want ErrMissingNote", err)
	}
	if _, err := store.RecordFeedback(ctx, advisefeedback.FeedbackInput{
		FindingID: fBad.FindingID, Kind: advisefeedback.FeedbackCorrection,
		Note: "Wrong bound class", Actor: "agent-7", SessionID: "sess-rank", ReceiptID: "rcpt-fb-0",
	}); !errors.Is(err, advisefeedback.ErrEvidenceRequired) {
		t.Fatalf("correction without evidence err = %v, want ErrEvidenceRequired", err)
	}
	if _, err := store.RecordFeedback(ctx, advisefeedback.FeedbackInput{
		RuleID: "memory.candidate_invalid_ev", Kind: advisefeedback.FeedbackSuggestion,
		Note:     "Has invalid evidence kind",
		Evidence: &advisefeedback.Evidence{Kind: "bogus_kind", Ref: "ref-1"},
	}); !errors.Is(err, advisefeedback.ErrInvalidEvidence) {
		t.Fatalf("invalid suggestion evidence err = %v, want ErrInvalidEvidence", err)
	}

	// Accept correction WITH query_hash evidence.
	if _, err := store.RecordFeedback(ctx, advisefeedback.FeedbackInput{
		FindingID: fBad.FindingID,
		Kind:      advisefeedback.FeedbackCorrection,
		Note:      "Verified via SQL that barrier wait is overlapped",
		Evidence:  &advisefeedback.Evidence{Kind: advisefeedback.EvidenceQueryHash, Ref: "sha256:9f86d081884c7d65"},
		Actor:     "agent-7",
		SessionID: "sess-rank",
		ReceiptID: "rcpt-fb-1",
	}); err != nil {
		t.Fatalf("correction with query_hash evidence: %v", err)
	}

	// Accept suggestion with capture evidence -> appears as candidate rule in ReviewQueue.
	if _, err := store.RecordFeedback(ctx, advisefeedback.FeedbackInput{
		RuleID:    "memory.tma_l2_promotion",
		Kind:      advisefeedback.FeedbackSuggestion,
		Note:      "Flag missing TMA L2 128B cache promotion hint",
		Evidence:  &advisefeedback.Evidence{Kind: advisefeedback.EvidenceCapture, Ref: "cap-synth-tma-42"},
		Actor:     "agent-7",
		SessionID: "sess-rank",
		ReceiptID: "rcpt-fb-2",
	}); err != nil {
		t.Fatalf("suggestion feedback: %v", err)
	}

	// Accept suggestion WITHOUT evidence -> recorded, but does NOT enter ReviewQueue as candidate_rule.
	if _, err := store.RecordFeedback(ctx, advisefeedback.FeedbackInput{
		RuleID:    "memory.unverified_idea",
		Kind:      advisefeedback.FeedbackSuggestion,
		Note:      "Idea without attached capture yet",
		Actor:     "agent-7",
		SessionID: "sess-rank",
		ReceiptID: "rcpt-fb-2b",
	}); err != nil {
		t.Fatalf("suggestion without evidence: %v", err)
	}

	// Accept confusing feedback on fNew.
	if _, err := store.RecordFeedback(ctx, advisefeedback.FeedbackInput{
		FindingID: fNew.FindingID,
		Kind:      advisefeedback.FeedbackConfusing,
		Note:      "Source line points to macro expansion rather than callsite",
		Actor:     "agent-7",
		SessionID: "sess-rank",
		ReceiptID: "rcpt-fb-3",
	}); err != nil {
		t.Fatalf("confusing feedback: %v", err)
	}

	// Invariant: feedback MUST NEVER auto-mutate the rule catalog.
	rulesAfter := store.Rules()
	if !reflect.DeepEqual(rulesBefore, rulesAfter) {
		t.Fatalf("rule catalog mutated after feedback: before=%+v after=%+v", rulesBefore, rulesAfter)
	}

	// Verify ranked order: fProven > fLucky > fNew > fBad.
	ranked := store.RankedFindings("cap-synth-rank", 20, "gpu_arch_a")
	if len(ranked) != 4 {
		t.Fatalf("expected 4 ranked findings, got %d", len(ranked))
	}
	if ranked[0].FindingID != fProven.FindingID {
		t.Fatalf("rank[0] = %s (%s, score=%.6f), want fProven %s", ranked[0].RuleID, ranked[0].FindingID, ranked[0].RankScore, fProven.FindingID)
	}
	if ranked[3].FindingID != fBad.FindingID {
		t.Fatalf("rank[3] = %s (score=%.6f), want fBad %s", ranked[3].RuleID, ranked[3].RankScore, fBad.FindingID)
	}
	if ranked[3].RankScore != 0 {
		t.Fatalf("fBad RankScore = %v, want 0 (0 helped with Evaluated >= ExplorationMinActed)", ranked[3].RankScore)
	}
	newIdx, badIdx := -1, -1
	for i, rf := range ranked {
		if rf.FindingID == fNew.FindingID {
			newIdx = i
		}
		if rf.FindingID == fBad.FindingID {
			badIdx = i
		}
	}
	if newIdx >= badIdx || ranked[newIdx].RankScore <= ranked[badIdx].RankScore {
		t.Fatalf("new rule exploration prior failed: fNew(idx=%d, score=%.6f) vs fBad(idx=%d, score=%.6f)",
			newIdx, ranked[newIdx].RankScore, badIdx, ranked[badIdx].RankScore)
	}
	if ranked[0].TrackRecord != "helped 7/11 on gpu_arch_a, median -6.2%" {
		t.Fatalf("ranked[0].TrackRecord = %q", ranked[0].TrackRecord)
	}
	if ranked[badIdx].PendingCorrections != 1 {
		t.Fatalf("fBad PendingCorrections = %d, want 1", ranked[badIdx].PendingCorrections)
	}

	// Verify ReviewQueue flags fBad AND includes evidence-backed candidate rule only.
	queue := store.ReviewQueue()
	var sawFlaggedBad, sawCandidate, sawUnverified bool
	for _, item := range queue {
		if item.Kind == "flagged_rule" && item.RuleID == testRuleSync {
			sawFlaggedBad = true
		}
		if item.Kind == "candidate_rule" && item.RuleID == "memory.tma_l2_promotion" && item.EvidenceCount == 1 {
			sawCandidate = true
		}
		if item.RuleID == "memory.unverified_idea" {
			sawUnverified = true
		}
	}
	if !sawFlaggedBad || !sawCandidate || sawUnverified {
		t.Fatalf("ReviewQueue mismatch: sawFlaggedBad=%v sawCandidate=%v sawUnverified=%v queue=%+v", sawFlaggedBad, sawCandidate, sawUnverified, queue)
	}

	// Verify "advice that worked" view per kernel.
	worked := store.AdviceThatWorked("synthetic_kernel_a", "gpu_arch_a")
	if len(worked) != 2 {
		t.Fatalf("AdviceThatWorked len = %d, want 2, got %+v", len(worked), worked)
	}
	if worked[0].FindingID != fProven.FindingID || worked[0].HelpedCount != 7 || worked[0].EvaluatedCount != 11 || len(worked[0].ReceiptIDs) != 7 {
		t.Fatalf("unexpected top AdviceThatWorked: %+v", worked[0])
	}
	if worked[0].TrackRecord != "helped 7/11 on gpu_arch_a, median -6.2%" {
		t.Fatalf("worked[0].TrackRecord = %q", worked[0].TrackRecord)
	}

	// Verify feedback JSONL export round-trips cleanly.
	jsonl, err := store.ExportFeedbackJSONL()
	if err != nil {
		t.Fatalf("ExportFeedbackJSONL: %v", err)
	}
	lines := strings.Split(strings.TrimSpace(string(jsonl)), "\n")
	if len(lines) != 4 {
		t.Fatalf("expected 4 JSONL feedback lines, got %d", len(lines))
	}
	for i, line := range lines {
		var fb advisefeedback.Feedback
		if err := json.Unmarshal([]byte(line), &fb); err != nil {
			t.Fatalf("JSONL line %d invalid JSON: %v", i, err)
		}
		if fb.FeedbackID == "" || fb.RuleID == "" || fb.Note == "" {
			t.Fatalf("JSONL line %d missing required fields: %+v", i, fb)
		}
	}

	// Verify sink received expected table rows.
	if sink.count(advisefeedback.TableFindings) != 4 {
		t.Fatalf("sink findings = %d, want 4", sink.count(advisefeedback.TableFindings))
	}
	if sink.count(advisefeedback.TableOutcomes) != 16 {
		t.Fatalf("sink outcomes = %d, want 16", sink.count(advisefeedback.TableOutcomes))
	}
	if sink.count(advisefeedback.TableFeedback) != 4 {
		t.Fatalf("sink feedback = %d, want 4", sink.count(advisefeedback.TableFeedback))
	}
}

func TestCorrectionRateFlaggingAndCustomOptions(t *testing.T) {
	store := advisefeedback.NewStore(nil,
		advisefeedback.WithConfig(advisefeedback.StoreConfig{
			MaxCorrectionRate:   0.25,
			MinCorrectionSample: 2,
		}),
		advisefeedback.WithRules(advisefeedback.RuleDefinition{
			RuleID:      "custom.synthetic_rule",
			Version:     "v2",
			KernelClass: "gemm",
			Title:       "Synthetic custom rule",
			Remedy:      "Apply synthetic optimization",
		}),
	)
	ctx := context.Background()

	// Surface 2 findings of the custom rule and attach 1 correction (50% > 25%).
	f1, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: "custom.synthetic_rule", Model: "synthetic_model_c", Device: "gpu_arch_b",
		Kernel: "synthetic_gemm", SourceLoc: "gemm.cu:10", CaptureDigest: "cap-c1",
	})
	if err != nil {
		t.Fatalf("SurfaceFinding 1: %v", err)
	}
	if f1.RuleVersion != "v2" || f1.KernelClass != "gemm" {
		t.Fatalf("custom rule defaults not applied: %+v", f1)
	}
	if _, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: "custom.synthetic_rule", Model: "synthetic_model_c", Device: "gpu_arch_b",
		Kernel: "synthetic_gemm", SourceLoc: "gemm.cu:20", CaptureDigest: "cap-c2",
	}); err != nil {
		t.Fatalf("SurfaceFinding 2: %v", err)
	}

	if _, err := store.RecordFeedback(ctx, advisefeedback.FeedbackInput{
		FindingID: f1.FindingID,
		Kind:      advisefeedback.FeedbackCorrection,
		Note:      "Counter-example shows kernel is compute-bound, not memory-bound",
		Evidence:  &advisefeedback.Evidence{Kind: advisefeedback.EvidenceCounterExampleAttempt, Ref: "att-synth-99"},
		Actor:     "reviewer-1",
	}); err != nil {
		t.Fatalf("RecordFeedback correction: %v", err)
	}

	stats := store.StatsForModel("custom.synthetic_rule", "synthetic_model_c", "gpu_arch_b", "gemm")
	if len(stats) != 1 || !stats[0].FlaggedForReview || stats[0].CorrectionCount != 1 {
		t.Fatalf("expected custom rule flagged for high correction rate, got %+v", stats)
	}
	queue := store.ReviewQueue()
	if len(queue) != 1 || queue[0].Kind != "flagged_rule" || queue[0].RuleID != "custom.synthetic_rule" {
		t.Fatalf("unexpected ReviewQueue for correction rate flag: %+v", queue)
	}
}

func TestPendingVerdictsPreEditGateAndScorerPromotion(t *testing.T) {
	sink := newMemorySink()
	store := advisefeedback.NewStore(sink, advisefeedback.WithRules(syntheticRuleCatalog()...))
	ctx := context.Background()

	f, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID:        testRuleAlloc,
		Model:         "synthetic_moe_a",
		Device:        "gpu_arch_a",
		Kernel:        "synthetic_decode_step",
		KernelClass:   "alloc",
		SourceLoc:     "decode.cu:10",
		CaptureDigest: "cap-synth-m1",
		GenerationID:  50,
		Summary:       "Remove staging memcpy on synthetic_moe_a",
	})
	if err != nil {
		t.Fatalf("SurfaceFinding: %v", err)
	}

	baseStats := store.StatsForModel(testRuleAlloc, "synthetic_moe_a", "gpu_arch_a", "alloc")
	if len(baseStats) != 1 {
		t.Fatalf("expected 1 baseline bucket, got %d", len(baseStats))
	}
	baseRank := baseStats[0].RankScore
	baseLCB := baseStats[0].WilsonLCB

	// Reject pending outcome if acts_on was NOT declared before edit.
	if _, err := store.RecordPendingOutcome(ctx, advisefeedback.PendingOutcomeInput{
		FindingID:          f.FindingID,
		SessionID:          "sess-p1",
		AttemptID:          "001",
		GenerationID:       51,
		ReceiptID:          "rcpt-51",
		Model:              "synthetic_moe_a",
		Device:             "gpu_arch_a",
		KernelClass:        "alloc",
		DeclaredBeforeEdit: false,
	}); !errors.Is(err, advisefeedback.ErrActsOnNotDeclaredBeforeEdit) {
		t.Fatalf("DeclaredBeforeEdit=false err = %v, want ErrActsOnNotDeclaredBeforeEdit", err)
	}

	// Reject pending outcome for unknown finding_id.
	if _, err := store.RecordPendingOutcome(ctx, advisefeedback.PendingOutcomeInput{
		FindingID:          "0000000000000000",
		DeclaredBeforeEdit: true,
	}); !errors.Is(err, advisefeedback.ErrFindingNotFound) {
		t.Fatalf("unknown finding pending err = %v, want ErrFindingNotFound", err)
	}

	// Record 2 pending outcomes declared before edit.
	for i, gen := range []int64{51, 52} {
		out, err := store.RecordPendingOutcome(ctx, advisefeedback.PendingOutcomeInput{
			FindingID:          f.FindingID,
			SessionID:          "sess-p1",
			AttemptID:          fmt.Sprintf("%03d", i+1),
			GenerationID:       gen,
			ReceiptID:          fmt.Sprintf("rcpt-p-%d", i+1),
			Model:              "synthetic_moe_a",
			Device:             "gpu_arch_a",
			KernelClass:        "alloc",
			DeclaredBeforeEdit: true,
		})
		if err != nil {
			t.Fatalf("RecordPendingOutcome %d: %v", i, err)
		}
		if out.Verdict != advisefeedback.VerdictPending || out.Model != "synthetic_moe_a" || out.ScorerUID != "" {
			t.Fatalf("unexpected pending outcome: %+v", out)
		}
	}

	// Pending verdicts MUST NOT affect ActedOn, Evaluated, Helped, NoEffect, Hurt, Invalid, WilsonLCB, RankScore, or AdviceThatWorked.
	pendingStats := store.StatsForModel(testRuleAlloc, "synthetic_moe_a", "gpu_arch_a", "alloc")
	if len(pendingStats) != 1 {
		t.Fatalf("expected 1 bucket, got %d", len(pendingStats))
	}
	st := pendingStats[0]
	if st.PendingCount != 2 {
		t.Fatalf("PendingCount = %d, want 2", st.PendingCount)
	}
	if st.ActedOn != 0 || st.Evaluated != 0 || st.Helped != 0 || st.NoEffect != 0 || st.Hurt != 0 || st.Invalid != 0 {
		t.Fatalf("pending verdicts polluted scored counts: %+v", st)
	}
	if st.WilsonLCB != baseLCB || st.RankScore != baseRank {
		t.Fatalf("pending verdicts altered ranking: LCB %.4f vs %.4f, Rank %.4f vs %.4f", st.WilsonLCB, baseLCB, st.RankScore, baseRank)
	}
	if !strings.Contains(st.TrackRecord, "[2 pending]") {
		t.Fatalf("TrackRecord missing pending count: %q", st.TrackRecord)
	}
	if worked := store.AdviceThatWorkedForModel("synthetic_decode_step", "synthetic_moe_a", "gpu_arch_a"); len(worked) != 0 {
		t.Fatalf("pending verdicts leaked into AdviceThatWorked: %+v", worked)
	}

	// Reject self-report and worker-UID promotion attempts.
	if _, err := store.RecordScorerOutcomeWithInput(ctx, advisefeedback.ScorerContext{
		ScorerUID:    "scorer-ext-1",
		WorkerUID:    "worker-100",
		SelfReported: true,
	}, advisefeedback.ScorerOutcomeInput{
		FindingID: f.FindingID, Model: "synthetic_moe_a", SessionID: "sess-p1", AttemptID: "001", GenerationID: 51,
		ReceiptID: "rcpt-s1", ParityPassed: true, Gain: 0.075,
	}); !errors.Is(err, advisefeedback.ErrSelfReportForbidden) {
		t.Fatalf("self-reported promotion err = %v, want ErrSelfReportForbidden", err)
	}
	if _, err := store.RecordScorerOutcomeWithInput(ctx, advisefeedback.ScorerContext{
		ScorerUID: "worker-100",
		WorkerUID: "worker-100",
	}, advisefeedback.ScorerOutcomeInput{
		FindingID: f.FindingID, Model: "synthetic_moe_a", SessionID: "sess-p1", AttemptID: "001", GenerationID: 51,
		ReceiptID: "rcpt-s1", ParityPassed: true, Gain: 0.075,
	}); !errors.Is(err, advisefeedback.ErrWorkerUIDForbidden) {
		t.Fatalf("worker-UID promotion err = %v, want ErrWorkerUIDForbidden", err)
	}

	// Promote attempt 001 (gen 51) via trusted external scorer -> PendingCount drops 2 -> 1, ActedOn/Evaluated become 1.
	promoted, err := store.RecordScorerOutcomeWithInput(ctx, advisefeedback.ScorerContext{
		ScorerUID: "scorer-ext-1",
		WorkerUID: "worker-100",
	}, advisefeedback.ScorerOutcomeInput{
		FindingID:    f.FindingID,
		Model:        "synthetic_moe_a",
		SessionID:    "sess-p1",
		AttemptID:    "001",
		GenerationID: 51,
		ReceiptID:    "rcpt-scorer-51",
		ParityPassed: true,
		Gain:         0.075,
	})
	if err != nil {
		t.Fatalf("RecordScorerOutcomeWithInput promote: %v", err)
	}
	if promoted.Verdict != advisefeedback.VerdictHelped || promoted.Model != "synthetic_moe_a" {
		t.Fatalf("unexpected promoted outcome: %+v", promoted)
	}

	afterStats := store.StatsForModel(testRuleAlloc, "synthetic_moe_a", "gpu_arch_a", "alloc")
	if len(afterStats) != 1 {
		t.Fatalf("expected 1 bucket after promotion, got %d", len(afterStats))
	}
	ast := afterStats[0]
	if ast.PendingCount != 1 || ast.ActedOn != 1 || ast.Evaluated != 1 || ast.Helped != 1 || ast.MedianVerifiedGain != 0.075 {
		t.Fatalf("unexpected stats after promoting 1 of 2 pending outcomes: %+v", ast)
	}
	if ast.WilsonLCB <= 0 {
		t.Fatalf("expected positive WilsonLCB after scored helped outcome, got %v", ast.WilsonLCB)
	}
	if rem := store.PendingOutcomes(testRuleAlloc, "synthetic_moe_a"); len(rem) != 1 || rem[0].GenerationID != 52 {
		t.Fatalf("expected 1 remaining pending outcome (gen 52), got %+v", rem)
	}
	if worked := store.AdviceThatWorkedForModel("synthetic_decode_step", "synthetic_moe_a", "gpu_arch_a"); len(worked) != 1 || worked[0].Model != "synthetic_moe_a" || worked[0].EvaluatedCount != 1 {
		t.Fatalf("unexpected AdviceThatWorkedForModel: %+v", worked)
	}

	// Verify sink saw both pending rows plus the promoted scorer row with model and gain columns populated.
	outcomeRows := sink.rows(advisefeedback.TableOutcomes)
	if len(outcomeRows) != 3 {
		t.Fatalf("sink outcome rows = %d, want 3", len(outcomeRows))
	}
	if outcomeRows[2]["verdict"] != string(advisefeedback.VerdictHelped) || outcomeRows[2]["model"] != "synthetic_moe_a" || outcomeRows[2]["gain"] != 0.075 {
		t.Fatalf("unexpected promoted sink row: %+v", outcomeRows[2])
	}
}

func TestRuleModelKernelClassKeyingAndTransferMatrix(t *testing.T) {
	store := advisefeedback.NewStore(nil, advisefeedback.WithRules(syntheticRuleCatalog()...))
	ctx := context.Background()

	// Surface the same rule across three synthetic models and two kernel classes.
	fModelA, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: testRuleMem, Model: "synthetic_model_a", Device: "gpu_arch_a",
		Kernel: "synthetic_moe_load", KernelClass: "memory", SourceLoc: "moe.cu:42", CaptureDigest: "cap-synth-xfer",
	})
	if err != nil {
		t.Fatalf("surface model_a: %v", err)
	}
	fModelB, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: testRuleMem, Model: "synthetic_model_b", Device: "gpu_arch_a",
		Kernel: "synthetic_attn_load", KernelClass: "memory", SourceLoc: "attn.cu:19", CaptureDigest: "cap-synth-xfer",
	})
	if err != nil {
		t.Fatalf("surface model_b: %v", err)
	}
	fModelAOtherClass, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: testRuleMem, Model: "synthetic_model_a", Device: "gpu_arch_a",
		Kernel: "synthetic_router_load", KernelClass: "router", SourceLoc: "router.cu:7", CaptureDigest: "cap-synth-xfer",
	})
	if err != nil {
		t.Fatalf("surface model_a router class: %v", err)
	}
	fModelCRegress, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: testRuleMem, Model: "synthetic_model_c", Device: "gpu_arch_a",
		Kernel: "synthetic_conv_load", KernelClass: "memory", SourceLoc: "conv.cu:9", CaptureDigest: "cap-synth-xfer",
	})
	if err != nil {
		t.Fatalf("surface model_c: %v", err)
	}

	// synthetic_model_a (memory): 3/4 helped, median +0.060 (6.0% speedup).
	for i, g := range []float64{0.050, 0.060, 0.070, -0.002} {
		if _, err := store.RecordScorerOutcome(ctx, fModelA.FindingID, advisefeedback.ScorerContext{
			ScorerUID: "scorer-1", WorkerUID: "worker-1",
			SessionID: "sess-x", AttemptID: "a", GenerationID: int64(10 + i),
			ReceiptID: fmt.Sprintf("rcpt-a-%d", i), ParityPassed: true, Gain: g,
		}); err != nil {
			t.Fatalf("model_a outcome %d: %v", i, err)
		}
	}
	// Plus 1 pending outcome on synthetic_model_a (must NOT count in TransferMatrix sample size).
	if _, err := store.RecordPendingOutcome(ctx, advisefeedback.PendingOutcomeInput{
		FindingID: fModelA.FindingID, SessionID: "sess-x", AttemptID: "a-pend", GenerationID: 99,
		ReceiptID: "rcpt-a-pend", Model: "synthetic_model_a", DeclaredBeforeEdit: true,
	}); err != nil {
		t.Fatalf("model_a pending: %v", err)
	}

	// synthetic_model_b (memory): 2/3 helped, median +0.045 (4.5% speedup).
	for i, g := range []float64{0.040, 0.050, -0.001} {
		if _, err := store.RecordScorerOutcome(ctx, fModelB.FindingID, advisefeedback.ScorerContext{
			ScorerUID: "scorer-1", WorkerUID: "worker-1",
			SessionID: "sess-x", AttemptID: "b", GenerationID: int64(20 + i),
			ReceiptID: fmt.Sprintf("rcpt-b-%d", i), ParityPassed: true, Gain: g,
		}); err != nil {
			t.Fatalf("model_b outcome %d: %v", i, err)
		}
	}

	// synthetic_model_a (router): 1/1 hurt (-0.030) -> isolated kernel_class bucket.
	if _, err := store.RecordScorerOutcome(ctx, fModelAOtherClass.FindingID, advisefeedback.ScorerContext{
		ScorerUID: "scorer-1", WorkerUID: "worker-1",
		SessionID: "sess-x", AttemptID: "ar", GenerationID: 30,
		ReceiptID: "rcpt-a-router", ParityPassed: true, Gain: -0.030,
	}); err != nil {
		t.Fatalf("model_a router outcome: %v", err)
	}

	// synthetic_model_c (memory): 1 helped, 2 hurt (hurt rate 66.7% > 25%) -> does NOT transfer.
	for i, g := range []float64{0.030, -0.040, -0.050} {
		if _, err := store.RecordScorerOutcome(ctx, fModelCRegress.FindingID, advisefeedback.ScorerContext{
			ScorerUID: "scorer-1", WorkerUID: "worker-1",
			SessionID: "sess-x", AttemptID: "c", GenerationID: int64(40 + i),
			ReceiptID: fmt.Sprintf("rcpt-c-%d", i), ParityPassed: true, Gain: g,
		}); err != nil {
			t.Fatalf("model_c outcome %d: %v", i, err)
		}
	}

	// Verify StatsForModel isolates rule x model x kernel_class cleanly.
	aMem := store.StatsForModel(testRuleMem, "synthetic_model_a", "gpu_arch_a", "memory")
	if len(aMem) != 1 || aMem[0].ActedOn != 4 || aMem[0].Evaluated != 4 || aMem[0].Helped != 3 || aMem[0].PendingCount != 1 || aMem[0].MedianVerifiedGain != 0.060 {
		t.Fatalf("unexpected model_a/memory stats: %+v", aMem)
	}
	aRouter := store.StatsForModel(testRuleMem, "synthetic_model_a", "gpu_arch_a", "router")
	if len(aRouter) != 1 || aRouter[0].ActedOn != 1 || aRouter[0].Hurt != 1 {
		t.Fatalf("unexpected model_a/router stats: %+v", aRouter)
	}
	bMem := store.StatsForModel(testRuleMem, "synthetic_model_b", "gpu_arch_a", "memory")
	if len(bMem) != 1 || bMem[0].ActedOn != 3 || bMem[0].Helped != 2 || math.Abs(bMem[0].MedianVerifiedGain-0.045) > 1e-12 {
		t.Fatalf("unexpected model_b/memory stats: %+v", bMem)
	}

	// Verify RankedFindingsForModel filters by model cleanly.
	rankedB := store.RankedFindingsForModel("cap-synth-xfer", 0, "synthetic_model_b", "gpu_arch_a")
	if len(rankedB) != 1 || rankedB[0].FindingID != fModelB.FindingID {
		t.Fatalf("unexpected RankedFindingsForModel(model_b): %+v", rankedB)
	}

	// Verify TransferMatrix compares all three models accurately.
	tm := store.TransferMatrix(testRuleMem)
	wantModels := []string{"synthetic_model_a", "synthetic_model_b", "synthetic_model_c"}
	if !reflect.DeepEqual(tm.Models, wantModels) {
		t.Fatalf("TransferMatrix.Models = %v, want %v", tm.Models, wantModels)
	}
	if len(tm.Entries) != 4 {
		t.Fatalf("TransferMatrix.Entries len = %d, want 4", len(tm.Entries))
	}
	aAgg := tm.ByModel["synthetic_model_a"]
	bAgg := tm.ByModel["synthetic_model_b"]
	if aAgg.ActedOn != 5 || aAgg.Evaluated != 5 || aAgg.Helped != 3 || aAgg.Hurt != 1 || aAgg.PendingCount != 1 || aAgg.MedianVerifiedGain != 0.060 {
		t.Fatalf("model_a ByModel = %+v", aAgg)
	}
	if bAgg.ActedOn != 3 || bAgg.Evaluated != 3 || bAgg.Helped != 2 || math.Abs(bAgg.MedianVerifiedGain-0.045) > 1e-12 {
		t.Fatalf("model_b ByModel = %+v", bAgg)
	}
	if len(tm.Pairs) != 3 {
		t.Fatalf("expected 3 pairs for 3 models, got %d: %+v", len(tm.Pairs), tm.Pairs)
	}
	pairMap := make(map[string]advisefeedback.ModelTransferPair, len(tm.Pairs))
	for _, p := range tm.Pairs {
		pairMap[p.ModelA+"|"+p.ModelB] = p
	}
	ab := pairMap["synthetic_model_a|synthetic_model_b"]
	if !ab.Transfers || ab.SampleSizeA != 5 || ab.SampleSizeB != 3 {
		t.Fatalf("expected model_a <-> model_b to transfer, got %+v", ab)
	}
	ac := pairMap["synthetic_model_a|synthetic_model_c"]
	if ac.Transfers {
		t.Fatalf("expected model_a <-> model_c NOT to transfer (high hurt rate on model_c), got %+v", ac)
	}
}

func TestSinkFuncAndErrorPropagation(t *testing.T) {
	ctx := context.Background()
	var seenTables []string
	sinkFn := advisefeedback.SinkFunc(func(_ context.Context, table string, rows []map[string]any) error {
		seenTables = append(seenTables, table)
		if len(rows) != 1 {
			return fmt.Errorf("expected 1 row, got %d", len(rows))
		}
		return nil
	})
	store := advisefeedback.NewStore(sinkFn, advisefeedback.WithRules(syntheticRuleCatalog()...))

	f, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: testRuleAlloc, Device: "gpu_arch_a", Kernel: "synthetic_k",
		SourceLoc: "k.cu:1", CaptureDigest: "cap-sink",
	})
	if err != nil {
		t.Fatalf("SurfaceFinding via SinkFunc: %v", err)
	}
	if _, err := store.RecordScorerOutcome(ctx, f.FindingID, advisefeedback.ScorerContext{
		ScorerUID: "s1", WorkerUID: "w1", ReceiptID: "r1", ParityPassed: true, Gain: 0.05,
	}); err != nil {
		t.Fatalf("RecordScorerOutcome via SinkFunc: %v", err)
	}
	if _, err := store.RecordFeedback(ctx, advisefeedback.FeedbackInput{
		FindingID: f.FindingID, Kind: advisefeedback.FeedbackConfusing, Note: "clarify units",
	}); err != nil {
		t.Fatalf("RecordFeedback via SinkFunc: %v", err)
	}
	wantTables := []string{advisefeedback.TableFindings, advisefeedback.TableOutcomes, advisefeedback.TableFeedback}
	if !reflect.DeepEqual(seenTables, wantTables) {
		t.Fatalf("seenTables = %v, want %v", seenTables, wantTables)
	}

	// Verify sink error propagation.
	sentinel := errors.New("sink unavailable")
	errSink := newMemorySink()
	errSink.err = sentinel
	errStore := advisefeedback.NewStore(errSink)
	if _, err := errStore.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: testRuleAlloc, Device: "gpu_arch_a", Kernel: "k", CaptureDigest: "cap-err",
	}); !errors.Is(err, sentinel) {
		t.Fatalf("SurfaceFinding sink err = %v, want %v", err, sentinel)
	}
}

func TestStoreConcurrentRaceSafety(t *testing.T) {
	sink := newMemorySink()
	store := advisefeedback.NewStore(sink, advisefeedback.WithRules(syntheticRuleCatalog()...))
	ctx := context.Background()

	const workers = 8
	var wg sync.WaitGroup
	wg.Add(workers)
	for w := 0; w < workers; w++ {
		w := w
		go func() {
			defer wg.Done()
			model := fmt.Sprintf("synthetic_model_%d", w%3)
			f, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
				RuleID:        testRuleMem,
				Model:         model,
				Device:        "gpu_arch_a",
				Kernel:        fmt.Sprintf("synthetic_kernel_%d", w),
				KernelClass:   "memory",
				SourceLoc:     fmt.Sprintf("k.cu:%d", w),
				CaptureDigest: "cap-race",
				GenerationID:  int64(w + 1),
				Metrics:       map[string]float64{"p50_ms": float64(w + 1)},
				Thresholds:    map[string]float64{"p50_ms": 5.0},
			})
			if err != nil {
				t.Errorf("worker %d SurfaceFinding: %v", w, err)
				return
			}
			// Mutate returned maps to prove complete isolation under -race.
			f.Metrics["p50_ms"] = 999
			f.Thresholds["p50_ms"] = 999

			if gf, ok := store.GetFinding(f.FindingID); ok {
				gf.Metrics["p50_ms"] = 888
				gf.Thresholds["p50_ms"] = 888
			}
			if _, err := store.RecordPendingOutcome(ctx, advisefeedback.PendingOutcomeInput{
				FindingID: f.FindingID, SessionID: "sess-race", AttemptID: fmt.Sprintf("att-%d", w),
				GenerationID: int64(w + 1), ReceiptID: fmt.Sprintf("rcpt-p-%d", w),
				Model: model, DeclaredBeforeEdit: true,
			}); err != nil {
				t.Errorf("worker %d RecordPendingOutcome: %v", w, err)
				return
			}
			if _, err := store.RecordScorerOutcomeWithInput(ctx, advisefeedback.ScorerContext{
				ScorerUID: "scorer-race", WorkerUID: "worker-race",
			}, advisefeedback.ScorerOutcomeInput{
				FindingID: f.FindingID, Model: model, SessionID: "sess-race", AttemptID: fmt.Sprintf("att-%d", w),
				GenerationID: int64(w + 1), ReceiptID: fmt.Sprintf("rcpt-s-%d", w),
				ParityPassed: true, Gain: 0.04 + 0.01*float64(w%3),
			}); err != nil {
				t.Errorf("worker %d RecordScorerOutcomeWithInput: %v", w, err)
				return
			}
			if _, err := store.RecordFeedback(ctx, advisefeedback.FeedbackInput{
				FindingID: f.FindingID, Kind: advisefeedback.FeedbackConfusing,
				Note: fmt.Sprintf("concurrent note %d", w), Actor: "tester",
			}); err != nil {
				t.Errorf("worker %d RecordFeedback: %v", w, err)
				return
			}
			_ = store.Rules()
			_ = store.Stats(testRuleMem, "gpu_arch_a")
			_ = store.StatsForModel(testRuleMem, model, "gpu_arch_a", "memory")
			_ = store.PendingOutcomes(testRuleMem, model)
			_ = store.RankedFindingsForModel("cap-race", 0, model, "gpu_arch_a")
			_ = store.TransferMatrix(testRuleMem)
			_ = store.ReviewQueue()
			_ = store.AdviceThatWorkedForModel("", model, "gpu_arch_a")
			if _, err := store.ExportFeedbackJSONL(); err != nil {
				t.Errorf("worker %d ExportFeedbackJSONL: %v", w, err)
			}
		}()
	}
	wg.Wait()

	if got := len(store.PendingOutcomes("", "")); got != 0 {
		t.Fatalf("expected 0 unresolved pending outcomes after promotion, got %d", got)
	}
	tm := store.TransferMatrix(testRuleMem)
	if len(tm.Models) != 3 {
		t.Fatalf("expected 3 models in TransferMatrix, got %v", tm.Models)
	}
}
