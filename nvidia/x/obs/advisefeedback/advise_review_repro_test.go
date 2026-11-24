package advisefeedback_test

import (
	"context"
	"errors"
	"fmt"
	"math"
	"reflect"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/advisefeedback"
)

func TestCritMapAliasingRace(t *testing.T) {
	store := advisefeedback.NewStore(nil)
	ctx := context.Background()

	inMetrics := map[string]float64{"p50_ms": 10.0}
	inThresholds := map[string]float64{"p50_ms": 5.0}

	f, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID:        "test.map_race",
		Model:         "m1",
		Device:        "gpu_a",
		Kernel:        "k1",
		SourceLoc:     "k.cu:1",
		CaptureDigest: "cap-race-map",
		Metrics:       inMetrics,
		Thresholds:    inThresholds,
	})
	if err != nil {
		t.Fatalf("SurfaceFinding: %v", err)
	}

	var wg sync.WaitGroup
	wg.Add(3)
	go func() {
		defer wg.Done()
		for i := 0; i < 500; i++ {
			f.Metrics["p50_ms"] = float64(i)
			f.Thresholds["p50_ms"] = float64(i)
			inMetrics["p50_ms"] = float64(i)
			inThresholds["p50_ms"] = float64(i)
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 500; i++ {
			ranked := store.RankedFindings("cap-race-map", 0, "gpu_a")
			for _, rf := range ranked {
				if rf.Metrics["p50_ms"] != 10.0 || rf.Thresholds["p50_ms"] != 5.0 {
					t.Errorf("stored maps corrupted: metrics=%v thresholds=%v", rf.Metrics, rf.Thresholds)
					return
				}
				rf.Metrics["p50_ms"] = -1
				rf.Thresholds["p50_ms"] = -1
			}
		}
	}()
	go func() {
		defer wg.Done()
		for i := 0; i < 500; i++ {
			gf, ok := store.GetFinding(f.FindingID)
			if !ok {
				t.Errorf("GetFinding(%s) missing", f.FindingID)
				return
			}
			if gf.Metrics["p50_ms"] != 10.0 || gf.Thresholds["p50_ms"] != 5.0 {
				t.Errorf("GetFinding maps corrupted: metrics=%v thresholds=%v", gf.Metrics, gf.Thresholds)
				return
			}
			gf.Metrics["p50_ms"] = -2
			gf.Thresholds["p50_ms"] = -2
		}
	}()
	wg.Wait()
}

func TestHighClassifyVerdictNaNInf(t *testing.T) {
	cases := []struct {
		name  string
		gain  float64
		noise float64
	}{
		{"nan_gain", math.NaN(), 0.02},
		{"pos_inf_gain", math.Inf(1), 0.02},
		{"neg_inf_gain", math.Inf(-1), 0.02},
		{"nan_noise", 0.05, math.NaN()},
		{"pos_inf_noise", 0.05, math.Inf(1)},
		{"neg_inf_noise", 0.05, math.Inf(-1)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := advisefeedback.ClassifyVerdict(true, false, tc.gain, tc.noise); got != advisefeedback.VerdictInvalid {
				t.Fatalf("ClassifyVerdict(%v, %v) = %s, want %s", tc.gain, tc.noise, got, advisefeedback.VerdictInvalid)
			}
		})
	}
}

func TestHighRecordOutcomeRejectsNaNInf(t *testing.T) {
	store := advisefeedback.NewStore(nil)
	ctx := context.Background()
	f, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: "test.nan_outcome", Device: "gpu_a", Kernel: "k", CaptureDigest: "cap-nan",
	})
	if err != nil {
		t.Fatalf("SurfaceFinding: %v", err)
	}
	for _, bad := range []float64{math.NaN(), math.Inf(1), math.Inf(-1)} {
		if _, err := store.RecordScorerOutcome(ctx, f.FindingID, advisefeedback.ScorerContext{
			ScorerUID: "s1", WorkerUID: "w1", ReceiptID: "r1", ParityPassed: true, Gain: bad,
		}); !errors.Is(err, advisefeedback.ErrInvalidGain) {
			t.Fatalf("RecordScorerOutcome(gain=%v) err = %v, want ErrInvalidGain", bad, err)
		}
		if _, err := store.RecordScorerOutcome(ctx, f.FindingID, advisefeedback.ScorerContext{
			ScorerUID: "s1", WorkerUID: "w1", ReceiptID: "r1", ParityPassed: true, Gain: 0.05, NoiseThreshold: bad,
		}); !errors.Is(err, advisefeedback.ErrInvalidGain) {
			t.Fatalf("RecordScorerOutcome(noise=%v) err = %v, want ErrInvalidGain", bad, err)
		}
		if _, err := store.RecordScorerOutcomeWithInput(ctx, advisefeedback.ScorerContext{
			ScorerUID: "s1", WorkerUID: "w1",
		}, advisefeedback.ScorerOutcomeInput{
			FindingID: f.FindingID, ReceiptID: "r1", ParityPassed: true, Gain: bad,
		}); !errors.Is(err, advisefeedback.ErrInvalidGain) {
			t.Fatalf("RecordScorerOutcomeWithInput(gain=%v) err = %v, want ErrInvalidGain", bad, err)
		}
		if _, err := store.RecordScorerOutcomeWithInput(ctx, advisefeedback.ScorerContext{
			ScorerUID: "s1", WorkerUID: "w1",
		}, advisefeedback.ScorerOutcomeInput{
			FindingID: f.FindingID, ReceiptID: "r1", ParityPassed: true, Gain: 0.05, NoiseThreshold: bad,
		}); !errors.Is(err, advisefeedback.ErrInvalidGain) {
			t.Fatalf("RecordScorerOutcomeWithInput(noise=%v) err = %v, want ErrInvalidGain", bad, err)
		}
	}
	st := store.Stats("test.nan_outcome", "gpu_a")
	if len(st) != 1 || st[0].ActedOn != 0 || math.IsNaN(st[0].MedianVerifiedGain) || math.IsNaN(st[0].RankScore) {
		t.Fatalf("non-finite outcomes polluted stats: %+v", st)
	}
}

func TestHighFindingIDSeparatorInjection(t *testing.T) {
	id1 := advisefeedback.ComputeFindingID("a|b", "c", "loc", "cap")
	id2 := advisefeedback.ComputeFindingID("a", "b|c", "loc", "cap")
	if id1 == id2 {
		t.Fatalf("ComputeFindingID separator collision: %q == %q", id1, id2)
	}
	m1 := advisefeedback.ComputeFindingIDForModel("a|b", "c", "k", "loc", "cap")
	m2 := advisefeedback.ComputeFindingIDForModel("a", "b|c", "k", "loc", "cap")
	if m1 == m2 {
		t.Fatalf("ComputeFindingIDForModel separator collision: %q == %q", m1, m2)
	}
}

func TestHighWilsonDenominatorExcludesInvalid(t *testing.T) {
	store := advisefeedback.NewStore(nil)
	ctx := context.Background()
	f, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: "test.wilson_denom", Device: "gpu_a", Kernel: "k", CaptureDigest: "cap-w",
	})
	if err != nil {
		t.Fatalf("SurfaceFinding: %v", err)
	}
	// 2 helped, 1 no_effect, 5 invalid -> valid evaluated n = 3, ActedOn = 8.
	for i := 0; i < 2; i++ {
		if _, err := store.RecordScorerOutcome(ctx, f.FindingID, advisefeedback.ScorerContext{
			ScorerUID: "s1", WorkerUID: "w1", ReceiptID: "rh", ParityPassed: true, Gain: 0.05,
		}); err != nil {
			t.Fatalf("helped: %v", err)
		}
	}
	if _, err := store.RecordScorerOutcome(ctx, f.FindingID, advisefeedback.ScorerContext{
		ScorerUID: "s1", WorkerUID: "w1", ReceiptID: "rn", ParityPassed: true, Gain: 0.0,
	}); err != nil {
		t.Fatalf("no_effect: %v", err)
	}
	for i := 0; i < 5; i++ {
		if _, err := store.RecordScorerOutcome(ctx, f.FindingID, advisefeedback.ScorerContext{
			ScorerUID: "s1", WorkerUID: "w1", ReceiptID: "ri", ParityPassed: false, Gain: 0.0,
		}); err != nil {
			t.Fatalf("invalid: %v", err)
		}
	}
	stats := store.Stats("test.wilson_denom", "gpu_a")
	if len(stats) != 1 {
		t.Fatalf("stats len = %d, want 1", len(stats))
	}
	st := stats[0]
	if st.ActedOn != 8 || st.Evaluated != 3 || st.Invalid != 5 || st.Helped != 2 || st.NoEffect != 1 {
		t.Fatalf("unexpected counts: %+v", st)
	}
	wantLCB := advisefeedback.WilsonLCB(2, 3)
	if math.Abs(st.WilsonLCB-wantLCB) > 1e-9 {
		t.Fatalf("WilsonLCB = %v, want %v (n=3 excluding 5 invalid)", st.WilsonLCB, wantLCB)
	}
	if math.Abs(st.HelpRate-2.0/3.0) > 1e-9 {
		t.Fatalf("HelpRate = %v, want 2/3", st.HelpRate)
	}
}

func TestMedSinkFailureNoPartialState(t *testing.T) {
	sink := newMemorySink()
	store := advisefeedback.NewStore(sink)
	ctx := context.Background()

	sentinel := errors.New("sink boom")
	sink.err = sentinel

	// Failed SurfaceFinding must leave zero state.
	if _, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: "test.rollback", Device: "gpu_a", Kernel: "k", CaptureDigest: "cap-rb",
	}); !errors.Is(err, sentinel) {
		t.Fatalf("SurfaceFinding err = %v, want %v", err, sentinel)
	}
	if got := store.RankedFindings("cap-rb", 0, "gpu_a"); len(got) != 0 {
		t.Fatalf("failed SurfaceFinding leaked %d finding(s)", len(got))
	}
	if got := store.Stats("test.rollback", "gpu_a"); len(got) != 0 {
		t.Fatalf("failed SurfaceFinding leaked stats: %+v", got)
	}

	// Succeed SurfaceFinding so we can test outcome + feedback rollback.
	sink.err = nil
	f, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: "test.rollback", Device: "gpu_a", Kernel: "k", CaptureDigest: "cap-rb",
	})
	if err != nil {
		t.Fatalf("SurfaceFinding: %v", err)
	}

	sink.err = sentinel
	if _, err := store.RecordPendingOutcome(ctx, advisefeedback.PendingOutcomeInput{
		FindingID: f.FindingID, SessionID: "s", AttemptID: "a", GenerationID: 1, DeclaredBeforeEdit: true,
	}); !errors.Is(err, sentinel) {
		t.Fatalf("RecordPendingOutcome err = %v, want %v", err, sentinel)
	}
	if got := store.PendingOutcomes("test.rollback", ""); len(got) != 0 {
		t.Fatalf("failed RecordPendingOutcome leaked %d pending outcome(s)", len(got))
	}

	if _, err := store.RecordScorerOutcome(ctx, f.FindingID, advisefeedback.ScorerContext{
		ScorerUID: "s1", WorkerUID: "w1", ReceiptID: "r1", ParityPassed: true, Gain: 0.05,
	}); !errors.Is(err, sentinel) {
		t.Fatalf("RecordScorerOutcome err = %v, want %v", err, sentinel)
	}
	if st := store.Stats("test.rollback", "gpu_a"); st[0].ActedOn != 0 {
		t.Fatalf("failed RecordScorerOutcome leaked ActedOn=%d", st[0].ActedOn)
	}

	if _, err := store.RecordFeedback(ctx, advisefeedback.FeedbackInput{
		FindingID: f.FindingID, Kind: advisefeedback.FeedbackConfusing, Note: "note",
	}); !errors.Is(err, sentinel) {
		t.Fatalf("RecordFeedback err = %v, want %v", err, sentinel)
	}
	if b, _ := store.ExportFeedbackJSONL(); len(b) != 0 {
		t.Fatalf("failed RecordFeedback leaked feedback: %q", string(b))
	}
}

func TestMedAdviceThatWorkedForModelFiltersOutcomeModel(t *testing.T) {
	store := advisefeedback.NewStore(nil)
	ctx := context.Background()

	f, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: "test.cross_model", Model: "model_a", Device: "gpu_a",
		Kernel: "k_shared", SourceLoc: "k.cu:1", CaptureDigest: "cap-cm",
	})
	if err != nil {
		t.Fatalf("SurfaceFinding: %v", err)
	}
	if _, err := store.RecordScorerOutcomeWithInput(ctx, advisefeedback.ScorerContext{
		ScorerUID: "s1", WorkerUID: "w1",
	}, advisefeedback.ScorerOutcomeInput{
		FindingID: f.FindingID, Model: "model_b", Device: "gpu_b",
		ReceiptID: "r1", ParityPassed: true, Gain: 0.05,
	}); err != nil {
		t.Fatalf("RecordScorerOutcomeWithInput: %v", err)
	}

	if got := store.AdviceThatWorkedForModel("k_shared", "model_a", ""); len(got) != 0 {
		t.Fatalf("AdviceThatWorkedForModel(model_a) = %+v, want empty", got)
	}
	gotB := store.AdviceThatWorkedForModel("k_shared", "model_b", "gpu_b")
	if len(gotB) != 1 || gotB[0].Model != "model_b" || gotB[0].Device != "gpu_b" {
		t.Fatalf("AdviceThatWorkedForModel(model_b, gpu_b) = %+v, want 1 entry for model_b/gpu_b", gotB)
	}
	if gotB[0].TrackRecord != "helped 1/1 on model_b/gpu_b, median -5.0%" {
		t.Fatalf("TrackRecord = %q", gotB[0].TrackRecord)
	}
}

func TestMedRecordFeedbackRuleIDMismatch(t *testing.T) {
	store := advisefeedback.NewStore(nil)
	ctx := context.Background()

	f, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: "rule.alpha", Device: "gpu_a", Kernel: "k", CaptureDigest: "cap-mm",
	})
	if err != nil {
		t.Fatalf("SurfaceFinding: %v", err)
	}
	if _, err := store.RecordFeedback(ctx, advisefeedback.FeedbackInput{
		FindingID: f.FindingID,
		RuleID:    "rule.beta",
		Kind:      advisefeedback.FeedbackConfusing,
		Note:      "mismatched rule",
	}); !errors.Is(err, advisefeedback.ErrRuleIDMismatch) {
		t.Fatalf("RecordFeedback with mismatched RuleID err = %v, want ErrRuleIDMismatch", err)
	}
	if b, _ := store.ExportFeedbackJSONL(); len(b) != 0 {
		t.Fatalf("mismatched RuleID feedback leaked: %q", string(b))
	}
	// Matching explicit RuleID succeeds cleanly.
	if _, err := store.RecordFeedback(ctx, advisefeedback.FeedbackInput{
		FindingID: f.FindingID,
		RuleID:    "rule.alpha",
		Kind:      advisefeedback.FeedbackConfusing,
		Note:      "matching rule",
	}); err != nil {
		t.Fatalf("RecordFeedback with matching RuleID failed: %v", err)
	}
}

func TestMedZeroHelpedRuleRankScoreZero(t *testing.T) {
	store := advisefeedback.NewStore(nil)
	ctx := context.Background()

	fZero, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID: "rule.zero_helped", Device: "gpu_a", Kernel: "k", CaptureDigest: "cap-zero",
	})
	if err != nil {
		t.Fatalf("SurfaceFinding: %v", err)
	}
	for i := 0; i < advisefeedback.DefaultExplorationMinActed; i++ {
		if _, err := store.RecordScorerOutcome(ctx, fZero.FindingID, advisefeedback.ScorerContext{
			ScorerUID: "s1", WorkerUID: "w1", ReceiptID: fmt.Sprintf("r-%d", i),
			ParityPassed: true, Gain: 0.0,
		}); err != nil {
			t.Fatalf("outcome %d: %v", i, err)
		}
	}
	stats := store.Stats("rule.zero_helped", "gpu_a")
	if len(stats) != 1 {
		t.Fatalf("stats len = %d, want 1", len(stats))
	}
	if stats[0].Evaluated != advisefeedback.DefaultExplorationMinActed || stats[0].Helped != 0 {
		t.Fatalf("unexpected stats: %+v", stats[0])
	}
	if stats[0].RankScore != 0 || stats[0].ExplorationPrior != 0 || stats[0].WilsonLCB != 0 {
		t.Fatalf("0-helped rule with Evaluated >= ExplorationMinActed must have RankScore == 0, got %+v", stats[0])
	}
}

func TestMedTransferMatrixRuleVersionAndDeterminism(t *testing.T) {
	store := advisefeedback.NewStore(nil)
	ctx := context.Background()

	versions := []struct {
		ver  string
		gain float64
	}{
		{"v1", 0.03},
		{"v2", 0.05},
		{"v3", 0.07},
		{"v4", 0.09},
	}
	for _, tc := range versions {
		f, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
			RuleID: "rule.multiver", RuleVersion: tc.ver, Model: "m1", Device: "gpu_a",
			Kernel: "k_" + tc.ver, KernelClass: "mem", SourceLoc: "k.cu:1", CaptureDigest: "cap-" + tc.ver,
		})
		if err != nil {
			t.Fatalf("SurfaceFinding %s: %v", tc.ver, err)
		}
		if _, err := store.RecordScorerOutcome(ctx, f.FindingID, advisefeedback.ScorerContext{
			ScorerUID: "s1", WorkerUID: "w1", ReceiptID: "r-" + tc.ver, ParityPassed: true, Gain: tc.gain,
		}); err != nil {
			t.Fatalf("RecordScorerOutcome %s: %v", tc.ver, err)
		}
	}

	first := store.TransferMatrix("rule.multiver")
	if len(first.Entries) != len(versions) {
		t.Fatalf("TransferMatrix.Entries len = %d, want %d", len(first.Entries), len(versions))
	}
	for i, tc := range versions {
		if first.Entries[i].RuleVersion != tc.ver {
			t.Fatalf("entry[%d].RuleVersion = %q, want %q", i, first.Entries[i].RuleVersion, tc.ver)
		}
		if first.Entries[i].MedianVerifiedGain != tc.gain {
			t.Fatalf("entry[%d].MedianVerifiedGain = %v, want %v", i, first.Entries[i].MedianVerifiedGain, tc.gain)
		}
	}
	for i := 0; i < 50; i++ {
		next := store.TransferMatrix("rule.multiver")
		if !reflect.DeepEqual(first, next) {
			t.Fatalf("TransferMatrix non-deterministic on iteration %d:\nfirst=%+v\nnext=%+v", i, first, next)
		}
	}
}

func TestSurfaceFindingPreservesFirstSeenMetadataOnResurface(t *testing.T) {
	sink := newMemorySink()
	store := advisefeedback.NewStore(sink)
	ctx := context.Background()

	t1 := time.Date(2026, 11, 24, 10, 0, 0, 0, time.UTC)
	t2 := t1.Add(5 * time.Minute)
	t0 := t1.Add(-1 * time.Minute)

	f1, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID:        "rule.resurface",
		RuleVersion:   "v1",
		Model:         "model_a",
		Device:        "gpu_a",
		Kernel:        "k_resurface",
		KernelClass:   "memory",
		SourceLoc:     "k.cu:10",
		CaptureDigest: "cap-resurface",
		GenerationID:  1,
		Severity:      "high",
		Summary:       "first",
		Remedy:        "first remedy",
		Metrics:       map[string]float64{"lat": 10},
		Thresholds:    map[string]float64{"t": 5},
		SurfacedAt:    t1,
	})
	if err != nil {
		t.Fatalf("first SurfaceFinding: %v", err)
	}
	if !f1.SurfacedAt.Equal(t1) || !f1.LastSeenAt.Equal(t1) || f1.SurfacedCount != 1 {
		t.Fatalf("first finding timestamps/count mismatch: SurfacedAt=%v LastSeenAt=%v SurfacedCount=%d",
			f1.SurfacedAt, f1.LastSeenAt, f1.SurfacedCount)
	}

	f2, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID:        "rule.resurface",
		RuleVersion:   "v2",
		Model:         "model_a",
		Device:        "gpu_b",
		Kernel:        "k_resurface",
		KernelClass:   "compute",
		SourceLoc:     "k.cu:10",
		CaptureDigest: "cap-resurface",
		GenerationID:  2,
		Severity:      "low",
		Summary:       "overwritten",
		Remedy:        "overwritten remedy",
		Metrics:       map[string]float64{"lat": 999},
		Thresholds:    map[string]float64{"t": 1},
		SurfacedAt:    t2,
	})
	if err != nil {
		t.Fatalf("second SurfaceFinding: %v", err)
	}
	if f2.FindingID != f1.FindingID {
		t.Fatalf("re-surface FindingID = %q, want %q", f2.FindingID, f1.FindingID)
	}

	got, ok := store.GetFinding(f1.FindingID)
	if !ok {
		t.Fatalf("GetFinding(%s) not found", f1.FindingID)
	}

	checkPreserved := func(label string, f advisefeedback.Finding, wantCount int, wantLast time.Time) {
		t.Helper()
		if f.Summary != "first" {
			t.Errorf("%s: Summary = %q, want %q", label, f.Summary, "first")
		}
		if f.Severity != "high" {
			t.Errorf("%s: Severity = %q, want %q", label, f.Severity, "high")
		}
		if f.Remedy != "first remedy" {
			t.Errorf("%s: Remedy = %q, want %q", label, f.Remedy, "first remedy")
		}
		if f.RuleVersion != "v1" || f.Device != "gpu_a" || f.KernelClass != "memory" {
			t.Errorf("%s: metadata overwritten: RuleVersion=%q Device=%q KernelClass=%q",
				label, f.RuleVersion, f.Device, f.KernelClass)
		}
		if f.GenerationID != 1 {
			t.Errorf("%s: GenerationID = %d, want 1", label, f.GenerationID)
		}
		if len(f.Metrics) != 1 || f.Metrics["lat"] != 10 {
			t.Errorf("%s: Metrics = %v, want map[lat:10]", label, f.Metrics)
		}
		if len(f.Thresholds) != 1 || f.Thresholds["t"] != 5 {
			t.Errorf("%s: Thresholds = %v, want map[t:5]", label, f.Thresholds)
		}
		if !f.SurfacedAt.Equal(t1) {
			t.Errorf("%s: SurfacedAt = %v, want %v", label, f.SurfacedAt, t1)
		}
		if f.LastSeenAt.Before(t1) || !f.LastSeenAt.Equal(wantLast) {
			t.Errorf("%s: LastSeenAt = %v, want %v (>= %v)", label, f.LastSeenAt, wantLast, t1)
		}
		if f.SurfacedCount != wantCount {
			t.Errorf("%s: SurfacedCount = %d, want %d", label, f.SurfacedCount, wantCount)
		}
		if f.Stats == nil || f.Stats.Surfaced != wantCount {
			t.Errorf("%s: Stats.Surfaced = %+v, want %d", label, f.Stats, wantCount)
		}
	}

	checkPreserved("returned f2", f2, 2, t2)
	checkPreserved("GetFinding", got, 2, t2)

	// Mutating returned maps must not affect stored state.
	f2.Metrics["lat"] = -1
	f2.Thresholds["t"] = -1
	got.Metrics["lat"] = -2
	got.Thresholds["t"] = -2

	// Stats must count both surfaces under the preserved first-seen bucket with no phantom bucket.
	stats := store.StatsForModel("rule.resurface", "model_a", "", "")
	if len(stats) != 1 || stats[0].Surfaced != 2 || stats[0].RuleVersion != "v1" || stats[0].Device != "gpu_a" || stats[0].KernelClass != "memory" {
		t.Fatalf("unexpected stats after re-surface: %+v", stats)
	}

	// RankedFindings must return the single preserved finding with updated count/LastSeenAt.
	ranked := store.RankedFindings("cap-resurface", 1, "gpu_a")
	if len(ranked) != 1 {
		t.Fatalf("RankedFindings(gen=1, gpu_a) len = %d, want 1", len(ranked))
	}
	checkPreserved("RankedFindings", ranked[0], 2, t2)
	if leaked := store.RankedFindings("cap-resurface", 2, ""); len(leaked) != 0 {
		t.Fatalf("RankedFindings(gen=2) unexpectedly returned %d finding(s): %+v", len(leaked), leaked)
	}

	// Out-of-order older timestamp must increment SurfacedCount without regressing LastSeenAt.
	f3, err := store.SurfaceFinding(ctx, advisefeedback.Finding{
		RuleID:        "rule.resurface",
		Model:         "model_a",
		Device:        "gpu_a",
		Kernel:        "k_resurface",
		SourceLoc:     "k.cu:10",
		CaptureDigest: "cap-resurface",
		Summary:       "older replay",
		SurfacedAt:    t0,
	})
	if err != nil {
		t.Fatalf("third SurfaceFinding: %v", err)
	}
	checkPreserved("returned f3 (older replay)", f3, 3, t2)

	// Verify ClickHouse advise_findings sink schema remains strictly 15 columns (no last_seen_at / surfaced_count).
	rows := sink.rows(advisefeedback.TableFindings)
	if len(rows) != 3 {
		t.Fatalf("sink advise_findings rows = %d, want 3", len(rows))
	}
	for i, row := range rows {
		if len(row) != 15 {
			t.Fatalf("sink row[%d] has %d columns, want 15: %v", i, len(row), row)
		}
		if _, has := row["last_seen_at"]; has {
			t.Fatalf("sink row[%d] emitted unexpected column last_seen_at", i)
		}
		if _, has := row["surfaced_count"]; has {
			t.Fatalf("sink row[%d] emitted unexpected column surfaced_count", i)
		}
	}
}
