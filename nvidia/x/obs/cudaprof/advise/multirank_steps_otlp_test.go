package advise

import (
	"bytes"
	"encoding/json"
	"errors"
	"strconv"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/otlp"
)

func TestRankStepReportOTLPSpans(t *testing.T) {
	const us = uint64(1_000)
	const idleNs = 50 * us

	extras := [][]uint64{
		{0, 0, 0},
		{20 * us, 0, 200 * us},
		{0, 100 * us, 0},
	}
	ranks := make([]Rank, len(extras))
	for i := range extras {
		ranks[i] = Rank{
			Name:    "TP" + strconv.Itoa(i),
			Capture: graphStepCapture(uint64(100+i), 0, false, extras[i], idleNs),
		}
	}

	rep, err := AnalyzeRankSteps(ranks, AlignClock, StepOptions{})
	if err != nil {
		t.Fatalf("AnalyzeRankSteps: %v", err)
	}

	spans, err := rep.OTLPSpans(&RankStepOTLPOptions{
		CaptureID: "sr3-tp3",
		Window:    "steady",
	})
	if err != nil {
		t.Fatalf("OTLPSpans: %v", err)
	}

	// 3 steps * (1 parent + 3 child ranks) = 12 spans.
	if len(spans) != 12 {
		t.Fatalf("len(spans) = %d, want 12", len(spans))
	}

	// Verify JSONL round-trip and OTLP protobuf encoding.
	var buf bytes.Buffer
	if err := otlp.WriteSpansJSONL(&buf, spans); err != nil {
		t.Fatalf("WriteSpansJSONL: %v", err)
	}
	roundTrip, err := otlp.ReadSpansJSONL(&buf)
	if err != nil {
		t.Fatalf("ReadSpansJSONL: %v", err)
	}
	if len(roundTrip) != len(spans) {
		t.Fatalf("roundTrip len = %d, want %d", len(roundTrip), len(spans))
	}
	wireBytes, err := otlp.MarshalTraces(roundTrip, nil)
	if err != nil {
		t.Fatalf("MarshalTraces: %v", err)
	}
	if len(wireBytes) == 0 {
		t.Fatal("MarshalTraces produced empty protobuf")
	}

	// Inspect step 2 (index 2): TP1 had 200us extra compute -> straggler.
	parent := roundTrip[8]
	if parent.Name != "tp.step.2" {
		t.Fatalf("step 2 parent name = %q, want tp.step.2", parent.Name)
	}
	if parent.ParentID != "" {
		t.Errorf("step 2 parent ParentID = %q, want empty", parent.ParentID)
	}
	if parent.Attrs["span_kind"] != otlp.SpanKindStep {
		t.Errorf("parent span_kind = %v, want %q", parent.Attrs["span_kind"], otlp.SpanKindStep)
	}
	if parent.Attrs["window"] != "steady" {
		t.Errorf("parent window = %v, want steady", parent.Attrs["window"])
	}
	if parent.Attrs["straggler_rank"] != "TP1" {
		t.Errorf("parent straggler_rank = %v, want TP1", parent.Attrs["straggler_rank"])
	}
	if got := mustInt64Attr(t, parent.Attrs, "skew_ns"); got != int64(200*us) {
		t.Errorf("parent skew_ns = %d, want %d", got, 200*us)
	}

	for r := 0; r < 3; r++ {
		child := roundTrip[9+r]
		wantName := "tp.step.2.TP" + strconv.Itoa(r)
		if child.Name != wantName {
			t.Errorf("child[%d].Name = %q, want %q", r, child.Name, wantName)
		}
		if child.ParentID != parent.SpanID {
			t.Errorf("child[%d].ParentID = %q, want %q", r, child.ParentID, parent.SpanID)
		}
		if child.TraceID != parent.TraceID {
			t.Errorf("child[%d].TraceID = %q, want %q", r, child.TraceID, parent.TraceID)
		}
		if child.Attrs["rank"] != "TP"+strconv.Itoa(r) {
			t.Errorf("child[%d].rank = %v, want TP%d", r, child.Attrs["rank"], r)
		}
		if child.Attrs["window"] != "steady" {
			t.Errorf("child[%d].window = %v, want steady", r, child.Attrs["window"])
		}
		wantStraggler := r == 1
		if child.Attrs["straggler"] != wantStraggler {
			t.Errorf("child[%d].straggler = %v, want %v", r, child.Attrs["straggler"], wantStraggler)
		}
		wantWait := int64(200 * us)
		if r == 1 {
			wantWait = 0
		}
		if got := mustInt64Attr(t, child.Attrs, "collective_wait_ns"); got != wantWait {
			t.Errorf("child[%d].collective_wait_ns = %d, want %d", r, got, wantWait)
		}
		wantBusy := int64(2_000*us - idleNs)
		wantCompute := wantBusy - wantWait
		if got := mustInt64Attr(t, child.Attrs, "compute_ns"); got != wantCompute {
			t.Errorf("child[%d].compute_ns = %d, want %d", r, got, wantCompute)
		}
	}
}

func TestRankStepReportOTLPSpansControls(t *testing.T) {
	// Empty / nil report fails closed with ErrEmptyOTLPBatch.
	if _, err := (*RankStepReport)(nil).OTLPSpans(nil); !errors.Is(err, otlp.ErrEmptyOTLPBatch) {
		t.Fatalf("nil report err = %v, want ErrEmptyOTLPBatch", err)
	}
	if _, err := (&RankStepReport{}).OTLPSpans(nil); !errors.Is(err, otlp.ErrEmptyOTLPBatch) {
		t.Fatalf("empty report err = %v, want ErrEmptyOTLPBatch", err)
	}

	// Inverted rank timestamps fail closed with ErrInvertedStageSpan.
	inv := &RankStepReport{
		Alignment: AlignClock,
		Steps: []StepBreakdown{
			{
				Index: 0,
				Ranks: []RankStepMetrics{
					{Name: "r0", StartNanos: 500, EndNanos: 400},
				},
			},
		},
	}
	if _, err := inv.OTLPSpans(nil); !errors.Is(err, otlp.ErrInvertedStageSpan) {
		t.Fatalf("inverted report err = %v, want ErrInvertedStageSpan", err)
	}

	// Negative aligned timestamps rebase cleanly while preserving durations.
	neg := &RankStepReport{
		Alignment: AlignCollective,
		Steps: []StepBreakdown{
			{
				Index: 0,
				Ranks: []RankStepMetrics{
					{Name: "r0", StartNanos: -100, EndNanos: 900, SpanNanos: 1000, BusyNanos: 800},
					{Name: "r1", StartNanos: -50, EndNanos: 950, SpanNanos: 1000, BusyNanos: 800},
				},
			},
		},
	}
	spans, err := neg.OTLPSpans(nil)
	if err != nil {
		t.Fatalf("negative rebase err: %v", err)
	}
	if spans[0].Start != 0 || spans[0].End != 1050 {
		t.Errorf("rebased parent = [%d, %d], want [0, 1050]", spans[0].Start, spans[0].End)
	}
	if spans[1].Start != 0 || spans[1].End != 1000 {
		t.Errorf("rebased r0 = [%d, %d], want [0, 1000]", spans[1].Start, spans[1].End)
	}
	if spans[2].Start != 50 || spans[2].End != 1050 {
		t.Errorf("rebased r1 = [%d, %d], want [50, 1050]", spans[2].Start, spans[2].End)
	}
}

func mustInt64Attr(t *testing.T, attrs map[string]any, key string) int64 {
	t.Helper()
	v, ok := attrs[key]
	if !ok {
		t.Fatalf("missing attribute %q", key)
	}
	switch n := v.(type) {
	case int:
		return int64(n)
	case int64:
		return n
	case json.Number:
		i, err := n.Int64()
		if err != nil {
			t.Fatalf("attr %q json.Number(%q): %v", key, n, err)
		}
		return i
	default:
		t.Fatalf("attr %q unexpected type %T (%v)", key, v, v)
		return 0
	}
}
