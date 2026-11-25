package advise

import (
	"bytes"
	"encoding/json"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func buildGraphTraceRankCapture(t *testing.T, pid uint64, dev uint32, spans [][2]uint64) *obsprofcore.Capture {
	t.Helper()
	var buf bytes.Buffer
	var seq uint64
	var session [16]byte
	session[0] = 7
	add := func(kind uint16, payload map[string]any) {
		seq++
		raw, err := json.Marshal(payload)
		if err != nil {
			t.Fatal(err)
		}
		if err := wire.Write(&buf, wire.Record{
			Kind:      kind,
			Identity:  wire.Identity{Session: session, Process: pid, Generation: 1},
			Sequence:  seq,
			Timestamp: seq * 1000,
			Payload:   raw,
		}, wire.Limits{}); err != nil {
			t.Fatal(err)
		}
	}
	add(wire.KindBootstrap, map[string]any{"kind": "bootstrap"})
	add(wire.KindCapability, map[string]any{"kind": "capability", "graph_trace_mode": "graph", "graph_traces": true})
	for i, sp := range spans {
		add(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "graph_trace", "valid": true,
			"name": "", "start": sp[0], "end": sp[1],
			"device": dev, "context": 1, "stream": 7, "correlation": uint32(i + 1), "graph_id": uint32(42),
		})
	}
	add(wire.KindFinalized, map[string]any{"kind": "finalized", "state": "collected"})
	return &obsprofcore.Capture{
		Files: map[string][]byte{
			"capture.journal": buf.Bytes(),
		},
	}
}

func TestAnalyzeRanksGraphTraceSpan(t *testing.T) {
	r0 := buildGraphTraceRankCapture(t, 100, 0, [][2]uint64{
		{1_000_000, 2_500_000},
		{3_000_000, 4_500_000},
	})
	r1 := buildGraphTraceRankCapture(t, 101, 1, [][2]uint64{
		{1_000_000, 2_600_000},
		{3_000_000, 4_600_000},
	})
	rep, err := AnalyzeRanks([]Rank{
		{Name: "rank0", Capture: r0},
		{Name: "rank1", Capture: r1},
	}, AlignClock)
	if err != nil {
		t.Fatalf("AnalyzeRanks: %v", err)
	}
	if rep.Ranks == nil || len(rep.Ranks.Ranks) != 2 {
		t.Fatalf("unexpected ranks summary: %+v", rep.Ranks)
	}
	// rank0: span = 4.5ms - 1.0ms = 3.5ms, compute (busy union of graph envelopes) = 1.5ms + 1.5ms = 3.0ms.
	if got := rep.Ranks.Ranks[0].SpanNanos; got != 3_500_000 {
		t.Errorf("rank0 SpanNanos = %d, want 3500000", got)
	}
	if got := rep.Ranks.Ranks[0].ComputeNanos; got != 3_000_000 {
		t.Errorf("rank0 ComputeNanos = %d, want 3000000", got)
	}
	// rank1: span = 4.6ms - 1.0ms = 3.6ms, compute = 1.6ms + 1.6ms = 3.2ms.
	if got := rep.Ranks.Ranks[1].SpanNanos; got != 3_600_000 {
		t.Errorf("rank1 SpanNanos = %d, want 3600000", got)
	}
	if got := rep.Ranks.Ranks[1].ComputeNanos; got != 3_200_000 {
		t.Errorf("rank1 ComputeNanos = %d, want 3200000", got)
	}
}
