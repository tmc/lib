package advise

import (
	"bytes"
	"encoding/json"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func buildOverheadJournal(t *testing.T, pid, gen uint64, capPayload map[string]any, activities []map[string]any, diagEvents [][]any, finPayload map[string]any) []byte {
	t.Helper()
	var buf bytes.Buffer
	var seq uint64
	session := [16]byte{1, 2, 3, 4}
	appendRec := func(kind uint16, ts uint64, payload any) {
		seq++
		raw, err := json.Marshal(payload)
		if err != nil {
			t.Fatalf("marshal payload: %v", err)
		}
		rec := wire.Record{
			Session:    session,
			Process:    pid,
			Generation: gen,
			Sequence:   seq,
			Kind:       kind,
			Timestamp:  ts,
			Payload:    raw,
		}
		b, err := rec.MarshalBinary(wire.Limits{MaxRecords: 1 << 20})
		if err != nil {
			t.Fatalf("marshal wire record: %v", err)
		}
		buf.Write(b)
	}
	if capPayload != nil {
		appendRec(wire.KindCapability, 1_000, capPayload)
	}
	for i, act := range activities {
		ts := uint64(2_000 + i*100)
		if s, ok := act["start"].(uint64); ok && s > 0 {
			ts = s
		}
		appendRec(wire.KindActivity, ts, act)
	}
	if len(diagEvents) > 0 {
		appendRec(wire.KindDiag, 5_000, map[string]any{
			"kind":   "diag",
			"type":   "events",
			"events": diagEvents,
		})
	}
	if finPayload != nil {
		appendRec(wire.KindFinalized, 10_000, finPayload)
	}
	return buf.Bytes()
}

func TestAnalyzeOverheadMultiRankNodeVsGraph(t *testing.T) {
	// Node mode: 2 ranks, 100ms window, 15,000 offered records each -> 150,000 rec/s (> 100k/s threshold).
	nodeCap := map[string]any{
		"kind":               "capability",
		"graph_traces":       false,
		"graph_trace_mode":   "node",
		"api_record_mode":    "referenced",
		"buffer_bytes":       4 << 20,
		"buffer_count":       32,
		"device_active_note": true,
	}
	nodeActs := []map[string]any{
		{"kind": "activity", "subtype": "kernel", "valid": true, "start": uint64(1_000_000_000), "end": uint64(1_050_000_000), "graph_id": 7},
		{"kind": "activity", "subtype": "kernel", "valid": true, "start": uint64(1_050_000_000), "end": uint64(1_100_000_000), "graph_id": 7},
	}
	nodeFin := map[string]any{
		"state":              "collected",
		"activity":           12000,
		"offered":            15000,
		"retained":           15000,
		"dropped":            0,
		"flushes":            3,
		"flush_nanos":        12_000_000,
		"flush_max_nanos":    6_000_000,
		"callbacks":          10,
		"callback_nanos":     20_000_000,
		"callback_max_nanos": 4_000_000,
		"buffer_pool": map[string]any{
			"buffers":      32,
			"buffer_bytes": 4 << 20,
			"granted":      16,
			"exhausted":    0,
			"high_water":   8,
			"touched":      8,
		},
	}

	j0 := buildOverheadJournal(t, 101, 1, nodeCap, nodeActs, nil, nodeFin)
	j1 := buildOverheadJournal(t, 102, 1, nodeCap, nodeActs, nil, nodeFin)
	status := map[string]any{
		"capture_success":  true,
		"run_completeness": "complete",
		"process_completeness": map[string]any{
			"generations": []map[string]any{
				{"process": 101, "generation": 1, "selected": true, "command": "sglang::scheduler_TP0"},
				{"process": 102, "generation": 1, "selected": true, "command": "sglang::scheduler_TP1"},
			},
		},
	}
	cap := obsjournaltest.Capture(map[string][]byte{
		"worker-process-101-1-capture.journal": j0,
		"worker-process-102-1-capture.journal": j1,
	}, status)

	rep, err := AnalyzeOverhead(cap, OverheadOptions{
		RankNames: map[[2]uint64]string{
			{101, 1}: "TP0",
			{102, 1}: "TP1",
		},
	})
	if err != nil {
		t.Fatalf("AnalyzeOverhead(node): %v", err)
	}
	if len(rep.Ranks) != 2 {
		t.Fatalf("ranks = %d, want 2", len(rep.Ranks))
	}
	if rep.Summary.GraphTraceMode != "node" {
		t.Errorf("summary graph_trace_mode = %q, want node", rep.Summary.GraphTraceMode)
	}
	if rep.Summary.TaxLevel != "high" {
		t.Errorf("summary tax_level = %q, want high", rep.Summary.TaxLevel)
	}
	if rep.Summary.TotalRecords != 30000 {
		t.Errorf("summary total_records = %d, want 30000", rep.Summary.TotalRecords)
	}
	if math.Abs(rep.Ranks[0].RecordsPerSec-150_000) > 1.0 {
		t.Errorf("rank0 rec/s = %.1f, want 150000", rep.Ranks[0].RecordsPerSec)
	}
	if rep.Ranks[0].Flush.Source != "finalized" || rep.Ranks[0].Flush.Count != 3 || rep.Ranks[0].Flush.MaxNanos != 6_000_000 {
		t.Errorf("rank0 flush = %+v, want source=finalized count=3 max=6ms", rep.Ranks[0].Flush)
	}
	if math.Abs(rep.Ranks[0].Flush.MeanNanos-4_000_000) > 1.0 {
		t.Errorf("rank0 flush mean = %.1f, want 4000000", rep.Ranks[0].Flush.MeanNanos)
	}
	foundGraphRec := false
	for _, rec := range rep.Summary.Recommendations {
		if strings.Contains(rec, "--graph-trace=graph") {
			foundGraphRec = true
			break
		}
	}
	if !foundGraphRec {
		t.Errorf("expected --graph-trace=graph recommendation, got %v", rep.Summary.Recommendations)
	}

	// Graph mode: same 100ms window, 500 offered records -> 5,000 rec/s -> low tax.
	graphCap := map[string]any{
		"kind":               "capability",
		"graph_traces":       true,
		"graph_trace_mode":   "graph",
		"api_record_mode":    "referenced",
		"buffer_bytes":       4 << 20,
		"buffer_count":       32,
		"device_active_note": true,
	}
	graphActs := []map[string]any{
		{"kind": "activity", "subtype": "graph_trace", "valid": true, "start": uint64(1_000_000_000), "end": uint64(1_100_000_000), "graph_id": 7},
	}
	graphFin := map[string]any{
		"state":           "collected",
		"activity":        400,
		"offered":         500,
		"retained":        500,
		"dropped":         0,
		"flushes":         1,
		"flush_nanos":     500_000,
		"flush_max_nanos": 500_000,
		"buffer_pool": map[string]any{
			"buffers":      32,
			"buffer_bytes": 4 << 20,
			"granted":      2,
			"exhausted":    0,
			"high_water":   1,
			"touched":      2,
		},
	}
	gCap := obsjournaltest.Capture(map[string][]byte{
		"worker-process-101-1-capture.journal": buildOverheadJournal(t, 101, 1, graphCap, graphActs, nil, graphFin),
		"worker-process-102-1-capture.journal": buildOverheadJournal(t, 102, 1, graphCap, graphActs, nil, graphFin),
	}, status)

	gRep, err := AnalyzeOverhead(gCap, OverheadOptions{})
	if err != nil {
		t.Fatalf("AnalyzeOverhead(graph): %v", err)
	}
	if gRep.Summary.GraphTraceMode != "graph" {
		t.Errorf("graph summary mode = %q, want graph", gRep.Summary.GraphTraceMode)
	}
	if gRep.Summary.TaxLevel != "low" {
		t.Errorf("graph summary tax = %q, want low (recs=%v)", gRep.Summary.TaxLevel, gRep.Summary.Recommendations)
	}
	if len(gRep.Summary.Recommendations) != 0 {
		t.Errorf("expected no recommendations for clean graph capture, got %v", gRep.Summary.Recommendations)
	}
}

func TestAnalyzeOverheadDroppedRecordsAndDiagFlushes(t *testing.T) {
	capPayload := map[string]any{
		"kind":               "capability",
		"graph_traces":       false,
		"graph_trace_mode":   "node",
		"buffer_bytes":       4 << 20,
		"buffer_count":       4,
		"device_active_note": true,
	}
	acts := []map[string]any{
		{"kind": "activity", "subtype": "kernel", "valid": true, "start": uint64(2_000_000_000), "end": uint64(3_000_000_000), "graph_id": 1},
		{"kind": "activity", "subtype": "overhead", "valid": true, "start": uint64(2_100_000_000), "end": uint64(2_105_000_000)},
	}
	// Older agent without finalized flushes field, but with diag cupti_flush spans.
	diagEvents := [][]any{
		{"cupti_flush", uint64(2_200_000_000), uint64(2_210_000_000), uint64(0), uint32(0), uint64(42)},
		{"cupti_flush", uint64(2_800_000_000), uint64(2_830_000_000), uint64(0), uint32(0), uint64(42)},
	}
	finPayload := map[string]any{
		"state":                  "collected",
		"activity":               8000,
		"offered":                10000,
		"retained":               8000,
		"dropped":                2000,
		"native_dropped":         1800,
		"queue_dropped":          200,
		"backpressure_waits":     5,
		"backpressure_nanos":     15_000_000,
		"backpressure_max_nanos": 5_000_000,
		"buffer_pool": map[string]any{
			"buffers":      4,
			"buffer_bytes": 4 << 20,
			"granted":      12,
			"exhausted":    3,
			"high_water":   4,
			"touched":      4,
		},
	}
	j := buildOverheadJournal(t, 555, 1, capPayload, acts, diagEvents, finPayload)
	// Notice dropped_records > 0 in capture-status.json: AnalyzeOverhead MUST accept it.
	cap := obsjournaltest.Capture(map[string][]byte{
		"capture.journal": j,
	}, map[string]any{
		"capture_success":  true,
		"run_completeness": "partial",
		"dropped_records":  2000,
		"activity_records": 8000,
	})

	rep, err := AnalyzeOverhead(cap, OverheadOptions{})
	if err != nil {
		t.Fatalf("AnalyzeOverhead(lossy): %v", err)
	}
	if len(rep.Ranks) != 1 {
		t.Fatalf("ranks = %d, want 1", len(rep.Ranks))
	}
	rk := rep.Ranks[0]
	if rk.DroppedRecords != 2000 || math.Abs(rk.DropRatePct-20.0) > 0.01 {
		t.Errorf("dropped = %d (%.2f%%), want 2000 (20.00%%)", rk.DroppedRecords, rk.DropRatePct)
	}
	if rk.Flush.Source != "diag" || rk.Flush.Count != 2 || rk.Flush.TotalNanos != 40_000_000 || rk.Flush.MaxNanos != 30_000_000 {
		t.Errorf("diag flush = %+v, want source=diag count=2 total=40ms max=30ms", rk.Flush)
	}
	if rk.Buffer.FillPct != 100.0 || rk.Buffer.Exhausted != 3 {
		t.Errorf("buffer = %+v, want fill=100%% exhausted=3", rk.Buffer)
	}
	if rk.CUPTIOverheadNanos != 5_000_000 {
		t.Errorf("cupti_overhead_nanos = %d, want 5000000", rk.CUPTIOverheadNanos)
	}
	if rk.TaxLevel != "high" {
		t.Errorf("tax_level = %q, want high", rk.TaxLevel)
	}

	var table bytes.Buffer
	if err := FormatOverheadTable(&table, rep); err != nil {
		t.Fatalf("FormatOverheadTable: %v", err)
	}
	out := table.String()
	for _, want := range []string{"RANK", "MODE", "REC/S", "DROP%", "FLUSH_MAX", "BUF_FILL", "TOTAL", "Recommendations:"} {
		if !strings.Contains(out, want) {
			t.Errorf("table missing %q:\n%s", want, out)
		}
	}
}

func TestAnalyzeOverheadStatusOnlyFallback(t *testing.T) {
	statusRaw, err := json.Marshal(map[string]any{
		"status": map[string]any{
			"activity_records": 50000,
			"dropped_records":  500,
			"capability": map[string]any{
				"graph_trace_mode": "node",
				"buffer_count":     32,
				"buffer_bytes":     4 << 20,
			},
			"phase_receipt": map[string]any{
				"duration_nanos": 250_000_000,
			},
		},
	})
	if err != nil {
		t.Fatalf("marshal status: %v", err)
	}
	cap := &obsprofcore.Capture{
		Files: map[string][]byte{
			"capture-status.json": statusRaw,
		},
	}
	rep, err := AnalyzeOverhead(cap, OverheadOptions{})
	if err != nil {
		t.Fatalf("AnalyzeOverhead(status-only): %v", err)
	}
	if len(rep.Ranks) != 1 {
		t.Fatalf("ranks = %d, want 1", len(rep.Ranks))
	}
	if rep.Ranks[0].GraphTraceMode != "node" {
		t.Errorf("mode = %q, want node", rep.Ranks[0].GraphTraceMode)
	}
	if rep.Ranks[0].Flush.Source != "unmeasured" {
		t.Errorf("flush source = %q, want unmeasured", rep.Ranks[0].Flush.Source)
	}
	if rep.Summary.TaxLevel != "high" {
		t.Errorf("tax = %q, want high", rep.Summary.TaxLevel)
	}
}

func TestAnalyzeOverheadFlushPctNotConflatedWithCallbacks(t *testing.T) {
	// Regression test: 174 ms flush in a 5.7 s capture is 3.05% (~3.1%), NOT 97.4%,
	// even when cumulative buffer-completed callback time is 5.5518 s (97.4%).
	capPayload := map[string]any{
		"kind":               "capability",
		"graph_traces":       true,
		"graph_trace_mode":   "graph",
		"api_record_mode":    "referenced",
		"buffer_bytes":       4 << 20,
		"buffer_count":       32,
		"device_active_note": true,
	}
	acts := []map[string]any{
		{"kind": "activity", "subtype": "graph_trace", "valid": true, "start": uint64(1_000_000_000), "end": uint64(6_700_000_000), "graph_id": 1},
	}
	finWithHighCallback := map[string]any{
		"state":              "collected",
		"activity":           100_000,
		"offered":            100_000,
		"retained":           100_000,
		"dropped":            0,
		"flushes":            12,
		"flush_nanos":        uint64(174_000_000),
		"flush_max_nanos":    uint64(25_000_000),
		"callbacks":          120,
		"callback_nanos":     uint64(5_551_800_000),
		"callback_max_nanos": uint64(60_000_000),
		"buffer_pool": map[string]any{
			"buffers":      32,
			"buffer_bytes": 4 << 20,
			"granted":      120,
			"exhausted":    0,
			"high_water":   8,
			"touched":      8,
		},
	}

	j := buildOverheadJournal(t, 701, 1, capPayload, acts, nil, finWithHighCallback)
	cap := obsjournaltest.Capture(map[string][]byte{
		"worker-process-701-1-capture.journal": j,
	}, map[string]any{
		"capture_success":  true,
		"run_completeness": "complete",
	})

	rep, err := AnalyzeOverhead(cap, OverheadOptions{})
	if err != nil {
		t.Fatalf("AnalyzeOverhead: %v", err)
	}
	if len(rep.Ranks) != 1 {
		t.Fatalf("ranks = %d, want 1", len(rep.Ranks))
	}
	rk := rep.Ranks[0]
	wantFlushPct := 100.0 * 174_000_000.0 / 5_700_000_000.0 // 3.0526%
	if math.Abs(rk.FlushTimePct-wantFlushPct) > 0.05 {
		t.Errorf("rank FlushTimePct = %.3f%%, want ~%.2f%%", rk.FlushTimePct, wantFlushPct)
	}
	if math.Abs(rep.Summary.FlushMaxPct-wantFlushPct) > 0.05 {
		t.Errorf("summary FlushMaxPct = %.3f%%, want ~%.2f%%", rep.Summary.FlushMaxPct, wantFlushPct)
	}
	if math.Abs(rk.CallbackTimePct-97.4) > 0.1 {
		t.Errorf("rank CallbackTimePct = %.2f%%, want ~97.4%%", rk.CallbackTimePct)
	}
	for _, rec := range rep.Summary.Recommendations {
		if strings.Contains(rec, "flush") && strings.Contains(rec, "97.4%") {
			t.Errorf("flush recommendation wrongly reported callback %% (97.4%%): %s", rec)
		}
	}
	var table bytes.Buffer
	if err := FormatOverheadTable(&table, rep); err != nil {
		t.Fatalf("FormatOverheadTable: %v", err)
	}
	out := table.String()
	for _, want := range []string{"FLUSH%", "174.00 ms", "3.1%", "5.700 s", "CUPTI buffer callback time reached 97.4%"} {
		if !strings.Contains(out, want) {
			t.Errorf("table missing %q:\n%s", want, out)
		}
	}
}

func TestOverheadFlushUsesAgentWallTime(t *testing.T) {
	const start, wall, flush, gpu = 1_000_000_000, 5_700_000_000, 174_000_000, 178_644_764
	var journal bytes.Buffer
	for i, frame := range []struct {
		kind uint16
		ts   uint64
		data string
	}{
		{wire.KindBootstrap, start, `{"kind":"bootstrap"}`},
		{wire.KindCapability, start + 1, `{"kind":"capability","graph_trace_mode":"graph"}`},
		{wire.KindActivity, start + gpu, `{"subtype":"graph_trace","valid":true,"start":1000000000,"end":1178644764}`},
		{wire.KindFinalized, start + wall, `{"state":"collected","activity":1,"flushes":12,"flush_nanos":174000000}`},
	} {
		r := wire.Record{Process: 701, Generation: 1, Sequence: uint64(i + 1), Kind: frame.kind, Timestamp: frame.ts, Payload: []byte(frame.data)}
		if err := wire.Write(&journal, r, wire.Limits{}); err != nil {
			t.Fatal(err)
		}
	}
	cap := obsjournaltest.Capture(map[string][]byte{"capture.journal": journal.Bytes()}, nil)
	rep, err := AnalyzeOverhead(cap, OverheadOptions{})
	if err != nil {
		t.Fatal(err)
	}
	if len(rep.Ranks) != 1 {
		t.Fatalf("ranks = %d, want 1", len(rep.Ranks))
	}
	rank := rep.Ranks[0]
	want := 100 * float64(flush) / float64(wall)
	if rank.DurationNanos != wall || rank.DurationBasis != "agent_wall" ||
		math.Abs(rank.FlushTimePct-want) > 0.001 || math.Abs(rep.Summary.FlushMaxPct-want) > 0.001 {
		t.Fatalf("duration = %d (%s), flush = %.3f%%, summary = %.3f%%, want %d (agent_wall), %.3f%%",
			rank.DurationNanos, rank.DurationBasis, rank.FlushTimePct, rep.Summary.FlushMaxPct, wall, want)
	}
	var table bytes.Buffer
	if err := FormatOverheadTable(&table, rep); err != nil {
		t.Fatal(err)
	}
	if out := table.String(); !strings.Contains(out, "174.00 ms") ||
		!strings.Contains(out, "5.700 s") || !strings.Contains(out, "3.1%") ||
		strings.Contains(out, "97.4%") {
		t.Fatalf("wrong flush attribution in table:\n%s", out)
	}
}
