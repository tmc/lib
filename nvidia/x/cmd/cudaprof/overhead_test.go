package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/advise"
)

func writeOverheadTestCapture(t *testing.T, dir, name string, mode string, offered, dropped uint64, flushes uint64, flushNS, flushMaxNS uint64) string {
	t.Helper()
	makeJournal := func(pid uint64) []byte {
		var buf bytes.Buffer
		var seq uint64
		session := [16]byte{9, 8, 7, 6}
		add := func(kind uint16, ts uint64, payload any) {
			seq++
			raw, err := json.Marshal(payload)
			if err != nil {
				t.Fatalf("marshal payload: %v", err)
			}
			rec := wire.Record{
				Session:    session,
				Process:    pid,
				Generation: 1,
				Sequence:   seq,
				Kind:       kind,
				Timestamp:  ts,
				Payload:    raw,
			}
			b, err := rec.MarshalBinary(wire.Limits{MaxRecords: 1 << 20})
			if err != nil {
				t.Fatalf("marshal wire: %v", err)
			}
			buf.Write(b)
		}
		add(wire.KindCapability, 1_000, map[string]any{
			"kind":               "capability",
			"graph_traces":       mode == "graph",
			"graph_trace_mode":   mode,
			"api_record_mode":    "referenced",
			"buffer_bytes":       4 << 20,
			"buffer_count":       32,
			"device_active_note": true,
		})
		subtype := "kernel"
		if mode == "graph" {
			subtype = "graph_trace"
		}
		add(wire.KindActivity, 1_000_000_000, map[string]any{
			"kind":     "activity",
			"subtype":  subtype,
			"name":     "decode_step",
			"valid":    true,
			"device":   0,
			"stream":   7,
			"graph_id": 3,
			"start":    uint64(1_000_000_000),
			"end":      uint64(1_100_000_000),
		})
		add(wire.KindFinalized, 1_100_000_500, map[string]any{
			"state":              "collected",
			"activity":           offered - dropped,
			"offered":            offered,
			"retained":           offered - dropped,
			"dropped":            dropped,
			"native_dropped":     dropped,
			"flushes":            flushes,
			"flush_nanos":        flushNS,
			"flush_max_nanos":    flushMaxNS,
			"callbacks":          4,
			"callback_nanos":     4_000_000,
			"callback_max_nanos": 1_500_000,
			"buffer_pool": map[string]any{
				"buffers":      32,
				"buffer_bytes": 4 << 20,
				"granted":      8,
				"exhausted":    0,
				"high_water":   6,
				"touched":      6,
			},
		})
		return buf.Bytes()
	}

	status := map[string]any{
		"capture_success":  true,
		"run_completeness": "complete",
		"activity_records": 2 * (offered - dropped),
		"dropped_records":  2 * dropped,
		"process_completeness": map[string]any{
			"generations": []map[string]any{
				{"process": 201, "generation": 1, "selected": true, "command": "sglang::scheduler_TP0"},
				{"process": 202, "generation": 1, "selected": true, "command": "sglang::scheduler_TP1"},
			},
		},
	}
	cap := testCapture(map[string][]byte{
		"worker-process-201-1-capture.journal": makeJournal(201),
		"worker-process-202-1-capture.journal": makeJournal(202),
	}, status)
	out := filepath.Join(dir, name)
	f, err := os.Create(out)
	if err != nil {
		t.Fatalf("create %s: %v", out, err)
	}
	if err := cudaprof.Write(f, cap); err != nil {
		_ = f.Close()
		t.Fatalf("Write(%s): %v", out, err)
	}
	if err := f.Close(); err != nil {
		t.Fatalf("close %s: %v", out, err)
	}
	return out
}

func TestOverheadCommandTableAndJSON(t *testing.T) {
	dir := t.TempDir()
	nodePath := writeOverheadTestCapture(t, dir, "node.pprof", "node", 15000, 0, 2, 10_000_000, 7_000_000)

	var jsonBuf bytes.Buffer
	if err := runOverheadCommand([]string{"-rank-pattern", `TP\d+`, "-json", nodePath}, &jsonBuf); err != nil {
		t.Fatalf("runOverheadCommand -json: %v", err)
	}
	var rep advise.OverheadReport
	if err := json.Unmarshal(jsonBuf.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal overhead json: %v\n%s", err, jsonBuf.String())
	}
	if len(rep.Ranks) != 2 {
		t.Fatalf("ranks = %d, want 2", len(rep.Ranks))
	}
	if rep.Ranks[0].Rank != "TP0" || rep.Ranks[1].Rank != "TP1" {
		t.Errorf("rank names = [%q, %q], want [TP0, TP1]", rep.Ranks[0].Rank, rep.Ranks[1].Rank)
	}
	if rep.Summary.GraphTraceMode != "node" || rep.Summary.TaxLevel != "high" {
		t.Errorf("summary = %+v, want mode=node tax=high", rep.Summary)
	}
	if rep.Summary.FlushCount != 4 || rep.Summary.FlushMaxNanos != 7_000_000 {
		t.Errorf("flush summary = count:%d max:%d, want count:4 max:7000000", rep.Summary.FlushCount, rep.Summary.FlushMaxNanos)
	}

	var tableBuf bytes.Buffer
	if err := runOverheadCommand([]string{"-rank-pattern", `TP\d+`, nodePath}, &tableBuf); err != nil {
		t.Fatalf("runOverheadCommand table: %v", err)
	}
	out := tableBuf.String()
	for _, want := range []string{"TP0", "TP1", "node", "TOTAL", "--graph-trace=graph"} {
		if !strings.Contains(out, want) {
			t.Errorf("table output missing %q:\n%s", want, out)
		}
	}
}

func TestOverheadCommandLossyAndSummaryDir(t *testing.T) {
	dir := t.TempDir()
	lossyPath := writeOverheadTestCapture(t, dir, "lossy.pprof", "graph", 1000, 250, 3, 15_000_000, 8_000_000)

	var jsonBuf bytes.Buffer
	if err := runOverheadCommand([]string{"-json", lossyPath}, &jsonBuf); err != nil {
		t.Fatalf("runOverheadCommand lossy: %v", err)
	}
	var rep advise.OverheadReport
	if err := json.Unmarshal(jsonBuf.Bytes(), &rep); err != nil {
		t.Fatalf("unmarshal: %v", err)
	}
	if rep.Summary.DroppedRecords != 500 {
		t.Errorf("dropped = %d, want 500", rep.Summary.DroppedRecords)
	}
	if rep.Summary.TaxLevel != "high" {
		t.Errorf("tax = %q, want high", rep.Summary.TaxLevel)
	}

	// Verify writeSummaryDir emits overhead.json cleanly.
	sumDir := filepath.Join(dir, "summary")
	if err := writeSummaryDir(sumDir, captureOptions{Output: lossyPath}, &captureStatus{}); err != nil {
		t.Fatalf("writeSummaryDir: %v", err)
	}
	raw, err := os.ReadFile(filepath.Join(sumDir, "overhead.json"))
	if err != nil {
		t.Fatalf("read overhead.json: %v", err)
	}
	var sumRep advise.OverheadReport
	if err := json.Unmarshal(raw, &sumRep); err != nil {
		t.Fatalf("unmarshal overhead.json: %v\n%s", err, raw)
	}
	if sumRep.Summary.GraphTraceMode != "graph" || sumRep.Summary.DroppedRecords != 500 {
		t.Errorf("overhead.json summary = %+v, want mode=graph dropped=500", sumRep.Summary)
	}
}
