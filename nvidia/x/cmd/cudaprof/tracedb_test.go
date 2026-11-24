package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestTraceDBLoadSQLAndNDJSON(t *testing.T) {
	pprofPath := mixedLaunchCapture(t, map[uint64]string{
		20: "sglang::scheduler_TP0",
		21: "sglang::scheduler_TP1",
	})

	// 1. Default SQL format to stdout.
	var sqlBuf bytes.Buffer
	if err := runTraceDBCommand([]string{
		"load", "-format", "sql", "-run-id", "run-99", "-generation-id", "gen-3", "-service", "sglang", pprofPath,
	}, &sqlBuf); err != nil {
		t.Fatalf("runTraceDBCommand sql: %v", err)
	}
	sqlOut := sqlBuf.String()
	if !strings.Contains(sqlOut, "INSERT INTO otel_traces (") {
		t.Fatalf("SQL output missing otel_traces INSERT:\n%s", sqlOut)
	}
	for _, want := range []string{"'decode_attn'", "'decode_ffn'", "'prefill_gemm'", "'run-99'", "'gen-3'", "'sglang'"} {
		if !strings.Contains(sqlOut, want) {
			t.Errorf("SQL output missing %s", want)
		}
	}

	// 2. NDJSON format written to -out file.
	ndjsonPath := filepath.Join(t.TempDir(), "out.ndjson")
	var stdout bytes.Buffer
	if err := runTraceDBCommand([]string{
		"load", "-format", "ndjson", "-out", ndjsonPath, "-run-id", "run-99", pprofPath,
	}, &stdout); err != nil {
		t.Fatalf("runTraceDBCommand ndjson: %v", err)
	}
	if stdout.Len() != 0 {
		t.Errorf("expected empty stdout when -out is set, got %q", stdout.String())
	}
	raw, err := os.ReadFile(ndjsonPath)
	if err != nil {
		t.Fatalf("read %s: %v", ndjsonPath, err)
	}
	lines := strings.Split(strings.TrimSpace(string(raw)), "\n")
	if len(lines) < 4 {
		t.Fatalf("expected at least 4 NDJSON lines, got %d", len(lines))
	}
	var traceRows int
	for i, line := range lines {
		var obj map[string]any
		if err := json.Unmarshal([]byte(line), &obj); err != nil {
			t.Fatalf("NDJSON line %d invalid JSON: %v", i, err)
		}
		if obj["table"] == "otel_traces" {
			traceRows++
			if obj["run_id"] != "run-99" {
				t.Errorf("line %d run_id = %v, want run-99", i, obj["run_id"])
			}
		}
	}
	if traceRows == 0 {
		t.Errorf("expected otel_traces rows in NDJSON output")
	}

	// 3. Invalid format rejected.
	if err := runTraceDBCommand([]string{"load", "-format", "csv", pprofPath}, &stdout); err == nil {
		t.Errorf("expected error for invalid -format csv")
	}

	// 4. Command registered in lookupCommand.
	if _, ok := lookupCommand("tracedb"); !ok {
		t.Errorf("tracedb command not registered in commands()")
	}
}
