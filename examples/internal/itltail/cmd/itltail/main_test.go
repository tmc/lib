package main

import (
	"bytes"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/examples/internal/itltail"
)

const stepsJSONL = `{"step_id":1,"wall_ms":11.1,"gpu_ms":11,"decode_rows":1,"graph_or_eager":"graph_hit"}
{"step_id":2,"wall_ms":11.1,"gpu_ms":11,"decode_rows":1,"graph_or_eager":"graph_hit"}
{"step_id":3,"wall_ms":14.3,"gpu_ms":11,"decode_rows":1,"graph_or_eager":"graph_capture","host_phases":{"graph_capture_us":3200}}
`

func mkPoint(c int, valid bool) map[string]any {
	return map[string]any{"concurrency": c, "valid": valid, "invalid": "errors", "requests": []map[string]any{
		{"server_req_id": "a", "itl_s": []float64{0.0111, 0.0143}, "token_step_ids": []int{1, 2, 3}},
	}}
}

func TestRun(t *testing.T) {
	dir := t.TempDir()
	steps := filepath.Join(dir, "steps.jsonl")
	if err := os.WriteFile(steps, []byte(stepsJSONL), 0o644); err != nil {
		t.Fatal(err)
	}
	record := func(points ...map[string]any) string {
		data, err := json.Marshal(map[string]any{"points": points})
		if err != nil {
			t.Fatal(err)
		}
		path := filepath.Join(t.TempDir(), "servebench.json")
		if err := os.WriteFile(path, data, 0o644); err != nil {
			t.Fatal(err)
		}
		return path
	}

	var out bytes.Buffer
	if err := run([]string{"-steps", steps, "-c", "1", record(mkPoint(1, true), mkPoint(4, true))}, &out); err != nil {
		t.Fatal(err)
	}
	var a itltail.Attribution
	if err := json.Unmarshal(out.Bytes(), &a); err != nil {
		t.Fatal(err)
	}
	if a.Samples != 2 || a.BaselineMs != 11 || a.AboveP99.Count != 1 || a.AboveP99.PrimaryCounts[itltail.GraphCapture] != 1 {
		t.Errorf("attribution %s", out.Bytes())
	}
	if !strings.Contains(out.String(), `"tail_above_p95"`) || !strings.Contains(out.String(), `"primary_share_pct"`) {
		t.Errorf("output lacks lane 58 field names:\n%s", out.Bytes())
	}

	for _, tt := range []struct {
		name string
		args []string
	}{
		{"invalid point", []string{"-steps", steps, record(mkPoint(1, false))}},
		{"ambiguous point", []string{"-steps", steps, record(mkPoint(1, true), mkPoint(4, true))}},
		{"absent point", []string{"-steps", steps, "-c", "16", record(mkPoint(1, true))}},
		{"no step log", []string{record(mkPoint(1, true))}},
	} {
		if err := run(tt.args, &out); err == nil {
			t.Errorf("%s: no error", tt.name)
		}
	}
}
