package tracecheckcmd

import (
	"bytes"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

const spansJSONL = `{"trace_id":"0102030405060708090a0b0c0d0e0f10","span_id":"0102030405060708","name":"step 0","start_ns":10,"end_ns":20,"attrs":{"span_kind":"step","serve.decode_rows":4}}
{"trace_id":"0102030405060708090a0b0c0d0e0f10","span_id":"0102030405060709","name":"step 1","start_ns":20,"end_ns":30,"attrs":{"span_kind":"step"}}
`

func TestRun(t *testing.T) {
	dir := t.TempDir()
	write := func(name, data string) string {
		t.Helper()
		p := filepath.Join(dir, name)
		if err := os.WriteFile(p, []byte(data), 0o644); err != nil {
			t.Fatal(err)
		}
		return p
	}
	spans := write("spans.jsonl", spansJSONL)
	tests := []struct {
		name   string
		args   []string
		code   int
		stdout string
		stderr string
	}{
		{"holds", []string{"-claims", write("ok.json", `[{"name":"steps","kind":"step","count":2,"timed":true}]`), spans}, 0, "ok 1 claims over 2 spans\n", ""},
		{"fails", []string{"-claims", write("bad.json", `[{"name":"steps","kind":"step","count":3,"keys":["serve.decode_rows"]}]`), spans}, 1,
			"FAIL claim \"steps\": 2 spans, report says 3\nFAIL claim \"steps\": serve.decode_rows missing on 1 of 2 spans\n", ""},
		{"bad claims", []string{"-claims", write("typo.json", `[{"name":"steps","kind":"step","keys":["serve.decode_row"]}]`), spans}, 2, "", "unregistered key"},
		{"missing spans", []string{"-claims", write("ok2.json", `[{"name":"steps","kind":"step","count":2}]`), filepath.Join(dir, "nope")}, 2, "", "no such file"},
		{"no claims flag", []string{spans}, 2, "", "usage"},
		{"no spans arg", []string{"-claims", "x.json"}, 2, "", "usage"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var stdout, stderr bytes.Buffer
			code := run(tt.args, &stdout, &stderr)
			if code != tt.code || stdout.String() != tt.stdout || !strings.Contains(stderr.String(), tt.stderr) {
				t.Errorf("run = %d, stdout %q, stderr %q; want %d, %q, %q", code, stdout.String(), stderr.String(), tt.code, tt.stdout, tt.stderr)
			}
		})
	}
}
