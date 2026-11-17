package loadprofilecmd

import (
	"encoding/json"
	"io"
	"os"
	"strings"
	"testing"
)

const steps = `{"step_id":1,"wall_start_unix_ns":0,"wall_end_unix_ns":1000000000,"prompt_parts":[{"req_id":"a","prompt_len":4,"first_chunk":true,"queued_wait_us":0}]}
{"step_id":2,"wall_start_unix_ns":1000000000,"wall_end_unix_ns":2000000000}
`

func capture(t *testing.T, args ...string) (map[string]any, error) {
	t.Helper()
	r, w, err := os.Pipe()
	if err != nil {
		t.Fatal(err)
	}
	stdout := os.Stdout
	os.Stdout = w
	err = run(args)
	os.Stdout = stdout
	w.Close()
	b, _ := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	var m map[string]any
	if err := json.Unmarshal(b, &m); err != nil {
		t.Fatalf("output is not JSON: %v\n%s", err, b)
	}
	return m, nil
}

func TestRun(t *testing.T) {
	name := t.TempDir() + "/x.steps.jsonl"
	if err := os.WriteFile(name, []byte(steps), 0o666); err != nil {
		t.Fatal(err)
	}
	m, err := capture(t, "-commit", "c1", "-model", "m1", "-device", "d1", "-window", "1s", name)
	if err != nil {
		t.Fatal(err)
	}
	run, _ := m["run"].(map[string]any)
	if run["commit"] != "c1" || run["model"] != "m1" || run["device"] != "d1" {
		t.Errorf("run = %v", m["run"])
	}
	if b, _ := json.Marshal(m["owed"]); strings.Contains(string(b), "run_identity") {
		t.Errorf("owed = %s, still owes run_identity", b)
	}
	if w, _ := m["windows"].([]any); len(w) != 2 || m["window"] != "1s" {
		t.Errorf("window %v windows %v, want 2 windows of 1s", m["window"], m["windows"])
	}
	if src, _ := m["source"].(map[string]any); src["path"] != "x.steps.jsonl" {
		t.Errorf("source = %v", m["source"])
	}

	m, err = capture(t, name)
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := m["run"]; ok {
		t.Errorf("run = %v without identity flags", m["run"])
	}
	if _, ok := m["windows"]; ok {
		t.Errorf("windows = %v without -window", m["windows"])
	}
	if b, _ := json.Marshal(m["owed"]); !strings.Contains(string(b), "run_identity") {
		t.Errorf("owed = %s, want run_identity", b)
	}
}

func TestRunErrors(t *testing.T) {
	name := t.TempDir() + "/x.steps.jsonl"
	if err := os.WriteFile(name, []byte(steps), 0o666); err != nil {
		t.Fatal(err)
	}
	for _, args := range [][]string{{}, {name, name}, {"-window", "-1s", name}, {"/nonexistent/steps.jsonl"}} {
		if _, err := capture(t, args...); err == nil {
			t.Errorf("run(%q) succeeded", args)
		}
	}
}
