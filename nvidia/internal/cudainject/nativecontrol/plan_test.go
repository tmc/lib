package nativecontrol_test

import (
	"bufio"
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/user"
	"path/filepath"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/journal"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
)

// TestPlan checks the launch-plan lines one profiler range writes: every
// call in API order, the pointers and sizes the reader resolves against,
// the host bytes of a write inside the range, a launch's geometry and
// attributes, and a failed call marked at its exit.
func TestPlan(t *testing.T) {
	result, status, captures := runEnv(t, []string{"CUDAPROF_ARGS=1", "CUDAPROF_PLAN=1"}, "plan")
	if status.ExitStatus() != 0 {
		t.Fatalf("harness exited %v", status)
	}
	if result.Fired != 17 {
		t.Fatalf("stub delivered %d callbacks, want 17", result.Fired)
	}
	lines := readPlan(t, filepath.Dir(only(t, captures).path))
	var ops []string
	for _, l := range lines {
		ops = append(ops, l["op"].(string))
	}
	want := "config alloc alloc mark fill copy launch launch attr hazard copy failed mark free end"
	if got := strings.Join(ops, " "); got != want {
		t.Fatalf("ops\n got %s\nwant %s", got, want)
	}
	for i, l := range lines[1 : len(lines)-1] {
		if int(l["seq"].(float64)) != i {
			t.Errorf("line %d has seq %v", i+1, l["seq"])
		}
	}
	check := func(i int, key string, want any) {
		t.Helper()
		got := lines[i][key]
		if f, ok := got.(float64); ok {
			got = int(f)
		}
		if got != want {
			t.Errorf("line %d (%s) %s = %v, want %v", i, lines[i]["op"], key, got, want)
		}
	}
	check(1, "ptr", 0x10000)
	check(1, "bytes", 4096)
	check(1, "kind", "device")
	check(1, "correlation", 501)
	check(4, "dst", 0x20000)
	check(4, "value", 0xab)
	check(4, "count", 64)
	check(5, "dir", "h2d")
	check(5, "dst", 0x10010)
	check(5, "hex", "01020304")
	check(6, "smem", 4096)
	check(6, "stream", 0x5100)
	check(6, "function", 0x4100)
	if g := lines[6]["grid"].([]any); g[0].(float64) != 3 {
		t.Errorf("launch grid %v", g)
	}
	attrs := lines[7]["attrs"].([]any)
	if len(attrs) != 1 || !strings.HasPrefix(attrs[0].(map[string]any)["hex"].(string), "020000000100000001000000") {
		t.Errorf("launch attrs %v, want one cluster attribute of 2x1x1", attrs)
	}
	check(8, "attr", 8)
	check(8, "value", 65536)
	check(9, "what", "wait_event")
	check(10, "dir", "d2h")
	if _, ok := lines[10]["hex"]; ok {
		t.Error("a d2h copy carries host bytes")
	}
	check(11, "result", 1)
	check(13, "ptr", 0x10000)
	check(14, "lost", 0)
}

// TestPlanOff checks that without CUDAPROF_PLAN the agent writes no plan
// file, and that a plan asked for without argument capture is refused in a
// failure record rather than written without parameter bytes.
func TestPlanOff(t *testing.T) {
	_, status, captures := runEnv(t, []string{"CUDAPROF_ARGS=1"}, "plan")
	if status.ExitStatus() != 0 {
		t.Fatalf("harness exited %v", status)
	}
	if _, err := os.Stat(filepath.Join(filepath.Dir(only(t, captures).path), "plan.jsonl")); !os.IsNotExist(err) {
		t.Errorf("plan.jsonl without CUDAPROF_PLAN: %v", err)
	}
	_, status, captures = runEnv(t, []string{"CUDAPROF_PLAN=1"}, "plan")
	if status.ExitStatus() != 0 {
		t.Fatalf("harness exited %v", status)
	}
	c := only(t, captures)
	if _, err := os.Stat(filepath.Join(filepath.Dir(c.path), "plan.jsonl")); !os.IsNotExist(err) {
		t.Errorf("plan.jsonl without CUDAPROF_ARGS: %v", err)
	}
	found := false
	for _, f := range c.failures {
		if strings.Contains(f, "plan capture needs CUDAPROF_ARGS") {
			found = true
		}
	}
	if !found {
		t.Errorf("failures %q, want the plan refusal", c.failures)
	}
}

func readPlan(t *testing.T, dir string) []map[string]any {
	t.Helper()
	f, err := os.Open(filepath.Join(dir, "plan.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	var out []map[string]any
	sc := bufio.NewScanner(f)
	for sc.Scan() {
		var m map[string]any
		if err := json.Unmarshal(sc.Bytes(), &m); err != nil {
			t.Fatalf("plan line %q: %v", sc.Text(), err)
		}
		out = append(out, m)
	}
	return out
}

// TestPlanJournalUnchanged checks that the plan writes only its side file:
// the journal of a run with CUDAPROF_PLAN=1 holds the same records as one
// without it, kind by kind and payload by payload, once the run-dependent
// numbers (timestamps, the process id, the agent's own clock readings) are
// masked. A plan that leaked into the journal would change what cudaprof
// decodes and what a timed capture reports.
func TestPlanJournalUnchanged(t *testing.T) {
	records := func(env ...string) []string {
		_, status, captures := runEnv(t, append([]string{"CUDAPROF_ARGS=1"}, env...), "plan")
		if status.ExitStatus() != 0 {
			t.Fatalf("harness exited %v", status)
		}
		rec, err := journal.Recover(only(t, captures).path, wire.Limits{MaxPayload: 4096, MaxRecords: 1 << 22})
		if err != nil {
			t.Fatal(err)
		}
		var out []string
		for _, r := range rec.Records {
			out = append(out, fmt.Sprintf("%d %d %s", r.Kind, r.Sequence, maskRun(r.Payload)))
		}
		return out
	}
	off, on := records(), records("CUDAPROF_PLAN=1")
	if len(off) != len(on) {
		t.Fatalf("%d records without the plan, %d with it", len(off), len(on))
	}
	for i := range off {
		if off[i] != on[i] {
			t.Errorf("record %d differs:\n off %s\n  on %s", i, off[i], on[i])
		}
	}
}

// maskRun replaces the numbers that differ between two runs of one
// scenario: every JSON number value whose key names a time, a process, or
// how the drain thread happened to batch its writes.
var runNumber = regexp.MustCompile(`"([a-z_]*(time|nanos|_ns|_ms|_at|start|end|pid|clock|elapsed|epoch|drain_)[a-z_]*)":[0-9]+`)

func maskRun(p []byte) []byte {
	return runNumber.ReplaceAll(p, []byte(`"$1":N`))
}

// TestPlanNamesNoHost checks that plan.jsonl names nothing about the
// machine or the person who ran it: no host name, user name, home or
// transport path, and no field that would carry one. ("dir" is a copy's
// direction.)
func TestPlanNamesNoHost(t *testing.T) {
	_, status, captures := runEnv(t, []string{"CUDAPROF_ARGS=1", "CUDAPROF_PLAN=1"}, "plan")
	if status.ExitStatus() != 0 {
		t.Fatalf("harness exited %v", status)
	}
	dir := filepath.Dir(only(t, captures).path)
	raw, err := os.ReadFile(filepath.Join(dir, "plan.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	var banned []string
	if h, err := os.Hostname(); err == nil && h != "" {
		banned = append(banned, h, strings.Split(h, ".")[0])
	}
	if u, err := user.Current(); err == nil {
		banned = append(banned, u.Username, u.HomeDir)
	}
	banned = append(banned, dir, filepath.Dir(dir), "/")
	for _, b := range banned {
		if len(b) > 0 && bytes.Contains(raw, []byte(b)) {
			t.Errorf("plan.jsonl contains %q", b)
		}
	}
	for _, l := range readPlan(t, dir) {
		for k := range l {
			switch k {
			case "host", "hostname", "user", "path", "file", "cwd", "pid", "uid", "ip":
				t.Errorf("plan line %v has a %q field", l["op"], k)
			}
		}
	}
}
