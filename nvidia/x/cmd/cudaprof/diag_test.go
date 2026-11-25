package main

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"reflect"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
)

// diagJournalFixture writes a journal holding the given diag payloads
// between a bootstrap, a capability and a finalized record.
func diagJournalFixture(t *testing.T, finalized string, diag ...string) string {
	t.Helper()
	id := wire.Identity{Session: [16]byte{9}, Process: 4242, Generation: 1}
	bodies := []struct {
		kind uint16
		body string
	}{{wire.KindBootstrap, `{"kind":"bootstrap"}`}, {wire.KindCapability, `{"kind":"capability","diag_timing":"on"}`}}
	for _, d := range diag {
		bodies = append(bodies, struct {
			kind uint16
			body string
		}{wire.KindDiag, d})
	}
	if finalized != "" {
		bodies = append(bodies, struct {
			kind uint16
			body string
		}{wire.KindFinalized, finalized})
	}
	var b bytes.Buffer
	for i, r := range bodies {
		if err := wire.Write(&b, wire.Record{Kind: r.kind, Identity: id, Sequence: uint64(i + 1), Timestamp: 1, Payload: []byte(r.body)}, wire.Limits{}); err != nil {
			t.Fatal(err)
		}
	}
	path := filepath.Join(t.TempDir(), "capture.journal")
	if err := os.WriteFile(path, b.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

const diagFinalized = `{"state":"collected","diag":{"period_ms":100,"events_capacity":8192,"records":3,"kinds":{"write":{"noted":3,"emitted":3,"overflow":0,"unemitted":0}},"args_copy":{"count":3,"sum_ns":90,"max_ns":50,"queried":1}}}`

func runDiag(t *testing.T, args ...string) diagReport {
	t.Helper()
	var out bytes.Buffer
	if err := runDiagCommand(args, &out); err != nil {
		t.Fatal(err)
	}
	var r diagReport
	if err := json.Unmarshal(out.Bytes(), &r); err != nil {
		t.Fatalf("diag output %s: %v", out.Bytes(), err)
	}
	return r
}

// TestDiagJoinsSteps joins spans to steps: a span inside one step counts
// there with its whole length, one across a boundary counts in both with
// its share of each, and the summary splits the steps at the p99 duration.
func TestDiagJoinsSteps(t *testing.T) {
	path := diagJournalFixture(t, diagFinalized,
		`{"kind":"diag","type":"io","seq":1,"final":false,"part":0,"output":"file","overflow":0,"events":[["write",110,120,4096,10],["buffer_complete",150,260,8000,40]],"last":false}`,
		`{"kind":"diag","type":"io","seq":1,"final":false,"part":1,"output":"file","overflow":0,"events":[["write",310,330,100,1]],"last":true}`,
		`{"kind":"diag","type":"args_copy","seq":1,"final":true,"start":0,"end":400,"count":3,"sum_ns":90,"max_ns":50,"queried":1,"hist":[0,0,0,0,1,2],"slowest":[[205,255,7,1],[105,125,5,0]]}`,
	)
	steps := filepath.Join(t.TempDir(), "steps.txt")
	// Step 2 is the slow one.
	if err := os.WriteFile(steps, []byte("# step start end\n0 100 200\n1 200 300\n2 300 500\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	r := runDiag(t, "-steps", steps, path)
	if r.Clock != "CLOCK_MONOTONIC" || len(r.Journals) != 1 {
		t.Fatalf("report clock %q, %d journals", r.Clock, len(r.Journals))
	}
	j := r.Journals[0]
	if !j.Complete || j.PID != 4242 || len(j.Spans) != 3 || len(j.ArgsCopy) != 1 || j.Output != "file" {
		t.Errorf("journal %+v: want complete, pid 4242, 3 spans, 1 copy period, output file", j)
	}
	want := []map[string]diagOverlap{
		{"write": {1, 4096, 10}, "buffer_complete": {1, 8000, 50}},
		{"buffer_complete": {1, 8000, 60}},
		{"write": {1, 100, 20}},
	}
	for i, s := range r.Steps {
		if !reflect.DeepEqual(s.Kinds, want[i]) {
			t.Errorf("step %d kinds %+v, want %+v", s.Step, s.Kinds, want[i])
		}
	}
	if got := []uint64{r.Steps[0].SlowCopies, r.Steps[1].SlowCopies, r.Steps[2].SlowCopies}; !reflect.DeepEqual(got, []uint64{1, 1, 0}) {
		t.Errorf("slow copies by step %v, want [1 1 0]", got)
	}
	sum := r.Summary
	if sum == nil || sum.P99NS != 200 || !reflect.DeepEqual(sum.TailSteps, []int64{2}) || sum.Tail.MeanOverlapNS["write"] != 20 || sum.Rest.MeanOverlapNS["buffer_complete"] != 55 {
		t.Errorf("summary %+v", sum)
	}
}

// TestDiagRefusesBadInput refuses what would make a join wrong: steps that
// overlap or run backwards, a span that ends before it starts, and io parts
// out of order. A journal with no diagnostics is reported as incomplete.
func TestDiagRefusesBadInput(t *testing.T) {
	good := diagJournalFixture(t, diagFinalized)
	for _, steps := range []string{"100 300\n200 400\n", "300 100\n", "1 2 3 4\n"} {
		path := filepath.Join(t.TempDir(), "steps.txt")
		if err := os.WriteFile(path, []byte(steps), 0o600); err != nil {
			t.Fatal(err)
		}
		if err := runDiagCommand([]string{"-steps", path, good}, new(bytes.Buffer)); err == nil {
			t.Errorf("steps %q accepted", steps)
		}
	}
	for _, body := range []string{
		`{"kind":"diag","type":"io","seq":1,"part":0,"events":[["write",20,10,1,1]],"last":true}`,
		`{"kind":"diag","type":"io","seq":1,"part":1,"events":[],"last":true}`,
		`{"kind":"diag","type":"other","seq":1}`,
	} {
		if err := runDiagCommand([]string{diagJournalFixture(t, diagFinalized, body)}, new(bytes.Buffer)); err == nil {
			t.Errorf("diag record %s accepted", body)
		}
	}
	r := runDiag(t, diagJournalFixture(t, `{"state":"collected","diag":null}`))
	if j := r.Journals[0]; j.Complete || len(j.Spans) != 0 || string(j.Totals) != "null" {
		t.Errorf("journal without diagnostics: %+v", j)
	}
	r = runDiag(t, diagJournalFixture(t, `{"state":"collected","diag":{"kinds":{"write":{"noted":5,"emitted":1,"overflow":4,"unemitted":0}}}}`))
	if j := r.Journals[0]; j.Complete {
		t.Errorf("journal with overflow reported complete: %+v", j)
	}
}

// TestDiagReadsTheAgent runs the agent's own diag scenario against the stub
// CUPTI and joins its spans to two steps split at the scenario's midpoint
// on the same clock. Every buffer completion lies inside the steps, and the
// spans the report holds are the agent's, counted the same way.
func TestDiagReadsTheAgent(t *testing.T) {
	target := stubAgentTarget(t)
	transport := t.TempDir()
	cmd := exec.Command(target, "diag", "4", "500", "8")
	cmd.Env = append(os.Environ(), "CUDAPROF_TRANSPORT="+transport, "CUDAPROF_SESSION=00112233445566778899aabbccddeeff",
		"CUDAPROF_DIAG_TIMING=1", "CUDAPROF_ARGS=1", "CUDAPROF_FLUSH_INTERVAL_MS=20")
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("stub agent: %v", err)
	}
	var h struct {
		Buffers    int    `json:"buffers"`
		MonoBefore uint64 `json:"mono_before"`
		MonoAfter  uint64 `json:"mono_after"`
	}
	if err := json.Unmarshal(out, &h); err != nil {
		t.Fatalf("harness output %q: %v", out, err)
	}
	mid := h.MonoBefore + (h.MonoAfter-h.MonoBefore)/2
	steps := filepath.Join(t.TempDir(), "steps.txt")
	if err := os.WriteFile(steps, []byte(fmt.Sprintf("%d %d\n%d %d\n", h.MonoBefore, mid, mid, h.MonoAfter)), 0o600); err != nil {
		t.Fatal(err)
	}
	r := runDiag(t, "-steps", steps, transport)
	if len(r.Journals) != 1 || !r.Journals[0].Complete {
		t.Fatalf("journals %+v, want one complete", r.Journals)
	}
	// A span that crosses the boundary between the two steps is joined to
	// both. Where the boundary falls among the completions is up to the
	// scheduler, so the journal says how many cross it.
	var completions, crossing, copies uint64
	for _, s := range r.Journals[0].Spans {
		if s.Kind == "buffer_complete" {
			completions++
			if s.StartNS < mid && mid < s.EndNS {
				crossing++
			}
		}
	}
	for _, c := range r.Journals[0].ArgsCopy {
		copies += c.Count
	}
	var joined uint64
	for _, s := range r.Steps {
		joined += s.Kinds["buffer_complete"].Spans
	}
	if completions != uint64(h.Buffers) || joined != completions+crossing || copies != 8 {
		t.Errorf("%d buffer completions, %d of them across the step boundary, %d joined to steps, %d copies; harness delivered %d buffers and 8 launches", completions, crossing, joined, copies, h.Buffers)
	}
	var totals struct {
		Kinds map[string]struct{ Noted, Emitted uint64 } `json:"kinds"`
	}
	if err := json.Unmarshal(r.Journals[0].Totals, &totals); err != nil {
		t.Fatal(err)
	}
	if k := totals.Kinds["buffer_complete"]; k.Noted != 4 || k.Emitted != 4 {
		t.Errorf("finalized buffer_complete %+v, want 4 noted and emitted", k)
	}
}

// TestEnvironmentExportsDiagTiming pins timing diagnostics as opt-in for
// capture, record and stream: CUDAPROF_DIAG_TIMING is always exported, 1 only
// when asked for, so an inherited value cannot turn them on.
func TestEnvironmentExportsDiagTiming(t *testing.T) {
	inherited := []string{"CUDAPROF_DIAG_TIMING=1"}
	for _, tc := range []struct {
		args []string
		want string
	}{
		{nil, "0"},
		{[]string{"--diag-timing"}, "1"},
		{[]string{"--diag-timing=false"}, "0"},
	} {
		o, err := parseCaptureArgs(append(tc.args, "--", "true"))
		if err != nil {
			t.Fatal(err)
		}
		o.Env = inherited
		if got := lookupEnv(captureEnvironment(o, "session", "dir"), "CUDAPROF_DIAG_TIMING"); got != tc.want {
			t.Errorf("capture %v: CUDAPROF_DIAG_TIMING = %q, want %q", tc.args, got, tc.want)
		}
	}
	for _, kind := range []string{"record", "stream"} {
		endpoint := map[string]string{"record": "--dir", "stream": "--socket"}[kind]
		for _, tc := range []struct {
			flags []string
			want  string
		}{
			{nil, "0"},
			{[]string{"--diag-timing=off"}, "0"},
			{[]string{"--diag-timing=on"}, "1"},
		} {
			o, err := parseRawArgs(kind, append(append([]string{endpoint, "/out"}, tc.flags...), "--", "target"))
			if err != nil {
				t.Fatal(err)
			}
			env, _, err := o.environment(inherited, "/out", "/agent")
			if err != nil {
				t.Fatal(err)
			}
			if got := lookupEnv(env, "CUDAPROF_DIAG_TIMING"); got != tc.want {
				t.Errorf("%s %v: CUDAPROF_DIAG_TIMING = %q, want %q", kind, tc.flags, got, tc.want)
			}
		}
		if _, err := parseRawArgs(kind, []string{endpoint, "/out", "--diag-timing=yes", "--", "target"}); err == nil {
			t.Errorf("%s accepted --diag-timing=yes", kind)
		}
	}
}

// TestObserveJournalAcceptsDiag reads a capture journal holding diag
// records: the capture reader must order them and not refuse the journal.
func TestObserveJournalAcceptsDiag(t *testing.T) {
	path := diagJournalFixture(t, `{"state":"initialized_no_activity","diag":null}`,
		`{"kind":"diag","type":"io","seq":1,"part":0,"events":[],"last":true}`)
	if _, _, _, _, _, _, err := observeJournal(path, "", 4242, 0); err != nil && strings.Contains(err.Error(), "diag") {
		t.Fatalf("observeJournal refused a diag record: %v", err)
	}
}

// TestDiagSplitsByThread reads spans and slowest copies that name their
// threads: each thread gets its own totals, the one that waited longest for
// admission first, and each step's admission waits are split by the thread
// that waited. Spans and copies without a thread id read as thread 0.
func TestDiagSplitsByThread(t *testing.T) {
	path := diagJournalFixture(t, diagFinalized,
		`{"kind":"diag","type":"io","seq":1,"final":false,"part":0,"output":"file","overflow":0,"events":[["buffer_complete",100,300,8000,40,7],["admit_wait",120,180,0,1,7],["admit_wait",200,260,0,1,9],["write",110,130,4096,10,8],["write",310,320,100,1]],"last":true}`,
		`{"kind":"diag","type":"args_copy","seq":1,"final":true,"start":0,"end":400,"count":3,"sum_ns":90,"max_ns":50,"queried":1,"hist":[0,0,0,0,1,2],"slowest":[[205,255,7,1,11],[105,125,5,0]]}`,
	)
	steps := filepath.Join(t.TempDir(), "steps.txt")
	if err := os.WriteFile(steps, []byte("100 190\n190 400\n"), 0o600); err != nil {
		t.Fatal(err)
	}
	r := runDiag(t, "-steps", steps, path)
	want := []diagThread{
		{Thread: "4242:7", PID: 4242, TID: 7, Kinds: map[string]diagThreadKind{"buffer_complete": {1, 200}, "admit_wait": {1, 60}}},
		{Thread: "4242:9", PID: 4242, TID: 9, Kinds: map[string]diagThreadKind{"admit_wait": {1, 60}}},
		{Thread: "4242:0", PID: 4242, TID: 0, Kinds: map[string]diagThreadKind{"write": {1, 10}}, SlowCopies: 1},
		{Thread: "4242:11", PID: 4242, TID: 11, SlowCopies: 1},
		{Thread: "4242:8", PID: 4242, TID: 8, Kinds: map[string]diagThreadKind{"write": {1, 20}}},
	}
	if !reflect.DeepEqual(r.Threads, want) {
		t.Errorf("threads\n%+v\nwant\n%+v", r.Threads, want)
	}
	if got := r.Journals[0].ArgsCopy[0].Slowest; got[0].TID != 11 || got[1].TID != 0 {
		t.Errorf("slowest copies %+v, want tids 11 and 0", got)
	}
	if got := r.Steps[0].AdmitWaitByThread; !reflect.DeepEqual(got, map[string]uint64{"4242:7": 60}) {
		t.Errorf("step 0 admit waits by thread %v", got)
	}
	if got := r.Steps[1].AdmitWaitByThread; !reflect.DeepEqual(got, map[string]uint64{"4242:9": 60}) {
		t.Errorf("step 1 admit waits by thread %v", got)
	}
	if sum := r.Summary; sum == nil || !reflect.DeepEqual(sum.Tail.AdmitWaitByThread, map[string]float64{"4242:9": 60}) || !reflect.DeepEqual(sum.Rest.AdmitWaitByThread, map[string]float64{"4242:7": 60}) {
		t.Errorf("summary %+v", sum)
	}
}

// TestDiagNamesTheWaitingThread runs the agent's args-flood scenario: one
// thread floods the ring behind a held-back drain while another launches
// with arguments. The report must put every admission wait on a thread
// other than the launching one, the flooding thread among them, and the
// slowest copies on the launching thread.
func TestDiagNamesTheWaitingThread(t *testing.T) {
	target := stubAgentTarget(t)
	transport := t.TempDir()
	cmd := exec.Command(target, "args-flood", "8", "3000", "800")
	cmd.Env = append(os.Environ(), "CUDAPROF_TRANSPORT="+transport, "CUDAPROF_SESSION=00112233445566778899aabbccddeeff",
		"CUDAPROF_DIAG_TIMING=1", "CUDAPROF_ARGS=1", "CUDAPROF_TEST_DRAIN_DELAY_US=2000")
	out, err := cmd.Output()
	if err != nil {
		t.Fatalf("stub agent: %v", err)
	}
	var h struct {
		BufferTID  uint64 `json:"buffer_tid"`
		LaunchTID  uint64 `json:"launch_tid"`
		MonoBefore uint64 `json:"mono_before"`
		MonoAfter  uint64 `json:"mono_after"`
	}
	if err := json.Unmarshal(out, &h); err != nil {
		t.Fatalf("harness output %q: %v", out, err)
	}
	steps := filepath.Join(t.TempDir(), "steps.txt")
	if err := os.WriteFile(steps, []byte(fmt.Sprintf("%d %d\n", h.MonoBefore, h.MonoAfter)), 0o600); err != nil {
		t.Fatal(err)
	}
	r := runDiag(t, "-steps", steps, transport)
	var flood, launch *diagThread
	for i, th := range r.Threads {
		switch th.TID {
		case h.BufferTID:
			flood = &r.Threads[i]
		case h.LaunchTID:
			launch = &r.Threads[i]
		}
	}
	if flood == nil || flood.Kinds["admit_wait"].Spans == 0 || flood.Kinds["buffer_complete"].Spans == 0 {
		t.Fatalf("flooding thread %d: %+v, want admission waits and buffer completions", h.BufferTID, flood)
	}
	if launch == nil || launch.SlowCopies == 0 || launch.Kinds["admit_wait"].Spans != 0 {
		t.Errorf("launching thread %d: %+v, want slowest copies and no admission wait", h.LaunchTID, launch)
	}
	if r.Threads[0].TID == h.LaunchTID {
		t.Errorf("threads lead with the launching thread: %+v", r.Threads[0])
	}
	waits := r.Summary.Rest.AdmitWaitByThread
	if len(r.Summary.Tail.AdmitWaitByThread) > 0 {
		waits = r.Summary.Tail.AdmitWaitByThread
	}
	pid := r.Journals[0].PID
	if waits[diagThreadKey(pid, h.BufferTID)] == 0 || waits[diagThreadKey(pid, h.LaunchTID)] != 0 {
		t.Errorf("admission waits by thread %v: want the flooding thread %d, not the launching thread %d", waits, h.BufferTID, h.LaunchTID)
	}
}
