package main

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/internal/cudainject/journal"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	obs_cudaprof "github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestParseCaptureArgsDormant(t *testing.T) {
	tests := []struct {
		name    string
		args    []string
		want    bool
		wantErr bool
	}{
		{name: "unset", args: []string{"--", "true"}, want: false},
		{name: "flag", args: []string{"--dormant", "--", "true"}, want: true},
		{name: "true", args: []string{"--dormant=true", "--", "true"}, want: true},
		{name: "false", args: []string{"--dormant=false", "--", "true"}, want: false},
		{name: "single dash", args: []string{"-dormant", "--", "true"}, want: true},
		{name: "invalid", args: []string{"--dormant=maybe", "--", "true"}, wantErr: true},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			o, err := parseCaptureArgs(tc.args)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("parseCaptureArgs(%v) succeeded, want error", tc.args)
				}
				return
			}
			if err != nil {
				t.Fatalf("parseCaptureArgs(%v): %v", tc.args, err)
			}
			if o.Dormant != tc.want {
				t.Errorf("Dormant = %v, want %v", o.Dormant, tc.want)
			}
		})
	}
}

func TestCaptureEnvironmentDormantPin(t *testing.T) {
	env := captureEnvironment(captureOptions{Env: []string{"CUDAPROF_DORMANT=1"}}, "session", "dir")
	if got := lookupEnv(env, "CUDAPROF_DORMANT"); got != "0" {
		t.Errorf("default CUDAPROF_DORMANT = %q, want 0 (pinned)", got)
	}
	env = captureEnvironment(captureOptions{Env: []string{}, Dormant: true}, "session", "dir")
	if got := lookupEnv(env, "CUDAPROF_DORMANT"); got != "1" {
		t.Errorf("with --dormant CUDAPROF_DORMANT = %q, want 1", got)
	}
	// Capture-range gating defaults dormant mode ON unless --dormant=false.
	env = captureEnvironment(captureOptions{CaptureRange: captureRangeProfilerAPI}, "session", "dir")
	if got := lookupEnv(env, "CUDAPROF_DORMANT"); got != "1" {
		t.Errorf("with --capture-range=cudaProfilerApi CUDAPROF_DORMANT = %q, want 1", got)
	}
	env = captureEnvironment(captureOptions{CaptureRange: captureRangeProfilerAPIGlobal}, "session", "dir")
	if got := lookupEnv(env, "CUDAPROF_DORMANT"); got != "1" {
		t.Errorf("with --capture-range=cudaProfilerApi:global CUDAPROF_DORMANT = %q, want 1", got)
	}
	env = captureEnvironment(captureOptions{CaptureRange: captureRangeProfilerAPI, Dormant: false, dormantSet: true}, "session", "dir")
	if got := lookupEnv(env, "CUDAPROF_DORMANT"); got != "0" {
		t.Errorf("with --capture-range=cudaProfilerApi --dormant=false CUDAPROF_DORMANT = %q, want 0", got)
	}
}

type dormantScenarioReport struct {
	Scenario                 string `json:"scenario"`
	Cycles                   uint32 `json:"cycles"`
	Subscribed               int    `json:"subscribed"`
	BeforeKinds              uint32 `json:"before_kinds"`
	InsideKinds              uint32 `json:"inside_kinds"`
	AfterKinds               uint32 `json:"after_kinds"`
	BeforeDriverLaunch       int    `json:"before_driver_launch"`
	BeforeRuntimeLaunch      int    `json:"before_runtime_launch"`
	BeforeRuntimeGraphLaunch int    `json:"before_runtime_graph_launch"`
	BeforeResourceNode       int    `json:"before_resource_node"`
	BeforeStartTrigger       int    `json:"before_start_trigger"`
	BeforeStopTrigger        int    `json:"before_stop_trigger"`
	InsideDriverLaunch       int    `json:"inside_driver_launch"`
	InsideRuntimeLaunch      int    `json:"inside_runtime_launch"`
	InsideRuntimeGraphLaunch int    `json:"inside_runtime_graph_launch"`
	AfterDriverLaunch        int    `json:"after_driver_launch"`
	AfterRuntimeLaunch       int    `json:"after_runtime_launch"`
	AfterRuntimeGraphLaunch  int    `json:"after_runtime_graph_launch"`
	AfterResourceNode        int    `json:"after_resource_node"`
	AfterStartTrigger        int    `json:"after_start_trigger"`
	AfterStopTrigger         int    `json:"after_stop_trigger"`
	FiredStart               int    `json:"fired_start"`
	FiredStop                int    `json:"fired_stop"`
	Before                   int    `json:"before"`
	Inside                   int    `json:"inside"`
	After                    int    `json:"after"`
}

// TestStubAgentDormantMode verifies that --dormant (CUDAPROF_DORMANT=1) with
// --capture-range=cudaProfilerApi keeps high-rate driver/runtime callbacks and
// activity kinds disabled while the range is closed (keeping only RESOURCE
// callbacks, the profiler-API triggers, and capture-time MARKER enabled),
// arms them on cudaProfilerStart, and disarms them immediately on
// cudaProfilerStop across multiple cycles.
func TestStubAgentDormantMode(t *testing.T) {
	target := stubAgentTarget(t)
	dir := t.TempDir()
	const session = "00112233445566778899aabbccddeeff"
	var base []string
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, "CUDAPROF_") {
			base = append(base, kv)
		}
	}
	// argv: scenario threads buffers per_buffer pause_us cycles
	cmd := exec.Command(target, "dormant", "1", "2", "4", "0", "2")
	cmd.Env = append(slices.Clone(base),
		"CUDAPROF_TRANSPORT="+dir,
		"CUDAPROF_SESSION="+session,
		"CUDAPROF_CAPTURE_RANGE=cudaProfilerApi",
		"CUDAPROF_DORMANT=1",
		"CUDAPROF_MODULES=1",
		"CUDAPROF_GRAPH_LIFECYCLE=1",
		"CUDAPROF_ANNOTATE_GRAPHS=1",
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("stub agent dormant: %v\n%s", err, out)
	}
	var rep dormantScenarioReport
	if err := json.Unmarshal(out, &rep); err != nil {
		t.Fatalf("decode dormant report %q: %v", out, err)
	}
	if rep.Subscribed != 1 {
		t.Fatalf("subscribed = %d, want 1", rep.Subscribed)
	}
	// Before range opens: only sticky GRAPH_TRACE is enabled (default mode is
	// "graph"); MARKER is disabled while not in graph capture; high-rate API
	// callbacks are OFF; RESOURCE and profiler-API triggers are ON.
	if rep.BeforeKinds != 1 {
		t.Errorf("before_kinds = %d, want 1 (sticky GRAPH_TRACE only; MARKER disabled while dormant)", rep.BeforeKinds)
	}
	if rep.BeforeDriverLaunch != 0 || rep.BeforeRuntimeLaunch != 0 || rep.BeforeRuntimeGraphLaunch != 0 {
		t.Errorf("before high-rate callbacks enabled: driver=%d runtime=%d graph=%d, want all 0",
			rep.BeforeDriverLaunch, rep.BeforeRuntimeLaunch, rep.BeforeRuntimeGraphLaunch)
	}
	if rep.BeforeResourceNode != 1 || rep.BeforeStartTrigger != 1 || rep.BeforeStopTrigger != 1 {
		t.Errorf("before required callbacks disabled: resource=%d start=%d stop=%d, want all 1",
			rep.BeforeResourceNode, rep.BeforeStartTrigger, rep.BeforeStopTrigger)
	}
	// Inside range: high-rate callbacks and activity kinds are armed.
	if rep.FiredStart != 1 || rep.FiredStop != 1 {
		t.Errorf("fired_start=%d fired_stop=%d, want 1, 1", rep.FiredStart, rep.FiredStop)
	}
	if rep.InsideKinds <= rep.BeforeKinds {
		t.Errorf("inside_kinds = %d, want > before_kinds (%d)", rep.InsideKinds, rep.BeforeKinds)
	}
	if rep.InsideDriverLaunch != 1 || rep.InsideRuntimeLaunch != 1 || rep.InsideRuntimeGraphLaunch != 1 {
		t.Errorf("inside high-rate callbacks not armed: driver=%d runtime=%d graph=%d, want all 1",
			rep.InsideDriverLaunch, rep.InsideRuntimeLaunch, rep.InsideRuntimeGraphLaunch)
	}
	if rep.Inside <= 0 {
		t.Errorf("inside records = %d, want > 0", rep.Inside)
	}
	// After range closes: high-rate callbacks and activity kinds are disarmed
	// again while sticky GRAPH_TRACE, RESOURCE, and profiler-API triggers remain enabled.
	if rep.AfterKinds != 1 {
		t.Errorf("after_kinds = %d, want 1 (sticky GRAPH_TRACE only; MARKER disabled while dormant)", rep.AfterKinds)
	}
	if rep.AfterDriverLaunch != 0 || rep.AfterRuntimeLaunch != 0 || rep.AfterRuntimeGraphLaunch != 0 {
		t.Errorf("after high-rate callbacks still enabled: driver=%d runtime=%d graph=%d, want all 0",
			rep.AfterDriverLaunch, rep.AfterRuntimeLaunch, rep.AfterRuntimeGraphLaunch)
	}
	if rep.AfterResourceNode != 1 || rep.AfterStartTrigger != 1 || rep.AfterStopTrigger != 1 {
		t.Errorf("after required callbacks lost: resource=%d start=%d stop=%d, want all 1",
			rep.AfterResourceNode, rep.AfterStartTrigger, rep.AfterStopTrigger)
	}

	journals, _ := filepath.Glob(filepath.Join(dir, "*", "*.journal"))
	if len(journals) != 1 {
		t.Fatalf("journals = %q, want 1", journals)
	}
	_, state, _, _, _, _, err := observeJournal(journals[0], session, cmd.Process.Pid, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(state.capabilityData), `"dormant":"armed"`) {
		t.Errorf("capability missing dormant:armed: %s", state.capabilityData)
	}
	if !strings.Contains(string(state.capabilityData), `"graph_trace_mode":"graph"`) {
		t.Errorf("capability missing default graph_trace_mode:graph: %s", state.capabilityData)
	}

	// Explicit opt-in CUDAPROF_GRAPH_TRACE=node: zero activity kinds enabled
	// while dormant (neither GRAPH_TRACE nor MARKER when not in graph capture).
	nodeDir := t.TempDir()
	nodeCmd := exec.Command(target, "dormant", "1", "2", "4", "0", "1")
	nodeCmd.Env = append(slices.Clone(base),
		"CUDAPROF_TRANSPORT="+nodeDir,
		"CUDAPROF_SESSION="+session,
		"CUDAPROF_CAPTURE_RANGE=cudaProfilerApi",
		"CUDAPROF_DORMANT=1",
		"CUDAPROF_GRAPH_TRACE=node",
		"CUDAPROF_MODULES=1",
		"CUDAPROF_GRAPH_LIFECYCLE=1",
		"CUDAPROF_ANNOTATE_GRAPHS=1",
	)
	nodeOut, err := nodeCmd.CombinedOutput()
	if err != nil {
		t.Fatalf("stub agent dormant node: %v\n%s", err, nodeOut)
	}
	var nodeRep dormantScenarioReport
	if err := json.Unmarshal(nodeOut, &nodeRep); err != nil {
		t.Fatalf("decode dormant node report %q: %v", nodeOut, err)
	}
	if nodeRep.BeforeKinds != 0 || nodeRep.AfterKinds != 0 {
		t.Errorf("node mode dormant kinds: before=%d after=%d, want 0/0", nodeRep.BeforeKinds, nodeRep.AfterKinds)
	}
	nodeJournals, _ := filepath.Glob(filepath.Join(nodeDir, "*", "*.journal"))
	if len(nodeJournals) != 1 {
		t.Fatalf("node journals = %q, want 1", nodeJournals)
	}
	_, nodeState, _, _, _, _, err := observeJournal(nodeJournals[0], session, nodeCmd.Process.Pid, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(nodeState.capabilityData), `"graph_trace_mode":"node"`) {
		t.Errorf("node mode capability missing graph_trace_mode:node: %s", nodeState.capabilityData)
	}
}

// TestStubAgentGraphTraceStickyAcrossRange verifies the Bake-off #1 fix:
// with CUDAPROF_GRAPH_TRACE=graph and CUDAPROF_CAPTURE_RANGE=cudaProfilerApi,
// CUPTI_ACTIVITY_KIND_GRAPH_TRACE stays enabled across closed ranges (never
// disabled before graph instantiation and re-enabled on cudaProfilerStart),
// while out-of-range graph_trace records are discarded and only in-range
// graph_trace records reach the journal.
func TestStubAgentGraphTraceStickyAcrossRange(t *testing.T) {
	target := stubAgentTarget(t)
	dir := t.TempDir()
	const session = "00112233445566778899aabbccddeeff"
	var base []string
	for _, kv := range os.Environ() {
		if !strings.HasPrefix(kv, "CUDAPROF_") {
			base = append(base, kv)
		}
	}
	// dormant scenario with CUDAPROF_GRAPH_TRACE=graph and graph_traces=2 per offer.
	// argv: scenario threads buffers per_buffer pause_us cycles [markers memsets undecoded overheads graph_traces]
	// Using capture-range with CUDAPROF_TEST_GRAPH_TRACES or dormant: let's pass
	// graph_traces via capture-range's standard offer args:
	// cupti_agent_control.c parses: argv[1]=scenario, argv[2]=threads, argv[3]=buffers,
	// argv[4]=per_buffer, argv[5]=pause_us, argv[6]=cycles/domain,
	// argv[7]=markers, argv[8]=memsets, argv[9]=undecoded, argv[10]=overheads, argv[11]=graph_traces.
	cmd := exec.Command(target, "dormant", "1", "1", "4", "0", "2", "0", "0", "0", "0", "3")
	cmd.Env = append(slices.Clone(base),
		"CUDAPROF_TRANSPORT="+dir,
		"CUDAPROF_SESSION="+session,
		"CUDAPROF_CAPTURE_RANGE=cudaProfilerApi",
		"CUDAPROF_DORMANT=1",
		"CUDAPROF_GRAPH_TRACE=graph",
	)
	out, err := cmd.CombinedOutput()
	if err != nil {
		t.Fatalf("stub agent graph-trace range: %v\n%s", err, out)
	}
	var rep dormantScenarioReport
	if err := json.Unmarshal(out, &rep); err != nil {
		t.Fatalf("decode report %q: %v", out, err)
	}
	if rep.Cycles != 2 || rep.BeforeRuntimeGraphLaunch != 0 || rep.AfterRuntimeGraphLaunch != 0 {
		t.Fatalf("two-cycle dormant graph hooks: %+v", rep)
	}
	// GRAPH_TRACE must stay enabled before and after the range (1 kind enabled
	// while closed, since neither graph_lifecycle nor annotate_graphs is set).
	if rep.BeforeKinds != 1 {
		t.Errorf("before_kinds = %d, want 1 (sticky GRAPH_TRACE)", rep.BeforeKinds)
	}
	if rep.AfterKinds != 1 {
		t.Errorf("after_kinds = %d, want 1 (sticky GRAPH_TRACE)", rep.AfterKinds)
	}
	// Stub delivered 3 graph_trace records per offer across two ranges; only the
	// 6 in-range graph_trace records must be retained in the journal.
	journals, _ := filepath.Glob(filepath.Join(dir, "*", "*.journal"))
	if len(journals) != 1 {
		t.Fatalf("journals = %q, want 1", journals)
	}
	_, state, _, activities, _, _, err := observeJournal(journals[0], session, cmd.Process.Pid, 0)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(state.capabilityData), `"graph_trace_mode":"graph"`) {
		t.Errorf("capability missing graph_trace_mode:graph: %s", state.capabilityData)
	}
	var graphTraces int
	for _, a := range activities {
		if a.Subtype == "graph_trace" {
			graphTraces++
		}
	}
	if graphTraces != 6 {
		t.Errorf("retained graph_trace records = %d, want 6 (out-of-range records must be dropped)", graphTraces)
	}
}

// TestGraphTraceModeInStatusSummaryAndFleet verifies that graph_trace_mode is
// explicitly recorded in capture-status.json, summary.json, and
// fleet-sample.json for node, graph, and off (--no-inject) modes.
func TestGraphTraceModeInStatusSummaryAndFleet(t *testing.T) {
	target := stubAgentTarget(t)
	cases := []struct {
		name string
		opts captureOptions
		want string
	}{
		{
			name: "default_graph",
			opts: captureOptions{
				command:      []string{target, "sustained", "1", "1", "4", "0"},
				NoInject:     true,
				Stdout:       io.Discard,
				DrainTimeout: time.Second,
			},
			want: "graph", // stub agent defaults to graph_trace_mode=graph
		},
		{
			name: "node",
			opts: captureOptions{
				command:      []string{target, "sustained", "1", "1", "4", "0"},
				NoInject:     true,
				GraphTrace:   graphTraceNode,
				Stdout:       io.Discard,
				DrainTimeout: time.Second,
			},
			want: "node",
		},
		{
			name: "graph",
			opts: captureOptions{
				command:      []string{target, "sustained", "1", "1", "4", "0"},
				NoInject:     true,
				GraphTrace:   graphTraceGraph,
				Stdout:       io.Discard,
				DrainTimeout: time.Second,
			},
			want: "graph",
		},
		{
			name: "off",
			opts: captureOptions{
				command:      []string{"true"},
				NoInject:     true,
				Stdout:       io.Discard,
				DrainTimeout: time.Second,
			},
			want: "off",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			res, err := runCapture(t.Context(), tc.opts)
			if err != nil {
				t.Fatalf("runCapture: %v", err)
			}
			if res.GraphTraceMode != tc.want {
				t.Errorf("captureResult.GraphTraceMode = %q, want %q", res.GraphTraceMode, tc.want)
			}
			st := compactCaptureStatus(res)
			statusJSON, err := json.Marshal(st)
			if err != nil {
				t.Fatal(err)
			}
			var decodedStatus struct {
				GraphTraceMode string `json:"graph_trace_mode"`
			}
			if err := json.Unmarshal(statusJSON, &decodedStatus); err != nil {
				t.Fatal(err)
			}
			if decodedStatus.GraphTraceMode != tc.want {
				t.Errorf("capture-status.json graph_trace_mode = %q, want %q", decodedStatus.GraphTraceMode, tc.want)
			}
			sum := buildCaptureSummary(tc.opts, &st, nil, nil)
			if sum.GraphTraceMode != tc.want {
				t.Errorf("summary.json graph_trace_mode = %q, want %q", sum.GraphTraceMode, tc.want)
			}
		})
	}

	// Verify fleet-sample.json records graph_trace_mode on both the envelope
	// and the embedded advise.FleetSample, and round-trips via readFleetSampleFile.
	dir := t.TempDir()
	buildRankJournal := func(pid uint64) []byte {
		var buf bytes.Buffer
		var seq uint64
		var session [16]byte
		session[0] = 1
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
				Timestamp: 1000 * seq,
				Payload:   raw,
			}, wire.Limits{}); err != nil {
				t.Fatal(err)
			}
		}
		add(wire.KindBootstrap, map[string]any{"kind": "bootstrap"})
		add(wire.KindCapability, map[string]any{"kind": "capability", "graph_trace_mode": "graph", "graph_traces": true})
		add(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "gemm_bf16_tn", "start": uint64(1_000_000), "end": uint64(1_500_000),
			"device": 0, "context": 1, "stream": 7,
		})
		add(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL", "start": uint64(1_600_000), "end": uint64(2_000_000),
			"device": 0, "context": 1, "stream": 7,
		})
		add(wire.KindFinalized, map[string]any{"kind": "finalized", "state": "collected"})
		return buf.Bytes()
	}
	statusBytes, err := json.Marshal(map[string]any{
		"status": map[string]any{
			"capture_success":  true,
			"run_completeness": "complete",
			"graph_trace_mode": "graph",
			"capability":       map[string]any{"graph_trace_mode": "graph", "graph_traces": true},
			"process_completeness": map[string]any{
				"generations": []map[string]any{
					{"process": 7001, "generation": 1, "role": "child", "selected": true, "command": "sglang::scheduler_TP0"},
					{"process": 7002, "generation": 1, "role": "child", "selected": true, "command": "sglang::scheduler_TP1"},
				},
			},
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	cap := &obs_cudaprof.Capture{
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
		},
		Files: map[string][]byte{
			"capture-status.json":                   statusBytes,
			"worker-process-7001-1-capture.journal": buildRankJournal(7001),
			"worker-process-7002-1-capture.journal": buildRankJournal(7002),
		},
	}
	doc, err := buildFleetSampleSummary(cap, filepath.Join(dir, "cap.pprof"), compareOptions{phase: -1})
	if err != nil {
		t.Fatalf("buildFleetSampleSummary: %v", err)
	}
	if doc.GraphTraceMode != "graph" {
		t.Errorf("fleetSampleFile.GraphTraceMode = %q, want graph", doc.GraphTraceMode)
	}
	if doc.Sample.GraphTraceMode != "graph" {
		t.Errorf("fleetSampleFile.Sample.GraphTraceMode = %q, want graph", doc.Sample.GraphTraceMode)
	}
	fleetPath := filepath.Join(dir, fleetSampleFileName)
	data, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(fleetPath, data, 0600); err != nil {
		t.Fatal(err)
	}
	loaded, err := readFleetSampleFile(fleetPath, fleetPath, "")
	if err != nil {
		t.Fatalf("readFleetSampleFile: %v", err)
	}
	if loaded.GraphTraceMode != "graph" {
		t.Errorf("loaded FleetSample.GraphTraceMode = %q, want graph", loaded.GraphTraceMode)
	}
}

// TestGraphTraceOnlyCaptureCompleteness verifies that a --graph-trace=graph
// capture containing only graph_trace replay envelopes (no node-level kernel
// records) counts graph_trace records in activity_records and finalizes as
// collected/complete with a MEASURED phase receipt rather than injection-failed.
func TestGraphTraceOnlyCaptureCompleteness(t *testing.T) {
	dir := t.TempDir()
	const sessionHex = "11223344556677889900aabbccddeeff"
	var sid [16]byte
	raw, err := hex.DecodeString(sessionHex)
	if err != nil {
		t.Fatal(err)
	}
	copy(sid[:], raw)

	gdir := filepath.Join(dir, "process-8100-1")
	if err := os.MkdirAll(gdir, 0700); err != nil {
		t.Fatal(err)
	}
	j, err := journal.Create(filepath.Join(gdir, "capture.journal"), sid, journal.Options{})
	if err != nil {
		t.Fatal(err)
	}
	var seq uint64
	add := func(kind uint16, ts uint64, payload string) {
		seq++
		if err := j.Append(wire.Record{
			Kind:      kind,
			Payload:   []byte(payload),
			Sequence:  seq,
			Timestamp: ts,
			Identity:  wire.Identity{Session: sid, Process: 8100, Generation: 1},
		}); err != nil {
			t.Fatal(err)
		}
	}
	add(wire.KindBootstrap, 100, `{"kind":"bootstrap"}`)
	add(wire.KindCapability, 110, `{"kind":"capability","clocks_unified":true,"capture_range":"cudaProfilerApi","graph_traces":true,"graph_trace_mode":"graph","device_active_note":true}`)
	add(wire.KindActivity, 120, `{"kind":"activity","subtype":"device_active"}`)
	add(wire.KindActivity, 1000, `{"kind":"activity","subtype":"capture_range","edge":"start","api":"cudaProfilerStart","index":1}`)
	add(wire.KindActivity, 1100, `{"kind":"activity","subtype":"graph_trace","name":"","valid":true,"start":1100,"end":1500,"device":0,"context":1,"stream":2,"correlation":1,"graph_id":42}`)
	add(wire.KindActivity, 1600, `{"kind":"activity","subtype":"graph_trace","name":"","valid":true,"start":1600,"end":2100,"device":0,"context":1,"stream":2,"correlation":2,"graph_id":42}`)
	add(wire.KindActivity, 2200, `{"kind":"activity","subtype":"graph_trace","name":"","valid":true,"start":2200,"end":2600,"device":0,"context":1,"stream":2,"correlation":3,"graph_id":42}`)
	add(wire.KindActivity, 3000, `{"kind":"activity","subtype":"capture_range","edge":"stop","api":"cudaProfilerStop","index":1}`)
	add(wire.KindFinalized, 3100, `{"state":"collected","trigger":"exit","activity":3}`)
	if err := j.Close(); err != nil {
		t.Fatal(err)
	}
	hs, _ := json.Marshal(captureHandshake{
		Protocol:       captureProtocolVersion,
		Session:        sessionHex,
		Process:        8100,
		Generation:     1,
		TransportReady: true,
	})
	if err := os.WriteFile(filepath.Join(gdir, "handshake.json"), hs, 0600); err != nil {
		t.Fatal(err)
	}

	res := captureResult{
		Protocol:   captureProtocolVersion,
		Session:    sessionHex,
		State:      captureStateFinalized,
		TargetPID:  8100,
		ScratchDir: dir,
	}
	res = observeCaptureSession(res, dir, sessionHex, observeOptions{injectionRequested: true})
	if res.ActivityRecords != 3 {
		t.Errorf("ActivityRecords = %d, want 3", res.ActivityRecords)
	}
	if res.Outcome != captureOutcomeCollected {
		t.Errorf("Outcome = %q, want %q (err=%q)", res.Outcome, captureOutcomeCollected, res.CaptureError)
	}
	if !res.CaptureSuccess {
		t.Errorf("CaptureSuccess = false, want true (outcome=%q err=%q)", res.Outcome, res.CaptureError)
	}
	if res.RunCompleteness != runComplete {
		t.Errorf("RunCompleteness = %q, want %q", res.RunCompleteness, runComplete)
	}
	if res.PhaseReceipt == nil || res.PhaseReceipt.Status != "MEASURED" {
		t.Errorf("PhaseReceipt = %+v, want Status=MEASURED", res.PhaseReceipt)
	}
	compact := compactCaptureStatus(res)
	if compact.ActivityRecords != 3 || compact.ActivityKinds["graph_trace"] != 3 {
		t.Errorf("compact status activity_records=%d graph_trace=%d, want 3/3", compact.ActivityRecords, compact.ActivityKinds["graph_trace"])
	}
}
