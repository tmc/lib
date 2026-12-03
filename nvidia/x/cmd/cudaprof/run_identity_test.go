package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
	obs_cudaprof "github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

func TestResolveRunIdentityPrecedence(t *testing.T) {
	env := map[string]string{
		"CUDAPROF_RUN_ID":         "env-run",
		"CUDAPROF_HARNESS_COMMIT": "env-commit",
		"CUDAPROF_POD_UID":        "env-cudaprof-pod",
		"POD_UID":                 "env-k8s-pod",
		"CUDAPROF_GENERATION_ID":  "3",
	}
	getenv := func(k string) string { return env[k] }

	// Explicit flags override environment variables.
	got := resolveRunIdentity(RunIdentity{
		RunID:         " flag-run ",
		HarnessCommit: "flag-commit",
		PodUID:        "flag-pod",
		GenerationID:  "7",
	}, getenv, profilerModeGraph)
	want := RunIdentity{
		RunID:         "flag-run",
		HarnessCommit: "flag-commit",
		PodUID:        "flag-pod",
		ProfilerMode:  profilerModeGraph,
		GenerationID:  "7",
	}
	if got != want {
		t.Fatalf("flag precedence = %+v, want %+v", got, want)
	}

	// Env fallback uses CUDAPROF_POD_UID ahead of POD_UID.
	got = resolveRunIdentity(RunIdentity{}, getenv, profilerModeNode)
	want = RunIdentity{
		RunID:         "env-run",
		HarnessCommit: "env-commit",
		PodUID:        "env-cudaprof-pod",
		ProfilerMode:  profilerModeNode,
		GenerationID:  "3",
	}
	if got != want {
		t.Fatalf("env fallback = %+v, want %+v", got, want)
	}

	// POD_UID fallback when CUDAPROF_POD_UID is unset.
	delete(env, "CUDAPROF_POD_UID")
	got = resolveRunIdentity(RunIdentity{}, getenv, profilerModeOff)
	if got.PodUID != "env-k8s-pod" || got.ProfilerMode != profilerModeOff {
		t.Fatalf("POD_UID fallback = %+v, want pod_uid=env-k8s-pod profiler_mode=off", got)
	}

	if !(RunIdentity{}).IsZero() || (RunIdentity{}).orNil() != nil {
		t.Fatal("empty RunIdentity should be zero and return nil from orNil")
	}
}

func TestDeriveCaptureProfilerMode(t *testing.T) {
	tests := []struct {
		name string
		opts captureOptions
		want string
	}{
		{name: "default_graph", opts: captureOptions{}, want: profilerModeGraph},
		{name: "explicit_node", opts: captureOptions{GraphTrace: graphTraceNode}, want: profilerModeNode},
		{name: "graph_mode", opts: captureOptions{GraphTrace: graphTraceGraph}, want: profilerModeGraph},
		{name: "pm_sampling", opts: captureOptions{PMSampling: true}, want: profilerModePMSampling},
		{name: "pm_sampling_overrides_graph", opts: captureOptions{GraphTrace: graphTraceGraph, PMSampling: true}, want: profilerModePMSampling},
		{name: "no_inject_off", opts: captureOptions{NoInject: true}, want: profilerModeOff},
		{name: "no_inject_overrides_pm", opts: captureOptions{NoInject: true, PMSampling: true}, want: profilerModeOff},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := deriveCaptureProfilerMode(tc.opts); got != tc.want {
				t.Fatalf("deriveCaptureProfilerMode(%+v) = %q, want %q", tc.opts, got, tc.want)
			}
		})
	}
}

func TestParseCaptureArgsRunIdentity(t *testing.T) {
	help := captureHelp()
	for _, flagName := range []string{"--run-id", "--harness-commit", "--pod-uid", "--generation-id"} {
		if !strings.Contains(help, flagName) {
			t.Fatalf("capture help missing %s", flagName)
		}
	}

	t.Setenv("CUDAPROF_RUN_ID", "env-run-1")
	t.Setenv("CUDAPROF_HARNESS_COMMIT", "deadbeef")
	t.Setenv("CUDAPROF_POD_UID", "")
	t.Setenv("POD_UID", "pod-uid-k8s")
	t.Setenv("CUDAPROF_GENERATION_ID", "2")

	// Env fallback + graph profiler mode derivation.
	opts, err := parseCaptureArgs([]string{"--no-inject=false", "--graph-trace=graph", "--", "true"})
	// --no-inject is a bare flag, so use valid flags without --no-inject-with-value.
	_ = opts
	_ = err

	opts, err = parseCaptureArgs([]string{"--graph-trace=graph", "--", "true"})
	if err != nil {
		t.Fatalf("parseCaptureArgs env fallback: %v", err)
	}
	want := RunIdentity{
		RunID:         "env-run-1",
		HarnessCommit: "deadbeef",
		PodUID:        "pod-uid-k8s",
		ProfilerMode:  profilerModeGraph,
		GenerationID:  "2",
	}
	if opts.RunIdentity != want {
		t.Fatalf("env fallback RunIdentity = %+v, want %+v", opts.RunIdentity, want)
	}

	// Explicit flags override env; --pm-sampling derives profiler_mode=pm-sampling.
	opts, err = parseCaptureArgs([]string{
		"--run-id", "cli-run-9",
		"--harness-commit=cafebabe",
		"--pod-uid", "cli-pod-uid",
		"--generation-id=0",
		"--pm-sampling",
		"--", "true",
	})
	if err != nil {
		t.Fatalf("parseCaptureArgs explicit flags: %v", err)
	}
	want = RunIdentity{
		RunID:         "cli-run-9",
		HarnessCommit: "cafebabe",
		PodUID:        "cli-pod-uid",
		ProfilerMode:  profilerModePMSampling,
		GenerationID:  "0",
	}
	if opts.RunIdentity != want {
		t.Fatalf("explicit RunIdentity = %+v, want %+v", opts.RunIdentity, want)
	}
}

func TestSGLangRunIdentity(t *testing.T) {
	t.Setenv("CUDAPROF_RUN_ID", "env-sglang-run")
	t.Setenv("CUDAPROF_HARNESS_COMMIT", "abc1234")
	t.Setenv("CUDAPROF_POD_UID", "")
	t.Setenv("POD_UID", "k8s-pod-42")
	t.Setenv("CUDAPROF_GENERATION_ID", "1")
	t.Setenv("CUDAPROF_PROFILER_MODE", "")

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"text":"ok","meta_info":{"prompt_tokens":4,"completion_tokens":8}}`))
	}))
	defer srv.Close()

	outDir := t.TempDir()
	var stdout bytes.Buffer
	err := runSGLangCommandWithHooks(context.Background(), []string{
		"-url", srv.URL,
		"-warmup=0",
		"-concurrency=1",
		"-requests=1",
		"-profile-endpoints=false",
		"-run-id", "cli-sglang-run",
		"-generation-id", "4",
		"-out-dir", outDir,
		"-json",
	}, &stdout, srv.Client(), sglangHooks{})
	if err != nil {
		t.Fatalf("runSGLangCommandWithHooks: %v", err)
	}

	var got sglangRunSummary
	if err := json.Unmarshal(stdout.Bytes(), &got); err != nil {
		t.Fatalf("decode sglang JSON: %v", err)
	}
	want := RunIdentity{
		RunID:         "cli-sglang-run",
		HarnessCommit: "abc1234",
		PodUID:        "k8s-pod-42",
		ProfilerMode:  profilerModeOff,
		GenerationID:  "4",
	}
	if got.RunIdentity == nil || *got.RunIdentity != want {
		t.Fatalf("stdout RunIdentity = %+v, want %+v", got.RunIdentity, want)
	}

	raw, err := os.ReadFile(filepath.Join(outDir, "sglang-run.json"))
	if err != nil {
		t.Fatalf("read sglang-run.json: %v", err)
	}
	var persisted sglangRunSummary
	if err := json.Unmarshal(raw, &persisted); err != nil {
		t.Fatalf("decode sglang-run.json: %v", err)
	}
	if persisted.RunIdentity == nil || *persisted.RunIdentity != want {
		t.Fatalf("sglang-run.json RunIdentity = %+v, want %+v", persisted.RunIdentity, want)
	}
}

func TestCaptureStatusAndPhaseReceiptRunIdentity(t *testing.T) {
	dir := t.TempDir()
	outPath := filepath.Join(dir, "capture.pprof")
	summaryPath := filepath.Join(dir, "summary.json")

	opts, err := parseCaptureArgs([]string{
		"--no-inject",
		"--run-id", "run-abc",
		"--harness-commit", "1234567890ab",
		"--pod-uid", "pod-uid-99",
		"--generation-id", "2",
		"-o", outPath,
		"--summary", summaryPath,
		"--", "true",
	})
	if err != nil {
		t.Fatalf("parseCaptureArgs: %v", err)
	}
	if err := runSummarizedCapture(opts, "", false); err != nil {
		t.Fatalf("runSummarizedCapture: %v", err)
	}

	want := RunIdentity{
		RunID:         "run-abc",
		HarnessCommit: "1234567890ab",
		PodUID:        "pod-uid-99",
		ProfilerMode:  profilerModeOff,
		GenerationID:  "2",
	}

	// Verify capture-status.json inside the written .pprof capture.
	cap, err := obs_cudaprof.Open(outPath)
	if err != nil {
		t.Fatalf("open capture: %v", err)
	}
	gotCapID := extractCaptureRunIdentity(cap)
	if gotCapID == nil || *gotCapID != want {
		t.Fatalf("capture-status.json run_identity = %+v, want %+v", gotCapID, want)
	}

	// Verify --summary JSON carries run_identity both top-level and under status.
	sumRaw, err := os.ReadFile(summaryPath)
	if err != nil {
		t.Fatalf("read summary: %v", err)
	}
	var sum captureSummary
	if err := json.Unmarshal(sumRaw, &sum); err != nil {
		t.Fatalf("decode summary: %v", err)
	}
	if sum.RunIdentity == nil || *sum.RunIdentity != want {
		t.Fatalf("summary.run_identity = %+v, want %+v", sum.RunIdentity, want)
	}
	if sum.Status == nil || sum.Status.RunIdentity == nil || *sum.Status.RunIdentity != want {
		t.Fatalf("summary.status.run_identity = %+v, want %+v", sum.Status, want)
	}

	// Verify phase_receipt carries run_identity on qualified receipts.
	res := captureResult{
		RunCompleteness: runComplete,
		Capability:      json.RawMessage(`{"capture_range":"cudaProfilerApi","clocks_unified":true}`),
		RunIdentity:     &want,
		Activities: []captureActivity{
			{Subtype: "kernel", Valid: true, Start: 1200, End: 1800, Name: "k1"},
		},
	}
	receipt := buildPhaseReceipt(res, []capturePhaseEdge{
		{Sequence: 1, Timestamp: 1000, Edge: "start", API: "cudaProfilerStart", Index: 1},
		{Sequence: 2, Timestamp: 2000, Edge: "stop", API: "cudaProfilerStop", Index: 1},
	})
	if receipt == nil || receipt.Status != "MEASURED" {
		t.Fatalf("unexpected phase receipt: %+v", receipt)
	}
	if receipt.RunIdentity == nil || *receipt.RunIdentity != want {
		t.Fatalf("phase_receipt.run_identity = %+v, want %+v", receipt.RunIdentity, want)
	}
}

func TestFleetSampleRunIdentityPersistence(t *testing.T) {
	const us = uint64(1_000)
	var session [16]byte
	session[0] = 0x77

	buildJournal := func(pid uint64) []byte {
		var buf bytes.Buffer
		seq := uint64(0)
		add := func(kind uint16, payload map[string]any) {
			b, err := json.Marshal(payload)
			if err != nil {
				t.Fatal(err)
			}
			seq++
			if err := wire.Write(&buf, wire.Record{
				Kind:     kind,
				Identity: wire.Identity{Session: session, Process: pid, Generation: 1},
				Sequence: seq,
				Payload:  b,
			}, wire.Limits{}); err != nil {
				t.Fatal(err)
			}
		}
		add(wire.KindBootstrap, map[string]any{"kind": "bootstrap"})
		add(wire.KindCapability, map[string]any{"kind": "capability"})
		add(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "gemm_bf16_tn", "start": 1000 * us, "end": 1500 * us,
			"device": 0, "context": 1, "stream": 7,
		})
		add(wire.KindActivity, map[string]any{
			"kind": "activity", "subtype": "kernel", "valid": true,
			"name": "ncclDevKernel_AllReduce_Sum_bf16_RING_LL", "start": 1600 * us, "end": 2000 * us,
			"device": 0, "context": 1, "stream": 7,
		})
		add(wire.KindFinalized, map[string]any{"kind": "finalized", "state": "collected"})
		return buf.Bytes()
	}

	want := RunIdentity{
		RunID:         "fleet-run-42",
		HarnessCommit: "f00dbabe",
		PodUID:        "pod-uid-7",
		ProfilerMode:  profilerModeNode,
		GenerationID:  "3",
	}
	statusBytes, err := json.Marshal(map[string]any{
		"status": map[string]any{
			"capture_success":  true,
			"run_completeness": "complete",
			"run_identity":     want,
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
			"worker-process-7001-1-capture.journal": buildJournal(7001),
			"worker-process-7002-1-capture.journal": buildJournal(7002),
		},
	}

	doc, err := buildFleetSampleSummary(cap, "tray0.pprof", compareOptions{phase: -1})
	if err != nil {
		t.Fatalf("buildFleetSampleSummary: %v", err)
	}
	if doc.RunIdentity == nil || *doc.RunIdentity != want {
		t.Fatalf("fleetSampleFile.RunIdentity = %+v, want %+v", doc.RunIdentity, want)
	}

	fleetPath := filepath.Join(t.TempDir(), fleetSampleFileName)
	data, err := json.MarshalIndent(doc, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(fleetPath, data, 0644); err != nil {
		t.Fatal(err)
	}

	sample, err := readFleetSampleFile(fleetPath, fleetPath, "")
	if err != nil {
		t.Fatalf("readFleetSampleFile: %v", err)
	}
	if sample.RunID != want.RunID ||
		sample.HarnessCommit != want.HarnessCommit ||
		sample.PodUID != want.PodUID ||
		sample.ProfilerMode != want.ProfilerMode ||
		sample.GenerationID != want.GenerationID {
		t.Fatalf("fleet sample identity = {run_id:%q harness_commit:%q pod_uid:%q profiler_mode:%q generation_id:%q}, want %+v",
			sample.RunID, sample.HarnessCommit, sample.PodUID, sample.ProfilerMode, sample.GenerationID, want)
	}
}
