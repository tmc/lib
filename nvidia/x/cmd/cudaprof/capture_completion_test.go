package main

import (
	"crypto/sha256"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/timeline"
	"github.com/tmc/lib/nvidia/x/obs/diag"
)

func completionFixture() captureResult {
	const pid, tid, ctx, correlation = 100, 101, 2, 3
	executable := fmt.Sprintf("%x", sha256.Sum256([]byte("executable identity")))
	return captureResult{
		Session: "this run", TargetPID: pid, RunCompleteness: runComplete, ChildrenFollowed: true, CaptureSuccess: true,
		Target:     &targetEnvironment{Executable: &executableIdentity{SHA256: executable}},
		SystemInfo: &diag.SystemInfo{UUID: "GPU-example"},
		Capability: json.RawMessage(`{
			"api_record_mode":"all","driver_api":true,"runtime_api":true,
			"synchronization":true,"nvtx_markers":true,"clocks_unified":true,"capture_range":"none"
		}`),
		IsolationBinding: cudaprof.Binding{
			Session: "this run", Process: cudaprof.Process{PID: pid},
			Window: cudaprof.IsolationWindow{Domain: "CLOCK_MONOTONIC", Start: 10, End: 80},
			Scope:  "capture_process_lifetime",
		},
		Activities: []captureActivity{
			{Subtype: "kernel", Valid: true, Process: pid, Context: ctx, Start: 20, End: 40},
			{Subtype: "sync", Valid: true, Process: pid, Context: ctx, Correlation: correlation,
				Start: 30, End: 50, SyncType: uint32(cupti.ActivitySynchronizationTypeContextSynchronize)},
			{Subtype: "marker", Valid: true, Process: pid, ProcessID: pid, ThreadID: tid,
				Start: 70, End: 70, Name: completionMarker("this run", executable), MarkerFlags: timeline.MarkerInstantaneous},
		},
		APIRecords: []captureAPI{
			{Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuCtxSynchronize), Correlation: correlation,
				ProcessID: pid, ThreadID: tid, Start: 29, End: 51},
		},
	}
}

func TestCaptureCompletionWitness(t *testing.T) {
	r := completionFixture()
	got, err := captureCompletionWitness(&r)
	if err != nil {
		t.Fatal(err)
	}
	if got.Context != 2 || got.Correlation != 3 || got.MarkerNanos != 70 ||
		got.Session != r.Session || got.BinarySHA256 != r.Target.Executable.SHA256 {
		t.Fatalf("completion witness: %+v", got)
	}
}

func TestCaptureCompletionRejectsIncompleteWitness(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*captureResult)
		err    string
	}{
		{"process exit only", func(r *captureResult) { r.Activities = r.Activities[:2] }, "marker is missing"},
		{"stale challenge", func(r *captureResult) {
			r.Activities[2].Name = completionMarker("previous run", r.Target.Executable.SHA256)
		}, "marker is missing"},
		{"wrong sync thread", func(r *captureResult) { r.APIRecords[0].ThreadID++ }, "lacks a successful"},
		{"sync failed", func(r *captureResult) { r.APIRecords[0].ReturnValue = 1 }, "lacks a successful"},
		{"stream sync", func(r *captureResult) {
			r.Activities[1].SyncType = uint32(cupti.ActivitySynchronizationTypeStreamSynchronize)
		}, "one CUDA context"},
		{"sync outside API", func(r *captureResult) { r.Activities[1].Start = 20 }, "one CUDA context"},
		{"other context", func(r *captureResult) { r.Activities[0].Context++ }, "does not cover all"},
		{"graph", func(r *captureResult) { r.Activities[0].GraphID = 2 }, "does not cover all"},
		{"kernel after sync", func(r *captureResult) { r.Activities[0].End = 75 }, "does not cover all"},
		{"API after sync", func(r *captureResult) {
			a := r.APIRecords[0]
			a.Start, a.End, a.Correlation = 71, 75, 4
			r.APIRecords = append(r.APIRecords, a)
		}, "follows the completion"},
		{"GPU worker", func(r *captureResult) { r.WorkerGenerations = []captureWorker{{Process: 999, DeviceActive: true}} }, "one GPU process"},
		{"no full API trace", func(r *captureResult) { r.Capability = json.RawMessage(`{"api_record_mode":"referenced"}`) }, "full CUDA API"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := completionFixture()
			tt.mutate(&r)
			got, err := captureCompletionWitness(&r)
			if got != nil || err == nil || !strings.Contains(err.Error(), tt.err) {
				t.Fatalf("got %+v, %v; want error containing %q", got, err, tt.err)
			}
		})
	}
}

func TestCaptureCompletionFlag(t *testing.T) {
	for _, tc := range []struct {
		flags []string
		want  bool
	}{
		{nil, false},
		{[]string{"--witness-device-completion", "--stamp-device", "--observe-isolation", "--api-records=all"}, true},
	} {
		o, err := parseCaptureArgs(append(tc.flags, "--", "runner"))
		if err != nil || o.WitnessCompletion != tc.want {
			t.Fatalf("WitnessCompletion=%t, want %t: %v", o.WitnessCompletion, tc.want, err)
		}
	}
	if _, err := parseCaptureArgs([]string{"--witness-device-completion", "--", "runner"}); err == nil {
		t.Fatal("accepted unqualified completion witness configuration")
	}
}
