package main

import (
	"errors"
	"io"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudacapture"
)

// TestTargetEndAccepted is the rule for a target that did not exit 0: its
// end is outside the capture only when the finalized records were on disk
// before it, which a SIGKILL and an acknowledged controller finalize both
// establish and nothing else does.
func TestTargetEndAccepted(t *testing.T) {
	whole := captureResult{CollectorFinalized: true, ActivityRecords: 341089, FinalizeTrigger: "profiler-stop", RunCompleteness: runComplete}
	with := func(edit func(*captureResult)) captureResult {
		r := whole
		edit(&r)
		return r
	}
	acked := &finalizeReceipt{Schema: finalizeReceiptSchema, Source: "file", Finalized: []uint64{41}, Complete: true}
	tests := []struct {
		name   string
		status captureResult
		want   bool
	}{
		{"exit 0", whole, true},
		{"finalize then SIGKILL", with(func(r *captureResult) { r.TargetSignal = "killed" }), true},
		{"finalize then SIGKILL, exit trigger", with(func(r *captureResult) { r.TargetSignal, r.FinalizeTrigger = "killed", "exit" }), true},
		{"SIGKILL before finalize", with(func(r *captureResult) { r.TargetSignal, r.CollectorFinalized = "killed", false }), false},
		{"SIGKILL, a child unfinalized", with(func(r *captureResult) { r.TargetSignal, r.UnfinalizedChildPIDs = "killed", []uint64{45} }), false},
		{"SIGKILL, a generation unqualified", with(func(r *captureResult) { r.TargetSignal, r.UnqualifiedGenerations = "killed", 1 }), false},
		{"SIGKILL, records dropped", with(func(r *captureResult) { r.TargetSignal, r.DroppedRecords = "killed", 3 }), false},
		{"SIGKILL, nothing recorded", with(func(r *captureResult) { r.TargetSignal, r.ActivityRecords = "killed", 0 }), false},
		{"SIGSEGV after finalize", with(func(r *captureResult) { r.TargetSignal = "segmentation fault" }), false},
		{"exit 1 after finalize", with(func(r *captureResult) { r.TargetExitCode = 1 }), false},
		{"SIGTERM finalize", with(func(r *captureResult) { r.TargetSignal, r.FinalizeTrigger = "terminated", "signal" }), true},
		{"controller finalize acknowledged, exit 143", with(func(r *captureResult) { r.TargetExitCode, r.FinalizeRequest = 143, acked }), true},
		{"controller finalize acknowledged, SIGINT", with(func(r *captureResult) { r.TargetSignal, r.FinalizeRequest = "interrupt", acked }), true},
		{"controller finalize left a process pending", with(func(r *captureResult) {
			r.TargetExitCode, r.FinalizeRequest = 143, &finalizeReceipt{Schema: finalizeReceiptSchema, Pending: []uint64{45}}
		}), false},
		{"controller finalize acknowledged, a child unfinalized", with(func(r *captureResult) {
			r.TargetExitCode, r.FinalizeRequest, r.UnfinalizedChildPIDs = 143, acked, []uint64{45}
		}), false},
	}
	for _, tt := range tests {
		if got := targetEndAccepted(tt.status); got != tt.want {
			t.Errorf("%s: accepted = %v, want %v", tt.name, got, tt.want)
		}
		if err := targetFailure(&tt.status); (err == nil) != tt.want {
			t.Errorf("%s: targetFailure = %v, want accepted %v", tt.name, err, tt.want)
		}
		marked := tt.status
		marked.CaptureSuccess = true
		if got := markTargetFailed(marked); got.CaptureSuccess != tt.want || (got.Outcome == captureOutcomeTargetFailed) == tt.want {
			t.Errorf("%s: markTargetFailed left success = %v, outcome %q", tt.name, got.CaptureSuccess, got.Outcome)
		}
	}
}

// killOrderCapture writes the capture artifact of one synthetic session
// whose target, pid 41, ended as given, and reads it back.
func killOrderCapture(t *testing.T, opts observeOptions, signal string, gens ...processGen) *cudacapture.Capture {
	t.Helper()
	result := observeProcesses(t, writeProcessSession(t, gens...), opts, signal, 0)
	result.Protocol, result.Session = captureProtocolVersion, processSession
	path := filepath.Join(t.TempDir(), "capture.pprof")
	if _, err := writeCapture(path, result, captureArtifactBudget{}); err != nil {
		t.Fatalf("write capture: %v", err)
	}
	cap, err := readCapturePath(path)
	if err != nil {
		t.Fatalf("read capture: %v", err)
	}
	return cap
}

// TestCompareKillOrder runs both orders of finalize and kill through the
// written artifact and into compare, for the target and for a child.
//
// Finalize then kill is a whole capture and compare takes it. Kill then no
// finalize is a prefix of unknown length, and compare refuses it in words
// that say which process, what was lost, and what would have avoided it.
func TestCompareKillOrder(t *testing.T) {
	const killed = "killed"
	reference := killOrderCapture(t, observeOptions{}, "", finalizedGen(41, "exit", 2))
	selected, err := parseProcessSelection("cmd:scheduler")
	if err != nil {
		t.Fatal(err)
	}
	selected.commands = map[[2]uint64]string{{42, 142}: "scheduler", {45, 145}: "tokenizer"}
	tests := []struct {
		name   string
		opts   observeOptions
		signal string
		gens   []processGen
		// want is empty when compare must accept, and otherwise every
		// substring its refusal must hold.
		want []string
		// launches is the number of kernels compare must see when it accepts.
		launches int
	}{
		{name: "target finalized then killed", signal: killed, gens: []processGen{finalizedGen(41, "profiler-stop", 2)}, launches: 2},
		{name: "target killed before finalize", signal: killed, gens: []processGen{killedWithRecordsGen(41, 2)},
			want: []string{"target died by SIGKILL: pid 41 killed-with-records (2 record(s) flushed, no finalized record)", "--finalize-request"}},
		{name: "child finalized then killed", signal: killed, gens: []processGen{emptyGen(41), finalizedGen(42, "controller", 3)}, launches: 3},
		{name: "child killed before finalize", gens: []processGen{finalizedGen(41, "exit", 1), killedWithRecordsGen(45, 2)},
			want: []string{`run_completeness is "partial"`, "pid 45 killed-with-records (2 record(s) flushed, no finalized record)", "--finalize-request", "--processes"}},
		{name: "launcher killed, child killed before finalize", signal: killed, gens: []processGen{emptyGen(41), finalizedGen(42, "exit", 1), killedWithRecordsGen(45, 2)},
			want: []string{"target died by SIGKILL: pid 45 killed-with-records (2 record(s) flushed, no finalized record)", "--finalize-request"}},
		// The unselected child's journal is in the artifact and unfinalized;
		// compare reads past it and counts only the scheduler's kernels.
		{name: "unselected child killed before finalize", opts: observeOptions{selection: selected}, signal: killed,
			gens: []processGen{emptyGen(41), finalizedGen(42, "controller", 3), killedWithRecordsGen(45, 2)}, launches: 3},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			cap := killOrderCapture(t, tt.opts, tt.signal, tt.gens...)
			c, err := compareCaptures(cap, reference, nil, nil, compareOptions{phase: -1})
			if len(tt.want) == 0 {
				if err != nil {
					t.Fatalf("compare refused a capture finalized before the kill: %v", err)
				}
				if got := c.Base.KernelCount; got != tt.launches {
					t.Errorf("compare saw %d launches, want %d", got, tt.launches)
				}
				return
			}
			if err == nil {
				t.Fatal("compare accepted a capture killed before it finalized")
			}
			for _, want := range tt.want {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("refusal %q does not say %q", err, want)
				}
			}
		})
	}
}

// TestCaptureExitNamesTheRemedy checks the line capture itself exits on:
// the same process, the same loss and the same two ways out that compare
// would name when it refused the capture later, and status 0 for a kill
// that came after the finalize.
func TestCaptureExitNamesTheRemedy(t *testing.T) {
	const killed = "killed"
	tests := []struct {
		name   string
		signal string
		gens   []processGen
		code   int // 0 when capture must exit 0
		want   []string
	}{
		{name: "child killed before finalize", gens: []processGen{finalizedGen(41, "exit", 1), killedWithRecordsGen(45, 2)},
			code: 2, want: []string{"pid 45", "--finalize-request", "--processes"}},
		{name: "target killed before finalize", signal: killed, gens: []processGen{killedWithRecordsGen(41, 2)},
			code: 128, want: []string{"target died by SIGKILL", "pid 41 killed-with-records", "--finalize-request"}},
		{name: "target finalized then killed", signal: killed, gens: []processGen{finalizedGen(41, "controller", 2)}},
		{name: "launcher and helpers killed, worker finalized", signal: killed, gens: []processGen{emptyGen(41), finalizedGen(42, "controller", 2), emptyGen(44)}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := observeProcesses(t, writeProcessSession(t, tt.gens...), observeOptions{}, tt.signal, 0)
			err := checkCaptureCompletion(io.Discard, result, captureOptions{})
			if tt.code == 0 {
				if err != nil {
					t.Fatalf("capture exits on %v, want status 0", err)
				}
				return
			}
			var coded *exitCodeError
			if !errors.As(err, &coded) || coded.Code != tt.code {
				t.Fatalf("capture exits on %v, want status %d", err, tt.code)
			}
			for _, want := range tt.want {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("exit line %q does not say %q", err, want)
				}
			}
		})
	}
}
