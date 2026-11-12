package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// readCaptureSummary reads a summary file as a consumer should: the schema
// and version are checked before any field is believed.
func readCaptureSummary(t *testing.T, path string) captureSummary {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var s captureSummary
	if err := json.Unmarshal(data, &s); err != nil {
		t.Fatalf("%s: %v\n%s", path, err, data)
	}
	if s.Schema != captureSummarySchema || s.Version != captureSummaryVersion {
		t.Fatalf("%s: schema %q version %d, want %q version %d", path, s.Schema, s.Version, captureSummarySchema, captureSummaryVersion)
	}
	return s
}

// captureTerminal points the process's stdout and stderr at files for the
// length of a test, and returns a function that restores them and reads
// what was written. The target inherits both, so this is the terminal a
// capture and its target share.
func captureTerminal(t *testing.T) (read func() (stdout, stderr string)) {
	t.Helper()
	dir := t.TempDir()
	oldOut, oldErr := os.Stdout, os.Stderr
	var files [2]*os.File
	for i, name := range []string{"stdout", "stderr"} {
		f, err := os.Create(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		files[i] = f
	}
	os.Stdout, os.Stderr = files[0], files[1]
	restore := func() { os.Stdout, os.Stderr = oldOut, oldErr }
	t.Cleanup(restore)
	return func() (string, string) {
		restore()
		var out [2]string
		for i, f := range files {
			f.Close()
			data, err := os.ReadFile(f.Name())
			if err != nil {
				t.Fatal(err)
			}
			out[i] = string(data)
		}
		return out[0], out[1]
	}
}

// TestSummaryFileSeparatesTheController runs a target that writes to both
// streams under a controller that has warnings to give, and checks that
// the terminal holds the target's bytes and nothing else, and the summary
// file holds the controller's.
func TestSummaryFileSeparatesTheController(t *testing.T) {
	dir := t.TempDir()
	lib := filepath.Join(dir, "libcapture.so")
	if err := os.WriteFile(lib, []byte("test fixture"), 0600); err != nil {
		t.Fatal(err)
	}
	summary := filepath.Join(dir, "summary.json")
	args := []string{"--inject", lib, "--inject-mode=cuda-injection", "--summary-file", summary, "--", "sh", "-c", "echo TARGET-OUT; echo TARGET-ERR >&2; exit 3"}

	read := captureTerminal(t)
	err := runCaptureCommand(args)
	stdout, stderr := read()

	if stdout != "TARGET-OUT\n" || stderr != "TARGET-ERR\n" {
		t.Errorf("terminal holds stdout %q and stderr %q, want only the target's lines", stdout, stderr)
	}
	if err == nil {
		t.Fatal("a capture whose target exited 3 returned no error")
	}
	s := readCaptureSummary(t, summary)
	if s.ExitCode != 3 || s.Error != err.Error() {
		t.Errorf("exit_code %d error %q, want the command's own: 3, %q", s.ExitCode, s.Error, err)
	}
	if !s.Ran || s.Target == nil || s.Target.ExitCode != 3 || s.Target.PID == 0 {
		t.Errorf("ran %v target %+v, want a target that exited 3", s.Ran, s.Target)
	}
	if s.CaptureSuccess || s.Outcome == "" || s.Status == nil || s.Status.Outcome != s.Outcome {
		t.Errorf("capture_success %v outcome %q status %v, want a failed capture whose status agrees", s.CaptureSuccess, s.Outcome, s.Status != nil)
	}
	var warned bool
	for _, m := range s.Messages {
		warned = warned || strings.Contains(m, "nvtx")
		if strings.HasPrefix(m, "cudaprof: ") {
			t.Errorf("message keeps its prefix: %q", m)
		}
	}
	if !warned {
		t.Errorf("messages %q do not hold the controller's nvtx warning", s.Messages)
	}

	// The same capture without the flag is the control: the controller's
	// lines are on the terminal with the target's.
	read = captureTerminal(t)
	runCaptureCommand(append([]string{"--json"}, append(args[:3:3], args[5:]...)...))
	stdout, stderr = read()
	if !strings.Contains(stderr, "cudaprof: warning: nvtx") || !strings.Contains(stdout, `"outcome"`) {
		t.Errorf("without --summary-file the terminal holds stdout %q and stderr %q, want the controller's status and warning there", stdout, stderr)
	}
}

// TestSummaryExitCode checks that the summary's exit_code is the status
// the command exits with, which main takes from the same error.
func TestSummaryExitCode(t *testing.T) {
	for _, tt := range []struct {
		err  error
		want int
	}{
		{nil, 0},
		{errors.New("write capture: disk full"), 1},
		{&exitCodeError{Code: 128, Err: errors.New("target died by SIGKILL")}, 128},
		{fmt.Errorf("capture: %w", &exitCodeError{Code: 2, Err: errors.New("capture incomplete")}), 2},
	} {
		s := buildCaptureSummary(captureOptions{}, nil, nil, tt.err)
		if s.ExitCode != tt.want || (tt.err == nil) != (s.Error == "") {
			t.Errorf("summary of %v: exit_code %d error %q, want %d", tt.err, s.ExitCode, s.Error, tt.want)
		}
	}
}

// TestSummaryFileRefusals checks that a summary nobody could write is found
// out before the workload runs, and that a capture which never starts its
// target still leaves a summary saying so.
func TestSummaryFileRefusals(t *testing.T) {
	sentinel := filepath.Join(t.TempDir(), "ran")
	err := runCaptureCommand([]string{"--no-inject", "--summary-file", filepath.Join(t.TempDir(), "missing", "summary.json"), "--", "touch", sentinel})
	if err == nil || !strings.Contains(err.Error(), "summary file") {
		t.Errorf("capture with an unwritable summary = %v, want a refusal", err)
	}
	if _, err := os.Stat(sentinel); !os.IsNotExist(err) {
		t.Errorf("target ran despite the refusal: %v", err)
	}

	summary := filepath.Join(t.TempDir(), "summary.json")
	read := captureTerminal(t)
	err = runCaptureCommand([]string{"--summary-file", summary, "--", "touch", sentinel})
	stdout, stderr := read()
	if err == nil {
		t.Fatal("capture with no agent returned no error")
	}
	if stdout != "" || stderr != "" {
		t.Errorf("terminal holds stdout %q and stderr %q, want nothing", stdout, stderr)
	}
	s := readCaptureSummary(t, summary)
	if s.Ran || s.Target != nil || s.ExitCode == 0 || s.Error == "" || len(s.Messages) == 0 {
		t.Errorf("summary = %+v, want a target that never ran, a nonzero exit and the reason", s)
	}
}

// TestProcessesCommand reads process completeness back out of written
// captures: one that carries the block, and one stripped of it, as a
// capture made before the block existed.
func TestProcessesCommand(t *testing.T) {
	result := observeProcesses(t, writeProcessSession(t, emptyGen(41), finalizedGen(42, "controller", 3), killedWithRecordsGen(45, 2), emptyGen(46)), observeOptions{}, "killed", 0)
	result.Protocol, result.Session = captureProtocolVersion, processSession
	write := func(result captureResult) string {
		path := filepath.Join(t.TempDir(), "capture.pprof")
		if _, err := writeCapture(path, result, captureArtifactBudget{}); err != nil {
			t.Fatal(err)
		}
		return path
	}
	path := write(result)

	var text bytes.Buffer
	if err := runProcessesCommand([]string{path}, &text); err != nil {
		t.Fatal(err)
	}
	for _, want := range []string{
		"NOT complete: pid 45 killed-with-records (2 record(s) flushed, no finalized record)",
		"finalized 1, killed-after-finalize 0, killed-with-records 1, empty 2, failed 0, unselected 0",
		"child   45   killed-with-records",
		"target  41   empty",
	} {
		if !strings.Contains(text.String(), want) {
			t.Errorf("report does not hold %q:\n%s", want, text.String())
		}
	}
	if strings.Contains(text.String(), "derived from") {
		t.Errorf("a capture that carries the block was reported as derived:\n%s", text.String())
	}

	var raw bytes.Buffer
	if err := runProcessesCommand([]string{"-json", path}, &raw); err != nil {
		t.Fatal(err)
	}
	var p processCompleteness
	if err := json.Unmarshal(raw.Bytes(), &p); err != nil {
		t.Fatal(err)
	}
	if p.Schema != processCompletenessSchema || p.Complete || p.KilledWithRecords != 1 || p.Empty != 2 || len(p.Generations) != 4 {
		t.Errorf("-json = %+v", p)
	}

	old := result
	old.ProcessCompleteness = nil
	text.Reset()
	if err := runProcessesCommand([]string{write(old)}, &text); err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(text.String(), "derived from worker_generations") || !strings.Contains(text.String(), "killed-with-records 1") {
		t.Errorf("report of a capture without the block:\n%s", text.String())
	}
}
