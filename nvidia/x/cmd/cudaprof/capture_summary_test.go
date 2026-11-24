package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"reflect"
	"strings"
	"testing"
	"time"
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
	args := []string{"--inject", lib, "--inject-mode=cuda-injection", "--summary", summary, "--", "sh", "-c", "echo TARGET-OUT; echo TARGET-ERR >&2; exit 3"}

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
		t.Errorf("without --summary the terminal holds stdout %q and stderr %q, want the controller's status and warning there", stdout, stderr)
	}

	// With -o and no --summary the warning is on stderr and in the
	// summary beside the output as well: the file is the whole account
	// either way.
	output := filepath.Join(dir, "c.pprof")
	read = captureTerminal(t)
	runCaptureCommand(append(append(args[:3:3], "-o", output), args[5:]...))
	stdout, stderr = read()
	if stdout != "TARGET-OUT\n" || !strings.Contains(stderr, "cudaprof: warning: nvtx") {
		t.Errorf("with -o stdout = %q and stderr = %q, want the target's stdout alone and the warning on stderr", stdout, stderr)
	}
	warned = false
	for _, m := range readCaptureSummary(t, summaryBesideOutput(output)).Messages {
		warned = warned || strings.Contains(m, "nvtx")
	}
	if !warned {
		t.Errorf("the summary beside the output does not hold the controller's nvtx warning")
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
	err := runCaptureCommand([]string{"--no-inject", "--summary", filepath.Join(t.TempDir(), "missing", "summary.json"), "--", "touch", sentinel})
	if err == nil || !strings.Contains(err.Error(), "summary file") {
		t.Errorf("capture with an unwritable summary = %v, want a refusal", err)
	}
	if _, err := os.Stat(sentinel); !os.IsNotExist(err) {
		t.Errorf("target ran despite the refusal: %v", err)
	}

	// No agent anywhere the default search looks, whatever this machine
	// has installed.
	t.Setenv("CUDAPROF_INJECT", "")
	t.Setenv("CUDAPROF_AGENT", "")
	t.Setenv("GOBIN", t.TempDir())
	t.Setenv("GOPATH", t.TempDir())
	summary := filepath.Join(t.TempDir(), "summary.json")
	read := captureTerminal(t)
	err = runCaptureCommand([]string{"--summary", summary, "--", "touch", sentinel})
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
	// The reason runs over several lines -- the refusal, each path
	// searched, how to build an agent -- and is one JSON string, in the
	// status and among the messages.
	const refusal, searched, build = "no injection library configured", "\n\tsearched for " + agentName + " in order:\n\t\t", "\n\tbuild one with: cudaprof agent -build"
	for name, text := range map[string]string{"capture_error": s.CaptureError, "messages[0]": s.Messages[0]} {
		if !strings.Contains(text, refusal) || !strings.Contains(text, searched) || !strings.Contains(text, build) {
			t.Errorf("%s = %q, want the refusal, the paths searched and the build hint in one string", name, text)
		}
	}
	if len(s.Messages) != 1 {
		t.Errorf("messages = %q, want the one multi-line message", s.Messages)
	}
	raw, err := os.ReadFile(summary)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(raw), `configured (specify --inject /path/to/agent.so, CUDAPROF_INJECT or CUDAPROF_AGENT, or pass --no-inject to run uninstrumented)\n\tsearched for`) {
		t.Errorf("summary file does not hold the multi-line error as one escaped string:\n%s", raw)
	}
}

// TestSummaryBesideOutput is the default: a capture given -o and no
// --summary writes its summary beside the output, and adds nothing to a
// stdout that is not a terminal, so a target whose stdout is being parsed
// keeps it to itself.
func TestSummaryBesideOutput(t *testing.T) {
	dir := t.TempDir()
	target := []string{"--", "sh", "-c", `echo "{not-json"; echo hello; echo err >&2`}
	const targetOut = "{not-json\nhello\n"
	run := func(flags ...string) (stdout, stderr string, err error) {
		t.Helper()
		read := captureTerminal(t)
		err = runCaptureCommand(append(append([]string{"--no-inject"}, flags...), target...))
		stdout, stderr = read()
		return stdout, stderr, err
	}
	embedded := func(output string) any {
		t.Helper()
		cap, err := readCapturePath(output)
		if err != nil {
			t.Fatal(err)
		}
		var envelope struct {
			Status any `json:"status"`
		}
		if err := json.Unmarshal(cap.Files["capture-status.json"], &envelope); err != nil || envelope.Status == nil {
			t.Fatalf("capture-status.json: %v", err)
		}
		return envelope.Status
	}
	summaryStatus := func(path string) any {
		t.Helper()
		data, err := os.ReadFile(path)
		if err != nil {
			t.Fatal(err)
		}
		var doc struct {
			Schema  string `json:"schema"`
			Version int    `json:"version"`
			Status  any    `json:"status"`
		}
		if err := json.Unmarshal(data, &doc); err != nil {
			t.Fatalf("%s is not one JSON document: %v\n%s", path, err, data)
		}
		if doc.Schema != captureSummarySchema || doc.Version != captureSummaryVersion {
			t.Errorf("%s: schema %q version %d", path, doc.Schema, doc.Version)
		}
		return doc.Status
	}

	output := filepath.Join(dir, "c.pprof")
	stdout, stderr, err := run("-o", output)
	if err != nil {
		t.Fatal(err)
	}
	if stdout != targetOut {
		t.Errorf("stdout = %q, want exactly the target's %q", stdout, targetOut)
	}
	if !strings.Contains(stderr, "err\n") {
		t.Errorf("stderr = %q, want the target's line", stderr)
	}
	beside := summaryBesideOutput(output)
	if beside != output+".status.json" {
		t.Errorf("summary path %q", beside)
	}
	if got, want := summaryStatus(beside), embedded(output); !reflect.DeepEqual(got, want) {
		t.Errorf("summary status differs from the embedded capture-status.json:\n got %v\nwant %v", got, want)
	}

	// A capture that could not publish its output leaves whatever summary
	// is beside that path alone: it would describe a file this run did
	// not write.
	taken := filepath.Join(dir, "taken.pprof")
	const earlier = "an earlier capture's summary\n"
	if err := os.WriteFile(summaryBesideOutput(taken), []byte(earlier), 0600); err != nil {
		t.Fatal(err)
	}
	// The target takes the output path while it runs, so the capture has
	// run its target and cannot publish.
	read := captureTerminal(t)
	err = runCaptureCommand([]string{"--no-inject", "-o", taken, "--", "mkdir", taken})
	read()
	if fi, serr := os.Stat(taken); err == nil || serr != nil || !fi.IsDir() {
		t.Fatalf("a capture whose output path the target took: err %v, stat %v; want the target to have run and the publish to fail", err, serr)
	}
	if after, _ := os.ReadFile(summaryBesideOutput(taken)); string(after) != earlier {
		t.Errorf("a capture that published nothing rewrote the summary beside its output path: %q", after)
	}

	// --summary names the file, and then stderr too is the target's alone
	// and nothing is written beside the output.
	output2, named := filepath.Join(dir, "c2.pprof"), filepath.Join(dir, "s.json")
	stdout, stderr, err = run("--summary", named, "-o", output2)
	if err != nil {
		t.Fatal(err)
	}
	if stdout != targetOut || stderr != "err\n" {
		t.Errorf("under --summary stdout = %q and stderr = %q, want exactly the target's", stdout, stderr)
	}
	if got, want := summaryStatus(named), embedded(output2); !reflect.DeepEqual(got, want) {
		t.Errorf("--summary status differs from the embedded capture-status.json:\n got %v\nwant %v", got, want)
	}
	if _, err := os.Stat(summaryBesideOutput(output2)); !os.IsNotExist(err) {
		t.Errorf("--summary also wrote beside the output: %v", err)
	}

	// --json is the one way the status reaches stdout, after the target's
	// own lines.
	stdout, _, err = run("--json", "-o", filepath.Join(dir, "c3.pprof"))
	if err != nil {
		t.Fatal(err)
	}
	rest, ok := strings.CutPrefix(stdout, targetOut)
	if !ok || !json.Valid([]byte(rest)) || !strings.Contains(rest, `"outcome"`) {
		t.Errorf("under --json stdout = %q, want the target's lines and then the status", stdout)
	}

	// And it does under --summary too.
	stdout, stderr, err = run("--json", "--summary", filepath.Join(dir, "s4.json"), "-o", filepath.Join(dir, "c4.pprof"))
	if err != nil {
		t.Fatal(err)
	}
	if rest, ok := strings.CutPrefix(stdout, targetOut); !ok || !json.Valid([]byte(rest)) || !strings.Contains(rest, `"outcome"`) || stderr != "err\n" {
		t.Errorf("under --json --summary stdout = %q and stderr = %q, want the target's lines, then the status, and the target's stderr alone", stdout, stderr)
	}

	// No -o and no --summary: there is nowhere to put a summary, and
	// stdout is still the target's.
	stdout, _, err = run()
	if err != nil {
		t.Fatal(err)
	}
	if stdout != targetOut {
		t.Errorf("without -o stdout = %q, want exactly the target's", stdout)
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

func waitGlobCount(t *testing.T, pattern string, want int) {
	t.Helper()
	deadline := time.Now().Add(30 * time.Second)
	for time.Now().Before(deadline) {
		if matches, _ := filepath.Glob(pattern); len(matches) >= want {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	matches, _ := filepath.Glob(pattern)
	t.Fatalf("timed out waiting for %d files matching %s (got %d)", want, pattern, len(matches))
}

// TestCaptureSummaryDir checks that --summary-dir writes compact JSON summaries
// (processes.json, kernels.json, advise.json) alongside consistent <-o>.status.json
// on finalize.
func TestCaptureSummaryDir(t *testing.T) {
	dir := t.TempDir()
	lib := filepath.Join(dir, "libcapture.so")
	if err := os.WriteFile(lib, []byte("test fixture"), 0600); err != nil {
		t.Fatal(err)
	}
	die := filepath.Join(dir, "die")
	outPath := filepath.Join(dir, "capture.pprof")
	sumDir := filepath.Join(dir, "summaries")
	termCh := make(chan struct{})

	opts := captureOptions{
		Inject:         lib,
		InjectMode:     injectModeCUDA,
		FollowChildren: true,
		Output:         outPath,
		SummaryDir:     sumDir,
		DrainTimeout:   500 * time.Millisecond,
		Env:            append(os.Environ(), "CUDAPROF_TEST_DIE="+die, "CUDAPROF_TEST_CHILDREN=agent"),
		command:        []string{os.Args[0], "-test.run=^TestFinalizeAgentHelper$", "role-agent"},
		termCh:         termCh,
	}

	read := captureTerminal(t)
	done := make(chan error, 1)
	go func() {
		done <- runSummarizedCapture(opts, "", false)
	}()

	// Wait for both target and child emulated agents to write their ready markers.
	waitGlobCount(t, filepath.Join(dir, "ready-*"), 2)

	// Trigger controller SIGTERM to finalize both live agents, stop the target,
	// write capture.pprof, capture.pprof.status.json, and summaries/*.json.
	close(termCh)

	var err error
	select {
	case err = <-done:
	case <-time.After(30 * time.Second):
		_ = os.WriteFile(die, nil, 0600)
		t.Fatal("capture did not finish after controller SIGTERM")
	}
	read()

	if err != nil {
		t.Fatalf("runSummarizedCapture returned error: %v", err)
	}

	// 1. Consistent <-o>.status.json must exist and report complete capture.
	s := readCaptureSummary(t, summaryBesideOutput(outPath))
	if s.ExitCode != 0 || !s.CaptureSuccess || s.RunCompleteness != runComplete {
		t.Fatalf("status.json = exit=%d success=%v completeness=%q err=%q, want exit=0 complete",
			s.ExitCode, s.CaptureSuccess, s.RunCompleteness, s.CaptureError)
	}
	if s.ActivityRecords != 4 {
		t.Errorf("activity_records = %d, want 4 (2 target + 2 child)", s.ActivityRecords)
	}

	// 2. processes.json
	procBytes, err := os.ReadFile(filepath.Join(sumDir, "processes.json"))
	if err != nil {
		t.Fatalf("read processes.json: %v", err)
	}
	var pc processCompleteness
	if err := json.Unmarshal(procBytes, &pc); err != nil {
		t.Fatalf("unmarshal processes.json: %v\n%s", err, procBytes)
	}
	if !pc.Complete || len(pc.Generations) != 2 {
		t.Errorf("processes.json: complete=%v generations=%d, want complete with 2 generations", pc.Complete, len(pc.Generations))
	}

	// 3. kernels.json (multi-process capture writes per-process reports)
	kernBytes, err := os.ReadFile(filepath.Join(sumDir, "kernels.json"))
	if err != nil {
		t.Fatalf("read kernels.json: %v", err)
	}
	var mp summaryMultiProcessKernels
	if err := json.Unmarshal(kernBytes, &mp); err != nil {
		t.Fatalf("unmarshal kernels.json: %v\n%s", err, kernBytes)
	}
	if len(mp.Processes) != 2 {
		t.Fatalf("kernels.json processes = %d, want 2:\n%s", len(mp.Processes), kernBytes)
	}
	totalLaunches := 0
	for _, p := range mp.Processes {
		if p.Error != "" || p.Report == nil {
			t.Fatalf("process %d kernels summary failed: %+v", p.Process, p)
		}
		if len(p.Report.Kernels) != 1 || p.Report.Kernels[0].Kernel != "k" || p.Report.Kernels[0].Launches != 2 {
			t.Errorf("process %d kernels = %+v, want 1 kernel 'k' with 2 launches", p.Process, p.Report.Kernels)
		}
		totalLaunches += p.Report.Kernels[0].Launches
	}
	if totalLaunches != 4 {
		t.Errorf("total kernel launches across processes = %d, want 4", totalLaunches)
	}

	// 4. advise.json
	advBytes, err := os.ReadFile(filepath.Join(sumDir, "advise.json"))
	if err != nil {
		t.Fatalf("read advise.json: %v", err)
	}
	if !json.Valid(advBytes) {
		t.Fatalf("advise.json is not valid JSON:\n%s", advBytes)
	}

	// 5. launches.json (per-rank graphed vs eager launch breakdown)
	launchBytes, err := os.ReadFile(filepath.Join(sumDir, "launches.json"))
	if err != nil {
		t.Fatalf("read launches.json: %v", err)
	}
	var lr LaunchReport
	if err := json.Unmarshal(launchBytes, &lr); err != nil {
		t.Fatalf("unmarshal launches.json: %v\n%s", err, launchBytes)
	}
	if len(lr.Ranks) != 2 {
		t.Fatalf("launches.json ranks = %d, want 2:\n%s", len(lr.Ranks), launchBytes)
	}
	launchKernels := 0
	for _, rk := range lr.Ranks {
		launchKernels += rk.EagerKernels.Count + rk.GraphKernels.Count
	}
	if launchKernels != 4 {
		t.Errorf("launches.json total kernels = %d, want 4:\n%s", launchKernels, launchBytes)
	}

	// 6. fleet-sample.json (compact advise.FleetSample with schema version)
	fleetBytes, err := os.ReadFile(filepath.Join(sumDir, fleetSampleFileName))
	if err != nil {
		t.Fatalf("read %s: %v", fleetSampleFileName, err)
	}
	var fs fleetSampleFile
	if err := json.Unmarshal(fleetBytes, &fs); err != nil {
		t.Fatalf("unmarshal %s: %v\n%s", fleetSampleFileName, err, fleetBytes)
	}
	if fs.Error != "" {
		t.Fatalf("%s reported error: %s", fleetSampleFileName, fs.Error)
	}
	if fs.Schema != fleetSampleSchema || fs.Version != fleetSampleVersion {
		t.Errorf("%s schema=%q version=%d, want %q v%d", fleetSampleFileName, fs.Schema, fs.Version, fleetSampleSchema, fleetSampleVersion)
	}
	if fs.Sample.Ranks != 2 || fs.Sample.EagerKernels+fs.Sample.GraphedKernels != 4 || fs.Sample.WindowNanos <= 0 {
		t.Errorf("%s sample = %+v, want 2 ranks, 4 kernels, positive window", fleetSampleFileName, fs.Sample)
	}
}

// TestCaptureSIGTERM verifies that when the capture controller receives SIGTERM
// (even without --finalize-request or --finalize-after), it broadcasts finalize
// to every live agent, stops the target, writes the capture + status.json, and
// exits 0.
func TestCaptureSIGTERM(t *testing.T) {
	dir := t.TempDir()
	lib := filepath.Join(dir, "libcapture.so")
	if err := os.WriteFile(lib, []byte("test fixture"), 0600); err != nil {
		t.Fatal(err)
	}
	die := filepath.Join(dir, "die")
	outPath := filepath.Join(dir, "sigterm.pprof")
	termCh := make(chan struct{})

	opts := captureOptions{
		Inject:         lib,
		InjectMode:     injectModeCUDA,
		FollowChildren: true,
		Output:         outPath,
		DrainTimeout:   500 * time.Millisecond,
		Env:            append(os.Environ(), "CUDAPROF_TEST_DIE="+die, "CUDAPROF_TEST_CHILDREN=agent"),
		command:        []string{os.Args[0], "-test.run=^TestFinalizeAgentHelper$", "role-agent"},
		termCh:         termCh,
	}

	read := captureTerminal(t)
	done := make(chan error, 1)
	go func() {
		done <- runSummarizedCapture(opts, "", false)
	}()

	waitGlobCount(t, filepath.Join(dir, "ready-*"), 2)
	close(termCh)

	var err error
	select {
	case err = <-done:
	case <-time.After(30 * time.Second):
		_ = os.WriteFile(die, nil, 0600)
		t.Fatal("capture did not exit after controller SIGTERM")
	}
	read()

	if err != nil {
		t.Fatalf("controller SIGTERM returned non-zero error: %v", err)
	}
	// Both agents must have acknowledged finalize before target was stopped.
	acked, _ := filepath.Glob(filepath.Join(dir, "acked-*"))
	if len(acked) != 2 {
		t.Errorf("got %d finalized agent acks, want 2", len(acked))
	}
	s := readCaptureSummary(t, summaryBesideOutput(outPath))
	if s.ExitCode != 0 || !s.CaptureSuccess || s.RunCompleteness != runComplete {
		t.Fatalf("status = %+v, want exit 0, capture_success=true, run_completeness=complete", s)
	}
	if s.FinalizeRequest == nil || s.FinalizeRequest.Source != "sigterm" || !s.FinalizeRequest.Complete {
		t.Errorf("finalize_request = %+v, want source=sigterm complete=true", s.FinalizeRequest)
	}
	if s.Status == nil || !s.Status.ControllerSIGTERM {
		t.Errorf("controller_sigterm = false, want true")
	}
}

// TestFallbackRankNames checks Item 7a: fallback process/rank names format as
// "pidP" alone unless a PID has >1 generation, avoiding unreadable GB300
// generation numbers such as 2768543466059231.
func TestFallbackRankNames(t *testing.T) {
	gens := []processGeneration{
		{Process: 1001, Generation: 2768543466059231},
		{Process: 1002, Generation: 2768543466059999},
		{Process: 2002, Generation: 11},
		{Process: 2002, Generation: 22},
	}
	got := fallbackRankNames(gens)
	want := map[[2]uint64]string{
		{1001, 2768543466059231}: "pid1001",
		{1002, 2768543466059999}: "pid1002",
		{2002, 11}:               "pid2002.11",
		{2002, 22}:               "pid2002.22",
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("fallbackRankNames() =\n%#v\nwant\n%#v", got, want)
	}
}
