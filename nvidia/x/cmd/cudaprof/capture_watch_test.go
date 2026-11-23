package main

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"syscall"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudainject/journal"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
)

// TestFinalizeAgentHelper is not a test. Run under a capture it stands in
// for a process carrying the native agent: it writes the journal the agent
// writes, watches CUDAPROF_FINALIZE_REQUEST as the agent does, and ends
// only by SIGKILL, as a framework's workers do. Its last argument is its
// role:
//
//	role-agent   finalizes when asked
//	role-deaf    never looks at the request
//	role-wrapper runs no CUDA and writes no journal
//
// The target also starts one child per role in CUDAPROF_TEST_CHILDREN.
func TestFinalizeAgentHelper(t *testing.T) {
	die := os.Getenv("CUDAPROF_TEST_DIE")
	if die == "" || os.Getenv("CUDAPROF_PROTOCOL") == "" {
		return
	}
	role := os.Args[len(os.Args)-1]
	if children := os.Getenv("CUDAPROF_TEST_CHILDREN"); children != "" {
		os.Unsetenv("CUDAPROF_TEST_CHILDREN")
		for _, child := range strings.Split(children, ",") {
			cmd := exec.Command(os.Args[0], "-test.run=^TestFinalizeAgentHelper$", "role-"+child)
			cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
			if err := cmd.Start(); err != nil {
				fmt.Fprintln(os.Stderr, "helper:", err)
				os.Exit(3)
			}
		}
	}
	fmt.Fprintln(os.Stdout, "TARGET-OUT", role)
	fmt.Fprintln(os.Stderr, "TARGET-ERR", role)

	var finalize func()
	if role != "role-wrapper" {
		finalize = startEmulatedAgent()
	}
	// Ready once the handshake is out: the controller counts a generation
	// from then.
	if err := os.WriteFile(filepath.Join(filepath.Dir(die), fmt.Sprintf("ready-%d", os.Getpid())), nil, 0600); err != nil {
		fmt.Fprintln(os.Stderr, "helper:", err)
		os.Exit(3)
	}
	request := os.Getenv("CUDAPROF_FINALIZE_REQUEST")
	deadline := time.Now().Add(30 * time.Second)
	for time.Now().Before(deadline) {
		if finalize != nil && role == "role-agent" && request != "" && request != "0" {
			if _, err := os.Stat(request); err == nil {
				finalize()
				finalize = nil
				if err := os.WriteFile(filepath.Join(filepath.Dir(die), fmt.Sprintf("acked-%d", os.Getpid())), nil, 0600); err != nil {
					fmt.Fprintln(os.Stderr, "helper:", err)
					os.Exit(3)
				}
			}
		}
		if _, err := os.Stat(die); err == nil {
			syscall.Kill(os.Getpid(), syscall.SIGKILL)
		}
		time.Sleep(5 * time.Millisecond)
	}
	fmt.Fprintln(os.Stderr, "helper: nobody killed", role)
	os.Exit(3)
}

// startEmulatedAgent writes what an agent has written by the time its
// process is doing work -- bootstrap, capability, the device-active note
// and two kernels -- and returns the function that finalizes the journal
// and acknowledges it.
func startEmulatedAgent() (finalize func()) {
	fail := func(err error) {
		fmt.Fprintln(os.Stderr, "helper:", err)
		os.Exit(3)
	}
	var sid [16]byte
	raw, err := hex.DecodeString(os.Getenv("CUDAPROF_SESSION"))
	if err != nil || len(raw) != len(sid) {
		fail(fmt.Errorf("CUDAPROF_SESSION=%q", os.Getenv("CUDAPROF_SESSION")))
	}
	copy(sid[:], raw)
	pid, generation := uint64(os.Getpid()), uint64(7)
	dir := filepath.Join(os.Getenv("CUDAPROF_TRANSPORT"), fmt.Sprintf("process-%d-%d", pid, generation))
	if err := os.MkdirAll(dir, 0700); err != nil {
		fail(err)
	}
	j, err := journal.Create(filepath.Join(dir, "capture.journal"), sid, journal.Options{})
	if err != nil {
		fail(err)
	}
	var sequence uint64
	write := func(kind uint16, payload string) {
		sequence++
		// Stamped from the clock the real agent reads.
		now, _ := monotonicNanos()
		r := wire.Record{Kind: kind, Payload: []byte(payload), Sequence: sequence, Timestamp: now, Identity: wire.Identity{Session: sid, Process: pid, Generation: generation}}
		if err := j.Append(r); err != nil {
			fail(err)
		}
	}
	write(wire.KindBootstrap, `{"kind":"bootstrap"}`)
	write(wire.KindCapability, `{"kind":"capability","device_active_note":true,"finalize_request":true}`)
	write(wire.KindActivity, `{"kind":"activity","subtype":"device_active"}`)
	for i := uint64(0); i < 2; i++ {
		write(wire.KindActivity, fmt.Sprintf(`{"kind":"activity","subtype":"kernel","name":"k","valid":true,"start":%d,"end":%d,"correlation":%d}`, pid*1000+i*100, pid*1000+i*100+50, i+1))
	}
	handshake, err := json.Marshal(captureHandshake{Protocol: 1, Session: os.Getenv("CUDAPROF_SESSION"), Process: pid, Generation: generation, TransportReady: true})
	if err != nil {
		fail(err)
	}
	if err := writeFileAtomic(filepath.Join(dir, "handshake.json"), handshake); err != nil {
		fail(err)
	}
	return func() {
		write(wire.KindFinalized, `{"state":"collected","trigger":"controller","activity":2}`)
		if err := j.Close(); err != nil {
			fail(err)
		}
		if err := os.WriteFile(filepath.Join(dir, "finalize.done"), nil, 0600); err != nil {
			fail(err)
		}
	}
}

// finalizeRun is one capture of the emulated framework.
type finalizeRun struct {
	request, die string
	done         chan struct{}
	result       captureResult
	err          error
	log          bytes.Buffer
}

// startFinalizeCapture captures a target of the given role with the given
// children, armed for a finalize request.
func startFinalizeCapture(t *testing.T, role, children string, opts captureOptions) *finalizeRun {
	t.Helper()
	// A SIGUSR1 that found no handler would end the test binary.
	sigs := make(chan os.Signal, 1)
	signal.Notify(sigs, syscall.SIGUSR1)
	t.Cleanup(func() { signal.Stop(sigs) })

	dir := t.TempDir()
	lib := filepath.Join(dir, "libcapture.so")
	if err := os.WriteFile(lib, []byte("test fixture"), 0600); err != nil {
		t.Fatal(err)
	}
	r := &finalizeRun{request: filepath.Join(dir, "finalize"), die: filepath.Join(dir, "die"), done: make(chan struct{})}
	opts.command = []string{os.Args[0], "-test.run=^TestFinalizeAgentHelper$", "role-" + role}
	opts.Env = append(os.Environ(), "CUDAPROF_TEST_DIE="+r.die, "CUDAPROF_TEST_CHILDREN="+children)
	opts.Inject, opts.InjectMode, opts.FollowChildren = lib, injectModeCUDA, true
	// A capture on the timer names no path, as its caller would not.
	if opts.FinalizeAfter == 0 {
		opts.FinalizeRequest = r.request
	}
	opts.Stdout, opts.Stderr = new(bytes.Buffer), new(bytes.Buffer)
	opts.Log = &r.log
	if opts.DrainTimeout == 0 {
		opts.DrainTimeout = 10 * time.Second
	}
	go func() {
		defer close(r.done)
		r.result, r.err = runCapture(context.Background(), opts)
	}()
	t.Cleanup(func() { r.kill(t) })
	return r
}

// kill ends the framework the way a framework ends: SIGKILL, everywhere.
func (r *finalizeRun) kill(t *testing.T) captureResult {
	t.Helper()
	if err := os.WriteFile(r.die, nil, 0600); err != nil {
		t.Fatal(err)
	}
	select {
	case <-r.done:
	case <-time.After(60 * time.Second):
		t.Fatal("capture did not end after its processes were killed")
	}
	return r.result
}

// waitReady waits until n processes of the framework are up and returns
// their pids.
func (r *finalizeRun) waitReady(t *testing.T, n int) []string {
	t.Helper()
	deadline := time.Now().Add(30 * time.Second)
	for time.Now().Before(deadline) {
		ready, _ := filepath.Glob(filepath.Join(filepath.Dir(r.die), "ready-*"))
		if len(ready) >= n {
			return ready
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("fewer than %d processes came up\n%s", n, r.log.String())
	return nil
}

func states(p *processCompleteness) string {
	if p == nil {
		return "<nil>"
	}
	return fmt.Sprintf("finalized=%d killed-after-finalize=%d killed-with-records=%d empty=%d failed=%d unselected=%d complete=%v",
		p.Finalized, p.KilledAfterFinalize, p.KilledWithRecords, p.Empty, p.Failed, p.Unselected, p.Complete)
}

// TestFinalizeRequest runs the sequence a framework that SIGKILLs its
// workers needs: finalize every process from outside, then kill them all.
// The control is the same framework killed without the request.
func TestFinalizeRequest(t *testing.T) {
	t.Run("finalize then kill", func(t *testing.T) {
		r := startFinalizeCapture(t, "agent", "agent,agent", captureOptions{})
		r.waitReady(t, 3)
		var out bytes.Buffer
		if err := runFinalizeCommand([]string{"-json", r.request}, &out); err != nil {
			t.Fatalf("cudaprof finalize: %v\n%s", err, r.log.String())
		}
		var receipt finalizeReceipt
		if err := json.Unmarshal(out.Bytes(), &receipt); err != nil {
			t.Fatal(err)
		}
		if receipt.Source != "file" || !receipt.Complete || len(receipt.Finalized) != 3 || len(receipt.Pending) != 0 {
			t.Fatalf("receipt = %+v, want 3 finalized from a file request", receipt)
		}
		got := r.kill(t)
		if r.err != nil {
			t.Fatal(r.err)
		}
		if signalName(got.TargetSignal) != "SIGKILL" || !got.CaptureSuccess || got.RunCompleteness != runComplete || got.FinalizeTrigger != "controller" || got.ActivityRecords != 6 {
			t.Errorf("signal %q success %v completeness %q trigger %q records %d (%s), want a complete capture of a SIGKILLed target, finalized by the controller, with 6 records",
				got.TargetSignal, got.CaptureSuccess, got.RunCompleteness, got.FinalizeTrigger, got.ActivityRecords, got.CaptureError)
		}
		if p := got.ProcessCompleteness; p == nil || p.KilledAfterFinalize != 1 || p.Finalized != 2 || !p.Complete {
			t.Errorf("process completeness: %s, want the target killed-after-finalize and two children finalized", states(p))
		}
		if got.FinalizeRequest == nil || !got.FinalizeRequest.Complete {
			t.Errorf("finalize_request = %+v, want the receipt", got.FinalizeRequest)
		}
		if err := targetFailure(&got); err != nil {
			t.Errorf("targetFailure: %v", err)
		}
		if err := checkCaptureCompletion(io.Discard, got, captureOptions{}); err != nil {
			t.Errorf("capture would exit on %v, want exit 0", err)
		}
		if !strings.Contains(r.log.String(), "target died by SIGKILL after all generations finalized") || !strings.Contains(r.log.String(), "; the capture is complete") {
			t.Errorf("log does not say the kill came after the finalize:\n%s", r.log.String())
		}
		// The status records the order it rests on: every generation's
		// finalize stamp precedes the controller's reading of the
		// target's end, on one clock.
		if got.TargetEndNanos == 0 {
			t.Error("no target_end_monotonic_nanos")
		}
		if p := got.ProcessCompleteness; p != nil {
			if p.TargetEndNanos != got.TargetEndNanos {
				t.Errorf("process_completeness target end %d, status %d", p.TargetEndNanos, got.TargetEndNanos)
			}
			for _, g := range p.Generations {
				if g.FinalizeNanos == 0 || g.FinalizeNanos >= got.TargetEndNanos {
					t.Errorf("pid %d finalized at %d, target ended at %d: want 0 < finalize < end", g.Process, g.FinalizeNanos, got.TargetEndNanos)
				}
			}
		}
	})

	t.Run("kill without finalize", func(t *testing.T) {
		r := startFinalizeCapture(t, "agent", "agent,agent", captureOptions{})
		r.waitReady(t, 3)
		got := r.kill(t)
		if got.CaptureSuccess || got.RunCompleteness == runComplete || got.FinalizeRequest != nil {
			t.Errorf("success %v completeness %q receipt %+v, want a refused capture and no receipt", got.CaptureSuccess, got.RunCompleteness, got.FinalizeRequest)
		}
		if p := got.ProcessCompleteness; p == nil || p.KilledWithRecords != 3 || p.Complete {
			t.Errorf("process completeness: %s, want three killed-with-records", states(p))
		}
		err := targetFailure(&got)
		if err == nil || !strings.Contains(err.Error(), "--finalize-request") {
			t.Errorf("targetFailure = %v, want a refusal that names --finalize-request", err)
		}
		var coded *exitCodeError
		if err := checkCaptureCompletion(io.Discard, got, captureOptions{}); !errors.As(err, &coded) || coded.Code != 128 {
			t.Errorf("capture would exit on %v, want status 128", err)
		}
	})

	t.Run("signal", func(t *testing.T) {
		r := startFinalizeCapture(t, "wrapper", "agent", captureOptions{})
		r.waitReady(t, 2)
		if err := syscall.Kill(os.Getpid(), syscall.SIGUSR1); err != nil {
			t.Fatal(err)
		}
		receipt := waitReceipt(t, r.request)
		if receipt.Source != "signal" || !receipt.Complete || len(receipt.Finalized) != 1 {
			t.Fatalf("receipt = %+v, want 1 finalized from a signal", receipt)
		}
		got := r.kill(t)
		if !got.CaptureSuccess || got.RunCompleteness != runComplete {
			t.Errorf("success %v completeness %q (%s), want a complete capture behind a wrapper that ran no CUDA", got.CaptureSuccess, got.RunCompleteness, got.CaptureError)
		}
		if p := got.ProcessCompleteness; p == nil || p.Finalized != 1 || p.KilledWithRecords != 0 || !p.Complete {
			t.Errorf("process completeness: %s, want one finalized child", states(p))
		}
	})

	// A process that never answers is named, and the caller is told not to
	// kill yet.
	t.Run("pending", func(t *testing.T) {
		r := startFinalizeCapture(t, "agent", "deaf", captureOptions{DrainTimeout: 300 * time.Millisecond})
		r.waitReady(t, 2)
		var out bytes.Buffer
		err := runFinalizeCommand([]string{"-json", r.request}, &out)
		var coded *exitCodeError
		if !errors.As(err, &coded) || coded.Code != 2 || !strings.Contains(err.Error(), "still running unfinalized") {
			t.Fatalf("cudaprof finalize = %v, want exit 2 naming the unfinalized process", err)
		}
		var receipt finalizeReceipt
		if err := json.Unmarshal(out.Bytes(), &receipt); err != nil {
			t.Fatal(err)
		}
		if receipt.Complete || len(receipt.Finalized) != 1 || len(receipt.Pending) != 1 {
			t.Fatalf("receipt = %+v, want 1 finalized and 1 pending", receipt)
		}
		got := r.kill(t)
		if got.CaptureSuccess || got.RunCompleteness == runComplete {
			t.Errorf("success %v completeness %q, want the capture refused: one process was killed unfinalized", got.CaptureSuccess, got.RunCompleteness)
		}
		if p := got.ProcessCompleteness; p == nil || p.KilledWithRecords != 1 || p.KilledAfterFinalize != 1 {
			t.Errorf("process completeness: %s, want one of each", states(p))
		}
	})

	// --processes leaves the deaf process out by its command line, and the
	// capture of the rest is whole.
	t.Run("unselected by command", func(t *testing.T) {
		r := startFinalizeCapture(t, "agent", "deaf,agent", captureOptions{DrainTimeout: 300 * time.Millisecond, Processes: "cmd:role-agent"})
		r.waitReady(t, 3)
		// Give the watch a poll to read the command lines of all three.
		time.Sleep(10 * sessionWatchInterval)
		var out bytes.Buffer
		runFinalizeCommand([]string{"-json", r.request}, &out)
		got := r.kill(t)
		p := got.ProcessCompleteness
		if !got.CaptureSuccess || got.RunCompleteness != runComplete || p == nil || p.Unselected != 1 || p.KilledAfterFinalize != 1 || p.Finalized != 1 || !p.Complete {
			t.Fatalf("success %v completeness %q (%s); process completeness: %s, want a complete capture with the deaf process unselected",
				got.CaptureSuccess, got.RunCompleteness, got.CaptureError, states(p))
		}
		for _, g := range p.Generations {
			if !strings.Contains(g.Command, "role-") {
				t.Errorf("pid %d: command %q, want its command line", g.Process, g.Command)
			}
			if deaf := strings.Contains(g.Command, "role-deaf"); deaf == g.Selected {
				t.Errorf("pid %d (%s): selected=%v", g.Process, g.Command, g.Selected)
			}
		}
		if got.ActivityRecords != 4 {
			t.Errorf("%d activity records, want the 4 of the two selected processes", got.ActivityRecords)
		}
	})
}

// TestFinalizeAfter is the finalize nobody asks for: the controller raises
// it on a timer, every process acknowledges, and the kill that follows
// costs nothing.
func TestFinalizeAfter(t *testing.T) {
	o, err := parseCaptureArgs([]string{"--finalize-after", "300ms", "--", "server"})
	if err != nil || o.FinalizeAfter != 300*time.Millisecond {
		t.Fatalf("--finalize-after 300ms parsed as %s, %v", o.FinalizeAfter, err)
	}
	for _, bad := range []string{"0", "-1s", "soon"} {
		if _, err := parseCaptureArgs([]string{"--finalize-after=" + bad, "--", "server"}); err == nil {
			t.Errorf("--finalize-after=%s accepted", bad)
		}
	}
	r := startFinalizeCapture(t, "agent", "agent", captureOptions{FinalizeAfter: o.FinalizeAfter})
	// Nothing raises the request but the timer: both processes finalize
	// with no path named and nobody asking.
	deadline := time.Now().Add(30 * time.Second)
	for {
		if done, _ := filepath.Glob(filepath.Join(filepath.Dir(r.die), "acked-*")); len(done) == 2 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("the timer finalized fewer than 2 processes\n%s", r.log.String())
		}
		time.Sleep(10 * time.Millisecond)
	}
	if stray, _ := filepath.Glob(r.request + "*"); len(stray) > 0 {
		t.Errorf("files at a request path nobody named: %v", stray)
	}
	got := r.kill(t)
	if r.err != nil {
		t.Fatal(r.err)
	}
	if !got.CaptureSuccess || got.RunCompleteness != runComplete || got.FinalizeTrigger != "controller" || got.FinalizeRequest == nil || got.FinalizeRequest.Source != "timer" {
		t.Errorf("success %v completeness %q trigger %q receipt %+v (%s), want a complete capture finalized by the controller's timer",
			got.CaptureSuccess, got.RunCompleteness, got.FinalizeTrigger, got.FinalizeRequest, got.CaptureError)
	}
	if err := checkCaptureCompletion(io.Discard, got, captureOptions{}); err != nil {
		t.Errorf("capture would exit on %v, want exit 0", err)
	}
}

// TestFinalizeAfterWithoutPath runs the timer with no request path: the
// agents are still told to watch, the receipt is returned for the status,
// and no file is written for a caller who named none.
func TestFinalizeAfterWithoutPath(t *testing.T) {
	sigs := make(chan os.Signal, 1)
	signal.Notify(sigs, syscall.SIGUSR1)
	t.Cleanup(func() { signal.Stop(sigs) })

	o := captureOptions{FinalizeAfter: 50 * time.Millisecond, DrainTimeout: 10 * time.Second}
	if !o.finalizeArmed() {
		t.Fatal("--finalize-after alone does not arm the agents")
	}
	dir := t.TempDir()
	gen := filepath.Join(dir, fmt.Sprintf("process-%d-7", os.Getpid()))
	if err := os.MkdirAll(gen, 0700); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(gen, "handshake.json"), []byte("{}"), 0600); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	w := startSessionWatch(dir, o, processSelection{}, io.Discard)
	if w == nil {
		t.Fatal("no watch for --finalize-after")
	}
	deadline := time.Now().Add(30 * time.Second)
	for {
		if _, err := os.Stat(finalizeRequestFile(dir)); err == nil {
			break
		}
		if time.Now().After(deadline) {
			w.stop()
			t.Fatal("the timer raised no request")
		}
		time.Sleep(5 * time.Millisecond)
	}
	if waited := time.Since(start); waited < o.FinalizeAfter {
		t.Errorf("request raised after %s, before the %s asked for", waited, o.FinalizeAfter)
	}
	if err := os.WriteFile(filepath.Join(gen, "finalize.done"), nil, 0600); err != nil {
		t.Fatal(err)
	}
	_, _, receipt := w.stop()
	if receipt == nil || receipt.Source != "timer" || !receipt.Complete || len(receipt.Finalized) != 1 {
		t.Fatalf("receipt = %+v, want one process finalized by the timer", receipt)
	}
	if stray, _ := filepath.Glob(".done*"); len(stray) > 0 {
		for _, f := range stray {
			os.Remove(f)
		}
		t.Errorf("a receipt was written for a caller who named no path: %v", stray)
	}
}

// waitReceipt waits for the controller's receipt of a request it was not
// asked for through cudaprof finalize.
func waitReceipt(t *testing.T, request string) finalizeReceipt {
	t.Helper()
	deadline := time.Now().Add(30 * time.Second)
	for time.Now().Before(deadline) {
		data, err := os.ReadFile(request + ".done")
		if err == nil {
			var r finalizeReceipt
			if err := json.Unmarshal(data, &r); err != nil {
				t.Fatal(err)
			}
			return r
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatal("no receipt")
	return finalizeReceipt{}
}

// TestFinalizeRequestRefusals covers the two ways the request cannot work,
// each refused before it costs a run.
func TestFinalizeRequestRefusals(t *testing.T) {
	path := filepath.Join(t.TempDir(), "finalize")
	if err := os.WriteFile(path+".done", []byte("stale"), 0600); err != nil {
		t.Fatal(err)
	}
	if err := prepareFinalizeRequest(path); err != nil {
		t.Fatal(err)
	}
	if _, err := os.Stat(path + ".done"); !os.IsNotExist(err) {
		t.Errorf("an earlier capture's receipt survived: %v", err)
	}
	if err := os.WriteFile(path, nil, 0600); err != nil {
		t.Fatal(err)
	}
	if err := prepareFinalizeRequest(path); err == nil || !strings.Contains(err.Error(), "already exists") {
		t.Errorf("prepareFinalizeRequest with the request already raised = %v, want a refusal", err)
	}
	sentinel := filepath.Join(t.TempDir(), "ran")
	if _, err := runCapture(context.Background(), captureOptions{command: []string{"touch", sentinel}, NoInject: true, FinalizeRequest: path}); err == nil {
		t.Error("runCapture started with the request already raised")
	}
	if _, err := os.Stat(sentinel); !os.IsNotExist(err) {
		t.Errorf("target ran despite the refusal: %v", err)
	}

	// Nobody is listening: finalize says so instead of waiting forever.
	idle := filepath.Join(t.TempDir(), "finalize")
	err := runFinalizeCommand([]string{"-timeout", "100ms", idle}, new(bytes.Buffer))
	var coded *exitCodeError
	if !errors.As(err, &coded) || coded.Code != 2 || !strings.Contains(err.Error(), "no receipt") {
		t.Errorf("cudaprof finalize with no capture = %v, want exit 2", err)
	}
}
