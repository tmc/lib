package main

import (
	"bytes"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
)

const processSession = "00112233445566778899aabbccddeeff"

// processGen is one synthetic process generation: the journal a process of
// that kind leaves behind.
type processGen struct {
	pid, generation uint64
	// oldAgent leaves device_active_note out of the capability record, as an
	// agent built before the note does.
	oldAgent bool
	// deviceActive writes the producer's note that CUPTI asked for a buffer.
	deviceActive bool
	kernels      int
	// collectedEmpty finalizes in state "collected" over overhead and
	// synchronization records alone, as a process that initialized CUDA,
	// launched nothing and was told to finalize does.
	collectedEmpty bool
	// trigger finalizes the journal, naming the route; "" leaves it
	// unfinalized, which is what a SIGKILL does.
	trigger string
	// cut removes this many bytes from the end of the journal, as a kill
	// inside a write does.
	cut int64
}

// The four generations a mixed capture is made of.
func finalizedGen(pid uint64, trigger string, kernels int) processGen {
	return processGen{pid: pid, generation: pid + 100, deviceActive: true, kernels: kernels, trigger: trigger}
}

func killedWithRecordsGen(pid uint64, kernels int) processGen {
	return processGen{pid: pid, generation: pid + 100, deviceActive: true, kernels: kernels}
}

func emptyGen(pid uint64) processGen { return processGen{pid: pid, generation: pid + 100} }

// finalizedEmptyGen initialized CUDA, launched nothing and finalized.
func finalizedEmptyGen(pid uint64, trigger string) processGen {
	return processGen{pid: pid, generation: pid + 100, deviceActive: true, collectedEmpty: true, trigger: trigger}
}

// writeProcessSession writes one capture session directory holding gens,
// laid out as the agent lays it out.
func writeProcessSession(t *testing.T, gens ...processGen) string {
	t.Helper()
	dir := t.TempDir()
	var sid [16]byte
	raw, _ := hex.DecodeString(processSession)
	copy(sid[:], raw)
	for _, g := range gens {
		gdir := filepath.Join(dir, fmt.Sprintf("process-%d-%d", g.pid, g.generation))
		if err := os.MkdirAll(gdir, 0700); err != nil {
			t.Fatal(err)
		}
		writeHandshake(t, gdir, processSession, g.pid, g.generation)
		capability := `{"kind":"capability","device_active_note":true}`
		if g.oldAgent {
			capability = `{"kind":"capability"}`
		}
		records := []wire.Record{
			{Kind: wire.KindBootstrap, Payload: []byte(`{"kind":"bootstrap"}`)},
			{Kind: wire.KindCapability, Payload: []byte(capability)},
		}
		if g.deviceActive {
			records = append(records, wire.Record{Kind: wire.KindActivity, Payload: []byte(`{"kind":"activity","subtype":"device_active"}`)})
		}
		for i := 0; i < g.kernels; i++ {
			start := g.pid*1000 + uint64(i)*100
			records = append(records, wire.Record{Kind: wire.KindActivity, Payload: []byte(fmt.Sprintf(
				`{"kind":"activity","subtype":"kernel","name":"k%d","valid":true,"start":%d,"end":%d,"correlation":%d}`, g.pid, start, start+50, i+1))})
		}
		written := g.kernels
		if g.collectedEmpty {
			start := g.pid * 1000
			records = append(records,
				wire.Record{Kind: wire.KindActivity, Payload: []byte(fmt.Sprintf(`{"kind":"activity","subtype":"overhead","valid":true,"start":%d,"end":%d}`, start, start+10))},
				wire.Record{Kind: wire.KindActivity, Payload: []byte(fmt.Sprintf(`{"kind":"activity","subtype":"sync","valid":true,"start":%d,"end":%d}`, start+20, start+30))})
			written += 2
		}
		if g.trigger != "" {
			state := "collected"
			if written == 0 {
				state = "initialized_no_activity"
			}
			records = append(records, wire.Record{Kind: wire.KindFinalized, Timestamp: g.pid*1000 + 900, Payload: []byte(fmt.Sprintf(`{"state":%q,"trigger":%q,"activity":%d}`, state, g.trigger, written))})
		}
		path := filepath.Join(gdir, "capture.journal")
		appendRecords(t, path, sid, g.pid, g.generation, records)
		if g.cut > 0 {
			fi, err := os.Stat(path)
			if err != nil {
				t.Fatal(err)
			}
			if err := os.Truncate(path, fi.Size()-g.cut); err != nil {
				t.Fatal(err)
			}
		}
	}
	return dir
}

// observeProcesses observes a session whose target is pid 41 and then gives
// the target the end it had, as runCapture does.
func observeProcesses(t *testing.T, dir string, opts observeOptions, signal string, exit int) captureResult {
	t.Helper()
	opts.injectionRequested = true
	// The wait returned at 50 ms: after every fixture generation finalized.
	result := observeCaptureSession(captureResult{TargetPID: 41, State: captureStateFinalized, ScratchDir: dir, TargetEndNanos: 50_000_000}, dir, processSession, opts)
	result.TargetSignal, result.TargetExitCode = signal, exit
	if signal != "" {
		result.TargetExitCode = -1
	}
	if signal != "" || exit != 0 {
		result = markTargetFailed(result)
	}
	return stampTargetEnd(result, io.Discard)
}

func checkProcessGolden(t *testing.T, name string, p *processCompleteness) {
	t.Helper()
	got, err := json.MarshalIndent(p, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	got = append(got, '\n')
	path := filepath.Join("testdata", "processes", name+".json")
	if *update {
		if err := os.WriteFile(path, got, 0644); err != nil {
			t.Fatal(err)
		}
		return
	}
	want, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got, want) {
		t.Errorf("%s differs; rerun with -update and inspect the diff\ngot:\n%s", path, got)
	}
}

// TestProcessCompletenessMixedJournals observes captures made of the four
// kinds of generation a serving framework leaves -- finalized, finalized and
// then killed, killed with records, and empty -- and checks both the verdict
// and the per-generation account against a golden file.
//
// The rules under test: an empty generation never makes a run partial,
// however many there are and however they ended; a finalized generation
// qualifies whatever happened to its process afterwards; one generation
// killed with records makes the run partial and is named; and a generation
// --processes left out is listed and costs nothing.
func TestProcessCompletenessMixedJournals(t *testing.T) {
	const killed = "killed" // syscall.SIGKILL.String()
	scheduler := map[[2]uint64]string{
		{42, 142}: "python -m server.scheduler --gpu 0",
		{43, 143}: "python -m server.scheduler --gpu 1",
		{44, 144}: "sh -c nvidia-smi",
		{45, 145}: "python -m server.tokenizer",
	}
	selection := func(spec string) processSelection {
		s, err := parseProcessSelection(spec)
		if err != nil {
			t.Fatal(err)
		}
		s.commands = scheduler
		return s
	}
	tests := []struct {
		name   string
		gens   []processGen
		opts   observeOptions
		signal string
		exit   int

		completeness string
		outcome      string
		success      bool
		activity     uint64
		unfinalized  []uint64
		reason       string // substring of process_completeness.reason
	}{
		{
			// The launcher ran no CUDA and was SIGKILLed; one worker was
			// finalized by the controller, one by its own exit, one helper
			// ran no CUDA and was killed.
			name:   "finalized_and_empty",
			gens:   []processGen{emptyGen(41), finalizedGen(42, "controller", 2), finalizedGen(43, "exit", 1), emptyGen(44)},
			signal: killed, completeness: runComplete, outcome: captureOutcomeCollected, success: true, activity: 3,
		},
		{
			name: "killed_with_records",
			gens: []processGen{emptyGen(41), finalizedGen(42, "controller", 2), finalizedGen(43, "exit", 1), emptyGen(44), killedWithRecordsGen(45, 2)},
			// One generation lost its records beside two that finalized:
			// the finalized records stay, the run is partial, and the
			// lost generation is named. See followedCollectionPublished.
			signal: killed, completeness: runPartial, outcome: captureOutcomeNotFinalized, activity: 3,
			unfinalized: []uint64{45}, reason: "pid 45 killed-with-records (2 record(s) flushed, no finalized record)",
		},
		{
			// Nothing was published and something was lost: there is no
			// collection to call partial.
			name:   "only_child_killed_with_records",
			gens:   []processGen{emptyGen(41), killedWithRecordsGen(45, 2)},
			signal: killed, completeness: runFailed, outcome: "initialized-no-activity",
			unfinalized: []uint64{45}, reason: "pid 45 killed-with-records (2 record(s) flushed, no finalized record)",
		},
		{
			// The same journals, with the capture told it is about the
			// schedulers: the tokenizer's kill costs nothing.
			name:   "killed_with_records_unselected",
			gens:   []processGen{emptyGen(41), finalizedGen(42, "controller", 2), finalizedGen(43, "exit", 1), emptyGen(44), killedWithRecordsGen(45, 2)},
			opts:   observeOptions{selection: selection(`cmd:server\.scheduler`)},
			signal: killed, completeness: runComplete, outcome: captureOutcomeCollected, success: true, activity: 3,
		},
		{
			// The one generation that lost records is left out, and
			// nothing else collected: nothing was lost that the capture
			// was about, so its collection stands, empty.
			name:   "only_child_killed_with_records_unselected",
			gens:   []processGen{emptyGen(41), killedWithRecordsGen(45, 2)},
			opts:   observeOptions{selection: selection(`cmd:server\.scheduler`)},
			signal: killed, completeness: runEmpty, outcome: "initialized-no-activity",
		},
		{
			// An unselected generation that finalized is left out all the
			// same: gpu 1's kernel is in no total.
			name:   "finalized_unselected",
			gens:   []processGen{emptyGen(41), finalizedGen(42, "controller", 2), finalizedGen(43, "exit", 1)},
			opts:   observeOptions{selection: selection(`cmd:--gpu 0`)},
			signal: killed, completeness: runComplete, outcome: captureOutcomeCollected, success: true, activity: 2,
		},
		{
			// The target initialized CUDA, launched nothing and finalized
			// when asked; a worker did the device work; a helper ran no
			// CUDA and was killed. Nothing is missing.
			name:   "finalized_empty_target",
			gens:   []processGen{finalizedEmptyGen(41, "controller"), finalizedGen(42, "controller", 3), emptyGen(44)},
			signal: killed, completeness: runComplete, outcome: captureOutcomeCollected, success: true, activity: 3,
		},
		{
			name:   "finalized_empty_child",
			gens:   []processGen{finalizedGen(41, "controller", 3), finalizedEmptyGen(42, "controller"), emptyGen(44)},
			signal: killed, completeness: runComplete, outcome: captureOutcomeCollected, success: true, activity: 3,
		},
		{
			// The same three with a fourth that was killed holding
			// records: partial, the three intact and the fourth named.
			name:   "finalized_empty_and_killed_with_records",
			gens:   []processGen{finalizedEmptyGen(41, "controller"), finalizedGen(42, "controller", 3), emptyGen(44), killedWithRecordsGen(45, 2)},
			signal: killed, completeness: runPartial, outcome: captureOutcomeNotFinalized, activity: 3,
			unfinalized: []uint64{45}, reason: "pid 45 killed-with-records (2 record(s) flushed, no finalized record)",
		},
		{
			// The target lost its records and a worker finalized: the
			// worker's records are the capture, and the target is named.
			name:   "target_killed_with_records_beside_finalized",
			gens:   []processGen{killedWithRecordsGen(41, 0), finalizedGen(42, "controller", 3)},
			signal: killed, completeness: runPartial, outcome: captureOutcomeNotFinalized, activity: 3,
			reason: "pid 41 killed-with-records (0 record(s) flushed",
		},
		{
			name:         "only_empty_children",
			gens:         []processGen{finalizedGen(41, "exit", 1), emptyGen(44), emptyGen(46), emptyGen(47)},
			completeness: runComplete, outcome: captureOutcomeCollected, success: true, activity: 1,
		},
		{
			name:   "target_killed_after_finalize",
			gens:   []processGen{finalizedGen(41, "profiler-stop", 2), emptyGen(44)},
			signal: killed, completeness: runComplete, outcome: captureOutcomeCollected, success: true, activity: 2,
		},
		{
			name:   "target_killed_with_records",
			gens:   []processGen{killedWithRecordsGen(41, 2), emptyGen(44)},
			signal: killed, completeness: runFailed, outcome: captureOutcomeNotFinalized,
			reason: "pid 41 killed-with-records",
		},
		{
			// CUPTI asked for a buffer and nothing was flushed: the records
			// were inside CUPTI when the process died.
			name:         "active_child_flushed_nothing",
			gens:         []processGen{finalizedGen(41, "exit", 1), killedWithRecordsGen(45, 0)},
			completeness: runPartial, outcome: captureOutcomeNotFinalized, activity: 1,
			unfinalized: []uint64{45}, reason: "pid 45 killed-with-records (0 record(s) flushed",
		},
		{
			name:         "truncated_child",
			gens:         []processGen{finalizedGen(41, "exit", 1), {pid: 45, generation: 145, deviceActive: true, kernels: 2, cut: 5}},
			completeness: runPartial, outcome: captureOutcomeNotFinalized, activity: 1,
			unfinalized: []uint64{45}, reason: "pid 45 killed-with-records",
		},
		{
			// An agent that predates the device_active note leaves the same
			// journal for a process that lost everything as for one that
			// had nothing, so it cannot be called empty.
			name:         "old_agent_cannot_prove_empty",
			gens:         []processGen{finalizedGen(41, "exit", 1), {pid: 44, generation: 144, oldAgent: true}},
			completeness: runPartial, outcome: captureOutcomeNotFinalized, activity: 1,
			unfinalized: []uint64{44}, reason: "pid 44 killed-with-records",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := observeProcesses(t, writeProcessSession(t, tt.gens...), tt.opts, tt.signal, tt.exit)
			if got.RunCompleteness != tt.completeness {
				t.Errorf("run_completeness = %q, want %q", got.RunCompleteness, tt.completeness)
			}
			if got.Outcome != tt.outcome || got.CaptureSuccess != tt.success {
				t.Errorf("outcome = %q, success = %v, want %q, %v (%s)", got.Outcome, got.CaptureSuccess, tt.outcome, tt.success, got.CaptureError)
			}
			if got.ActivityRecords != tt.activity {
				t.Errorf("activity_records = %d, want %d", got.ActivityRecords, tt.activity)
			}
			if fmt.Sprint(got.UnfinalizedChildPIDs) != fmt.Sprint(tt.unfinalized) {
				t.Errorf("unfinalized_child_pids = %v, want %v", got.UnfinalizedChildPIDs, tt.unfinalized)
			}
			p := got.ProcessCompleteness
			if p == nil {
				t.Fatal("no process_completeness")
			}
			if p.Complete != (tt.reason == "") || !strings.Contains(p.Reason, tt.reason) {
				t.Errorf("complete = %v, reason = %q, want reason containing %q", p.Complete, p.Reason, tt.reason)
			}
			// The counts are a partition of the selected generations.
			if n := p.Finalized + p.KilledAfterFinalize + p.KilledWithRecords + p.Empty + p.Failed + p.Unselected; n != uint64(len(p.Generations)) || len(p.Generations) != len(tt.gens) {
				t.Errorf("counts sum to %d over %d listed generations, %d written", n, len(p.Generations), len(tt.gens))
			}
			checkProcessGolden(t, tt.name, p)
		})
	}
}

// TestProcessState is the classification rule by itself.
func TestProcessState(t *testing.T) {
	tests := []struct {
		name   string
		w      captureWorker
		killed bool
		want   string
	}{
		{"finalized", captureWorker{Disposition: "finalized", ActivityRecords: 1}, false, processFinalized},
		{"finalized then killed", captureWorker{Disposition: "finalized", ActivityRecords: 1}, true, processKilledAfterFinalize},
		{"finalized empty", captureWorker{Disposition: "finalized", NoDeviceWork: true}, false, processEmpty},
		{"finalized empty then killed", captureWorker{Disposition: "finalized", NoDeviceWork: true}, true, processEmpty},
		{"finalized empty with a failure", captureWorker{Disposition: "finalized", NoDeviceWork: true, Failure: "producer_failure"}, true, processFailed},
		// A status written before the flag: finalized, whatever it held.
		{"finalized, no count", captureWorker{Disposition: "finalized"}, false, processFinalized},
		{"finalized with a failure", captureWorker{Disposition: "finalized", Failure: "producer_failure"}, false, processFailed},
		{"no cuda", captureWorker{Disposition: captureWorkerNoCUDA}, false, processEmpty},
		{"no cuda and killed", captureWorker{Disposition: captureWorkerNoCUDA}, true, processEmpty},
		{"unfinalized", captureWorker{Disposition: "incomplete", Failure: errJournalNotFinalized.Error()}, false, processKilledWithRecords},
		{"truncated", captureWorker{Disposition: "incomplete", Failure: errJournalTruncated.Error()}, false, processKilledWithRecords},
		{"recovered", captureWorker{Disposition: captureWorkerUnfinalizedPartial}, false, processKilledWithRecords},
		{"injection failed", captureWorker{Disposition: "injection-failed", Failure: "atfork"}, false, processFailed},
		{"identity mismatch", captureWorker{Disposition: "identity-mismatch"}, false, processFailed},
		{"undecodable", captureWorker{Disposition: "incomplete", Failure: "invalid bootstrap ordering"}, false, processFailed},
	}
	for _, tt := range tests {
		if got := tt.w.state(tt.killed); got != tt.want {
			t.Errorf("%s: state = %q, want %q", tt.name, got, tt.want)
		}
	}
}

func TestParseProcessSelection(t *testing.T) {
	tests := []struct {
		spec    string
		wantErr bool
		// selected reports whether a child with each command is selected.
		selected map[string]bool
	}{
		{"", false, map[string]bool{"python worker": true, "": true}},
		{"all", false, map[string]bool{"python worker": true, "": true}},
		{"target", false, map[string]bool{"python worker": false, "": false}},
		{"cmd:worker", false, map[string]bool{"python worker": true, "python tokenizer": false, "": false}},
		{"cmd:^python .*(worker|sched)", false, map[string]bool{"python sched": true, "sh worker": false}},
		{"cmd:", true, nil},
		{"cmd:(", true, nil},
		{"pid:12", true, nil},
		{"children", true, nil},
	}
	for _, tt := range tests {
		s, err := parseProcessSelection(tt.spec)
		if (err != nil) != tt.wantErr {
			t.Errorf("parseProcessSelection(%q) error = %v, wantErr %v", tt.spec, err, tt.wantErr)
			continue
		}
		for command, want := range tt.selected {
			if got := s.selects(false, command); got != want {
				t.Errorf("%q selects child %q = %v, want %v", tt.spec, command, got, want)
			}
			if !s.selects(true, command) {
				t.Errorf("%q does not select the target", tt.spec)
			}
		}
	}
}
