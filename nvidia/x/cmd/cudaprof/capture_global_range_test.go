package main

import (
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strconv"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/internal/cudainject/journal"
	"github.com/tmc/lib/nvidia/internal/cudainject/wire"
)

func TestCaptureRangeFlags(t *testing.T) {
	tests := []struct {
		name    string
		args    []string
		want    string
		wantErr string
	}{
		{
			name: "global joined",
			args: []string{"--capture-range=cudaProfilerApi:global", "--", "true"},
			want: captureRangeProfilerAPIGlobal,
		},
		{
			name: "global separated",
			args: []string{"--capture-range", "cudaProfilerApi:global", "--", "true"},
			want: captureRangeProfilerAPIGlobal,
		},
		{
			name: "global single dash",
			args: []string{"-capture-range=cudaProfilerApi:global", "--", "true"},
			want: captureRangeProfilerAPIGlobal,
		},
		{
			name: "per-process unchanged",
			args: []string{"--capture-range=cudaProfilerApi", "--", "true"},
			want: captureRangeProfilerAPI,
		},
		{
			name: "none unchanged",
			args: []string{"--capture-range=none", "--", "true"},
			want: captureRangeNone,
		},
		{
			name:    "invalid range",
			args:    []string{"--capture-range=nvtx", "--", "true"},
			wantErr: "cudaProfilerApi:global",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			got, err := parseCaptureArgs(tc.args)
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("parseCaptureArgs(%v) err = %v, want substring %q", tc.args, err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("parseCaptureArgs(%v): %v", tc.args, err)
			}
			if got.CaptureRange != tc.want {
				t.Fatalf("CaptureRange = %q, want %q", got.CaptureRange, tc.want)
			}
		})
	}

	env := captureEnvironment(captureOptions{CaptureRange: captureRangeProfilerAPIGlobal}, "session", "dir")
	if got := lookupEnv(env, "CUDAPROF_CAPTURE_RANGE"); got != captureRangeProfilerAPIGlobal {
		t.Fatalf("CUDAPROF_CAPTURE_RANGE = %q, want %q", got, captureRangeProfilerAPIGlobal)
	}
}

// TestGlobalRangeAgentHelper is a subprocess helper for TestGlobalRangeBroadcastAcrossProcesses.
// Role "opener" (Process A) spawns two child workers ("worker-b" and "worker-c"),
// waits for all three to initialize, emits cudaProfilerStart, waits for all three
// to open collection and record a kernel, emits cudaProfilerStop, waits for all
// three to close collection, and finalizes. Workers B and C never call start/stop.
func TestGlobalRangeAgentHelper(t *testing.T) {
	coordDir := os.Getenv("CUDAPROF_TEST_GLOBAL_COORD")
	if coordDir == "" || os.Getenv("CUDAPROF_PROTOCOL") == "" {
		return
	}
	role := os.Args[len(os.Args)-1]
	fail := func(err error) {
		fmt.Fprintln(os.Stderr, "global-range-helper:", role, err)
		os.Exit(3)
	}

	var children []*exec.Cmd
	if role == "role-opener" {
		for _, childRole := range []string{"role-worker-b", "role-worker-c"} {
			cmd := exec.Command(os.Args[0], "-test.run=^TestGlobalRangeAgentHelper$", childRole)
			cmd.Stdout, cmd.Stderr = os.Stdout, os.Stderr
			if err := cmd.Start(); err != nil {
				fail(err)
			}
			children = append(children, cmd)
		}
	}

	var sid [16]byte
	raw, err := hex.DecodeString(os.Getenv("CUDAPROF_SESSION"))
	if err != nil || len(raw) != len(sid) {
		fail(fmt.Errorf("CUDAPROF_SESSION=%q", os.Getenv("CUDAPROF_SESSION")))
	}
	copy(sid[:], raw)

	pid := uint64(os.Getpid())
	generation := uint64(11)
	transport := os.Getenv("CUDAPROF_TRANSPORT")
	workerDir := filepath.Join(transport, fmt.Sprintf("process-%d-%d", pid, generation))
	if err := os.MkdirAll(workerDir, 0700); err != nil {
		fail(err)
	}
	j, err := journal.Create(filepath.Join(workerDir, "capture.journal"), sid, journal.Options{})
	if err != nil {
		fail(err)
	}

	var seq uint64
	writeRec := func(kind uint16, ts uint64, payload string) {
		seq++
		r := wire.Record{
			Kind:      kind,
			Payload:   []byte(payload),
			Sequence:  seq,
			Timestamp: ts,
			Identity:  wire.Identity{Session: sid, Process: pid, Generation: generation},
		}
		if err := j.Append(r); err != nil {
			fail(err)
		}
	}
	now := func() uint64 {
		ts, _ := monotonicNanos()
		return ts
	}

	clocksUnified := true
	if os.Getenv("CUDAPROF_TEST_UNUNIFIED_ROLE") == role {
		clocksUnified = false
	}
	writeRec(wire.KindBootstrap, now(), `{"kind":"bootstrap"}`)
	writeRec(wire.KindCapability, now(), fmt.Sprintf(`{"kind":"capability","capture_range":"cudaProfilerApi:global","clocks_unified":%t,"device_active_note":true}`, clocksUnified))
	writeRec(wire.KindActivity, now(), `{"kind":"activity","subtype":"device_active"}`)

	handshake, err := json.Marshal(captureHandshake{
		Protocol:       1,
		Session:        os.Getenv("CUDAPROF_SESSION"),
		Process:        pid,
		Generation:     generation,
		TransportReady: true,
	})
	if err != nil {
		fail(err)
	}
	if err := writeFileAtomic(filepath.Join(workerDir, "handshake.json"), handshake); err != nil {
		fail(err)
	}

	// Signal ready to the opener and record our PID by role.
	if err := os.WriteFile(filepath.Join(coordDir, role+".pid"), []byte(strconv.FormatUint(pid, 10)), 0600); err != nil {
		fail(err)
	}

	type controlState struct {
		epoch uint64
		state string
		index uint32
		pid   uint64
		api   string
		ts    uint64
	}
	readControl := func() (controlState, bool) {
		data, err := os.ReadFile(rangeControlFile(transport))
		if err != nil {
			return controlState{}, false
		}
		var cs controlState
		for _, line := range strings.Split(strings.TrimSpace(string(data)), "\n") {
			k, v, ok := strings.Cut(line, "=")
			if !ok {
				continue
			}
			switch k {
			case "epoch":
				cs.epoch, _ = strconv.ParseUint(v, 10, 64)
			case "state":
				cs.state = v
			case "index":
				n, _ := strconv.ParseUint(v, 10, 32)
				cs.index = uint32(n)
			case "pid":
				cs.pid, _ = strconv.ParseUint(v, 10, 64)
			case "api":
				cs.api = v
			case "ts":
				cs.ts, _ = strconv.ParseUint(v, 10, 64)
			}
		}
		return cs, cs.epoch > 0 && cs.state != ""
	}

	waitFiles := func(names ...string) {
		deadline := time.Now().Add(15 * time.Second)
		for time.Now().Before(deadline) {
			all := true
			for _, name := range names {
				if _, err := os.Stat(filepath.Join(coordDir, name)); err != nil {
					all = false
					break
				}
			}
			if all {
				return
			}
			time.Sleep(2 * time.Millisecond)
		}
		fail(fmt.Errorf("timed out waiting for %v", names))
	}

	// Simulate pre-range GPU work: while collecting is false, nothing is written.
	collecting := false
	var recorded uint64
	emitWork := func(label string) {
		if !collecting {
			return
		}
		t0 := now()
		time.Sleep(time.Millisecond)
		t1 := now()
		if t1 <= t0 {
			t1 = t0 + 100
		}
		writeRec(wire.KindActivity, t1, fmt.Sprintf(
			`{"kind":"activity","subtype":"kernel","name":"%s_%s","valid":true,"start":%d,"end":%d,"correlation":%d}`,
			role, label, t0, t1, recorded+1,
		))
		recorded++
	}
	emitWork("before_range")

	if role == "role-opener" {
		waitFiles("role-worker-b.pid", "role-worker-c.pid")
		startTS := now()
		trig, _ := json.Marshal(rangeTriggerEvent{
			Action:     "start",
			API:        "cudaProfilerStart",
			PID:        pid,
			Generation: generation,
			Seq:        1,
			Timestamp:  startTS,
		})
		if err := writeFileAtomic(filepath.Join(transport, fmt.Sprintf("range-trigger-%d-%d-1.json", pid, generation)), trig); err != nil {
			fail(err)
		}
	}

	// All three processes wait for the controller's broadcast to open collection.
	var lastEpoch uint64
	deadline := time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		if cs, ok := readControl(); ok && cs.epoch > lastEpoch && cs.state == "open" {
			lastEpoch = cs.epoch
			collecting = true
			openTS := now()
			writeRec(wire.KindActivity, openTS, fmt.Sprintf(
				`{"kind":"activity","subtype":"capture_range","edge":"start","api":"%s","index":%d,"toggle_failures":0,"flush_nanos":0,"trigger_pid":%d,"trigger_timestamp":%d,"global":true}`,
				cs.api, cs.index, cs.pid, cs.ts,
			))
			emitWork("in_range")
			if err := os.WriteFile(filepath.Join(coordDir, role+".opened"), nil, 0600); err != nil {
				fail(err)
			}
			break
		}
		time.Sleep(2 * time.Millisecond)
	}
	if !collecting {
		fail(fmt.Errorf("never observed global open broadcast"))
	}

	if role == "role-opener" {
		waitFiles("role-opener.opened", "role-worker-b.opened", "role-worker-c.opened")
		stopTS := now()
		trig, _ := json.Marshal(rangeTriggerEvent{
			Action:     "stop",
			API:        "cudaProfilerStop",
			PID:        pid,
			Generation: generation,
			Seq:        2,
			Timestamp:  stopTS,
		})
		if err := writeFileAtomic(filepath.Join(transport, fmt.Sprintf("range-trigger-%d-%d-2.json", pid, generation)), trig); err != nil {
			fail(err)
		}
	}

	// All three processes wait for the controller's broadcast to close collection.
	closed := false
	deadline = time.Now().Add(15 * time.Second)
	for time.Now().Before(deadline) {
		if cs, ok := readControl(); ok && cs.epoch > lastEpoch && cs.state == "closed" {
			lastEpoch = cs.epoch
			collecting = false
			closeTS := now()
			writeRec(wire.KindActivity, closeTS, fmt.Sprintf(
				`{"kind":"activity","subtype":"capture_range","edge":"stop","api":"%s","index":%d,"toggle_failures":0,"flush_nanos":0,"trigger_pid":%d,"trigger_timestamp":%d,"global":true}`,
				cs.api, cs.index, cs.pid, cs.ts,
			))
			closed = true
			break
		}
		time.Sleep(2 * time.Millisecond)
	}
	if !closed {
		fail(fmt.Errorf("never observed global close broadcast"))
	}

	// Post-range work must be ignored because collection is closed.
	emitWork("after_range")

	writeRec(wire.KindFinalized, now(), fmt.Sprintf(`{"state":"collected","trigger":"exit","activity":%d}`, recorded))
	if err := j.Close(); err != nil {
		fail(err)
	}
	for _, cmd := range children {
		if err := cmd.Wait(); err != nil {
			fail(fmt.Errorf("child wait: %w", err))
		}
	}
}

func runGlobalRangeHelperCapture(t *testing.T, ununifiedRole string) (captureResult, map[string]uint64) {
	t.Helper()
	dir := t.TempDir()
	coordDir := filepath.Join(dir, "coord")
	if err := os.MkdirAll(coordDir, 0700); err != nil {
		t.Fatal(err)
	}
	lib := filepath.Join(dir, "libcapture.so")
	if err := os.WriteFile(lib, []byte("test fixture"), 0600); err != nil {
		t.Fatal(err)
	}

	env := append(os.Environ(), "CUDAPROF_TEST_GLOBAL_COORD="+coordDir)
	if ununifiedRole != "" {
		env = append(env, "CUDAPROF_TEST_UNUNIFIED_ROLE="+ununifiedRole)
	}
	var stdout, stderr, logBuf bytes.Buffer
	opts := captureOptions{
		command:        []string{os.Args[0], "-test.run=^TestGlobalRangeAgentHelper$", "role-opener"},
		Env:            env,
		Inject:         lib,
		InjectMode:     injectModeCUDA,
		FollowChildren: true,
		CaptureRange:   captureRangeProfilerAPIGlobal,
		DrainTimeout:   10 * time.Second,
		Stdout:         &stdout,
		Stderr:         &stderr,
		Log:            &logBuf,
		openGPU: func() (func() []gpuReading, func(), error) {
			return func() []gpuReading { return nil }, func() {}, nil
		},
	}
	result, err := runCapture(context.Background(), opts)
	if err != nil {
		t.Fatalf("runCapture failed: %v\nstdout:\n%s\nstderr:\n%s\nlog:\n%s", err, stdout.String(), stderr.String(), logBuf.String())
	}

	pids := make(map[string]uint64, 3)
	for _, role := range []string{"role-opener", "role-worker-b", "role-worker-c"} {
		b, err := os.ReadFile(filepath.Join(coordDir, role+".pid"))
		if err != nil {
			t.Fatalf("read %s pid: %v", role, err)
		}
		pid, err := strconv.ParseUint(strings.TrimSpace(string(b)), 10, 64)
		if err != nil {
			t.Fatalf("parse %s pid %q: %v", role, string(b), err)
		}
		pids[role] = pid
	}
	return result, pids
}

func TestGlobalRangeBroadcastAcrossProcesses(t *testing.T) {
	result, pids := runGlobalRangeHelperCapture(t, "")

	if !result.CaptureSuccess {
		t.Fatalf("CaptureSuccess = false, outcome=%q err=%q", result.Outcome, result.CaptureError)
	}
	if result.RunCompleteness != runComplete {
		t.Fatalf("RunCompleteness = %q, want %q", result.RunCompleteness, runComplete)
	}
	if len(result.NativeKnobMismatch) != 0 {
		t.Fatalf("NativeKnobMismatch = %v, want empty", result.NativeKnobMismatch)
	}
	if result.ActivityRecords != 3 {
		t.Fatalf("ActivityRecords = %d, want 3 (one in-range kernel per process A, B, C)", result.ActivityRecords)
	}

	seenProcesses := make(map[uint64]string)
	for _, act := range result.Activities {
		if act.Subtype == "kernel" {
			seenProcesses[act.Process] = act.Name
		}
	}
	for role, pid := range pids {
		name, ok := seenProcesses[pid]
		if !ok {
			t.Errorf("missing in-range kernel for %s (pid %d); got %v", role, pid, seenProcesses)
			continue
		}
		if !strings.Contains(name, "in_range") {
			t.Errorf("process %s recorded unexpected kernel %q", role, name)
		}
	}

	if result.GlobalRange == nil {
		t.Fatal("GlobalRange is nil")
	}
	if result.GlobalRange.Mode != captureRangeProfilerAPIGlobal {
		t.Errorf("GlobalRange.Mode = %q, want %q", result.GlobalRange.Mode, captureRangeProfilerAPIGlobal)
	}
	if !result.GlobalRange.ClockAligned {
		t.Errorf("GlobalRange.ClockAligned = false (reason=%q), want true", result.GlobalRange.Reason)
	}
	if len(result.GlobalRange.Phases) != 1 {
		t.Fatalf("len(GlobalRange.Phases) = %d, want 1", len(result.GlobalRange.Phases))
	}
	phase := result.GlobalRange.Phases[0]
	openerPID := pids["role-opener"]
	if phase.OpenerPID != openerPID {
		t.Errorf("phase.OpenerPID = %d, want %d", phase.OpenerPID, openerPID)
	}
	if phase.CloserPID != openerPID {
		t.Errorf("phase.CloserPID = %d, want %d", phase.CloserPID, openerPID)
	}
	if phase.OpenAPI != "cudaProfilerStart" || phase.CloseAPI != "cudaProfilerStop" {
		t.Errorf("phase APIs = (%q, %q), want (cudaProfilerStart, cudaProfilerStop)", phase.OpenAPI, phase.CloseAPI)
	}
	if !phase.ClockAligned {
		t.Errorf("phase.ClockAligned = false (reason=%q), want true", phase.ClockAlignReason)
	}
	if phase.DurationNanos == 0 || phase.CloseTimestamp <= phase.OpenTimestamp {
		t.Errorf("invalid phase timestamps: open=%d close=%d duration=%d", phase.OpenTimestamp, phase.CloseTimestamp, phase.DurationNanos)
	}
	if len(phase.Participants) != 3 {
		t.Fatalf("len(phase.Participants) = %d, want 3", len(phase.Participants))
	}
	partByPID := make(map[uint64]captureGlobalPhaseParticipant, len(phase.Participants))
	for _, p := range phase.Participants {
		partByPID[p.Process] = p
	}
	for role, pid := range pids {
		p, ok := partByPID[pid]
		if !ok {
			t.Errorf("missing participant for %s (pid %d)", role, pid)
			continue
		}
		if !p.ClocksUnified {
			t.Errorf("participant %s (pid %d) ClocksUnified = false, want true", role, pid)
		}
		if p.OpenTimestamp == 0 || p.CloseTimestamp <= p.OpenTimestamp {
			t.Errorf("participant %s (pid %d) invalid edges: open=%d close=%d", role, pid, p.OpenTimestamp, p.CloseTimestamp)
		}
	}

	if result.PhaseReceipt == nil {
		t.Fatal("PhaseReceipt is nil")
	}
	if result.PhaseReceipt.Status != "MEASURED" {
		t.Fatalf("PhaseReceipt.Status = %q (reason=%q), want MEASURED", result.PhaseReceipt.Status, result.PhaseReceipt.Reason)
	}
	if result.PhaseReceipt.KernelCount != 3 {
		t.Errorf("PhaseReceipt.KernelCount = %d, want 3", result.PhaseReceipt.KernelCount)
	}
}

func TestGlobalRangeClockAlignmentUnunified(t *testing.T) {
	result, pids := runGlobalRangeHelperCapture(t, "role-worker-b")

	if result.GlobalRange == nil {
		t.Fatal("GlobalRange is nil")
	}
	if result.GlobalRange.ClockAligned {
		t.Fatal("GlobalRange.ClockAligned = true, want false when worker-b has clocks_unified=false")
	}
	if len(result.GlobalRange.Phases) != 1 {
		t.Fatalf("len(GlobalRange.Phases) = %d, want 1", len(result.GlobalRange.Phases))
	}
	phase := result.GlobalRange.Phases[0]
	if phase.ClockAligned {
		t.Fatal("phase.ClockAligned = true, want false")
	}
	wantPID := fmt.Sprintf("%d", pids["role-worker-b"])
	if !strings.Contains(phase.ClockAlignReason, wantPID) {
		t.Errorf("phase.ClockAlignReason = %q, want it to name worker-b pid %s", phase.ClockAlignReason, wantPID)
	}
}

func TestGlobalRangeIgnoresUnselectedTrigger(t *testing.T) {
	dir := t.TempDir()
	sel, err := parseProcessSelection("target")
	if err != nil {
		t.Fatalf("parseProcessSelection: %v", err)
	}
	w := startGlobalRangeWatch(dir, sel, &bytes.Buffer{})
	w.setTargetPID(100)

	// Unselected worker PID 200 triggers start: controller must ignore it.
	unselected, _ := json.Marshal(rangeTriggerEvent{
		Action: "start", API: "cudaProfilerStart", PID: 200, Generation: 1, Seq: 1, Timestamp: 1000,
	})
	if err := writeFileAtomic(filepath.Join(dir, "range-trigger-200-1-1.json"), unselected); err != nil {
		t.Fatal(err)
	}
	time.Sleep(15 * time.Millisecond)
	if _, err := os.Stat(rangeControlFile(dir)); err == nil {
		t.Fatal("range.control was created for an unselected process trigger")
	}

	// Selected target PID 100 triggers start and stop: controller broadcasts both.
	selStart, _ := json.Marshal(rangeTriggerEvent{
		Action: "start", API: "cudaProfilerStart", PID: 100, Generation: 1, Seq: 1, Timestamp: 2000,
	})
	if err := writeFileAtomic(filepath.Join(dir, "range-trigger-100-1-1.json"), selStart); err != nil {
		t.Fatal(err)
	}
	time.Sleep(15 * time.Millisecond)
	selStop, _ := json.Marshal(rangeTriggerEvent{
		Action: "stop", API: "cudaProfilerStop", PID: 100, Generation: 1, Seq: 2, Timestamp: 3000,
	})
	if err := writeFileAtomic(filepath.Join(dir, "range-trigger-100-1-2.json"), selStop); err != nil {
		t.Fatal(err)
	}
	time.Sleep(15 * time.Millisecond)

	phases := w.stop()
	if len(phases) != 1 {
		t.Fatalf("len(phases) = %d, want 1", len(phases))
	}
	if phases[0].OpenerPID != 100 || phases[0].CloserPID != 100 {
		t.Errorf("phase opener/closer = (%d, %d), want (100, 100)", phases[0].OpenerPID, phases[0].CloserPID)
	}
}

func TestCaptureRangePerProcessUnchanged(t *testing.T) {
	r := captureResult{
		TransportReady:     true,
		CollectorFinalized: true,
		ActivityRecords:    1,
		RunCompleteness:    runComplete,
		Capability:         []byte(`{"capture_range":"cudaProfilerApi","clocks_unified":true}`),
		Activities: []captureActivity{
			{Subtype: "kernel", Valid: true, Start: 100, End: 150},
		},
	}
	edges := []capturePhaseEdge{
		{Sequence: 1, Timestamp: 90, Edge: "start", API: "cudaProfilerStart", Index: 0},
		{Sequence: 2, Timestamp: 160, Edge: "stop", API: "cudaProfilerStop", Index: 0},
	}
	got := buildCapturePhaseReceipt(r, edges, false)
	if got == nil || got.Status != "MEASURED" || got.KernelCount != 1 {
		t.Fatalf("per-process buildCapturePhaseReceipt = %+v, want MEASURED with 1 kernel", got)
	}
	if r.GlobalRange != nil {
		t.Fatalf("per-process capture unexpectedly populated GlobalRange: %+v", r.GlobalRange)
	}
}
