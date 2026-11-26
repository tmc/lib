package nativecontrol_test

import (
	"bytes"
	"encoding/json"
	"slices"
	"testing"
)

// argsQueueWindow is the part of a window record the args queue adds.
type argsQueueWindow struct {
	Final         bool    `json:"final"`
	QueueFull     *uint64 `json:"args_queue_full"`
	QueueFullB    uint64  `json:"args_queue_full_bytes"`
	QueueUnlisted uint64  `json:"args_queue_full_unlisted"`
}

// TestArgsQueueFull fills an args queue of eight slots with the drain held,
// so the counts are the scenario's and not the scheduler's. A launch that
// finds no room for every part its record could take carries no bytes: it
// gets an args record absent as queue_full while the drop list has room, and
// is counted as unlisted after that. A record of several parts is in the
// journal whole or not at all. recorded, capture_bound and queue_full
// partition the launches, and the windows carry the queue_full counts.
func TestArgsQueueFull(t *testing.T) {
	result, status, captures := runEnv(t, []string{"CUDAPROF_ARGS=1", "CUDAPROF_ARGS_QUEUE=8", "CUDAPROF_WINDOW_MS=20"}, "args-queue")
	if status.ExitStatus() != 0 {
		t.Fatalf("harness exited %v", status)
	}
	if result.Offered != 20 {
		t.Fatalf("harness offered %d kernels, want 20", result.Offered)
	}
	c := only(t, captures)
	if got := capabilityNumber(t, c, "arg_queue"); got != 8 {
		t.Errorf("capability arg_queue = %v, want 8", got)
	}
	launches := assembleArgs(t, c.args)

	big := []uint32{501, 517, 518}
	small := []uint32{502, 503, 504, 505, 520}
	listed := []uint32{506, 507, 508, 509, 510, 511, 512, 513, 519}
	unlisted := []uint32{514, 515, 516}
	for _, corr := range big {
		l := launches[corr]
		if l == nil || l.head.Absent != "" || l.head.Path != "extra" || l.head.Size != 4096 || len(l.image) != 4096 || l.parts < 2 {
			t.Errorf("correlation %d: %+v, want a whole extra record of 4096 bytes in several parts", corr, l)
		}
	}
	for _, corr := range small {
		if l := launches[corr]; l == nil || l.head.Absent != "" || len(l.image) != 32 || l.parts != 1 {
			t.Errorf("correlation %d: %+v, want 32 bytes in one part", corr, l)
		}
	}
	for _, corr := range listed {
		l := launches[corr]
		if l == nil {
			t.Errorf("correlation %d: no args record", corr)
			continue
		}
		h := l.head
		if h.Absent != "queue_full" || h.Size != 0 || len(l.image) != 0 || l.parts != 1 || h.Params != nil || h.Domain != "driver" {
			t.Errorf("correlation %d: %+v, want one driver record absent queue_full with no bytes", corr, h)
		}
		want := map[bool]struct {
			path string
			full uint64
		}{true: {"extra", 6000}, false: {"params", 32}}[corr == 506 || corr == 519]
		if h.Path != want.path || h.FullSize != want.full {
			t.Errorf("correlation %d: path %q full_size %d, want %q %d", corr, h.Path, h.FullSize, want.path, want.full)
		}
	}
	for _, corr := range unlisted {
		if l := launches[corr]; l != nil {
			t.Errorf("correlation %d: an args record past the drop list: %+v", corr, l.head)
		}
	}
	if n := len(big) + len(small) + len(listed); len(launches) != n {
		t.Errorf("%d launches have records, want %d", len(launches), n)
	}

	a := c.finalized.Args
	if a == nil {
		t.Fatal("finalized record carries no args")
	}
	full := a.Absent["queue_full"]
	if a.Launches != 20 || a.Recorded != 8 || full != 12 || a.CaptureBound != 0 || a.Recorded+a.CaptureBound+full != a.Launches {
		t.Errorf("launches %d recorded %d capture_bound %d queue_full %d, want 20 = 8 + 0 + 12", a.Launches, a.Recorded, a.CaptureBound, full)
	}
	if a.QueueFullUnlisted != 3 || a.QueueFullBytes != 2*4096+10*32 || a.Bytes != 3*4096+5*32 || a.Truncated != 3 {
		t.Errorf("unlisted %d queue_full_bytes %d bytes %d truncated %d, want 3, %d, %d, 3", a.QueueFullUnlisted, a.QueueFullBytes, a.Bytes, a.Truncated, 2*4096+10*32, 3*4096+5*32)
	}
	if a.Queue != 8 || a.QueueHighWater != 7 {
		t.Errorf("queue %d high water %d, want 8 and 7", a.Queue, a.QueueHighWater)
	}
	if a.Records != uint64(len(c.args)) {
		t.Errorf("records %d, journal holds %d", a.Records, len(c.args))
	}
	for r, n := range a.Absent {
		if r != "queue_full" && n != 0 {
			t.Errorf("absent %s = %d, want 0", r, n)
		}
	}
	if k := c.finalized.ByKind["args"]; k.Offered != uint64(len(c.args)) || k.Retained != k.Offered || k.Dropped != 0 {
		t.Errorf("by_kind args = %+v, want %d offered and retained", k, len(c.args))
	}
	checkPerKindReconciles(t, c, 0, nil)

	// The windows carry the running counts, the final one the totals.
	var last argsQueueWindow
	var prev uint64
	n := 0
	for _, raw := range c.windowsRaw {
		var w argsQueueWindow
		if err := json.Unmarshal(raw, &w); err != nil {
			t.Fatal(err)
		}
		if w.QueueFull == nil {
			t.Fatalf("window %s has no args_queue_full", raw)
		}
		if *w.QueueFull < prev {
			t.Errorf("window args_queue_full fell from %d to %d", prev, *w.QueueFull)
		}
		prev = *w.QueueFull
		last = w
		n++
	}
	if n == 0 || !last.Final || *last.QueueFull != 12 || last.QueueFullB != a.QueueFullBytes || last.QueueUnlisted != 3 {
		t.Errorf("final window %+v of %d, want queue_full 12, bytes %d, unlisted 3", last, n, a.QueueFullBytes)
	}
}

// TestArgsQueueFullTornMultipart is TestArgsQueueFull's big launches seen
// from the bytes: every part of a recorded record is in the journal, and a
// launch refused leaves not one of its parts behind.
func TestArgsQueueFullTornMultipart(t *testing.T) {
	_, _, captures := runEnv(t, []string{"CUDAPROF_ARGS=1", "CUDAPROF_ARGS_QUEUE=8"}, "args-queue")
	c := only(t, captures)
	parts := map[uint32][]uint32{}
	for _, r := range c.args {
		parts[r.Correlation] = append(parts[r.Correlation], r.Part)
	}
	for _, corr := range []uint32{506, 519} {
		if got := parts[corr]; !slices.Equal(got, []uint32{0}) {
			t.Errorf("correlation %d: parts %v, want the one queue_full record", corr, got)
		}
	}
	for _, corr := range []uint32{501, 517, 518} {
		got := parts[corr]
		if len(got) < 2 {
			t.Errorf("correlation %d: parts %v, want several", corr, got)
			continue
		}
		for i, p := range got {
			if p != uint32(i) {
				t.Errorf("correlation %d: parts %v, want 0 to %d in order", corr, got, len(got)-1)
				break
			}
		}
	}
}

// TestArgsQueueBadSize runs with an args queue size out of range. The agent
// says so in a failure record and runs with the default.
func TestArgsQueueBadSize(t *testing.T) {
	for _, v := range []string{"0", "65537", "eight"} {
		_, _, captures := runEnv(t, []string{"CUDAPROF_ARGS=1", "CUDAPROF_ARGS_QUEUE=" + v}, "args")
		c := only(t, captures)
		if got := capabilityNumber(t, c, "arg_queue"); got != 2048 {
			t.Errorf("CUDAPROF_ARGS_QUEUE=%s: capability arg_queue = %v, want 2048", v, got)
		}
		found := false
		for _, f := range c.failures {
			found = found || bytes.Contains([]byte(f), []byte("CUDAPROF_ARGS_QUEUE"))
		}
		if !found {
			t.Errorf("CUDAPROF_ARGS_QUEUE=%s: no failure record names it (%q)", v, c.failures)
		}
	}
}

// TestArgsQueueNeverWaits floods the ring from one thread, behind a drain
// held back so the flood waits for admission, while a second thread
// launches with arguments. Every admission wait must be the flooding
// thread's or another of the agent's own, never the launching thread's, and
// every launch must be recorded: the args queue is large enough that a
// launch never finds it full here. The diag spans must name the threads
// that did the work, and kernels with and without arguments must account
// for every kernel.
func TestArgsQueueNeverWaits(t *testing.T) {
	// A 10s admission deadline keeps concurrent host I/O stalls (where a 2s
	// deadline still expired under heavy multi-package host load and dropped
	// diag records) from turning the flood's intentional ring backpressure into
	// capacity drops; checkRetention in control_test.go covers the 100 ms default.
	bin := controlBinary(t, "-DADMIT_WAIT_NANOS=10000000000L")
	// Keep this backpressure fixture independent of the production ring size.
	env := append([]string{"CUDAPROF_PENDING_RECORDS=2048"}, diagEnv...)
	result, status, captures := runBuilt(t, bin, env, "args-flood", "6", "3000", "1500")
	if status.ExitStatus() != 0 {
		t.Fatalf("harness exited %v", status)
	}
	if result.BufferTID == 0 || result.LaunchTID == 0 || result.BufferTID == result.LaunchTID {
		t.Fatalf("harness threads %d and %d, want two nonzero ids", result.BufferTID, result.LaunchTID)
	}
	c := only(t, captures)
	if got := capabilityString(t, c, "diag_tid"); got == "" || got == "none" {
		t.Errorf("capability diag_tid = %q", got)
	}
	events := ioEvents(t, c.diag)
	checkDiagAccounting(t, c, events)
	kinds := byKind(events)
	var floodWaits int
	for _, e := range kinds["admit_wait"] {
		switch e.TID {
		case result.LaunchTID:
			t.Errorf("admit_wait [%d, %d] on the launching thread %d", e.Start, e.End, e.TID)
		case result.BufferTID:
			floodWaits++
		case 0:
			t.Errorf("admit_wait [%d, %d] names no thread", e.Start, e.End)
		}
	}
	if floodWaits == 0 {
		t.Fatal("the flood never waited for admission; the scenario did not fill the ring")
	}
	// The flood's buffers, then those holding the launches' kernel records.
	if got := len(kinds["buffer_complete"]); got <= result.Buffers {
		t.Errorf("%d buffer_complete spans, harness delivered %d buffers and then the kernels", got, result.Buffers)
	}
	for _, e := range kinds["buffer_complete"] {
		if e.TID != result.BufferTID {
			t.Errorf("buffer_complete on thread %d, the harness completed buffers on %d", e.TID, result.BufferTID)
		}
	}
	for _, e := range kinds["write"] {
		if e.TID == 0 || e.TID == result.BufferTID || e.TID == result.LaunchTID {
			t.Errorf("write on thread %d, want the drain's", e.TID)
		}
	}
	var slow int
	for _, r := range c.diag {
		for _, s := range r.Slowest {
			slow++
			if s[4] != result.LaunchTID {
				t.Errorf("slowest copy %v on thread %d, the harness launched on %d", s, s[4], result.LaunchTID)
			}
		}
	}
	if slow == 0 {
		t.Error("no slowest copies")
	}

	a := c.finalized.Args
	if a == nil || a.Launches != uint64(result.Launches) || a.Recorded != a.Launches || a.Absent["queue_full"] != 0 {
		t.Fatalf("finalized args %+v, want all %d launches recorded", a, result.Launches)
	}
	launches := assembleArgs(t, c.args)
	if len(launches) != result.Launches || result.Kernels != result.Launches {
		t.Errorf("%d launches with records, %d kernels offered, harness launched %d", len(launches), result.Kernels, result.Launches)
	}
	if fin := c.finalized; fin.BackpressureWaits != uint64(len(kinds["admit_wait"])) {
		t.Errorf("backpressure waits %d, admit_wait spans %d", fin.BackpressureWaits, len(kinds["admit_wait"]))
	}
}

// TestArgsQueueOffUnchanged runs the flood with argument capture off: no
// argument record or byte, and no args queue in the capability or the
// windows.
func TestArgsQueueOffUnchanged(t *testing.T) {
	_, _, captures := runEnv(t, []string{"CUDAPROF_WINDOW_MS=20", "CUDAPROF_TEST_DRAIN_DELAY_US=2000"}, "args-flood", "2", "3000", "200")
	c := only(t, captures)
	if n := c.counts[kindArgs]; n != 0 || c.argBytes != 0 {
		t.Errorf("journal holds %d args records, %d bytes; want none", n, c.argBytes)
	}
	if bytes.Contains(c.capabilityJSON, []byte(`"arg_queue"`)) {
		t.Errorf("capability names an args queue with capture off: %s", c.capabilityJSON)
	}
	for _, raw := range c.windowsRaw {
		if bytes.Contains(raw, []byte("args_queue")) {
			t.Errorf("window names the args queue with capture off: %s", raw)
		}
	}
	if c.finalized == nil || c.finalized.Args != nil || c.finalized.ByKind["args"].Offered != 0 {
		t.Errorf("finalized %+v, want no args", c.finalized)
	}
}

// capabilityNumber is one numeric field of the capability record.
func capabilityNumber(t *testing.T, c capture, field string) float64 {
	t.Helper()
	var m map[string]any
	if err := json.Unmarshal(c.capabilityJSON, &m); err != nil {
		t.Fatalf("capability: %v", err)
	}
	n, _ := m[field].(float64)
	return n
}
