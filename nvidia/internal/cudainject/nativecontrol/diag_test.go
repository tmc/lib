package nativecontrol_test

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"os"
	"os/exec"
	"slices"
	"sort"
	"testing"

	"github.com/tmc/lib/nvidia/internal/testdeadline"
)

// diagRecord is one timing diagnostics record: type io holds spans of the
// producer's own work, type args_copy one period's fold of the time each
// launch spent copying its arguments.
type diagRecord struct {
	Kind     string      `json:"kind"`
	Type     string      `json:"type"`
	Seq      uint64      `json:"seq"`
	Final    bool        `json:"final"`
	Part     uint32      `json:"part"`
	Output   string      `json:"output"`
	Overflow uint64      `json:"overflow"`
	Events   []diagEvent `json:"events"`
	Last     bool        `json:"last"`

	Start   uint64      `json:"start"`
	End     uint64      `json:"end"`
	Count   uint64      `json:"count"`
	SumNS   uint64      `json:"sum_ns"`
	MaxNS   uint64      `json:"max_ns"`
	Queried uint64      `json:"queried"`
	Hist    []uint64    `json:"hist"`
	Slowest [][5]uint64 `json:"slowest"`
}

// diagEvent is one span: [kind, start, end, bytes, count, tid], times in
// CLOCK_MONOTONIC nanoseconds, tid the thread that did the work.
type diagEvent struct {
	Kind                   string
	Start, End, Bytes, TID uint64
	Count                  uint32
}

func (e *diagEvent) UnmarshalJSON(b []byte) error {
	var v []json.RawMessage
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	if len(v) != 6 {
		return fmt.Errorf("diag event has %d fields, want 6", len(v))
	}
	for i, dst := range []any{&e.Kind, &e.Start, &e.End, &e.Bytes, &e.Count, &e.TID} {
		if err := json.Unmarshal(v[i], dst); err != nil {
			return err
		}
	}
	return nil
}

// diagTotals is the finalized record's diag object.
type diagTotals struct {
	PeriodMS       int                 `json:"period_ms"`
	EventsCapacity int                 `json:"events_capacity"`
	Records        uint64              `json:"records"`
	Kinds          map[string]diagKind `json:"kinds"`
	ArgsCopy       struct {
		Count   uint64 `json:"count"`
		SumNS   uint64 `json:"sum_ns"`
		MaxNS   uint64 `json:"max_ns"`
		Queried uint64 `json:"queried"`
	} `json:"args_copy"`
}

// diagKind accounts for one kind of span: noted = emitted + overflow +
// unemitted.
type diagKind struct {
	Noted     uint64 `json:"noted"`
	Emitted   uint64 `json:"emitted"`
	Overflow  uint64 `json:"overflow"`
	Unemitted uint64 `json:"unemitted"`
}

var diagEnv = []string{
	"CUDAPROF_DIAG_TIMING=1",
	"CUDAPROF_ARGS=1",
	"CUDAPROF_FLUSH_INTERVAL_MS=20",
	// Pin the ring to 2048 slots so 6x3000 records reliably fill it and trigger
	// admission waits even under host load (default ring is 16384 slots).
	"CUDAPROF_PENDING_RECORDS=2048",
	// Holding each batch back fills the ring, so admission waits.
	"CUDAPROF_TEST_DRAIN_DELAY_US=2000",
}

// ioEvents returns the io records' spans in journal order, failing on a
// record out of sequence: seqs rise, parts of one seq count up from 0, and
// only the last part says last.
func ioEvents(t *testing.T, records []diagRecord) []diagEvent {
	t.Helper()
	var out []diagEvent
	var seq uint64
	var part uint32
	open := false
	for _, r := range records {
		if r.Kind != "diag" {
			t.Fatalf("diag record of kind %q", r.Kind)
		}
		if r.Type != "io" {
			continue
		}
		switch {
		case open && (r.Seq != seq || r.Part != part+1):
			t.Fatalf("io record seq %d part %d follows seq %d part %d", r.Seq, r.Part, seq, part)
		case !open && (r.Seq <= seq || r.Part != 0):
			t.Fatalf("io record seq %d part %d starts a set after seq %d", r.Seq, r.Part, seq)
		}
		seq, part, open = r.Seq, r.Part, !r.Last
		out = append(out, r.Events...)
	}
	if open {
		t.Fatalf("io record seq %d has no last part", seq)
	}
	return out
}

// frame is one journal frame: where it starts, its kind and its header
// timestamp.
type frame struct {
	offset    uint64
	kind      uint16
	timestamp uint64
}

// frames walks the CDW1 frames of a journal's bytes.
func frames(t *testing.T, raw []byte) []frame {
	t.Helper()
	var out []frame
	for off := 0; off < len(raw); {
		if len(raw)-off < 80 || !bytes.Equal(raw[off:off+4], []byte("CDW1")) {
			t.Fatalf("no frame at offset %d", off)
		}
		n := int(binary.BigEndian.Uint32(raw[off+8:]))
		out = append(out, frame{uint64(off), binary.BigEndian.Uint16(raw[off+6:]), binary.BigEndian.Uint64(raw[off+60:])})
		off += 80 + n
	}
	return out
}

// checkWritesArePrefix checks the write spans against the bytes they wrote.
// Every journal write holds the journal lock across its span and is noted
// before releasing it, so the writes a set of diag records holds are those
// that finished first, and their bytes, summed, must end exactly on a frame
// boundary with as many frames before it as the spans' counts say.
func checkWritesArePrefix(t *testing.T, raw []byte, events []diagEvent) {
	t.Helper()
	var n, records uint64
	for _, e := range events {
		if e.Kind == "write" || e.Kind == "write_record" {
			n += e.Bytes
			records += uint64(e.Count)
		}
	}
	if n == 0 {
		t.Fatal("no write spans carry bytes")
	}
	fs := frames(t, raw)
	i := sort.Search(len(fs), func(i int) bool { return fs[i].offset >= n })
	end := uint64(len(raw))
	if i < len(fs) {
		end = fs[i].offset
	}
	if end != n {
		t.Errorf("write spans account for %d bytes, which is not a frame boundary of the %d-byte journal", n, len(raw))
	}
	if uint64(i) != records {
		t.Errorf("write spans count %d records, the first %d bytes hold %d frames", records, n, i)
	}
}

// checkSpans checks that spans of one kind are well formed, lie within
// [lo, hi] on the producer's clock, and, where one thread or one lock
// serializes them, do not overlap.
func checkSpans(t *testing.T, what string, events []diagEvent, lo, hi uint64, serial bool) {
	t.Helper()
	if len(events) == 0 {
		t.Errorf("%s: no spans", what)
		return
	}
	sorted := slices.Clone(events)
	slices.SortFunc(sorted, func(a, b diagEvent) int { return int(int64(a.Start - b.Start)) })
	for i, e := range sorted {
		if e.End < e.Start {
			t.Errorf("%s: span ends at %d before it starts at %d", what, e.End, e.Start)
		}
		if e.Start < lo || e.End > hi {
			t.Errorf("%s: span [%d, %d] outside [%d, %d]", what, e.Start, e.End, lo, hi)
		}
		if serial && i > 0 && e.Start < sorted[i-1].End {
			t.Errorf("%s: span [%d, %d] overlaps [%d, %d]", what, e.Start, e.End, sorted[i-1].Start, sorted[i-1].End)
		}
	}
}

func byKind(events []diagEvent) map[string][]diagEvent {
	m := map[string][]diagEvent{}
	for _, e := range events {
		m[e.Kind] = append(m[e.Kind], e)
	}
	return m
}

// checkDiagAccounting checks, for each kind, noted = emitted + overflow +
// unemitted, and that the journal holds exactly the emitted spans.
func checkDiagAccounting(t *testing.T, c capture, events []diagEvent) {
	t.Helper()
	d := c.finalized.Diag
	inJournal := map[string]uint64{}
	for _, e := range events {
		inJournal[e.Kind]++
	}
	for _, k := range []string{"write", "write_record", "cupti_flush", "buffer_complete", "admit_wait", "module_file"} {
		a, ok := d.Kinds[k]
		if !ok {
			t.Errorf("finalized diag has no kind %q", k)
			continue
		}
		if a.Emitted+a.Overflow+a.Unemitted != a.Noted {
			t.Errorf("diag %s: emitted %d + overflow %d + unemitted %d != noted %d", k, a.Emitted, a.Overflow, a.Unemitted, a.Noted)
		}
		if inJournal[k] != a.Emitted {
			t.Errorf("diag %s: journal holds %d spans, finalized says %d emitted", k, inJournal[k], a.Emitted)
		}
		delete(inJournal, k)
	}
	for k := range inJournal {
		t.Errorf("journal holds spans of unknown kind %q", k)
	}
	if d.Records != c.counts[kindDiag] || c.finalized.ByKind["diag"].Offered != d.Records {
		t.Errorf("diag records: finalized %d, by_kind offered %d, journal %d", d.Records, c.finalized.ByKind["diag"].Offered, c.counts[kindDiag])
	}
}

// TestDiagTiming runs launches, buffers, flushes and admission waits with
// timing diagnostics on. Every span must be on the producer's monotonic
// clock, inside the run, and not overlap another span its thread or lock
// serializes with it. The write spans must account for the journal's own
// bytes, the admission waits for the finalized record's backpressure, the
// buffer completions for every buffer, and the argument-copy folds for
// every launch.
func TestDiagTiming(t *testing.T) {
	// A generous admission deadline keeps concurrent host I/O stalls from
	// dropping diag records while the scenario intentionally fills the ring;
	// checkRetention in control_test.go covers the 100 ms default deadline.
	bin := controlBinary(t, "-DADMIT_WAIT_NANOS=2000000000L")
	result, status, captures := runBuilt(t, bin, diagEnv, "diag", "6", "3000", "40")
	if status.ExitStatus() != 0 {
		t.Fatalf("harness exited %v", status)
	}
	c := only(t, captures)
	if got := capabilityString(t, c, "diag_timing"); got != "on" {
		t.Fatalf("capability diag_timing = %q, want on", got)
	}
	if got := capabilityString(t, c, "diag_clock"); got != "monotonic" {
		t.Errorf("capability diag_clock = %q, want monotonic", got)
	}
	if c.finalized == nil || c.finalized.Diag == nil {
		t.Fatal("finalized record carries no diag")
	}
	raw, err := os.ReadFile(c.path)
	if err != nil {
		t.Fatal(err)
	}
	fs := frames(t, raw)
	lo, hi := fs[0].timestamp, c.finalizedAt
	events := ioEvents(t, c.diag)
	for _, r := range c.diag {
		if r.Type == "io" && r.Output != "file" {
			t.Errorf("io record output %q, want file", r.Output)
		}
	}
	checkDiagAccounting(t, c, events)
	for k, a := range c.finalized.Diag.Kinds {
		if a.Overflow != 0 {
			t.Errorf("diag %s: %d spans overflowed a run this size", k, a.Overflow)
		}
	}
	checkWritesArePrefix(t, raw, events)

	kinds := byKind(events)
	writes := append(slices.Clone(kinds["write"]), kinds["write_record"]...)
	checkSpans(t, "journal writes", writes, lo, hi, true)
	checkSpans(t, "cupti_flush", kinds["cupti_flush"], lo, hi, true)
	// The scenario's buffers are offered from its one thread, inside its own
	// clock readings.
	checkSpans(t, "buffer_complete", kinds["buffer_complete"], result.MonoBefore, result.MonoAfter, true)
	checkSpans(t, "admit_wait", kinds["admit_wait"], result.MonoBefore, result.MonoAfter, false)

	if got := len(kinds["buffer_complete"]); got != result.Buffers || got != 6 {
		t.Errorf("%d buffer_complete spans, harness delivered %d buffers, want 6", got, result.Buffers)
	}
	for _, e := range kinds["buffer_complete"] {
		if e.Count != 3000 || e.Bytes == 0 || e.Bytes != kinds["buffer_complete"][0].Bytes {
			t.Errorf("buffer_complete span count %d bytes %d, want 3000 records and the buffer's bytes", e.Count, e.Bytes)
		}
	}
	var waited uint64
	for _, e := range kinds["admit_wait"] {
		if e.Count != 1 || e.Bytes != 0 {
			t.Errorf("admit_wait span count %d bytes %d, want 1 and 0", e.Count, e.Bytes)
		}
		waited += e.End - e.Start
	}
	fin := c.finalized
	if a := fin.Diag.Kinds["admit_wait"]; a.Noted != fin.BackpressureWaits || a.Noted == 0 {
		t.Errorf("%d admit_wait spans noted, finalized counts %d backpressure waits; want equal and nonzero", a.Noted, fin.BackpressureWaits)
	} else if a.Unemitted == 0 && waited != fin.BackpressureNanos {
		t.Errorf("admit_wait spans sum to %d ns, finalized backpressure_nanos %d", waited, fin.BackpressureNanos)
	}

	// Argument copies: periods that tile the run, folds that add up, and
	// the slowest launches named with their own timestamps.
	var copies, queried uint64
	var prevEnd, maxNS uint64
	for _, r := range c.diag {
		if r.Type != "args_copy" {
			continue
		}
		if prevEnd != 0 && r.Start != prevEnd {
			t.Errorf("args_copy seq %d starts at %d, the period before ended at %d", r.Seq, r.Start, prevEnd)
		}
		prevEnd = r.End
		copies += r.Count
		queried += r.Queried
		maxNS = max(maxNS, r.MaxNS)
		var hist uint64
		for _, n := range r.Hist {
			hist += n
		}
		if len(r.Hist) != 40 || hist != r.Count || r.SumNS < r.MaxNS {
			t.Errorf("args_copy seq %d: %d buckets summing to %d of count %d, sum %d max %d", r.Seq, len(r.Hist), hist, r.Count, r.SumNS, r.MaxNS)
		}
		if want := min(r.Count, 16); uint64(len(r.Slowest)) != want {
			t.Errorf("args_copy seq %d: %d slowest of %d launches, want %d", r.Seq, len(r.Slowest), r.Count, want)
		}
		for i, s := range r.Slowest {
			enter, exit, corr, q := s[0], s[1], s[2], s[3]
			if exit < enter || exit-enter > r.MaxNS || enter < result.MonoBefore || exit > result.MonoAfter {
				t.Errorf("args_copy seq %d slowest %v outside the run or above max %d", r.Seq, s, r.MaxNS)
			}
			if i > 0 && exit-enter > r.Slowest[i-1][1]-r.Slowest[i-1][0] {
				t.Errorf("args_copy seq %d: slowest not in descending order at %d", r.Seq, i)
			}
			if corr < 1000 || corr >= 1040 || q > 1 || q == 1 && corr != 1000 {
				t.Errorf("args_copy seq %d slowest %v: correlation or query flag wrong", r.Seq, s)
			}
		}
	}
	if copies != 40 || fin.Diag.ArgsCopy.Count != 40 || fin.Args.Launches != 40 {
		t.Errorf("args_copy counts %d launches, finalized %d, args launches %d; want 40", copies, fin.Diag.ArgsCopy.Count, fin.Args.Launches)
	}
	if queried != 1 || fin.Diag.ArgsCopy.Queried != 1 || maxNS != fin.Diag.ArgsCopy.MaxNS {
		t.Errorf("args_copy queried %d (finalized %d), max %d (finalized %d); want one query and equal maxima", queried, fin.Diag.ArgsCopy.Queried, maxNS, fin.Diag.ArgsCopy.MaxNS)
	}
}

// TestDiagTimingOff runs the same work with diagnostics off. The journal
// must hold no diag record, the capability must say off, and the finalized
// record must carry no diag accounting.
func TestDiagTimingOff(t *testing.T) {
	for _, env := range [][]string{nil, {"CUDAPROF_DIAG_TIMING=0"}, {"CUDAPROF_DIAG_TIMING="}} {
		_, _, captures := runEnv(t, append([]string{"CUDAPROF_ARGS=1", "CUDAPROF_FLUSH_INTERVAL_MS=20"}, env...), "diag", "2", "100", "4")
		c := only(t, captures)
		if n := c.counts[kindDiag]; n != 0 {
			t.Errorf("%v: journal holds %d diag records", env, n)
		}
		if got := capabilityString(t, c, "diag_timing"); got != "off" {
			t.Errorf("%v: capability diag_timing = %q, want off", env, got)
		}
		if c.finalized == nil || c.finalized.Diag != nil || c.finalized.ByKind["diag"].Offered != 0 {
			t.Errorf("%v: finalized diag %+v, by_kind diag %+v; want null and none", env, c.finalized.Diag, c.finalized.ByKind["diag"])
		}
	}
}

// TestDiagTimingOverflow runs the scenario against buffers of four spans.
// Most spans find their buffer full; each must be counted, by kind, so the
// accounting still closes and the io records say how many were lost.
func TestDiagTimingOverflow(t *testing.T) {
	bin := controlBinary(t, "-DDIAG_EVENTS=4", "-DADMIT_WAIT_NANOS=2000000000L")
	_, status, captures := runBuilt(t, bin, diagEnv, "diag", "6", "3000", "40")
	if status.ExitStatus() != 0 {
		t.Fatalf("harness exited %v", status)
	}
	c := only(t, captures)
	if c.finalized == nil || c.finalized.Diag == nil || c.finalized.Diag.EventsCapacity != 4 {
		t.Fatalf("finalized diag %+v, want a capacity of 4", c.finalized)
	}
	events := ioEvents(t, c.diag)
	checkDiagAccounting(t, c, events)
	var overflow uint64
	for _, a := range c.finalized.Diag.Kinds {
		overflow += a.Overflow
	}
	if overflow == 0 {
		t.Fatal("no span overflowed buffers of four")
	}
	var last uint64
	perSeq := map[uint64]int{}
	for _, r := range c.diag {
		if r.Type != "io" {
			continue
		}
		perSeq[r.Seq] += len(r.Events)
		if r.Overflow < last || r.Overflow > overflow {
			t.Errorf("io record seq %d says %d overflowed, after %d, of %d in all", r.Seq, r.Overflow, last, overflow)
		}
		last = r.Overflow
	}
	if last == 0 {
		t.Error("no io record reports the overflow")
	}
	for seq, n := range perSeq {
		if n > 4 {
			t.Errorf("seq %d holds %d spans from a buffer of 4", seq, n)
		}
	}
}

// TestDiagTimingOverSocket streams the scenario. The write spans are then
// socket sends, and must account for the bytes the receiver read.
func TestDiagTimingOverSocket(t *testing.T) {
	l := socketListener(t)
	ctx := testdeadline.Context(t)
	cmd := exec.CommandContext(ctx, controlBinary(t, "-DADMIT_WAIT_NANOS=2000000000L"), "diag", "2", "500", "4")
	cmd.Env = append(os.Environ(), "CUDAPROF_STREAM="+l.Addr().String(), "CUDAPROF_TRANSPORT="+t.TempDir(), "CUDAPROF_SESSION="+sessionHex)
	cmd.Env = append(cmd.Env, diagEnv...)
	if err := cmd.Start(); err != nil {
		t.Fatal(err)
	}
	defer cmd.Process.Kill()
	conn, err := l.AcceptUnix()
	if err != nil {
		t.Fatal(err)
	}
	defer conn.Close()
	conn.SetReadDeadline(ioDeadline(ctx))
	raw, err := io.ReadAll(conn)
	if err != nil {
		t.Fatal(err)
	}
	if err := cmd.Wait(); err != nil {
		t.Fatal(testdeadline.Err(ctx, err))
	}
	var records []diagRecord
	for _, f := range frames(t, raw) {
		if f.kind != kindDiag {
			continue
		}
		n := binary.BigEndian.Uint32(raw[f.offset+8:])
		var r diagRecord
		if err := json.Unmarshal(raw[f.offset+80:f.offset+80+uint64(n)], &r); err != nil {
			t.Fatal(err)
		}
		if r.Type == "io" && r.Output != "socket" {
			t.Errorf("io record output %q, want socket", r.Output)
		}
		records = append(records, r)
	}
	events := ioEvents(t, records)
	checkWritesArePrefix(t, raw, events)
	checkSpans(t, "socket writes", append(byKind(events)["write"], byKind(events)["write_record"]...), 0, ^uint64(0), true)
}
