package obsdst_test

import (
	"encoding/binary"
	"math/rand/v2"
	"slices"
	"strconv"
	"testing"

	"github.com/tmc/fuzztape"
	cudaflightrecorder "github.com/tmc/lib/nvidia/x/obs/iket"
	iket "github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

// ringSim is a flight ring held as the raw bytes a host snapshot copies out
// of device memory, beside the history of every record appended to it.
//
// Appends follow the documented host ABI ([iket.FlightRing.Append]): the
// writer claims Seq = WriteIdx, stores the record at Seq % Capacity and wraps.
// The sm_121a cave in nvidia/x/isa/sass writes a different layout; this
// simulation does not model it.
type ringSim struct {
	cap   uint32
	buf   []byte
	hist  []iket.FlightRecord // hist[s] is the record appended with Seq s
	torn  []bool              // torn[i]: slot i's bytes were scribbled after its last append
	clock uint64

	// skip names invariants the checks must not assert. Tests that
	// calibrate the machine set it to show each invariant catches its bug.
	skip map[string]bool
}

const (
	invPlacement    = "placement"    // records sit at their own slot, unique and in the window
	invConservation = "conservation" // RecordsForRecorder accounts for every decoded record
)

// ringKnownBugs lists invariants the decoder does not yet satisfy.
var ringKnownBugs = map[string]bool{
	invPlacement:    true,
	invConservation: true,
}

func newRingSim(t *fuzztape.T, skip map[string]bool) *ringSim {
	capacity := uint32(1 + t.IntN(8))
	h := iket.NewFlightRingHeader(capacity, iket.FlightConfig{Mode: iket.FlightModeEntryExit})
	s := &ringSim{
		cap:  capacity,
		buf:  make([]byte, iket.FlightRingHeaderSize+int(capacity)*iket.FlightRecordSize),
		torn: make([]bool, capacity),
		skip: skip,
	}
	if err := iket.EncodeFlightRingHeader(s.buf, h); err != nil {
		t.Fatalf("EncodeFlightRingHeader: %v", err)
	}
	return s
}

func (s *ringSim) writeIdx() uint64 {
	return binary.LittleEndian.Uint64(s.buf[iket.FlightRingWriteIdxOffset:])
}

func (s *ringSim) slot(i int) []byte {
	off := iket.FlightRingHeaderSize + i*iket.FlightRecordSize
	return s.buf[off : off+iket.FlightRecordSize]
}

// ringFlags are the Flags values an instrumented kernel writes.
var ringFlags = []uint32{
	iket.FlightFlagEntry,
	iket.FlightFlagExit,
	iket.FlightFlagEntry | iket.FlightFlagExit,
	iket.FlightFlagMark,
	iket.FlightFlagEntry | iket.FlightFlagOverflow,
}

func (s *ringSim) append(t *fuzztape.T) {
	s.clock += uint64(t.IntN(1000))
	rec := iket.FlightRecord{
		Clock:    s.clock,
		KernelID: uint32(t.IntN(3)),
		Flags:    fuzztape.Pick(t.Tape, ringFlags),
		SMID:     uint32(t.IntN(2)),
		CTAID:    uint32(t.IntN(2)),
		Seq:      s.writeIdx(),
	}
	i := int(rec.Seq % uint64(s.cap))
	if err := iket.EncodeFlightRecord(s.slot(i), rec); err != nil {
		t.Fatalf("EncodeFlightRecord: %v", err)
	}
	binary.LittleEndian.PutUint64(s.buf[iket.FlightRingWriteIdxOffset:], rec.Seq+1)
	s.hist = append(s.hist, rec)
	s.torn[i] = false
}

// scribble overwrites part of one slot with tape bytes: a store the snapshot
// caught halfway, or a crashing kernel writing through a bad pointer.
func (s *ringSim) scribble(t *fuzztape.T) {
	i := t.IntN(int(s.cap))
	lo := t.IntN(iket.FlightRecordSize)
	b := t.Bytes(iket.FlightRecordSize - lo)
	copy(s.slot(i)[lo:], b)
	s.torn[i] = true
}

// misplace copies one slot's bytes over another, so a valid record with an
// in-window Seq sits at the wrong slot and its Seq appears twice.
func (s *ringSim) misplace(t *fuzztape.T) {
	from, to := t.IntN(int(s.cap)), t.IntN(int(s.cap))
	if from == to {
		t.Reject("same slot")
	}
	copy(s.slot(to), s.slot(from))
	s.torn[to] = true
}

// snapshot returns the ring as a host copy would see it with the header's
// WriteIdx read lag appends early (lag < 0 reads |lag| appends late, as if
// slots were copied before the header).
func (s *ringSim) snapshot(lag int) ([]byte, uint64) {
	b := slices.Clone(s.buf)
	w := s.writeIdx()
	switch {
	case lag > 0:
		w -= min(w, uint64(lag))
	case lag < 0:
		w += uint64(-lag)
	}
	binary.LittleEndian.PutUint64(b[iket.FlightRingWriteIdxOffset:], w)
	return b, w
}

// check decodes a snapshot whose header reports WriteIdx w and asserts what
// a decoder can establish from the bytes alone.
func (s *ringSim) check(t *fuzztape.T, data []byte, w uint64) {
	t.Helper()
	snap, err := cudaflightrecorder.DecodeFlightRingSnapshot(data, cudaflightrecorder.FlightRingDecodeOptions{})
	if err != nil {
		t.Fatalf("DecodeFlightRingSnapshot: %v", err)
	}
	var lo uint64
	if w > uint64(s.cap) {
		lo = w - uint64(s.cap)
	}
	if snap.Overwritten != lo {
		t.Fatalf("Overwritten = %d, want %d for WriteIdx %d capacity %d", snap.Overwritten, lo, w, s.cap)
	}

	for k, r := range snap.Records {
		if r.Seq < lo || r.Seq >= w {
			t.Fatalf("record %d: seq %d outside window [%d, %d)", k, r.Seq, lo, w)
		}
		if r.Flags == 0 {
			t.Fatalf("record %d: seq %d is an empty slot", k, r.Seq)
		}
	}
	if !s.skip[invPlacement] {
		for k, r := range snap.Records {
			if k > 0 && r.Seq <= snap.Records[k-1].Seq {
				t.Fatalf("record %d: seq %d after seq %d", k, r.Seq, snap.Records[k-1].Seq)
			}
			at, err := iket.DecodeFlightRecord(s.slot(int(r.Seq % uint64(s.cap))))
			if err != nil {
				t.Fatalf("DecodeFlightRecord: %v", err)
			}
			if at.Seq != r.Seq || at.Clock != r.Clock || at.Flags != r.Flags || at.KernelID != r.KernelID {
				t.Fatalf("record %d: seq %d is not the record at slot %d (%+v)", k, r.Seq, r.Seq%uint64(s.cap), at)
			}
		}
	}

	// Every intact record the header's window covers is returned unchanged.
	// A duplicate Seq is the placement invariant's to report, so any one
	// of the records claiming seq may be the intact one.
	got := make(map[uint64][]cudaflightrecorder.DecodedFlightRecord)
	for _, r := range snap.Records {
		got[r.Seq] = append(got[r.Seq], r)
	}
	end := min(w, uint64(len(s.hist)))
	start := max(lo, uint64(len(s.hist))-min(uint64(len(s.hist)), uint64(s.cap)))
	for seq := start; seq < end; seq++ {
		if s.torn[seq%uint64(s.cap)] {
			continue
		}
		want := s.hist[seq]
		rs := got[seq]
		if len(rs) == 0 {
			t.Fatalf("intact record seq %d (%+v) missing from snapshot", seq, want)
		}
		if !slices.ContainsFunc(rs, func(r cudaflightrecorder.DecodedFlightRecord) bool {
			return r.Clock == want.Clock && r.Flags == want.Flags && r.KernelID == want.KernelID && r.SMID == want.SMID && r.CTAID == want.CTAID
		}) {
			t.Fatalf("seq %d decoded as %+v, want %+v", seq, rs, want)
		}
	}

	checkSpans(t, snap)
	if !s.skip[invConservation] {
		checkConservation(t, snap)
	}
}

// checkSpans asserts that each span pairs an entry with a later exit of the
// same kernel, SM and CTA, and measures the clocks between them.
func checkSpans(t *fuzztape.T, snap *cudaflightrecorder.FlightRingSnapshot) {
	t.Helper()
	bySeq := make(map[uint64]cudaflightrecorder.DecodedFlightRecord)
	dup := make(map[uint64]bool)
	for _, r := range snap.Records {
		if _, ok := bySeq[r.Seq]; ok {
			dup[r.Seq] = true
		}
		bySeq[r.Seq] = r
	}
	for k, sp := range snap.Spans {
		if dup[sp.EntrySeq] || dup[sp.ExitSeq] {
			continue // ambiguous; the placement invariant reports it
		}
		entry, ok1 := bySeq[sp.EntrySeq]
		exit, ok2 := bySeq[sp.ExitSeq]
		if !ok1 || !ok2 {
			t.Fatalf("span %d: entry seq %d or exit seq %d not in snapshot", k, sp.EntrySeq, sp.ExitSeq)
		}
		if entry.Flags&iket.FlightFlagEntry == 0 || exit.Flags&iket.FlightFlagExit == 0 || sp.EntrySeq > sp.ExitSeq {
			t.Fatalf("span %d pairs %s seq %d with %s seq %d", k, entry.Kind, entry.Seq, exit.Kind, exit.Seq)
		}
		if entry.KernelID != exit.KernelID || entry.SMID != exit.SMID || entry.CTAID != exit.CTAID ||
			sp.KernelID != entry.KernelID || sp.SMID != entry.SMID || sp.CTAID != entry.CTAID {
			t.Fatalf("span %d %+v pairs records of different kernels or CTAs: %+v and %+v", k, sp, entry, exit)
		}
		if exit.Clock >= entry.Clock && sp.DurationClocks != exit.Clock-entry.Clock {
			t.Fatalf("span %d: duration %d clocks, want %d", k, sp.DurationClocks, exit.Clock-entry.Clock)
		}
	}
	if len(dup) > 0 {
		return
	}
	if got, want := spanSeqs(snap.Spans), pairSeqs(snap.Records); !slices.Equal(got, want) {
		t.Fatalf("spans pair seqs %v, want %v", got, want)
	}
}

// pairSeqs is the reference pairing: in Seq order, an exit closes the most
// recent open entry of the same kernel, SM and CTA, and a record with both
// flags is a span by itself. It returns [entry, exit] Seq pairs in the order
// the spans close.
func pairSeqs(records []cudaflightrecorder.DecodedFlightRecord) [][2]uint64 {
	type key struct{ kernel, sm, cta uint32 }
	open := make(map[key][]uint64)
	var out [][2]uint64
	for _, r := range records {
		k := key{r.KernelID, r.SMID, r.CTAID}
		entry, exit := r.Flags&iket.FlightFlagEntry != 0, r.Flags&iket.FlightFlagExit != 0
		switch {
		case entry && exit:
			out = append(out, [2]uint64{r.Seq, r.Seq})
		case entry:
			open[k] = append(open[k], r.Seq)
		case exit:
			if n := len(open[k]); n > 0 {
				out = append(out, [2]uint64{open[k][n-1], r.Seq})
				open[k] = open[k][:n-1]
			}
		}
	}
	return out
}

func spanSeqs(spans []cudaflightrecorder.DecodedFlightSpan) [][2]uint64 {
	out := make([][2]uint64, 0, len(spans))
	for _, sp := range spans {
		out = append(out, [2]uint64{sp.EntrySeq, sp.ExitSeq})
	}
	return out
}

// checkConservation asserts that RecordsForRecorder accounts for every
// decoded record exactly once: as an end of a span, or on its own.
func checkConservation(t *fuzztape.T, snap *cudaflightrecorder.FlightRingSnapshot) {
	t.Helper()
	seen := make(map[uint64]int)
	for _, r := range snap.RecordsForRecorder() {
		if v, ok := r.Labels["seq"]; ok {
			seq, err := strconv.ParseUint(v, 10, 64)
			if err != nil {
				t.Fatalf("record label seq=%q: %v", v, err)
			}
			seen[seq]++
			continue
		}
		entry, err1 := strconv.ParseUint(r.Labels["entry_seq"], 10, 64)
		exit, err2 := strconv.ParseUint(r.Labels["exit_seq"], 10, 64)
		if err1 != nil || err2 != nil {
			t.Fatalf("span record without seq labels: %v", r.Labels)
		}
		seen[entry]++
		if exit != entry {
			seen[exit]++
		}
	}
	for _, r := range snap.Records {
		if n := seen[r.Seq]; n != 1 {
			t.Fatalf("record seq %d (%s) appears %d times in RecordsForRecorder, want 1", r.Seq, r.Kind, n)
		}
		delete(seen, r.Seq)
	}
	for seq := range seen {
		t.Fatalf("RecordsForRecorder reports seq %d, which the snapshot does not hold", seq)
	}
}

func ringMachine(skip map[string]bool) fuzztape.Machine[*ringSim] {
	return fuzztape.Machine[*ringSim]{
		Name: "FuzzFlightRingMachine",
		Init: func(t *fuzztape.T) *ringSim { return newRingSim(t, skip) },
		Ops: []fuzztape.Op[*ringSim]{
			{Name: "append", Weight: 6, Apply: func(t *fuzztape.T, s *ringSim) { s.append(t) }},
			{Name: "scribble", Apply: func(t *fuzztape.T, s *ringSim) { s.scribble(t) }},
			{Name: "misplace", When: func(s *ringSim) bool { return s.cap > 1 }, Apply: func(t *fuzztape.T, s *ringSim) { s.misplace(t) }},
			{Name: "torn-header", Apply: func(t *fuzztape.T, s *ringSim) {
				lag := t.IntN(2*int(s.cap)+1) - int(s.cap)
				data, w := s.snapshot(lag)
				t.Logf("torn-header lag=%d writeIdx=%d", lag, w)
				s.check(t, data, w)
			}},
		},
		Check: func(t *fuzztape.T, s *ringSim) {
			data, w := s.snapshot(0)
			s.check(t, data, w)
		},
	}
}

func FuzzFlightRingMachine(f *testing.F) { ringMachine(ringKnownBugs).Fuzz(f) }
func TestFlightRingMachine(t *testing.T) { ringMachine(ringKnownBugs).Run(t, 2000) }

// TestFlightRingMachineCalibration shows that each invariant the decoder
// does not yet satisfy is one the machine catches: with it enabled, a
// bounded search of fixed-seed inputs fails.
func TestFlightRingMachineCalibration(t *testing.T) {
	for inv := range ringKnownBugs {
		t.Run(inv, func(t *testing.T) {
			skip := map[string]bool{}
			for k := range ringKnownBugs {
				skip[k] = k != inv
			}
			m := ringMachine(skip)
			m.Name = ""
			if f := firstFailure(m, 20000); f == nil {
				t.Fatalf("machine with %s enabled passed 20000 inputs; it no longer catches the bug", inv)
			} else {
				t.Logf("%s caught: %s", inv, f.Message)
			}
		})
	}
}

// firstFailure execs up to n inputs from a fixed seed and returns the
// first failure.
func firstFailure[S any](m fuzztape.Machine[S], n int) *fuzztape.Failure {
	r := rand.New(rand.NewPCG(1, 2))
	for range n {
		data := make([]byte, 16+r.IntN(240))
		for i := range data {
			data[i] = byte(r.Uint32())
		}
		if res := m.Exec(data); res.Failure != nil {
			return res.Failure
		}
	}
	return nil
}
