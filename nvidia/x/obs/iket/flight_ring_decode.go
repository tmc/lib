package iket

import (
	"encoding/binary"
	"fmt"
	"strconv"

	ikettrace "github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

// A FlightLayout names the byte layout of a flight ring buffer. The decoder
// never infers it: the caller says which writer produced the ring.
type FlightLayout uint8

const (
	// FlightLayoutHost is the layout [ikettrace.FlightRing.Append] and
	// [ikettrace.FlightRing.Encode] write: a validated header, and records
	// that carry their own Seq and wrap at Capacity.
	FlightLayoutHost FlightLayout = iota

	// FlightLayoutCaveV0 is the layout the sm_121a flight cave writes
	// (cudasass.AssembleFlightCave). The device reads Capacity, a uint32 at
	// header offset 16, increments the uint32 at offset 8 (the low half of
	// WriteIdx) once per event, and writes no other header field. Event idx
	// goes to the slot at 64 + 32*idx, of which the cave stores only:
	//
	//	+0   uint32  SR_CLOCKLO
	//	+12  uint32  0 for entry, 1 for exit
	//	+20  uint32  SR_CTAID.X
	//
	// Once idx reaches Capacity it stores nothing, so the ring holds the
	// first Capacity events and never wraps. The records carry no Seq and no
	// kernel, SM or thread identity: the decoder numbers them by slot, and
	// pairs no spans. A slot an event has claimed but not yet stored, in a
	// snapshot taken while the kernel runs, reads as an entry at clock 0.
	FlightLayoutCaveV0
)

func (l FlightLayout) String() string {
	switch l {
	case FlightLayoutHost:
		return "host"
	case FlightLayoutCaveV0:
		return "cave_v0"
	}
	return "FlightLayout(" + strconv.Itoa(int(l)) + ")"
}

// MarshalText returns the layout's name.
func (l FlightLayout) MarshalText() ([]byte, error) { return []byte(l.String()), nil }

// UnmarshalText sets l to the layout named by text.
func (l *FlightLayout) UnmarshalText(text []byte) error {
	for _, v := range []FlightLayout{FlightLayoutHost, FlightLayoutCaveV0} {
		if string(text) == v.String() {
			*l = v
			return nil
		}
	}
	return fmt.Errorf("cudaflightrecorder: unknown flight ring layout %q", text)
}

// FlightRingDecodeOptions configures how raw binary [ikettrace.FlightRing] buffers
// are decoded into [FlightRingSnapshot] values.
type FlightRingDecodeOptions struct {
	// Layout is the layout the ring was written in. The zero value is
	// [FlightLayoutHost].
	Layout FlightLayout

	// KernelNames maps numeric KernelID values to symbol names. When a
	// KernelID is absent, KernelName defaults to "kernel_<id>". A
	// [FlightLayoutCaveV0] ring records no KernelID, so its records take
	// the name of KernelID 0.
	KernelNames map[uint32]string

	// ClockToNs converts a device clock reading into host-calibrated
	// nanoseconds. When nil, the raw clock value is cast to int64.
	ClockToNs func(clock uint64) int64
}

// DecodedFlightRecord is a host-decoded [ikettrace.FlightRecord] with resolved
// kernel name, nanosecond timestamp, and event kind.
type DecodedFlightRecord struct {
	Seq         uint64 `json:"seq"`
	Clock       uint64 `json:"clock"`
	TimestampNs int64  `json:"timestamp_ns"`
	KernelID    uint32 `json:"kernel_id"`
	KernelName  string `json:"kernel_name"`
	SMID        uint32 `json:"smid"`
	CTAID       uint32 `json:"ctaid"`
	Flags       uint32 `json:"flags"`
	Kind        string `json:"kind"`
}

// DecodedFlightSpan pairs matching entry and exit [DecodedFlightRecord] events
// for the same (KernelID, SMID, CTAID) tuple.
type DecodedFlightSpan struct {
	KernelID       uint32 `json:"kernel_id"`
	KernelName     string `json:"kernel_name"`
	SMID           uint32 `json:"smid"`
	CTAID          uint32 `json:"ctaid"`
	EntryClock     uint64 `json:"entry_clock"`
	ExitClock      uint64 `json:"exit_clock"`
	DurationClocks uint64 `json:"duration_clocks"`
	EntryNs        int64  `json:"entry_ns"`
	ExitNs         int64  `json:"exit_ns"`
	DurationNs     uint64 `json:"duration_ns"`
	EntrySeq       uint64 `json:"entry_seq"`
	ExitSeq        uint64 `json:"exit_seq"`
}

// FlightRingSnapshot holds the decoded header, __iket_flight_cfg mirror,
// ordered slot records, and paired entry/exit spans from a binary flight ring.
//
// Overwritten counts the records a host-layout ring wrapped over. A
// [FlightLayoutCaveV0] ring never wraps; Overflowed counts the events its
// writer could not store because the ring was full, WriteIdx - Capacity.
type FlightRingSnapshot struct {
	Layout      FlightLayout               `json:"layout,omitempty"`
	Header      ikettrace.FlightRingHeader `json:"header"`
	Config      ikettrace.FlightConfig     `json:"config"`
	Records     []DecodedFlightRecord      `json:"records"`
	Spans       []DecodedFlightSpan        `json:"spans"`
	Overwritten uint64                     `json:"overwritten"`
	Overflowed  uint64                     `json:"overflowed,omitempty"`
}

// Truncation describes the events s does not hold, or returns "" if it
// holds them all.
func (s *FlightRingSnapshot) Truncation() string {
	switch {
	case s == nil:
		return ""
	case s.Overflowed > 0:
		return fmt.Sprintf("overflowed: %d events > capacity %d, %d records lost", s.Header.WriteIdx, s.Header.Capacity, s.Overflowed)
	case s.Overwritten > 0:
		return fmt.Sprintf("wrapped: %d records overwritten", s.Overwritten)
	}
	return ""
}

// DecodeFlightRingSnapshot decodes a binary [ikettrace.FlightRing] buffer produced
// by device instrumentation or [ikettrace.FlightRing.Encode] into a
// [FlightRingSnapshot].
func DecodeFlightRingSnapshot(data []byte, opts FlightRingDecodeOptions) (*FlightRingSnapshot, error) {
	switch opts.Layout {
	case FlightLayoutHost:
	case FlightLayoutCaveV0:
		return decodeCaveV0(data, opts)
	default:
		return nil, fmt.Errorf("cudaflightrecorder: unknown flight ring layout %v", opts.Layout)
	}
	ring, err := ikettrace.DecodeFlightRing(data)
	if err != nil {
		return nil, fmt.Errorf("cudaflightrecorder: decode flight ring: %w", err)
	}
	return DecodeFlightRing(ring, opts)
}

// DecodeFlightRing converts an already-parsed host-layout
// [ikettrace.FlightRing] into a [FlightRingSnapshot]. Other layouts have no
// parsed form: decode them with [DecodeFlightRingSnapshot].
func DecodeFlightRing(ring *ikettrace.FlightRing, opts FlightRingDecodeOptions) (*FlightRingSnapshot, error) {
	if ring == nil {
		return nil, fmt.Errorf("cudaflightrecorder: nil flight ring")
	}
	if opts.Layout != FlightLayoutHost {
		return nil, fmt.Errorf("cudaflightrecorder: a parsed flight ring has the host layout, not %v", opts.Layout)
	}
	if err := ring.Header.Validate(); err != nil {
		return nil, fmt.Errorf("cudaflightrecorder: validate flight ring header: %w", err)
	}

	clockToNs := opts.ClockToNs
	if clockToNs == nil {
		clockToNs = func(clock uint64) int64 { return int64(clock) }
	}

	raw := ring.OrderedRecords()
	records := make([]DecodedFlightRecord, len(raw))
	for i, r := range raw {
		name := opts.KernelNames[r.KernelID]
		if name == "" {
			name = "kernel_" + strconv.FormatUint(uint64(r.KernelID), 10)
		}
		records[i] = DecodedFlightRecord{
			Seq:         r.Seq,
			Clock:       r.Clock,
			TimestampNs: clockToNs(r.Clock),
			KernelID:    r.KernelID,
			KernelName:  name,
			SMID:        r.SMID,
			CTAID:       r.CTAID,
			Flags:       r.Flags,
			Kind:        flightRecordKind(r.Flags),
		}
	}

	var overwritten uint64
	if ring.Header.WriteIdx > uint64(ring.Header.Capacity) {
		overwritten = ring.Header.WriteIdx - uint64(ring.Header.Capacity)
	}

	return &FlightRingSnapshot{
		Header:      ring.Header,
		Config:      ring.Header.Config(),
		Records:     records,
		Spans:       pairFlightSpans(records),
		Overwritten: overwritten,
	}, nil
}

// decodeCaveV0 decodes a ring in [FlightLayoutCaveV0].
func decodeCaveV0(data []byte, opts FlightRingDecodeOptions) (*FlightRingSnapshot, error) {
	if len(data) < ikettrace.FlightRingHeaderSize {
		return nil, fmt.Errorf("cudaflightrecorder: cave v0 ring header needs %d bytes, got %d", ikettrace.FlightRingHeaderSize, len(data))
	}
	writeIdx := uint64(binary.LittleEndian.Uint32(data[8:]))
	capacity := binary.LittleEndian.Uint32(data[16:])
	if capacity == 0 {
		return nil, fmt.Errorf("cudaflightrecorder: cave v0 ring has zero capacity")
	}
	n := min(writeIdx, uint64(capacity))
	if need := ikettrace.FlightRingHeaderSize + n*ikettrace.FlightRecordSize; uint64(len(data)) < need {
		return nil, fmt.Errorf("cudaflightrecorder: cave v0 ring of %d records needs %d bytes, got %d", n, need, len(data))
	}
	clockToNs := opts.ClockToNs
	if clockToNs == nil {
		clockToNs = func(clock uint64) int64 { return int64(clock) }
	}
	name := opts.KernelNames[0]
	if name == "" {
		name = "kernel_0"
	}
	records := make([]DecodedFlightRecord, n)
	for i := range n {
		slot := data[ikettrace.FlightRingHeaderSize+i*ikettrace.FlightRecordSize:]
		var flags uint32
		switch binary.LittleEndian.Uint32(slot[12:]) {
		case 0:
			flags = ikettrace.FlightFlagEntry
		case 1:
			flags = ikettrace.FlightFlagExit
		}
		clock := uint64(binary.LittleEndian.Uint32(slot[0:]))
		records[i] = DecodedFlightRecord{
			Seq:         i,
			Clock:       clock,
			TimestampNs: clockToNs(clock),
			KernelName:  name,
			CTAID:       binary.LittleEndian.Uint32(slot[20:]),
			Flags:       flags,
			Kind:        flightRecordKind(flags),
		}
	}
	return &FlightRingSnapshot{
		Layout:     FlightLayoutCaveV0,
		Header:     ikettrace.FlightRingHeader{WriteIdx: writeIdx, Capacity: capacity, SlotSize: ikettrace.FlightRecordSize},
		Records:    records,
		Overflowed: writeIdx - n,
	}, nil
}

// RecordsForRecorder converts s into [Record] entries suitable for pushing
// into a [Recorder]: one per paired span, in span order, followed by one
// zero-duration entry for each record no span consumes, in Seq order. Those
// are the entries of kernels that never exited, which a hung or crashed
// kernel leaves, exits whose entry was overwritten, and markers.
func (s *FlightRingSnapshot) RecordsForRecorder() []Record {
	if s == nil {
		return nil
	}
	paired := make(map[uint64]bool, 2*len(s.Spans))
	out := make([]Record, 0, len(s.Records))
	for _, sp := range s.Spans {
		paired[sp.EntrySeq] = true
		paired[sp.ExitSeq] = true
		out = append(out, Record{
			TimestampNs: sp.EntryNs,
			KernelName:  sp.KernelName,
			DurationNs:  sp.DurationNs,
			Labels: map[string]string{
				"source":    "iket_flight_ring",
				"kernel_id": strconv.FormatUint(uint64(sp.KernelID), 10),
				"smid":      strconv.FormatUint(uint64(sp.SMID), 10),
				"ctaid":     strconv.FormatUint(uint64(sp.CTAID), 10),
				"entry_seq": strconv.FormatUint(sp.EntrySeq, 10),
				"exit_seq":  strconv.FormatUint(sp.ExitSeq, 10),
			},
		})
	}
	for _, r := range s.Records {
		if paired[r.Seq] {
			continue
		}
		labels := map[string]string{
			"source": "iket_flight_ring",
			"ctaid":  strconv.FormatUint(uint64(r.CTAID), 10),
			"seq":    strconv.FormatUint(r.Seq, 10),
			"kind":   r.Kind,
		}
		if s.Layout == FlightLayoutHost {
			// A cave v0 record carries neither.
			labels["kernel_id"] = strconv.FormatUint(uint64(r.KernelID), 10)
			labels["smid"] = strconv.FormatUint(uint64(r.SMID), 10)
		}
		out = append(out, Record{
			TimestampNs: r.TimestampNs,
			KernelName:  r.KernelName,
			Labels:      labels,
		})
	}
	return out
}

type flightSpanKey struct {
	kernelID uint32
	smid     uint32
	ctaid    uint32
}

func pairFlightSpans(records []DecodedFlightRecord) []DecodedFlightSpan {
	pending := make(map[flightSpanKey][]DecodedFlightRecord)
	var spans []DecodedFlightSpan
	for _, r := range records {
		key := flightSpanKey{
			kernelID: r.KernelID,
			smid:     r.SMID,
			ctaid:    r.CTAID,
		}
		isEntry := r.Flags&ikettrace.FlightFlagEntry != 0
		isExit := r.Flags&ikettrace.FlightFlagExit != 0
		switch {
		case isEntry && isExit:
			spans = append(spans, DecodedFlightSpan{
				KernelID:   r.KernelID,
				KernelName: r.KernelName,
				SMID:       r.SMID,
				CTAID:      r.CTAID,
				EntryClock: r.Clock,
				ExitClock:  r.Clock,
				EntryNs:    r.TimestampNs,
				ExitNs:     r.TimestampNs,
				EntrySeq:   r.Seq,
				ExitSeq:    r.Seq,
			})
		case isEntry:
			pending[key] = append(pending[key], r)
		case isExit:
			stack := pending[key]
			if len(stack) == 0 {
				continue
			}
			entry := stack[len(stack)-1]
			pending[key] = stack[:len(stack)-1]
			var durClocks uint64
			if r.Clock >= entry.Clock {
				durClocks = r.Clock - entry.Clock
			}
			var durNs uint64
			if r.TimestampNs >= entry.TimestampNs {
				durNs = uint64(r.TimestampNs - entry.TimestampNs)
			}
			spans = append(spans, DecodedFlightSpan{
				KernelID:       r.KernelID,
				KernelName:     entry.KernelName,
				SMID:           r.SMID,
				CTAID:          r.CTAID,
				EntryClock:     entry.Clock,
				ExitClock:      r.Clock,
				DurationClocks: durClocks,
				EntryNs:        entry.TimestampNs,
				ExitNs:         r.TimestampNs,
				DurationNs:     durNs,
				EntrySeq:       entry.Seq,
				ExitSeq:        r.Seq,
			})
		}
	}
	return spans
}

func flightRecordKind(flags uint32) string {
	switch {
	case flags&ikettrace.FlightFlagEntry != 0 && flags&ikettrace.FlightFlagExit != 0:
		return "entry_exit"
	case flags&ikettrace.FlightFlagEntry != 0:
		return "entry"
	case flags&ikettrace.FlightFlagExit != 0:
		return "exit"
	case flags&ikettrace.FlightFlagMark != 0:
		return "mark"
	default:
		return "unknown"
	}
}
