package iket

import (
	"fmt"
	"strconv"

	ikettrace "github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

// FlightRingDecodeOptions configures how raw binary [ikettrace.FlightRing] buffers
// are decoded into [FlightRingSnapshot] values.
type FlightRingDecodeOptions struct {
	// KernelNames maps numeric KernelID values to symbol names. When a
	// KernelID is absent, KernelName defaults to "kernel_<id>".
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
type FlightRingSnapshot struct {
	Header      ikettrace.FlightRingHeader `json:"header"`
	Config      ikettrace.FlightConfig     `json:"config"`
	Records     []DecodedFlightRecord      `json:"records"`
	Spans       []DecodedFlightSpan        `json:"spans"`
	Overwritten uint64                     `json:"overwritten"`
}

// DecodeFlightRingSnapshot decodes a binary [ikettrace.FlightRing] buffer produced
// by device instrumentation or [ikettrace.FlightRing.Encode] into a
// [FlightRingSnapshot].
func DecodeFlightRingSnapshot(data []byte, opts FlightRingDecodeOptions) (*FlightRingSnapshot, error) {
	ring, err := ikettrace.DecodeFlightRing(data)
	if err != nil {
		return nil, fmt.Errorf("cudaflightrecorder: decode flight ring: %w", err)
	}
	return DecodeFlightRing(ring, opts)
}

// DecodeFlightRing converts an already-parsed [ikettrace.FlightRing] into a
// [FlightRingSnapshot].
func DecodeFlightRing(ring *ikettrace.FlightRing, opts FlightRingDecodeOptions) (*FlightRingSnapshot, error) {
	if ring == nil {
		return nil, fmt.Errorf("cudaflightrecorder: nil flight ring")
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

// RecordsForRecorder converts paired spans in s into [Record] entries suitable
// for pushing into a [Recorder]. Unpaired entry or marker records are emitted
// with zero duration.
func (s *FlightRingSnapshot) RecordsForRecorder() []Record {
	if s == nil {
		return nil
	}
	if len(s.Spans) > 0 {
		out := make([]Record, 0, len(s.Spans))
		for _, sp := range s.Spans {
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
		return out
	}
	out := make([]Record, 0, len(s.Records))
	for _, r := range s.Records {
		out = append(out, Record{
			TimestampNs: r.TimestampNs,
			KernelName:  r.KernelName,
			Labels: map[string]string{
				"source":    "iket_flight_ring",
				"kernel_id": strconv.FormatUint(uint64(r.KernelID), 10),
				"smid":      strconv.FormatUint(uint64(r.SMID), 10),
				"ctaid":     strconv.FormatUint(uint64(r.CTAID), 10),
				"seq":       strconv.FormatUint(r.Seq, 10),
				"kind":      r.Kind,
			},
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
