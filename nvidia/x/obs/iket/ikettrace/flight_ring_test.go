package ikettrace

import (
	"bytes"
	"encoding/binary"
	"errors"
	"slices"
	"testing"
)

func TestFlightRingABIConstants(t *testing.T) {
	if FlightCfgSymbol != "__iket_flight_cfg" {
		t.Fatalf("FlightCfgSymbol = %q, want __iket_flight_cfg", FlightCfgSymbol)
	}
	if FlightCfgSize != 16 {
		t.Fatalf("FlightCfgSize = %d, want 16", FlightCfgSize)
	}
	if FlightRingHeaderSize != 64 {
		t.Fatalf("FlightRingHeaderSize = %d, want 64", FlightRingHeaderSize)
	}
	if FlightRecordSize != 32 {
		t.Fatalf("FlightRecordSize = %d, want 32", FlightRecordSize)
	}
	if FlightRingWriteIdxOffset != 8 {
		t.Fatalf("FlightRingWriteIdxOffset = %d, want 8", FlightRingWriteIdxOffset)
	}
	if FlightRingCapacityOffset != 16 {
		t.Fatalf("FlightRingCapacityOffset = %d, want 16", FlightRingCapacityOffset)
	}
}

func TestFlightRingHeaderRoundTrip(t *testing.T) {
	cfg := FlightConfig{
		RingPtr: 0x00007fff12345678,
		Mode:    FlightModeEntryExit,
		Mask:    0xdeadbeef,
	}
	want := NewFlightRingHeader(1024, cfg)
	want.WriteIdx = 42
	want.Dropped = 3

	raw, err := want.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary: %v", err)
	}
	if len(raw) != FlightRingHeaderSize {
		t.Fatalf("MarshalBinary len = %d, want %d", len(raw), FlightRingHeaderSize)
	}

	// Verify exact ABI field offsets.
	if got := binary.LittleEndian.Uint32(raw[0:4]); got != FlightRingMagic {
		t.Errorf("offset 0 magic = 0x%08x, want 0x%08x", got, FlightRingMagic)
	}
	if got := binary.LittleEndian.Uint32(raw[4:8]); got != FlightRingVersion {
		t.Errorf("offset 4 version = %d, want %d", got, FlightRingVersion)
	}
	if got := binary.LittleEndian.Uint64(raw[FlightRingWriteIdxOffset : FlightRingWriteIdxOffset+8]); got != 42 {
		t.Errorf("offset %d write_idx = %d, want 42", FlightRingWriteIdxOffset, got)
	}
	if got := binary.LittleEndian.Uint32(raw[FlightRingCapacityOffset : FlightRingCapacityOffset+4]); got != 1024 {
		t.Errorf("offset %d capacity = %d, want 1024", FlightRingCapacityOffset, got)
	}

	var got FlightRingHeader
	if err := got.UnmarshalBinary(raw); err != nil {
		t.Fatalf("UnmarshalBinary: %v", err)
	}
	if got != want {
		t.Fatalf("header round-trip = %+v, want %+v", got, want)
	}
	if got.Config() != cfg {
		t.Fatalf("header.Config() = %+v, want %+v", got.Config(), cfg)
	}

	// Verify ParseFlightConfig round-trip on cfg.Bytes().
	parsedCfg, err := ParseFlightConfig(cfg.Bytes())
	if err != nil {
		t.Fatalf("ParseFlightConfig: %v", err)
	}
	if parsedCfg != cfg {
		t.Fatalf("ParseFlightConfig = %+v, want %+v", parsedCfg, cfg)
	}

	// Verify WithConfig updates only config fields.
	newCfg := FlightConfig{RingPtr: 0xfeedface00001000, Mode: FlightModeFull, Mask: 0x00ff}
	updated := got.WithConfig(newCfg)
	if updated.Config() != newCfg {
		t.Fatalf("WithConfig().Config() = %+v, want %+v", updated.Config(), newCfg)
	}
	if updated.WriteIdx != got.WriteIdx || updated.Capacity != got.Capacity {
		t.Fatalf("WithConfig altered ring metadata: %+v vs %+v", updated, got)
	}
}

func TestFlightRingHeaderValidationErrors(t *testing.T) {
	base := NewFlightRingHeader(64, FlightConfig{Mode: FlightModeFull})

	tests := []struct {
		name    string
		mutate  func(*FlightRingHeader)
		wantErr error
	}{
		{
			name:    "bad magic",
			mutate:  func(h *FlightRingHeader) { h.Magic = 0x12345678 },
			wantErr: ErrFlightRingInvalidMagic,
		},
		{
			name:    "unsupported version",
			mutate:  func(h *FlightRingHeader) { h.Version = 99 },
			wantErr: ErrFlightRingUnsupportedVersion,
		},
		{
			name:    "zero capacity",
			mutate:  func(h *FlightRingHeader) { h.Capacity = 0; h.Flags &^= FlightRingFlagPowerOfTwo },
			wantErr: ErrFlightRingInvalidLayout,
		},
		{
			name:    "wrong slot size",
			mutate:  func(h *FlightRingHeader) { h.SlotSize = 24 },
			wantErr: ErrFlightRingInvalidLayout,
		},
		{
			name:    "invalid mode",
			mutate:  func(h *FlightRingHeader) { h.Mode = 3 },
			wantErr: ErrFlightRingInvalidLayout,
		},
		{
			name:    "unknown flags",
			mutate:  func(h *FlightRingHeader) { h.Flags |= 1 << 30 },
			wantErr: ErrFlightRingInvalidLayout,
		},
		{
			name:    "power of two flag mismatch",
			mutate:  func(h *FlightRingHeader) { h.Capacity = 12; h.Flags |= FlightRingFlagPowerOfTwo },
			wantErr: ErrFlightRingInvalidLayout,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			h := base
			tc.mutate(&h)
			if err := h.Validate(); !errors.Is(err, tc.wantErr) {
				t.Fatalf("Validate() = %v, want %v", err, tc.wantErr)
			}
			if _, err := h.MarshalBinary(); !errors.Is(err, tc.wantErr) {
				t.Fatalf("MarshalBinary() = %v, want %v", err, tc.wantErr)
			}
		})
	}

	if _, err := DecodeFlightRingHeader(make([]byte, FlightRingHeaderSize-1)); !errors.Is(err, ErrFlightRingShortBuffer) {
		t.Fatalf("short DecodeFlightRingHeader = %v, want %v", err, ErrFlightRingShortBuffer)
	}
	if err := (*FlightRingHeader)(nil).UnmarshalBinary(make([]byte, FlightRingHeaderSize)); !errors.Is(err, ErrFlightRingInvalidLayout) {
		t.Fatalf("nil UnmarshalBinary = %v, want %v", err, ErrFlightRingInvalidLayout)
	}
}

func TestFlightRecordRoundTrip(t *testing.T) {
	want := FlightRecord{
		Clock:    0x0000123456789abc,
		KernelID: 7,
		Flags:    FlightFlagEntry | FlightFlagOverflow,
		SMID:     15,
		CTAID:    128,
		Seq:      99,
	}
	if !want.IsEntry() || want.IsExit() {
		t.Fatalf("entry/exit predicates mismatch: isEntry=%v isExit=%v", want.IsEntry(), want.IsExit())
	}

	raw, err := want.MarshalBinary()
	if err != nil {
		t.Fatalf("MarshalBinary: %v", err)
	}
	if len(raw) != FlightRecordSize {
		t.Fatalf("MarshalBinary len = %d, want %d", len(raw), FlightRecordSize)
	}

	var got FlightRecord
	if err := got.UnmarshalBinary(raw); err != nil {
		t.Fatalf("UnmarshalBinary: %v", err)
	}
	if got != want {
		t.Fatalf("record round-trip = %+v, want %+v", got, want)
	}

	if _, err := DecodeFlightRecord(make([]byte, FlightRecordSize-1)); !errors.Is(err, ErrFlightRingShortBuffer) {
		t.Fatalf("short DecodeFlightRecord = %v, want %v", err, ErrFlightRingShortBuffer)
	}
}

func TestFlightRingEncodeDecodeAndWrap(t *testing.T) {
	cfg := FlightConfig{
		RingPtr: 0x10000000,
		Mode:    FlightModeEntryExit,
		Mask:    0xffffffff,
	}
	ring, err := NewFlightRing(4, cfg)
	if err != nil {
		t.Fatalf("NewFlightRing: %v", err)
	}

	// Append 6 records into a 4-slot ring; slots 0..1 are overwritten by seq 4..5.
	for i := uint64(0); i < 6; i++ {
		flags := FlightFlagEntry
		if i%2 == 1 {
			flags = FlightFlagExit
		}
		seq := ring.Append(FlightRecord{
			Clock:    1000 + i*100,
			KernelID: 10,
			Flags:    flags,
			SMID:     uint32(i % 2),
			CTAID:    uint32(i / 2),
		})
		if seq != i {
			t.Fatalf("Append seq = %d, want %d", seq, i)
		}
	}

	enc1, err := ring.Encode()
	if err != nil {
		t.Fatalf("Encode: %v", err)
	}
	enc2, err := ring.Encode()
	if err != nil {
		t.Fatalf("Encode second pass: %v", err)
	}
	if !bytes.Equal(enc1, enc2) {
		t.Fatal("Encode is not deterministic")
	}

	decoded, err := DecodeFlightRing(enc1)
	if err != nil {
		t.Fatalf("DecodeFlightRing: %v", err)
	}
	if decoded.Header != ring.Header {
		t.Fatalf("decoded Header = %+v, want %+v", decoded.Header, ring.Header)
	}
	if decoded.Header.Dropped != 2 {
		t.Fatalf("decoded Dropped = %d, want 2", decoded.Header.Dropped)
	}

	ordered := decoded.OrderedRecords()
	if len(ordered) != 4 {
		t.Fatalf("OrderedRecords len = %d, want 4", len(ordered))
	}
	for i, rec := range ordered {
		wantSeq := uint64(i + 2)
		if rec.Seq != wantSeq {
			t.Errorf("ordered[%d].Seq = %d, want %d", i, rec.Seq, wantSeq)
		}
		if rec.Clock != 1000+wantSeq*100 {
			t.Errorf("ordered[%d].Clock = %d, want %d", i, rec.Clock, 1000+wantSeq*100)
		}
	}

	// Truncated ring buffer must fail with ErrFlightRingShortBuffer.
	if _, err := DecodeFlightRing(enc1[:len(enc1)-1]); !errors.Is(err, ErrFlightRingShortBuffer) {
		t.Fatalf("truncated DecodeFlightRing = %v, want %v", err, ErrFlightRingShortBuffer)
	}
}

// A torn snapshot or a crashing kernel can leave a slot holding a record
// that belongs elsewhere. OrderedRecords must return each Seq once, from the
// slot its writer stored it in.
func TestFlightRingOrderedRecordsTornSlots(t *testing.T) {
	rec := func(seq uint64) FlightRecord {
		return FlightRecord{Clock: 100 + seq, KernelID: 1, Flags: FlightFlagEntry, Seq: seq}
	}
	tests := []struct {
		name  string
		slots []FlightRecord // capacity 4
		write uint64
		want  []uint64
	}{
		{"intact", []FlightRecord{rec(0), rec(1), rec(2), {}}, 3, []uint64{0, 1, 2}},
		{"wrapped", []FlightRecord{rec(4), rec(5), rec(2), rec(3)}, 6, []uint64{2, 3, 4, 5}},
		{"copied slot", []FlightRecord{rec(0), rec(1), rec(1), {}}, 3, []uint64{0, 1}},
		{"misplaced seq", []FlightRecord{rec(0), rec(2), {}, {}}, 3, []uint64{0}},
		{"scribbled seq", []FlightRecord{rec(0), rec(1), rec(6), rec(3)}, 4, []uint64{0, 1, 3}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ring, err := NewFlightRing(4, FlightConfig{Mode: FlightModeEntryExit})
			if err != nil {
				t.Fatal(err)
			}
			copy(ring.Slots, tt.slots)
			ring.Header.WriteIdx = tt.write
			var got []uint64
			for _, r := range ring.OrderedRecords() {
				got = append(got, r.Seq)
			}
			if !slices.Equal(got, tt.want) {
				t.Errorf("OrderedRecords seqs = %v, want %v", got, tt.want)
			}
		})
	}
}
