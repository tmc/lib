package iket_test

import (
	"encoding/binary"
	"encoding/json"
	"slices"
	"strings"
	"testing"

	cudasass "github.com/tmc/lib/nvidia/x/isa/sass"
	cudaflightrecorder "github.com/tmc/lib/nvidia/x/obs/iket"
)

// caveEvent is one event as the flight cave stores it.
type caveEvent struct {
	clock uint32
	exit  bool
	ctaid uint32
}

// caveRing returns a ring buffer as a cave v0 kernel leaves it after
// writeIdx events, of which events holds the first capacity. Bytes the
// cave never writes are filled with junk.
func caveRing(capacity, writeIdx uint32, events []caveEvent) []byte {
	b := make([]byte, cudaflightrecorder.FlightRingHeaderSize+int(capacity)*cudaflightrecorder.FlightRecordSize)
	for i := range b {
		b[i] = 0xa5
	}
	binary.LittleEndian.PutUint32(b[8:], writeIdx)
	binary.LittleEndian.PutUint32(b[16:], capacity)
	for i, e := range events {
		slot := b[cudaflightrecorder.FlightRingHeaderSize+i*cudaflightrecorder.FlightRecordSize:]
		binary.LittleEndian.PutUint32(slot[0:], e.clock)
		var flags uint32
		if e.exit {
			flags = 1
		}
		binary.LittleEndian.PutUint32(slot[12:], flags)
		binary.LittleEndian.PutUint32(slot[20:], e.ctaid)
	}
	return b
}

func TestFlightRingDecodeCaveV0(t *testing.T) {
	cave := cudaflightrecorder.FlightRingDecodeOptions{
		Layout:      cudaflightrecorder.FlightLayoutCaveV0,
		KernelNames: map[uint32]string{0: "gemm"},
	}
	events := []caveEvent{{100, false, 0}, {110, false, 1}, {150, true, 1}, {160, true, 0}}
	type rec struct {
		seq   uint64
		clock uint64
		kind  string
		ctaid uint32
	}
	tests := []struct {
		name       string
		capacity   uint32
		writeIdx   uint32
		events     []caveEvent
		want       []rec
		overflowed uint64
		truncation string
	}{
		{"empty", 4, 0, nil, nil, 0, ""},
		{"partial", 8, 4, events, []rec{{0, 100, "entry", 0}, {1, 110, "entry", 1}, {2, 150, "exit", 1}, {3, 160, "exit", 0}}, 0, ""},
		{"full", 4, 4, events, []rec{{0, 100, "entry", 0}, {1, 110, "entry", 1}, {2, 150, "exit", 1}, {3, 160, "exit", 0}}, 0, ""},
		{"overflowed", 2, 9, events[:2], []rec{{0, 100, "entry", 0}, {1, 110, "entry", 1}}, 7, "overflowed: 9 events > capacity 2, 7 records lost"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			snap, err := cudaflightrecorder.DecodeFlightRingSnapshot(caveRing(tt.capacity, tt.writeIdx, tt.events), cave)
			if err != nil {
				t.Fatal(err)
			}
			var got []rec
			for _, r := range snap.Records {
				if r.KernelName != "gemm" {
					t.Errorf("record %d: KernelName = %q, want gemm", r.Seq, r.KernelName)
				}
				got = append(got, rec{r.Seq, r.Clock, r.Kind, r.CTAID})
			}
			if !slices.Equal(got, tt.want) {
				t.Errorf("records = %v, want %v", got, tt.want)
			}
			if len(snap.Spans) != 0 {
				t.Errorf("spans = %v, want none: cave v0 records carry no thread identity", snap.Spans)
			}
			if snap.Overflowed != tt.overflowed || snap.Overwritten != 0 {
				t.Errorf("Overflowed, Overwritten = %d, %d, want %d, 0", snap.Overflowed, snap.Overwritten, tt.overflowed)
			}
			if got := snap.Truncation(); got != tt.truncation {
				t.Errorf("Truncation() = %q, want %q", got, tt.truncation)
			}
			recs := snap.RecordsForRecorder()
			if len(recs) != len(tt.want) {
				t.Fatalf("RecordsForRecorder returned %d records, want %d", len(recs), len(tt.want))
			}
			for _, r := range recs {
				if _, ok := r.Labels["smid"]; ok {
					t.Errorf("record labels %v claim an SM the cave did not record", r.Labels)
				}
			}
		})
	}
}

// A cave v0 snapshot must survive the JSON a bundle stores it as.
func TestFlightRingCaveV0SnapshotJSON(t *testing.T) {
	snap, err := cudaflightrecorder.DecodeFlightRingSnapshot(caveRing(2, 3, []caveEvent{{100, false, 1}, {150, true, 1}}),
		cudaflightrecorder.FlightRingDecodeOptions{Layout: cudaflightrecorder.FlightLayoutCaveV0})
	if err != nil {
		t.Fatal(err)
	}
	data, err := json.Marshal(snap)
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(string(data), `"layout":"cave_v0"`) || !strings.Contains(string(data), `"overflowed":1`) {
		t.Errorf("snapshot JSON %s lacks layout or overflowed", data)
	}
	var back cudaflightrecorder.FlightRingSnapshot
	if err := json.Unmarshal(data, &back); err != nil {
		t.Fatal(err)
	}
	if back.Layout != cudaflightrecorder.FlightLayoutCaveV0 || back.Overflowed != 1 || len(back.Records) != 2 {
		t.Errorf("round trip: layout %v, overflowed %d, %d records", back.Layout, back.Overflowed, len(back.Records))
	}
	var l cudaflightrecorder.FlightLayout
	if err := json.Unmarshal([]byte(`"cave_v9"`), &l); err == nil {
		t.Error("unmarshaled unknown layout cave_v9")
	}
}

func TestFlightRingDecodeCaveV0Errors(t *testing.T) {
	cave := cudaflightrecorder.FlightRingDecodeOptions{Layout: cudaflightrecorder.FlightLayoutCaveV0}
	tests := []struct {
		name string
		data []byte
		opts cudaflightrecorder.FlightRingDecodeOptions
		want string
	}{
		{"short header", make([]byte, 63), cave, "header needs 64 bytes"},
		{"zero capacity", caveRing(0, 0, nil), cave, "zero capacity"},
		{"short slots", caveRing(4, 3, nil)[:64+2*32], cave, "3 records needs 160 bytes"},
		{"host layout", caveRing(4, 3, nil), cudaflightrecorder.FlightRingDecodeOptions{}, "magic"},
		{"unknown layout", caveRing(4, 3, nil), cudaflightrecorder.FlightRingDecodeOptions{Layout: 9}, "unknown flight ring layout"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := cudaflightrecorder.DecodeFlightRingSnapshot(tt.data, tt.opts)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Errorf("DecodeFlightRingSnapshot = %v, want error containing %q", err, tt.want)
			}
		})
	}
	if _, err := cudaflightrecorder.DecodeFlightRing(nil, cave); err == nil {
		t.Error("DecodeFlightRing(nil, cave v0) succeeded")
	}
}

// TestFlightCaveV0MatchesAssembler ties FlightLayoutCaveV0 to the code the
// flight cave assembler emits, so that the two cannot drift apart: it finds
// the cave's header loads and atomic and its event stores, places a value
// at each store's offset as the device would, and requires the decoder to
// read it back as the field the cave stored.
func TestFlightCaveV0MatchesAssembler(t *testing.T) {
	nop := make([]byte, 16)
	binary.LittleEndian.PutUint64(nop[0:8], 0x0000000000007918)
	binary.LittleEndian.PutUint64(nop[8:16], 0x000fc00000000000)
	exit := make([]byte, 16)
	binary.LittleEndian.PutUint64(exit[0:8], 0x000000000000794d)
	binary.LittleEndian.PutUint64(exit[8:16], 0x000fea0003800000)
	cave, err := cudasass.AssembleFlightCave(0x200, nop, exit)
	if err != nil {
		t.Fatal(err)
	}

	// Learn the opcode, offset, width and register fields from the
	// encoders, rather than from tables of their own.
	must := func(e cudasass.Encoding, err error) cudasass.Encoding {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
		return e
	}
	var c cudasass.ControlCode
	stg32 := must(cudasass.EncodeSTG(16, 13, 0x54, 32, 4, "", c))
	stg64 := must(cudasass.EncodeSTG(16, 13, 0x54, 64, 4, "", c))
	ldg32 := must(cudasass.EncodeLDG(8, 10, 0x10, 32, 4, "", c))
	atom32 := must(cudasass.EncodeATOMGAdd(12, 8, 15, 0, 32, 4, "", c))
	clk := must(cudasass.EncodeCS2RClockLo(13, "", c))
	opcode := func(e cudasass.Encoding) uint64 { return e.Lo & 0xfff }
	offset := func(e cudasass.Encoding) int32 { return int32(int64(e.Lo) >> 40) }
	srcB := func(e cudasass.Encoding) uint8 { return uint8(e.Lo >> 32) }
	dest := func(e cudasass.Encoding) uint8 { return uint8(e.Lo >> 16) }
	widthMask := stg32.Hi ^ stg64.Hi
	is32 := func(e, ref cudasass.Encoding) bool { return e.Hi&widthMask == ref.Hi&widthMask }
	if offset(stg32) != 0x54 || srcB(stg32) != 13 || dest(clk) != 13 || offset(ldg32) != 0x10 || widthMask == 0 {
		t.Fatalf("encoder field layout changed: STG offset %#x source R%d, CS2R dest R%d, LDG offset %#x, width mask %#x",
			offset(stg32), srcB(stg32), dest(clk), offset(ldg32), widthMask)
	}
	const rz = 255

	// Classify each probe's stores by the register they store: the
	// CS2R SR_CLOCKLO destination is the clock, RZ (entry) or the other
	// register at the same offset (exit) is the flags, and the third is
	// SR_CTAID.X.
	type fields struct{ clock, flags, ctaid int32 }
	scan := func(start, end uint64, exit bool, flagsOff int32) fields {
		t.Helper()
		var clockReg uint8
		var capLoads, atomics int
		type store struct {
			off int32
			reg uint8
		}
		var stores []store
		for off := start; off < end; off += 16 {
			e := cudasass.Encoding{
				Lo: binary.LittleEndian.Uint64(cave.Code[off:]),
				Hi: binary.LittleEndian.Uint64(cave.Code[off+8:]),
			}
			switch opcode(e) {
			case opcode(clk):
				clockReg = dest(e)
			case opcode(ldg32):
				if offset(e) == 0x10 && is32(e, ldg32) {
					capLoads++
				}
			case opcode(atom32):
				if is32(e, atom32) {
					atomics++
				}
			case opcode(stg32):
				if !is32(e, stg32) {
					t.Errorf("store at %#x is not 32 bits wide", off)
				}
				stores = append(stores, store{offset(e) - cudaflightrecorder.FlightRingHeaderSize, srcB(e)})
			}
		}
		// The cave adds 1 at RingPtr + 1*8 with a 32-bit atomic, then loads
		// the uint32 Capacity at RingPtr+16.
		if capLoads != 1 || atomics != 1 {
			t.Fatalf("%d 32-bit Capacity loads at +0x10 and %d 32-bit atomics, want 1 and 1", capLoads, atomics)
		}
		if len(stores) != 3 {
			t.Fatalf("%d stores, want 3 (clock, flags, ctaid): %v", len(stores), stores)
		}
		f := fields{-1, -1, -1}
		for _, s := range stores {
			switch {
			case s.reg == clockReg:
				f.clock = s.off
			case !exit && s.reg == rz, exit && s.off == flagsOff && s.reg != rz:
				f.flags = s.off
			default:
				f.ctaid = s.off
			}
		}
		if f.clock < 0 || f.flags < 0 || f.ctaid < 0 {
			t.Fatalf("stores %v (clock register R%d): fields %+v", stores, clockReg, f)
		}
		return f
	}
	entry := scan(cave.EntryOffset, cave.ExitOffset, false, -1)
	exitF := scan(cave.ExitOffset, uint64(len(cave.Code)), true, entry.flags)
	if entry != exitF {
		t.Fatalf("entry stores fields at %+v, exit at %+v", entry, exitF)
	}

	// Store one entry and one exit event as the device would, the exit's
	// flags register holding 1 (UMOV UR6, 0x1; MOV), and decode them.
	ring := caveRing(4, 2, nil)
	put := func(slot int, field int32, v uint32) {
		binary.LittleEndian.PutUint32(ring[cudaflightrecorder.FlightRingHeaderSize+slot*cudaflightrecorder.FlightRecordSize+int(field):], v)
	}
	put(0, entry.clock, 0x8badf00d)
	put(0, entry.flags, 0)
	put(0, entry.ctaid, 0x2a)
	put(1, entry.clock, 0x8badf0ff)
	put(1, entry.flags, 1)
	put(1, entry.ctaid, 0x2b)
	snap, err := cudaflightrecorder.DecodeFlightRingSnapshot(ring, cudaflightrecorder.FlightRingDecodeOptions{Layout: cudaflightrecorder.FlightLayoutCaveV0})
	if err != nil {
		t.Fatal(err)
	}
	type rec struct {
		clock uint64
		kind  string
		ctaid uint32
	}
	var got []rec
	for _, r := range snap.Records {
		got = append(got, rec{r.Clock, r.Kind, r.CTAID})
	}
	want := []rec{{0x8badf00d, "entry", 0x2a}, {0x8badf0ff, "exit", 0x2b}}
	if !slices.Equal(got, want) {
		t.Errorf("cave stores at %+v decode as %v, want %v", entry, got, want)
	}
}
