package mega

import (
	"bytes"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"io"
	"reflect"
	"testing"
)

func sampleDescriptor() *Descriptor {
	d := &Descriptor{
		Header: Header{Epoch: 3, StepID: 41, DeadlineNs: 1_000_000, GraphKey: 0xfeedface, Yield: 5, Flags: Eager | Trace},
		Rows: []Row{
			{Token: 128000, Pos: 0, Slot: 2, Seq: 7},
			{Token: 791, Pos: 1, Slot: 2, Seq: 7},
			{Token: 15, Pos: 33, Slot: 0, Seq: 5},
		},
		Outputs: []uint32{1, 2},
	}
	d.SetActive(0, 3)
	d.SetRole(1, StepRoleBackground)
	d.SetRole(65, StepRoleBackground)
	return d
}

func TestRoundTrip(t *testing.T) {
	big := &Descriptor{Rows: make([]Row, MaxRows), Outputs: make([]uint32, MaxOutputs)}
	for i := range big.Rows {
		big.Rows[i] = Row{Token: int32(i), Pos: int32(i), Slot: int32(i % 64), Seq: uint32(i)}
	}
	ranks := &Descriptor{Rows: make([]Row, 3)}
	ranks.SetActive(0, 1)
	ranks.SetActive(70, 1)
	ranks.SetActive(MaxRanks-1, 1)
	roles := &Descriptor{Header: Header{Yield: 1<<32 - 1}}
	for c := range MaxCTAs {
		roles.SetRole(c, StepRoleBackground)
	}
	tests := []struct {
		name string
		d    *Descriptor
	}{
		{"empty", &Descriptor{}},
		{"sample", sampleDescriptor()},
		{"abort", &Descriptor{Header: Header{StepID: 9, Abort: 2}}},
		{"negative deadline", &Descriptor{Header: Header{DeadlineNs: -1}}},
		{"ranks", ranks},
		{"roles", roles},
		{"max", big},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, err := tt.d.MarshalBinary()
			if err != nil {
				t.Fatal(err)
			}
			if len(b) != tt.d.Size() {
				t.Fatalf("encoded %d bytes, Size says %d", len(b), tt.d.Size())
			}
			var got Descriptor
			if err := got.UnmarshalBinary(b); err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(&got, tt.d) {
				t.Fatalf("UnmarshalBinary = %+v, want %+v", got.Header, tt.d.Header)
			}
			var buf bytes.Buffer
			if err := Encode(&buf, tt.d); err != nil {
				t.Fatal(err)
			}
			if err := Encode(&buf, tt.d); err != nil {
				t.Fatal(err)
			}
			for i := range 2 {
				got, err := Decode(&buf)
				if err != nil {
					t.Fatalf("Decode %d: %v", i, err)
				}
				if !reflect.DeepEqual(got, tt.d) {
					t.Fatalf("Decode %d = %+v, want %+v", i, got.Header, tt.d.Header)
				}
			}
			if _, err := Decode(&buf); err != io.EOF {
				t.Fatalf("Decode at end = %v, want io.EOF", err)
			}
		})
	}
}

// TestLayout pins the offsets of the header fields, so a change to the
// layout is a deliberate change to this test and to Version.
func TestLayout(t *testing.T) {
	if HeaderSize != 656 {
		t.Fatalf("HeaderSize = %d, want 656", HeaderSize)
	}
	b, err := sampleDescriptor().MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	le := binary.LittleEndian
	for _, f := range []struct {
		name string
		off  int
		want uint64
		size int
	}{
		{"magic", 0, Magic, 4},
		{"version", 4, Version, 2},
		{"header size", 6, HeaderSize, 2},
		{"flags", 8, uint64(Eager | Trace), 4},
		{"abort", 12, 0, 4},
		{"epoch", 16, 3, 8},
		{"step", 24, 41, 8},
		{"deadline", 32, 1_000_000, 8},
		{"graph key", 40, 0xfeedface, 8},
		{"rows", 48, 3, 4},
		{"outputs", 52, 2, 4},
		{"active ranks", 56, 1, 8},
		{"rank 0 tokens", 72, 3, 4},
		{"yield", 584, 5, 4},
		{"reserved", 588, 0, 4},
		{"background ctas 0-63", 592, 1 << 1, 8},
		{"background ctas 64-127", 600, 1 << 1, 8},
		{"background ctas 448-511", 648, 0, 8},
		{"row 0 token", HeaderSize, 128000, 4},
		{"row 2 slot", HeaderSize + 2*RowSize + 8, 0, 4},
		{"row 2 pos", HeaderSize + 2*RowSize + 4, 33, 4},
		{"output 1", HeaderSize + 3*RowSize + 4, 2, 4},
	} {
		var got uint64
		switch f.size {
		case 2:
			got = uint64(le.Uint16(b[f.off:]))
		case 4:
			got = uint64(le.Uint32(b[f.off:]))
		case 8:
			got = le.Uint64(b[f.off:])
		}
		if got != f.want {
			t.Errorf("%s at %d = %d, want %d", f.name, f.off, got, f.want)
		}
	}
}

func TestRefused(t *testing.T) {
	good, err := sampleDescriptor().MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	le := binary.LittleEndian
	edit := func(f func(b []byte) []byte) []byte {
		return f(bytes.Clone(good))
	}
	// resum recomputes the trailer so that the check under test, not the
	// checksum, is what refuses the record.
	resum := func(b []byte) []byte {
		n := len(b) - TrailerSize
		le.PutUint32(b[n:], crcOf(b[:n]))
		return b
	}
	tests := []struct {
		name string
		b    []byte
	}{
		{"empty", nil},
		{"short header", good[:HeaderSize-1]},
		{"header only", good[:HeaderSize]},
		{"truncated body", good[:len(good)-1]},
		{"trailing byte", append(bytes.Clone(good), 0)},
		{"magic", edit(func(b []byte) []byte { b[0] ^= 1; return resum(b) })},
		{"version", edit(func(b []byte) []byte { le.PutUint16(b[4:], Version+1); return resum(b) })},
		{"header size", edit(func(b []byte) []byte { le.PutUint16(b[6:], HeaderSize+4); return resum(b) })},
		// The resummed cases pass the checksum, so only the length check
		// refuses them.
		{"trailing bytes resummed", edit(func(b []byte) []byte { return resum(append(b, 0, 0, 0, 0)) })},
		{"truncated resummed", edit(func(b []byte) []byte { return resum(b[:len(b)-OutputSize]) })},
		{"huge row count", edit(func(b []byte) []byte { le.PutUint32(b[48:], 1<<32-1); return b })},
		{"huge output count", edit(func(b []byte) []byte { le.PutUint32(b[52:], 1<<32-1); return b })},
		{"too many rows", edit(func(b []byte) []byte { le.PutUint32(b[48:], MaxRows+1); return b })},
		{"too many outputs", edit(func(b []byte) []byte { le.PutUint32(b[52:], MaxOutputs+1); return b })},
		{"row count", edit(func(b []byte) []byte { le.PutUint32(b[48:], 2); return resum(b) })},
		{"checksum", edit(func(b []byte) []byte { b[HeaderSize] ^= 1; return b })},
		{"unknown flag", edit(func(b []byte) []byte { le.PutUint32(b[8:], 1<<31); return resum(b) })},
		{"output range", edit(func(b []byte) []byte { le.PutUint32(b[HeaderSize+3*RowSize:], 3); return resum(b) })},
		{"inactive rank", edit(func(b []byte) []byte { le.PutUint32(b[72+4:], 1); return resum(b) })},
		{"rank sum", edit(func(b []byte) []byte { le.PutUint32(b[72:], 2); return resum(b) })},
		{"reserved", edit(func(b []byte) []byte { le.PutUint32(b[588:], 1); return resum(b) })},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			var d Descriptor
			err := d.UnmarshalBinary(tt.b)
			if !errors.Is(err, ErrFormat) {
				t.Errorf("UnmarshalBinary = %v, want ErrFormat", err)
			}
			// Decode reads one record from a stream, so a trailing byte is
			// the next record's, not this one's.
			if _, err := Decode(bytes.NewReader(tt.b)); err == nil && tt.name != "trailing byte" && tt.name != "trailing bytes resummed" {
				t.Errorf("Decode accepted it")
			}
		})
	}
}

// TestRefusedControl is the planted-defect control for TestRefused: the
// unedited record, passed through the same helpers, must decode.
func TestRefusedControl(t *testing.T) {
	b, err := sampleDescriptor().MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	n := len(b) - TrailerSize
	binary.LittleEndian.PutUint32(b[n:], crcOf(b[:n]))
	var d Descriptor
	if err := d.UnmarshalBinary(b); err != nil {
		t.Fatalf("resummed good record refused: %v", err)
	}
}

func TestEncodeRefusesInvalid(t *testing.T) {
	tests := []struct {
		name string
		d    *Descriptor
	}{
		{"rows", &Descriptor{Rows: make([]Row, MaxRows+1)}},
		{"outputs", &Descriptor{Rows: make([]Row, MaxOutputs+1), Outputs: make([]uint32, MaxOutputs+1)}},
		{"output range", &Descriptor{Rows: make([]Row, 1), Outputs: []uint32{1}}},
		{"flags", &Descriptor{Header: Header{Flags: 1 << 20}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := Encode(io.Discard, tt.d); err == nil {
				t.Error("Encode accepted it")
			}
		})
	}
}

func TestDecodeTruncatedStream(t *testing.T) {
	good, err := sampleDescriptor().MarshalBinary()
	if err != nil {
		t.Fatal(err)
	}
	for n := 1; n < len(good); n++ {
		_, err := Decode(bytes.NewReader(good[:n]))
		if !errors.Is(err, io.ErrUnexpectedEOF) {
			t.Fatalf("Decode of %d of %d bytes = %v, want io.ErrUnexpectedEOF", n, len(good), err)
		}
	}
}

func FuzzDecode(f *testing.F) {
	for _, d := range []*Descriptor{{}, sampleDescriptor()} {
		b, err := d.MarshalBinary()
		if err != nil {
			f.Fatal(err)
		}
		f.Add(b)
		f.Add(b[:len(b)/2])
	}
	f.Fuzz(func(t *testing.T, b []byte) {
		if d, err := Decode(bytes.NewReader(b)); err == nil {
			if _, err := d.MarshalBinary(); err != nil {
				t.Fatalf("decoded descriptor does not encode: %v", err)
			}
		}
		var d Descriptor
		if err := d.UnmarshalBinary(b); err != nil {
			return
		}
		again, err := d.MarshalBinary()
		if err != nil {
			t.Fatalf("decoded descriptor does not encode: %v", err)
		}
		if !bytes.Equal(again, b) {
			t.Fatal("re-encoding differs from the input")
		}
	})
}

func BenchmarkMarshal(b *testing.B) {
	d := &Descriptor{Rows: make([]Row, 64), Outputs: make([]uint32, 64)}
	buf := make([]byte, 0, d.Size())
	b.ReportAllocs()
	for b.Loop() {
		var err error
		if buf, err = d.AppendBinary(buf[:0]); err != nil {
			b.Fatal(err)
		}
	}
}

func crcOf(b []byte) uint32 { return crc32.Checksum(b, castagnoli) }

func TestRole(t *testing.T) {
	var h Header
	for _, c := range []int{0, 63, 64, MaxCTAs - 1} {
		h.SetRole(c, StepRoleBackground)
	}
	h.SetRole(64, StepRoleForeground)
	for _, tt := range []struct {
		c    int
		want StepRole
	}{
		{-1, StepRoleForeground},
		{0, StepRoleBackground},
		{1, StepRoleForeground},
		{63, StepRoleBackground},
		{64, StepRoleForeground},
		{MaxCTAs - 1, StepRoleBackground},
		{MaxCTAs, StepRoleForeground},
	} {
		if got := h.Role(tt.c); got != tt.want {
			t.Errorf("Role(%d) = %d, want %d", tt.c, got, tt.want)
		}
	}
}
