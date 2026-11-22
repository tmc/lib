package racedet

import (
	"encoding/binary"
	"errors"
	"reflect"
	"testing"
)

func TestTraceRoundTrip(t *testing.T) {
	tests := []struct {
		name string
		tr   Trace
	}{
		{"empty", Trace{Grid: Dim3{1, 1, 1}, Block: Dim3{64, 1, 1}, Events: []Event{}}},
		{"waw", Trace{Grid: Dim3{1, 1, 1}, Block: Dim3{64, 1, 1}, Events: []Event{
			{Kind: Store, Thread: 0, Offset: 12, Size: 4, PTXLine: 30},
			{Kind: Store, Thread: 32, Offset: 12, Size: 4, PTXLine: 31},
		}}},
		{"barrier", Trace{Grid: Dim3{2, 1, 1}, Block: Dim3{32, 2, 1}, Events: []Event{
			{Kind: Store, CTA: 1, Thread: 63, Offset: 4096, Size: 16, PTXLine: 7},
			{Kind: Bar, CTA: 1, Thread: 63, PTXLine: 8},
			{Kind: Bar, CTA: 1, Thread: 0, BarID: 3, Count: 64, PTXLine: 8},
			{Kind: Load, CTA: 1, Thread: 0, Offset: 4096, Size: 1, PTXLine: 9},
		}}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			b, err := tt.tr.Encode()
			if err != nil {
				t.Fatal(err)
			}
			if want := headerSize + len(tt.tr.Events)*EventSize; len(b) != want {
				t.Fatalf("encoded %d bytes, want %d", len(b), want)
			}
			got, err := Decode(b)
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(*got, tt.tr) {
				t.Errorf("round trip:\n got %+v\nwant %+v", *got, tt.tr)
			}
		})
	}
}

func TestDecodeRefuses(t *testing.T) {
	good, err := (&Trace{Grid: Dim3{1, 1, 1}, Block: Dim3{32, 1, 1}, Events: []Event{
		{Kind: Store, Offset: 0, Size: 4},
		{Kind: Load, Thread: 1, Offset: 0, Size: 4},
	}}).Encode()
	if err != nil {
		t.Fatal(err)
	}
	edit := func(f func(b []byte) []byte) []byte {
		return f(append([]byte(nil), good...))
	}
	tests := []struct {
		name    string
		in      []byte
		dropped bool
	}{
		{"dropped", edit(func(b []byte) []byte { binary.LittleEndian.PutUint64(b[40:], 1); return b }), true},
		{"empty", nil, false},
		{"truncated header", good[:headerSize-1], false},
		{"bad magic", edit(func(b []byte) []byte { b[0] = 'X'; return b }), false},
		{"unknown version", edit(func(b []byte) []byte { binary.LittleEndian.PutUint32(b[4:], 2); return b }), false},
		{"unknown kind", edit(func(b []byte) []byte { b[headerSize+EventSize] = 9; return b }), false},
		{"zero kind", edit(func(b []byte) []byte { b[headerSize] = 0; return b }), false},
		{"truncated event", good[:len(good)-1], false},
		{"missing event", good[:len(good)-EventSize], false},
		{"trailing bytes", append(append([]byte(nil), good...), 0), false},
		{"huge count", edit(func(b []byte) []byte { binary.LittleEndian.PutUint64(b[32:], 1<<62); return b }), false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tr, err := Decode(tt.in)
			if err == nil {
				t.Fatalf("Decode = %+v, want error", tr)
			}
			if errors.Is(err, ErrDropped) != tt.dropped {
				t.Errorf("errors.Is(%v, ErrDropped) = %v, want %v", err, !tt.dropped, tt.dropped)
			}
		})
	}
	if _, err := Decode(good); err != nil {
		t.Fatalf("control: Decode of the unedited trace: %v", err)
	}
}

func TestEncodeRefuses(t *testing.T) {
	tests := []struct {
		name string
		e    Event
	}{
		{"unknown kind", Event{Kind: 4}},
		{"negative offset", Event{Kind: Load, Offset: -1, Size: 4}},
		{"size too big", Event{Kind: Load, Size: 256}},
	}
	for _, tt := range tests {
		if _, err := (&Trace{Events: []Event{tt.e}}).Encode(); err == nil {
			t.Errorf("%s: Encode succeeded", tt.name)
		}
	}
}
