package racedet

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
)

// An EventKind is the kind of a traced event.
type EventKind uint8

const (
	Load  EventKind = iota + 1 // a shared memory load
	Store                      // a shared memory store
	Bar                        // a thread's return from bar.sync
)

func (k EventKind) String() string {
	switch k {
	case Load:
		return "load"
	case Store:
		return "store"
	case Bar:
		return "bar"
	}
	return fmt.Sprintf("EventKind(%d)", uint8(k))
}

// An Event is one shared memory access or barrier of one thread.
type Event struct {
	Kind    EventKind
	CTA     int // linear CTA index in the grid
	Thread  int // linear thread index in the CTA
	Offset  int // byte offset in the CTA's shared memory (Load, Store)
	Size    int // bytes accessed (Load, Store)
	BarID   int // barrier id (Bar)
	Count   int // threads the barrier waits for, or 0 for the whole CTA (Bar)
	PTXLine int // line of the instruction in the PTX module, or 0
}

// Dim3 is a grid or block extent.
type Dim3 struct {
	X, Y, Z int
}

// Size returns X*Y*Z.
func (d Dim3) Size() int { return d.X * d.Y * d.Z }

// A Trace is a launch's shared memory accesses and barriers, in the order
// the device logged them. Each thread's events are in its program order.
type Trace struct {
	Grid    Dim3
	Block   Dim3
	Events  []Event
	Dropped uint64 // events the device could not record
}

// TraceVersion is the version of the binary form Encode writes.
const TraceVersion = 1

// The binary form is little endian: a header, then fixed-size events.
//
//	header: "RDTR" version:u32 grid:3×u32 block:3×u32 count:u64 dropped:u64
//	event:  kind:u8 size:u8 barid:u8 0:u8 cta:u32 thread:u32 offset:u32 count:u32 ptxline:u32
//
// The device runtime writes events in this form.
const (
	traceMagic  = "RDTR"
	headerSize  = 48
	EventSize   = 24 // bytes of one encoded event
	maxEventVal = math.MaxUint32
)

// Encode returns the binary form of t.
func (t *Trace) Encode() ([]byte, error) {
	for _, d := range []Dim3{t.Grid, t.Block} {
		for _, v := range []int{d.X, d.Y, d.Z} {
			if v < 0 || v > maxEventVal {
				return nil, fmt.Errorf("encode trace: dimension %d out of range", v)
			}
		}
	}
	b := make([]byte, headerSize, headerSize+len(t.Events)*EventSize)
	copy(b, traceMagic)
	le := binary.LittleEndian
	le.PutUint32(b[4:], TraceVersion)
	for i, v := range []int{t.Grid.X, t.Grid.Y, t.Grid.Z, t.Block.X, t.Block.Y, t.Block.Z} {
		le.PutUint32(b[8+4*i:], uint32(v))
	}
	le.PutUint64(b[32:], uint64(len(t.Events)))
	le.PutUint64(b[40:], t.Dropped)
	for i, e := range t.Events {
		if e.Kind < Load || e.Kind > Bar {
			return nil, fmt.Errorf("encode trace: event %d: unknown kind %d", i, e.Kind)
		}
		if e.Size < 0 || e.Size > math.MaxUint8 || e.BarID < 0 || e.BarID > math.MaxUint8 {
			return nil, fmt.Errorf("encode trace: event %d: size %d or barrier %d out of range", i, e.Size, e.BarID)
		}
		var ev [EventSize]byte
		ev[0], ev[1], ev[2] = byte(e.Kind), byte(e.Size), byte(e.BarID)
		for j, v := range []int{e.CTA, e.Thread, e.Offset, e.Count, e.PTXLine} {
			if v < 0 || v > maxEventVal {
				return nil, fmt.Errorf("encode trace: event %d: field %d out of range", i, v)
			}
			le.PutUint32(ev[4+4*j:], uint32(v))
		}
		b = append(b, ev[:]...)
	}
	return b, nil
}

// ErrDropped is returned by Decode for a trace whose device runtime ran
// out of room and dropped events.
var ErrDropped = errors.New("trace dropped events")

// Decode parses the binary form of a trace. It refuses a trace that
// dropped events, an unknown version or event kind, and input that is
// truncated or has trailing bytes.
func Decode(b []byte) (*Trace, error) {
	if len(b) < headerSize {
		return nil, fmt.Errorf("decode trace: %d bytes, shorter than the %d-byte header", len(b), headerSize)
	}
	if string(b[:4]) != traceMagic {
		return nil, fmt.Errorf("decode trace: bad magic %q", b[:4])
	}
	le := binary.LittleEndian
	if v := le.Uint32(b[4:]); v != TraceVersion {
		return nil, fmt.Errorf("decode trace: unknown version %d", v)
	}
	var d [6]int
	for i := range d {
		d[i] = int(le.Uint32(b[8+4*i:]))
	}
	n := le.Uint64(b[32:])
	t := &Trace{
		Grid:    Dim3{d[0], d[1], d[2]},
		Block:   Dim3{d[3], d[4], d[5]},
		Dropped: le.Uint64(b[40:]),
	}
	if t.Dropped > 0 {
		return nil, fmt.Errorf("decode trace: %w: %d", ErrDropped, t.Dropped)
	}
	body := b[headerSize:]
	if n > uint64(len(body))/EventSize || uint64(len(body)) != n*EventSize {
		return nil, fmt.Errorf("decode trace: %d events need %d bytes, have %d", n, n*EventSize, len(body))
	}
	t.Events = make([]Event, n)
	for i := range t.Events {
		ev := body[i*EventSize : (i+1)*EventSize]
		k := EventKind(ev[0])
		if k < Load || k > Bar {
			return nil, fmt.Errorf("decode trace: event %d: unknown kind %d", i, ev[0])
		}
		t.Events[i] = Event{
			Kind:    k,
			Size:    int(ev[1]),
			BarID:   int(ev[2]),
			CTA:     int(le.Uint32(ev[4:])),
			Thread:  int(le.Uint32(ev[8:])),
			Offset:  int(le.Uint32(ev[12:])),
			Count:   int(le.Uint32(ev[16:])),
			PTXLine: int(le.Uint32(ev[20:])),
		}
	}
	return t, nil
}
