package ring

import (
	"cmp"
	_ "embed"
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"slices"
	"time"
)

// Header is cudaprofile.cuh, the device side: cudaprofile_begin,
// cudaprofile_end, cudaprofile_record and cudaprofile_now.
//
//go:embed cudaprofile.cuh
var Header string

// EventSize is the size in bytes of one recorded event.
const EventSize = 32

// Layout constants shared with [Header].
const (
	magic       = 0x46525043 // "CPRF"
	version     = 1
	seal        = 0x4c414553 // "SEAL"
	headerSize  = 32
	counterSize = 8
)

// A Config describes a buffer: Rings rings of Capacity events each.
// Events from SM s go to ring s % Rings, so Rings at least the device's
// SM count gives each SM its own ring.
type Config struct {
	Rings    int
	Capacity int // events per ring
}

// Size returns the size in bytes of a buffer laid out for c.
func (c Config) Size() (int, error) {
	if c.Rings < 1 || uint64(c.Rings) > math.MaxUint32 || c.Capacity < 1 || uint64(c.Capacity) > math.MaxUint32 {
		return 0, fmt.Errorf("cudaprofile: invalid config %d rings of %d events", c.Rings, c.Capacity)
	}
	hi, events := bits.Mul64(uint64(c.Rings), uint64(c.Capacity))
	hi2, ev := bits.Mul64(events, EventSize)
	size := ev + headerSize + counterSize*uint64(c.Rings)
	if hi != 0 || hi2 != 0 || size < ev || size > math.MaxInt {
		return 0, fmt.Errorf("cudaprofile: config %d rings of %d events overflows", c.Rings, c.Capacity)
	}
	return int(size), nil
}

// NewBuffer returns a zeroed buffer laid out for c, with its header
// written. Copy it to device memory and pass the device pointer to the
// kernel; copy all of it back for [Decode].
func NewBuffer(c Config) ([]byte, error) {
	n, err := c.Size()
	if err != nil {
		return nil, err
	}
	b := make([]byte, n)
	le := binary.LittleEndian
	le.PutUint32(b[0:], magic)
	le.PutUint32(b[4:], version)
	le.PutUint32(b[8:], uint32(c.Rings))
	le.PutUint32(b[12:], uint32(c.Capacity))
	le.PutUint32(b[16:], EventSize)
	return b, nil
}

// An Event is one span recorded by cudaprofile_end. Times are
// %globaltimer readings in nanoseconds.
type Event struct {
	Start, End uint64
	SM         uint32 // %smid when the span ended
	Block      uint32 // linear block index
	Warp       uint16 // warp index within the block
	ID         uint16
}

// Duration returns the span's length.
func (e Event) Duration() time.Duration { return time.Duration(e.End - e.Start) }

// IsMarker reports whether e is a zero-length point marker (Start == End).
func (e Event) IsMarker() bool { return e.Start != 0 && e.Start == e.End }

// A Trace is a decoded buffer.
type Trace struct {
	Config  Config
	Events  []Event // ordered by SM, start, block, warp and id
	Dropped uint64  // events lost to full rings
}

// ErrNoEvents reports a well-formed buffer that recorded nothing and
// dropped nothing: a kernel that never reached cudaprofile_end, or was
// given another buffer.
var ErrNoEvents = errors.New("cudaprofile: no events recorded")

// A DropError reports events lost because their ring was full.
type DropError struct {
	Dropped uint64
}

func (e *DropError) Error() string {
	return fmt.Sprintf("cudaprofile: %d events dropped to full rings", e.Dropped)
}

// Decode decodes a buffer written by kernels using [Header]. It checks
// the header against the buffer's length, and checks every slot: each
// reserved slot must hold a sealed event with start <= end from an SM
// that maps to its ring, and every unreserved slot must be zero.
//
// If any ring overflowed, Decode returns the trace and a [*DropError].
// If nothing was recorded or dropped, it returns the trace and
// [ErrNoEvents]. Any other error means the buffer is not a capture.
func Decode(b []byte) (*Trace, error) {
	if len(b) < headerSize {
		return nil, fmt.Errorf("cudaprofile: buffer of %d bytes is shorter than its header", len(b))
	}
	le := binary.LittleEndian
	if m := le.Uint32(b[0:]); m != magic {
		return nil, fmt.Errorf("cudaprofile: bad magic %#x", m)
	}
	if v := le.Uint32(b[4:]); v != version {
		return nil, fmt.Errorf("cudaprofile: unsupported version %d", v)
	}
	if s := le.Uint32(b[16:]); s != EventSize {
		return nil, fmt.Errorf("cudaprofile: event size %d, want %d", s, EventSize)
	}
	if le.Uint32(b[20:]) != 0 || le.Uint64(b[24:]) != 0 {
		return nil, errors.New("cudaprofile: reserved header fields are not zero")
	}
	c := Config{Rings: int(le.Uint32(b[8:])), Capacity: int(le.Uint32(b[12:]))}
	n, err := c.Size()
	if err != nil {
		return nil, err
	}
	if len(b) != n {
		return nil, fmt.Errorf("cudaprofile: buffer is %d bytes, want %d for %d rings of %d events", len(b), n, c.Rings, c.Capacity)
	}
	t := &Trace{Config: c}
	events := headerSize + counterSize*c.Rings
	for r := range c.Rings {
		count := le.Uint64(b[headerSize+counterSize*r:])
		used := min(count, uint64(c.Capacity))
		t.Dropped += count - used
		for i := range c.Capacity {
			off := events + (r*c.Capacity+i)*EventSize
			slot := b[off : off+EventSize]
			if uint64(i) >= used {
				if !ringZero(slot) {
					return nil, fmt.Errorf("cudaprofile: ring %d slot %d is past the ring's %d events but not zero", r, i, used)
				}
				continue
			}
			e, err := decodeEvent(slot)
			if err != nil {
				return nil, fmt.Errorf("cudaprofile: ring %d slot %d: %w", r, i, err)
			}
			if int(e.SM%uint32(c.Rings)) != r {
				return nil, fmt.Errorf("cudaprofile: ring %d slot %d: SM %d belongs to ring %d", r, i, e.SM, e.SM%uint32(c.Rings))
			}
			t.Events = append(t.Events, e)
		}
	}
	slices.SortFunc(t.Events, compareEvents)
	if t.Dropped > 0 {
		return t, &DropError{t.Dropped}
	}
	if len(t.Events) == 0 {
		return t, ErrNoEvents
	}
	return t, nil
}

func decodeEvent(b []byte) (Event, error) {
	le := binary.LittleEndian
	if s := le.Uint32(b[28:]); s != seal {
		return Event{}, fmt.Errorf("reserved but not sealed (seal %#x)", s)
	}
	e := Event{
		Start: le.Uint64(b[0:]),
		End:   le.Uint64(b[8:]),
		SM:    le.Uint32(b[16:]),
		Block: le.Uint32(b[20:]),
		ID:    le.Uint16(b[24:]),
		Warp:  le.Uint16(b[26:]),
	}
	if e.Start == 0 {
		return Event{}, errors.New("start is zero")
	}
	if e.End < e.Start {
		return Event{}, fmt.Errorf("end %d before start %d", e.End, e.Start)
	}
	return e, nil
}

func ringZero(b []byte) bool {
	for _, x := range b {
		if x != 0 {
			return false
		}
	}
	return true
}

func compareEvents(a, b Event) int {
	switch {
	case a.SM != b.SM:
		return cmp.Compare(a.SM, b.SM)
	case a.Start != b.Start:
		return cmp.Compare(a.Start, b.Start)
	case a.Block != b.Block:
		return cmp.Compare(a.Block, b.Block)
	case a.Warp != b.Warp:
		return cmp.Compare(a.Warp, b.Warp)
	case a.ID != b.ID:
		return cmp.Compare(a.ID, b.ID)
	}
	return cmp.Compare(a.End, b.End)
}
