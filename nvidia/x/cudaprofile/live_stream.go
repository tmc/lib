package cudaprofile

import (
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
	"sync/atomic"
	"unsafe"
)

// DefaultMaxStuckPolls is the default number of consecutive [LiveStreamConsumer.Poll]
// calls a reserved event slot may remain unsealed before Poll reports a stuck-ring error.
const DefaultMaxStuckPolls = 4

// LiveStreamConsumer incrementally polls a coherent or host-mapped
// [cudaprofile] buffer while a persistent kernel executes, decoding newly
// sealed events and optionally recycling consumed slots.
type LiveStreamConsumer struct {
	cfg           Config
	cursors       []uint64
	reportedDrops []uint64
	stuckSlot     []uint64
	stuckPolls    []int
	maxStuckPolls int
}

// NewLiveStreamConsumer constructs a [LiveStreamConsumer] for buffers created
// with c.
func NewLiveStreamConsumer(c Config) (*LiveStreamConsumer, error) {
	if _, err := c.Size(); err != nil {
		return nil, err
	}
	return &LiveStreamConsumer{
		cfg:           c,
		cursors:       make([]uint64, c.Rings),
		reportedDrops: make([]uint64, c.Rings),
		stuckSlot:     make([]uint64, c.Rings),
		stuckPolls:    make([]int, c.Rings),
		maxStuckPolls: DefaultMaxStuckPolls,
	}, nil
}

// SetMaxStuckPolls configures the number of consecutive polls a reserved slot
// may remain unsealed before [LiveStreamConsumer.Poll] returns a stuck-ring
// error. Setting n <= 0 disables stuck-ring detection.
func (lsc *LiveStreamConsumer) SetMaxStuckPolls(n int) {
	if lsc != nil {
		lsc.maxStuckPolls = n
	}
}

func loadSealAcquire(slot []byte) uint32 {
	return atomic.LoadUint32((*uint32)(unsafe.Pointer(&slot[28])))
}

func loadCounterAcquire(b []byte, off int) uint64 {
	return atomic.LoadUint64((*uint64)(unsafe.Pointer(&b[off])))
}

func storeCounterRelease(b []byte, off int, v uint64) {
	atomic.StoreUint64((*uint64)(unsafe.Pointer(&b[off])), v)
}

func (lsc *LiveStreamConsumer) validateBuffer(b []byte) error {
	if lsc == nil {
		return errors.New("cudaprofile: nil LiveStreamConsumer")
	}
	if len(b) < headerSize {
		return fmt.Errorf("cudaprofile: buffer of %d bytes is shorter than its header", len(b))
	}
	le := binary.LittleEndian
	if m := le.Uint32(b[0:]); m != magic {
		return fmt.Errorf("cudaprofile: bad magic %#x", m)
	}
	if v := le.Uint32(b[4:]); v != version {
		return fmt.Errorf("cudaprofile: unsupported version %d", v)
	}
	if s := le.Uint32(b[16:]); s != EventSize {
		return fmt.Errorf("cudaprofile: event size %d, want %d", s, EventSize)
	}
	if le.Uint32(b[20:]) != 0 || le.Uint64(b[24:]) != 0 {
		return errors.New("cudaprofile: reserved header fields are not zero")
	}
	c := Config{Rings: int(le.Uint32(b[8:])), Capacity: int(le.Uint32(b[12:]))}
	if c != lsc.cfg {
		return fmt.Errorf("cudaprofile: buffer config %+v does not match consumer config %+v", c, lsc.cfg)
	}
	n, err := lsc.cfg.Size()
	if err != nil {
		return err
	}
	if len(b) != n {
		return fmt.Errorf("cudaprofile: buffer is %d bytes, want %d for %d rings of %d events", len(b), n, lsc.cfg.Rings, lsc.cfg.Capacity)
	}
	return nil
}

// Poll scans b from the current per-ring cursors, decoding newly sealed events
// and advancing each ring cursor up to the first unsealed slot or the ring's
// recorded event count. The returned dropped count is the delta of newly
// dropped events since the previous Poll call. If a reserved slot remains
// unsealed across MaxStuckPolls consecutive polls, Poll returns an error.
func (lsc *LiveStreamConsumer) Poll(b []byte) (events []Event, dropped uint64, err error) {
	if err := lsc.validateBuffer(b); err != nil {
		return nil, 0, err
	}
	eventsOff := headerSize + counterSize*lsc.cfg.Rings
	capU64 := uint64(lsc.cfg.Capacity)

	for r := range lsc.cfg.Rings {
		count := loadCounterAcquire(b, headerSize+counterSize*r)
		used := min(count, capU64)
		if count > capU64 {
			totalDrops := count - capU64
			if totalDrops > lsc.reportedDrops[r] {
				dropped += totalDrops - lsc.reportedDrops[r]
				lsc.reportedDrops[r] = totalDrops
			}
		}
		for lsc.cursors[r] < used {
			i := int(lsc.cursors[r])
			off := eventsOff + (r*lsc.cfg.Capacity+i)*EventSize
			slot := b[off : off+EventSize]
			if loadSealAcquire(slot) != seal {
				if lsc.stuckPolls[r] > 0 && lsc.stuckSlot[r] == lsc.cursors[r] {
					lsc.stuckPolls[r]++
				} else {
					lsc.stuckSlot[r] = lsc.cursors[r]
					lsc.stuckPolls[r] = 1
				}
				if lsc.maxStuckPolls > 0 && lsc.stuckPolls[r] >= lsc.maxStuckPolls {
					return nil, dropped, fmt.Errorf("cudaprofile: ring %d slot %d stuck unsealed for %d polls", r, i, lsc.stuckPolls[r])
				}
				break
			}
			lsc.stuckPolls[r] = 0
			e, err := decodeEvent(slot)
			if err != nil {
				return nil, dropped, fmt.Errorf("cudaprofile: ring %d slot %d: %w", r, i, err)
			}
			if int(e.SM%uint32(lsc.cfg.Rings)) != r {
				return nil, dropped, fmt.Errorf("cudaprofile: ring %d slot %d: SM %d belongs to ring %d", r, i, e.SM, e.SM%uint32(lsc.cfg.Rings))
			}
			events = append(events, e)
			lsc.cursors[r]++
		}
		if lsc.cursors[r] == used {
			lsc.stuckPolls[r] = 0
		}
	}
	slices.SortFunc(events, compareEvents)
	return events, dropped, nil
}

// DrainAndResetRing polls all remaining sealed events across all rings, zeroes
// the consumed event slots, and resets ring counters, drop counters, and
// consumer cursors to 0 so b can be reused across epochs without reallocating.
//
// The producer kernel MUST be quiesced (for example after stream
// synchronization or at a host-synchronized epoch barrier) before calling
// DrainAndResetRing; resetting counters while device warps are actively calling
// atomicAdd races on the ring counters and slots.
func (lsc *LiveStreamConsumer) DrainAndResetRing(b []byte) ([]Event, error) {
	events, _, err := lsc.Poll(b)
	if err != nil {
		return nil, err
	}
	eventsOff := headerSize + counterSize*lsc.cfg.Rings
	for r := range lsc.cfg.Rings {
		consumed := int(lsc.cursors[r])
		for i := range consumed {
			off := eventsOff + (r*lsc.cfg.Capacity+i)*EventSize
			clear(b[off : off+EventSize])
		}
		storeCounterRelease(b, headerSize+counterSize*r, 0)
		lsc.cursors[r] = 0
		lsc.reportedDrops[r] = 0
		lsc.stuckSlot[r] = 0
		lsc.stuckPolls[r] = 0
	}
	return events, nil
}
