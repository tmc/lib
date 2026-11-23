package tier

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"
)

var (
	// ErrClosed reports an operation on a closed mover, store, or manager.
	ErrClosed = errors.New("tier: closed")

	// ErrInvalidSlot reports a slot index outside the configured pool bounds.
	ErrInvalidSlot = errors.New("tier: invalid slot")

	// ErrSlotInFlight reports a VRAM slot access or transfer while an
	// asynchronous DMA transfer on that slot has not yet completed Wait.
	ErrSlotInFlight = errors.New("tier: VRAM slot accessed while DMA in flight")

	// ErrBlockSizeMismatch reports a buffer length that differs from the
	// configured block byte size.
	ErrBlockSizeMismatch = errors.New("tier: block byte length mismatch")
)

// Completion tracks an in-flight asynchronous VRAM<->host DMA transfer.
type Completion interface {
	// Wait blocks until the DMA transfer finishes or ctx is done. Cancelling
	// ctx stops waiting without cancelling the underlying transfer.
	Wait(ctx context.Context) error
}

// DeviceMover transfers fixed-size KV blocks between GPU VRAM slots and host
// memory asynchronously without synchronizing the caller's compute stream.
type DeviceMover interface {
	BlockBytes() int
	WriteVRAM(slot int, src []byte) error
	ReadVRAM(slot int, dst []byte) error
	CopyToHostAsync(ctx context.Context, vramSlot int, dst []byte) (Completion, error)
	CopyFromHostAsync(ctx context.Context, src []byte, vramSlot int) (Completion, error)
	Close() error
}

// MemoryMoverConfig configures an in-memory [MemoryMover] for host tests and
// simulation.
type MemoryMoverConfig struct {
	Slots         int
	BlockBytes    int
	ToHostDelay   time.Duration
	FromHostDelay time.Duration
	FailToHost    func(slot int) error
	FailFromHost  func(slot int) error
}

type inflightKind uint8

const (
	inflightNone inflightKind = iota
	inflightToHost
	inflightFromHost
)

// MemoryMover is a pure-Go, thread-safe [DeviceMover] with configurable
// simulated DMA latency, fault injection, and strict in-flight slot overwrite
// detection. Any attempt to write a VRAM slot or launch an overlapping DMA
// before the prior [Completion.Wait] completes fails with [ErrSlotInFlight]
// and increments [MemoryMover.InFlightViolations].
type MemoryMover struct {
	slots      int
	blockBytes int

	mu       sync.Mutex
	vram     [][]byte
	inFlight []inflightKind
	closed   bool
	closeCh  chan struct{}
	wg       sync.WaitGroup

	toHostDelay   atomic.Int64
	fromHostDelay atomic.Int64
	faultMu       sync.RWMutex
	failToHost    func(slot int) error
	failFromHost  func(slot int) error

	violations atomic.Int64
}

// NewMemoryMover creates a pure-Go [MemoryMover] with cfg.Slots VRAM slots of
// cfg.BlockBytes bytes each.
func NewMemoryMover(cfg MemoryMoverConfig) (*MemoryMover, error) {
	if cfg.Slots <= 0 {
		return nil, fmt.Errorf("tier: memory mover slots %d must be > 0", cfg.Slots)
	}
	if cfg.BlockBytes <= 0 {
		return nil, fmt.Errorf("tier: memory mover block bytes %d must be > 0", cfg.BlockBytes)
	}
	if int64(cfg.Slots) > (1<<62)/int64(cfg.BlockBytes) {
		return nil, fmt.Errorf("tier: memory mover pool size overflows")
	}
	vram := make([][]byte, cfg.Slots)
	for i := range vram {
		vram[i] = make([]byte, cfg.BlockBytes)
	}
	m := &MemoryMover{
		slots:        cfg.Slots,
		blockBytes:   cfg.BlockBytes,
		vram:         vram,
		inFlight:     make([]inflightKind, cfg.Slots),
		closeCh:      make(chan struct{}),
		failToHost:   cfg.FailToHost,
		failFromHost: cfg.FailFromHost,
	}
	m.toHostDelay.Store(int64(cfg.ToHostDelay))
	m.fromHostDelay.Store(int64(cfg.FromHostDelay))
	return m, nil
}

// BlockBytes returns the fixed byte size of each VRAM block.
func (m *MemoryMover) BlockBytes() int { return m.blockBytes }

// Slots returns the number of VRAM slots managed by m.
func (m *MemoryMover) Slots() int { return m.slots }

// SetDelays updates the simulated D2H and H2D transfer latencies.
func (m *MemoryMover) SetDelays(toHost, fromHost time.Duration) {
	m.toHostDelay.Store(int64(toHost))
	m.fromHostDelay.Store(int64(fromHost))
}

// SetFailToHost replaces the fault-injection hook for D2H transfers.
func (m *MemoryMover) SetFailToHost(fn func(slot int) error) {
	m.faultMu.Lock()
	m.failToHost = fn
	m.faultMu.Unlock()
}

// SetFailFromHost replaces the fault-injection hook for H2D transfers.
func (m *MemoryMover) SetFailFromHost(fn func(slot int) error) {
	m.faultMu.Lock()
	m.failFromHost = fn
	m.faultMu.Unlock()
}

// InFlightViolations returns the number of detected concurrent slot accesses
// that violated DMA in-flight ownership.
func (m *MemoryMover) InFlightViolations() int64 {
	return m.violations.Load()
}

// WriteVRAM writes src into the given VRAM slot. It fails with [ErrSlotInFlight]
// if any DMA transfer on slot has not yet completed Wait.
func (m *MemoryMover) WriteVRAM(slot int, src []byte) error {
	if len(src) != m.blockBytes {
		return fmt.Errorf("%w: got %d, want %d", ErrBlockSizeMismatch, len(src), m.blockBytes)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return ErrClosed
	}
	if slot < 0 || slot >= m.slots {
		return fmt.Errorf("%w: %d", ErrInvalidSlot, slot)
	}
	if m.inFlight[slot] != inflightNone {
		m.violations.Add(1)
		return fmt.Errorf("%w: write to slot %d", ErrSlotInFlight, slot)
	}
	copy(m.vram[slot], src)
	return nil
}

// ReadVRAM copies the given VRAM slot into dst. It fails with [ErrSlotInFlight]
// if an H2D transfer into slot has not yet completed Wait.
func (m *MemoryMover) ReadVRAM(slot int, dst []byte) error {
	if len(dst) != m.blockBytes {
		return fmt.Errorf("%w: got %d, want %d", ErrBlockSizeMismatch, len(dst), m.blockBytes)
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return ErrClosed
	}
	if slot < 0 || slot >= m.slots {
		return fmt.Errorf("%w: %d", ErrInvalidSlot, slot)
	}
	if m.inFlight[slot] == inflightFromHost {
		m.violations.Add(1)
		return fmt.Errorf("%w: read from slot %d during H2D", ErrSlotInFlight, slot)
	}
	copy(dst, m.vram[slot])
	return nil
}

// CopyToHostAsync starts an asynchronous D2H copy from vramSlot into dst.
// The slot remains marked in-flight until the returned [Completion.Wait]
// observes completion.
func (m *MemoryMover) CopyToHostAsync(ctx context.Context, vramSlot int, dst []byte) (Completion, error) {
	if ctx != nil && ctx.Err() != nil {
		return nil, ctx.Err()
	}
	if len(dst) != m.blockBytes {
		return nil, fmt.Errorf("%w: got %d, want %d", ErrBlockSizeMismatch, len(dst), m.blockBytes)
	}
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return nil, ErrClosed
	}
	if vramSlot < 0 || vramSlot >= m.slots {
		m.mu.Unlock()
		return nil, fmt.Errorf("%w: %d", ErrInvalidSlot, vramSlot)
	}
	if m.inFlight[vramSlot] != inflightNone {
		m.violations.Add(1)
		m.mu.Unlock()
		return nil, fmt.Errorf("%w: D2H on slot %d", ErrSlotInFlight, vramSlot)
	}
	m.inFlight[vramSlot] = inflightToHost
	m.wg.Add(1)
	m.mu.Unlock()

	comp := &memoryCompletion{
		mover: m,
		slot:  vramSlot,
		done:  make(chan struct{}),
	}
	delay := time.Duration(m.toHostDelay.Load())
	go func() {
		defer m.wg.Done()
		defer close(comp.done)
		if delay > 0 {
			timer := time.NewTimer(delay)
			select {
			case <-timer.C:
			case <-m.closeCh:
				timer.Stop()
				comp.err = ErrClosed
				return
			}
		}
		m.faultMu.RLock()
		failFn := m.failToHost
		m.faultMu.RUnlock()
		if failFn != nil {
			if err := failFn(vramSlot); err != nil {
				comp.err = err
				return
			}
		}
		m.mu.Lock()
		if m.closed {
			comp.err = ErrClosed
		} else {
			copy(dst, m.vram[vramSlot])
		}
		m.mu.Unlock()
	}()
	return comp, nil
}

// CopyFromHostAsync starts an asynchronous H2D copy from src into vramSlot.
// The slot remains marked in-flight until the returned [Completion.Wait]
// observes completion.
func (m *MemoryMover) CopyFromHostAsync(ctx context.Context, src []byte, vramSlot int) (Completion, error) {
	if ctx != nil && ctx.Err() != nil {
		return nil, ctx.Err()
	}
	if len(src) != m.blockBytes {
		return nil, fmt.Errorf("%w: got %d, want %d", ErrBlockSizeMismatch, len(src), m.blockBytes)
	}
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return nil, ErrClosed
	}
	if vramSlot < 0 || vramSlot >= m.slots {
		m.mu.Unlock()
		return nil, fmt.Errorf("%w: %d", ErrInvalidSlot, vramSlot)
	}
	if m.inFlight[vramSlot] != inflightNone {
		m.violations.Add(1)
		m.mu.Unlock()
		return nil, fmt.Errorf("%w: H2D on slot %d", ErrSlotInFlight, vramSlot)
	}
	m.inFlight[vramSlot] = inflightFromHost
	m.wg.Add(1)
	m.mu.Unlock()

	comp := &memoryCompletion{
		mover: m,
		slot:  vramSlot,
		done:  make(chan struct{}),
	}
	delay := time.Duration(m.fromHostDelay.Load())
	go func() {
		defer m.wg.Done()
		defer close(comp.done)
		if delay > 0 {
			timer := time.NewTimer(delay)
			select {
			case <-timer.C:
			case <-m.closeCh:
				timer.Stop()
				comp.err = ErrClosed
				return
			}
		}
		m.faultMu.RLock()
		failFn := m.failFromHost
		m.faultMu.RUnlock()
		if failFn != nil {
			if err := failFn(vramSlot); err != nil {
				comp.err = err
				return
			}
		}
		m.mu.Lock()
		if m.closed {
			comp.err = ErrClosed
		} else {
			copy(m.vram[vramSlot], src)
		}
		m.mu.Unlock()
	}()
	return comp, nil
}

// Close stops simulated transfers, waits for in-flight goroutines to finish,
// and releases internal state. Repeated calls are safe.
func (m *MemoryMover) Close() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return nil
	}
	m.closed = true
	close(m.closeCh)
	m.mu.Unlock()

	m.wg.Wait()

	m.mu.Lock()
	clear(m.inFlight)
	m.mu.Unlock()
	return nil
}

type memoryCompletion struct {
	mover    *MemoryMover
	slot     int
	done     chan struct{}
	err      error
	released sync.Once
}

func (c *memoryCompletion) Wait(ctx context.Context) error {
	if ctx == nil || ctx.Done() == nil {
		<-c.done
	} else {
		select {
		case <-c.done:
		case <-ctx.Done():
			return ctx.Err()
		}
	}
	c.released.Do(func() {
		c.mover.mu.Lock()
		c.mover.inFlight[c.slot] = inflightNone
		c.mover.mu.Unlock()
	})
	return c.err
}
