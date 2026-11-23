package tier

import (
	"context"
	"errors"
	"fmt"
	"sync"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cuda"
)

// CUDAMoverConfig configures a pure-Go CUDA [CUDAMover].
type CUDAMoverConfig struct {
	Device       *cuda.Device
	Slots        int
	BlockBytes   int
	StagingSlabs int // pinned host staging buffers; defaults to min(4, Slots)
}

// CUDAMover implements [DeviceMover] over NVIDIA CUDA using purego bindings
// (zero cgo). It allocates one contiguous VRAM pool sliced into fixed-size
// slots, a dedicated non-blocking [cuda.Stream] so transfers never synchronize
// with compute streams, a pool of page-locked [cuda.HostAllocation] staging
// slabs, and per-transfer [cuda.Event] completions.
//
// Device execution is [cuda.ErrHardwarePending] until qualified on a real GPU
// with KVTIER_NATIVE=1 under gpu-lock.
type CUDAMover struct {
	dev            *cuda.Device
	slots          int
	blockBytes     int
	vram           cuda.Slice[byte]
	transferStream *cuda.Stream
	stagingPool    chan cuda.HostAllocation[byte]
	allSlabs       []cuda.HostAllocation[byte]

	lifeMu       sync.RWMutex
	closed       bool
	closeCh      chan struct{}
	activeMu     sync.Mutex
	activeEvents map[*cuda.Event]struct{}
}

// NewCUDAMover allocates a VRAM block pool, a dedicated non-blocking transfer
// stream, and pinned host staging slabs on cfg.Device.
func NewCUDAMover(cfg CUDAMoverConfig) (*CUDAMover, error) {
	if cfg.Device == nil {
		return nil, errors.New("tier: nil CUDA device")
	}
	if cfg.Slots <= 0 {
		return nil, fmt.Errorf("tier: CUDA mover slots %d must be > 0", cfg.Slots)
	}
	if cfg.BlockBytes <= 0 {
		return nil, fmt.Errorf("tier: CUDA mover block bytes %d must be > 0", cfg.BlockBytes)
	}
	if int64(cfg.Slots) > (1<<62)/int64(cfg.BlockBytes) {
		return nil, fmt.Errorf("tier: CUDA mover VRAM pool size overflows")
	}
	stagingCount := cfg.StagingSlabs
	if stagingCount <= 0 {
		stagingCount = min(4, cfg.Slots)
	}

	transferStream, err := cfg.Device.NewStreamWithFlags(driver.StreamNonBlocking)
	if err != nil {
		if transferStream != nil {
			_ = transferStream.Close()
		}
		return nil, fmt.Errorf("tier: create CUDA transfer stream: %w", err)
	}

	totalBytes := cfg.Slots * cfg.BlockBytes
	vram, err := cuda.Alloc[byte](cfg.Device, totalBytes)
	if err != nil {
		if vram.Ptr() != 0 {
			_ = vram.Close()
		}
		_ = transferStream.Close()
		return nil, fmt.Errorf("tier: allocate CUDA VRAM pool: %w", err)
	}

	allSlabs := make([]cuda.HostAllocation[byte], 0, stagingCount)
	stagingPool := make(chan cuda.HostAllocation[byte], stagingCount)
	for i := 0; i < stagingCount; i++ {
		var slab cuda.HostAllocation[byte]
		allocErr := cfg.Device.WithContext(func() error {
			var e error
			slab, e = cuda.AllocHost[byte](cfg.BlockBytes)
			return e
		})
		if slab.Ptr() != 0 {
			allSlabs = append(allSlabs, slab)
		}
		if allocErr != nil {
			_ = closePinnedSlabs(cfg.Device, allSlabs)
			_ = vram.Close()
			_ = transferStream.Close()
			return nil, fmt.Errorf("tier: allocate CUDA pinned staging slab %d: %w", i, allocErr)
		}
		stagingPool <- slab
	}

	return &CUDAMover{
		dev:            cfg.Device,
		slots:          cfg.Slots,
		blockBytes:     cfg.BlockBytes,
		vram:           vram,
		transferStream: transferStream,
		stagingPool:    stagingPool,
		allSlabs:       allSlabs,
		closeCh:        make(chan struct{}),
		activeEvents:   make(map[*cuda.Event]struct{}),
	}, nil
}

// BlockBytes returns the fixed byte size of each VRAM block.
func (m *CUDAMover) BlockBytes() int { return m.blockBytes }

// Slots returns the number of VRAM slots managed by m.
func (m *CUDAMover) Slots() int { return m.slots }

func (m *CUDAMover) slotSlice(slot int) cuda.Slice[byte] {
	off := slot * m.blockBytes
	return m.vram.Slice(off, off+m.blockBytes)
}

// WriteVRAM copies src synchronously into the given VRAM slot.
func (m *CUDAMover) WriteVRAM(slot int, src []byte) error {
	if len(src) != m.blockBytes {
		return fmt.Errorf("%w: got %d, want %d", ErrBlockSizeMismatch, len(src), m.blockBytes)
	}
	if slot < 0 || slot >= m.slots {
		return fmt.Errorf("%w: %d", ErrInvalidSlot, slot)
	}
	m.lifeMu.RLock()
	defer m.lifeMu.RUnlock()
	if m.closed {
		return ErrClosed
	}
	if err := m.slotSlice(slot).CopyFromHost(src); err != nil {
		return fmt.Errorf("tier: write CUDA VRAM slot %d: %w", slot, err)
	}
	return nil
}

// ReadVRAM copies the given VRAM slot synchronously into dst.
func (m *CUDAMover) ReadVRAM(slot int, dst []byte) error {
	if len(dst) != m.blockBytes {
		return fmt.Errorf("%w: got %d, want %d", ErrBlockSizeMismatch, len(dst), m.blockBytes)
	}
	if slot < 0 || slot >= m.slots {
		return fmt.Errorf("%w: %d", ErrInvalidSlot, slot)
	}
	m.lifeMu.RLock()
	defer m.lifeMu.RUnlock()
	if m.closed {
		return ErrClosed
	}
	if err := m.slotSlice(slot).CopyToHost(dst); err != nil {
		return fmt.Errorf("tier: read CUDA VRAM slot %d: %w", slot, err)
	}
	return nil
}

func (m *CUDAMover) acquireSlab(ctx context.Context) (cuda.HostAllocation[byte], error) {
	if ctx == nil || ctx.Done() == nil {
		select {
		case slab := <-m.stagingPool:
			return slab, nil
		case <-m.closeCh:
			return cuda.HostAllocation[byte]{}, ErrClosed
		}
	}
	select {
	case slab := <-m.stagingPool:
		return slab, nil
	case <-m.closeCh:
		return cuda.HostAllocation[byte]{}, ErrClosed
	case <-ctx.Done():
		return cuda.HostAllocation[byte]{}, ctx.Err()
	}
}

func (m *CUDAMover) releaseSlabLocked(slab cuda.HostAllocation[byte]) {
	if m.closed {
		return
	}
	m.stagingPool <- slab
}

func (m *CUDAMover) trackEvent(ev *cuda.Event) {
	m.activeMu.Lock()
	m.activeEvents[ev] = struct{}{}
	m.activeMu.Unlock()
}

func (m *CUDAMover) untrackEvent(ev *cuda.Event) {
	m.activeMu.Lock()
	delete(m.activeEvents, ev)
	m.activeMu.Unlock()
}

// CopyToHostAsync enqueues an asynchronous D2H transfer from vramSlot into a
// pinned staging slab on the dedicated transfer stream and records a
// [cuda.Event] completion. When [Completion.Wait] succeeds, the staged bytes
// are copied into dst and the pinned slab is returned to the pool.
func (m *CUDAMover) CopyToHostAsync(ctx context.Context, vramSlot int, dst []byte) (Completion, error) {
	if ctx != nil && ctx.Err() != nil {
		return nil, ctx.Err()
	}
	if len(dst) != m.blockBytes {
		return nil, fmt.Errorf("%w: got %d, want %d", ErrBlockSizeMismatch, len(dst), m.blockBytes)
	}
	if vramSlot < 0 || vramSlot >= m.slots {
		return nil, fmt.Errorf("%w: %d", ErrInvalidSlot, vramSlot)
	}
	slab, err := m.acquireSlab(ctx)
	if err != nil {
		return nil, err
	}

	m.lifeMu.RLock()
	if m.closed {
		m.lifeMu.RUnlock()
		return nil, ErrClosed
	}
	ev, err := m.dev.NewEventWithFlags(driver.EventDisableTiming)
	if err != nil {
		if ev != nil {
			_ = ev.Close()
		}
		m.releaseSlabLocked(slab)
		m.lifeMu.RUnlock()
		return nil, fmt.Errorf("tier: create CUDA D2H completion event: %w", err)
	}
	comp, err := m.slotSlice(vramSlot).CopyToPinnedAsync(slab, m.transferStream)
	if err != nil {
		if comp != nil {
			_ = comp.Close()
		}
		_ = ev.Close()
		m.releaseSlabLocked(slab)
		m.lifeMu.RUnlock()
		return nil, fmt.Errorf("tier: enqueue CUDA D2H slot %d: %w", vramSlot, err)
	}
	if err := ev.Record(m.transferStream); err != nil {
		_ = comp.Close()
		_ = ev.Close()
		m.releaseSlabLocked(slab)
		m.lifeMu.RUnlock()
		return nil, fmt.Errorf("tier: record CUDA D2H event slot %d: %w", vramSlot, err)
	}
	m.trackEvent(ev)
	m.lifeMu.RUnlock()

	return &cudaCompletion{
		mover: m,
		event: ev,
		comp:  comp,
		slab:  slab,
		dst:   dst,
	}, nil
}

// CopyFromHostAsync stages src into a pinned host slab, enqueues an
// asynchronous H2D transfer onto the dedicated transfer stream, and records a
// [cuda.Event] completion.
func (m *CUDAMover) CopyFromHostAsync(ctx context.Context, src []byte, vramSlot int) (Completion, error) {
	if ctx != nil && ctx.Err() != nil {
		return nil, ctx.Err()
	}
	if len(src) != m.blockBytes {
		return nil, fmt.Errorf("%w: got %d, want %d", ErrBlockSizeMismatch, len(src), m.blockBytes)
	}
	if vramSlot < 0 || vramSlot >= m.slots {
		return nil, fmt.Errorf("%w: %d", ErrInvalidSlot, vramSlot)
	}
	slab, err := m.acquireSlab(ctx)
	if err != nil {
		return nil, err
	}

	m.lifeMu.RLock()
	if m.closed {
		m.lifeMu.RUnlock()
		return nil, ErrClosed
	}
	copy(slab.Slice(), src)
	ev, err := m.dev.NewEventWithFlags(driver.EventDisableTiming)
	if err != nil {
		if ev != nil {
			_ = ev.Close()
		}
		m.releaseSlabLocked(slab)
		m.lifeMu.RUnlock()
		return nil, fmt.Errorf("tier: create CUDA H2D completion event: %w", err)
	}
	comp, err := m.slotSlice(vramSlot).CopyFromPinnedAsync(slab, m.transferStream)
	if err != nil {
		if comp != nil {
			_ = comp.Close()
		}
		_ = ev.Close()
		m.releaseSlabLocked(slab)
		m.lifeMu.RUnlock()
		return nil, fmt.Errorf("tier: enqueue CUDA H2D slot %d: %w", vramSlot, err)
	}
	if err := ev.Record(m.transferStream); err != nil {
		_ = comp.Close()
		_ = ev.Close()
		m.releaseSlabLocked(slab)
		m.lifeMu.RUnlock()
		return nil, fmt.Errorf("tier: record CUDA H2D event slot %d: %w", vramSlot, err)
	}
	m.trackEvent(ev)
	m.lifeMu.RUnlock()

	return &cudaCompletion{
		mover: m,
		event: ev,
		comp:  comp,
		slab:  slab,
	}, nil
}

// Close synchronizes and destroys the transfer stream, destroys any remaining
// completion events, frees pinned host staging slabs, and releases the VRAM
// pool. Repeated calls are safe.
func (m *CUDAMover) Close() error {
	if m == nil {
		return nil
	}
	m.lifeMu.Lock()
	defer m.lifeMu.Unlock()
	if m.closed {
		return nil
	}
	m.closed = true
	close(m.closeCh)

	var errs []error
	if m.transferStream != nil {
		if err := m.transferStream.Close(); err != nil {
			errs = append(errs, err)
		}
		m.transferStream = nil
	}
	m.activeMu.Lock()
	for ev := range m.activeEvents {
		if err := ev.Close(); err != nil {
			errs = append(errs, err)
		}
		delete(m.activeEvents, ev)
	}
	m.activeMu.Unlock()

	if err := closePinnedSlabs(m.dev, m.allSlabs); err != nil {
		errs = append(errs, err)
	}
	m.allSlabs = nil

	if m.vram.Ptr() != 0 {
		if err := m.vram.Close(); err != nil {
			errs = append(errs, err)
		}
		m.vram = cuda.Slice[byte]{}
	}
	return errors.Join(errs...)
}

func closePinnedSlabs(dev *cuda.Device, slabs []cuda.HostAllocation[byte]) error {
	var errs []error
	for _, slab := range slabs {
		if slab.Ptr() == 0 {
			continue
		}
		if err := dev.WithContext(slab.Close); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

type cudaCompletion struct {
	mover *CUDAMover
	mu    sync.Mutex
	done  bool
	event *cuda.Event
	comp  *cuda.Completion
	slab  cuda.HostAllocation[byte]
	dst   []byte
}

func (c *cudaCompletion) Wait(ctx context.Context) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.done {
		return nil
	}
	if err := c.event.Synchronize(ctx); err != nil {
		return fmt.Errorf("tier: wait CUDA transfer event: %w", err)
	}
	if err := c.comp.Wait(ctx); err != nil {
		return fmt.Errorf("tier: wait CUDA pinned completion: %w", err)
	}

	c.mover.lifeMu.RLock()
	var err error
	if c.mover.closed {
		err = ErrClosed
	} else {
		if c.dst != nil {
			copy(c.dst, c.slab.Slice())
		}
		c.mover.untrackEvent(c.event)
		if closeErr := c.event.Close(); closeErr != nil {
			err = fmt.Errorf("tier: close CUDA transfer event: %w", closeErr)
		}
		c.mover.releaseSlabLocked(c.slab)
	}
	c.mover.lifeMu.RUnlock()

	c.done = true
	return err
}
