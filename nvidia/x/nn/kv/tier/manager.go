package tier

import (
	"container/list"
	"context"
	"errors"
	"fmt"
	"math"
	"sync"
	"sync/atomic"
)

var (
	// ErrVRAMExhausted reports that no free VRAM slot is available (all slots
	// are pinned or currently occupied/in-flight).
	ErrVRAMExhausted = errors.New("tier: VRAM slots exhausted")

	// ErrNotInVRAM reports that a block exists in a lower tier and must be
	// prefetched before it can be pinned in VRAM.
	ErrNotInVRAM = errors.New("tier: block not in VRAM")

	// ErrNotFound reports that no block exists for the requested key.
	ErrNotFound = errors.New("tier: block not found")

	// ErrInvalidPin reports a nil, forged, stale, or double-released [Pin].
	ErrInvalidPin = errors.New("tier: invalid or stale pin")

	// ErrDuplicateKey reports an [Manager.Alloc] call for an existing key.
	ErrDuplicateKey = errors.New("tier: block key already exists")

	// ErrQueueFull reports that the asynchronous prefetch queue reached
	// [Config.PrefetchQueueDepth].
	ErrQueueFull = errors.New("tier: prefetch queue full")
)

// Tier identifies a storage tier in the three-level KV-cache hierarchy.
type Tier uint8

const (
	TierVRAM Tier = iota
	TierRAM
	TierNVMe
)

// String returns a human-readable tier name.
func (t Tier) String() string {
	switch t {
	case TierVRAM:
		return "VRAM"
	case TierRAM:
		return "RAM"
	case TierNVMe:
		return "NVMe"
	default:
		return fmt.Sprintf("Tier(%d)", uint8(t))
	}
}

// NotInVRAMError reports that a requested block resides in a lower tier rather
// than VRAM. It matches [ErrNotInVRAM] with [errors.Is].
type NotInVRAMError struct {
	Key  BlockKey
	Tier Tier
}

func (e *NotInVRAMError) Error() string {
	return fmt.Sprintf("tier: block %d resides in %s, not VRAM", e.Key, e.Tier)
}

func (e *NotInVRAMError) Unwrap() error { return ErrNotInVRAM }

// BlockKey uniquely identifies a logical KV block managed by a [Manager].
type BlockKey uint64

// Pin is a checked, single-use lease on a VRAM-resident KV block. While held,
// the block cannot be spilled or evicted from [Pin.VRAMSlot]. Release it once
// via [Manager.Unpin] or [Pin.Unpin].
type Pin struct {
	Key        BlockKey
	VRAMSlot   int
	Generation uint64

	mgr      *Manager
	unpinned atomic.Bool
}

// Unpin releases the pin lease through its owning [Manager].
func (p *Pin) Unpin() error {
	if p == nil || p.mgr == nil {
		return ErrInvalidPin
	}
	return p.mgr.Unpin(p)
}

// Config configures a three-tier [Manager].
type Config struct {
	VRAMBlocks         int
	RAMBlocks          int
	NVMeBlocks         int
	BlockBytes         int
	HighWatermark      float64 // fraction in (0, 1]; zero defaults to 0.8
	LowWatermark       float64 // fraction in [0, HighWatermark]; zero defaults to 0.6 when HighWatermark is zero
	SpillQueueDepth    int     // zero defaults to max(4, VRAMBlocks)
	PrefetchQueueDepth int     // zero defaults to max(16, VRAMBlocks*2)
	NVMeDir            string  // required if NVMe is nil
	Mover              DeviceMover
	NVMe               *NVMeStore
}

// Validate checks cfg for structural validity.
func (cfg Config) Validate() error {
	if cfg.VRAMBlocks <= 0 {
		return fmt.Errorf("tier: VRAMBlocks %d must be > 0", cfg.VRAMBlocks)
	}
	if cfg.RAMBlocks <= 0 {
		return fmt.Errorf("tier: RAMBlocks %d must be > 0", cfg.RAMBlocks)
	}
	if cfg.NVMeBlocks <= 0 {
		return fmt.Errorf("tier: NVMeBlocks %d must be > 0", cfg.NVMeBlocks)
	}
	if cfg.BlockBytes <= 0 {
		return fmt.Errorf("tier: BlockBytes %d must be > 0", cfg.BlockBytes)
	}
	hw := cfg.HighWatermark
	lw := cfg.LowWatermark
	if math.IsNaN(hw) || math.IsInf(hw, 0) {
		return errors.New("tier: invalid HighWatermark")
	}
	if math.IsNaN(lw) || math.IsInf(lw, 0) {
		return errors.New("tier: invalid LowWatermark")
	}
	if hw == 0 && lw == 0 {
		hw = 0.8
		lw = 0.6
	} else if hw == 0 {
		hw = 0.8
	}
	if hw <= 0 || hw > 1 {
		return fmt.Errorf("tier: HighWatermark %g must be in (0, 1]", hw)
	}
	if lw < 0 || lw > hw {
		return fmt.Errorf("tier: LowWatermark %g must be in [0, HighWatermark=%g]", lw, hw)
	}
	if cfg.SpillQueueDepth < 0 {
		return fmt.Errorf("tier: SpillQueueDepth %d must be >= 0", cfg.SpillQueueDepth)
	}
	if cfg.PrefetchQueueDepth < 0 {
		return fmt.Errorf("tier: PrefetchQueueDepth %d must be >= 0", cfg.PrefetchQueueDepth)
	}
	if cfg.Mover != nil && cfg.Mover.BlockBytes() != cfg.BlockBytes {
		return fmt.Errorf("%w: mover has %d, config has %d", ErrBlockSizeMismatch, cfg.Mover.BlockBytes(), cfg.BlockBytes)
	}
	if cfg.NVMe != nil {
		if cfg.NVMe.BlockBytes() != cfg.BlockBytes {
			return fmt.Errorf("%w: NVMe store has %d, config has %d", ErrBlockSizeMismatch, cfg.NVMe.BlockBytes(), cfg.BlockBytes)
		}
		if cfg.NVMe.Slots() < cfg.NVMeBlocks {
			return fmt.Errorf("tier: NVMe store has %d slots, config requires %d", cfg.NVMe.Slots(), cfg.NVMeBlocks)
		}
	} else if cfg.NVMeDir == "" {
		return errors.New("tier: NVMeDir is required when NVMe store is nil")
	}
	return nil
}

// Stats reports point-in-time occupancy and lifecycle counters for a [Manager].
type Stats struct {
	VRAMUsed          int
	RAMUsed           int
	NVMeUsed          int
	SpillsVRAMToRAM   uint64
	SpillsRAMToNVMe   uint64
	PrefetchesToRAM   uint64
	PrefetchesToVRAM  uint64
	EvictionsFromNVMe uint64
	CorruptReads      uint64
	SpillErrors       uint64
	ActivePins        int
}

type blockState uint8

const (
	stateVRAM blockState = iota
	stateSpillingToRAM
	stateRAM
	stateSpillingToNVMe
	stateNVMe
	statePrefetchingRAM
	statePrefetchingVRAM
)

type blockEntry struct {
	key        BlockKey
	state      blockState
	vramSlot   int
	ramSlot    int
	nvmeSlot   int
	generation uint64
	nvmeGen    uint64
	pinCount   int
	lruElem    *list.Element

	inflightDone chan struct{}
	prefetch     *prefetchOp
}

type prefetchOp struct {
	key     BlockKey
	entry   *blockEntry
	done    chan struct{}
	err     error
	futures []*PrefetchFuture
}

// PrefetchFuture represents an in-flight asynchronous promotion of a KV block
// into GPU VRAM. Concurrent [Manager.Prefetch] calls for the same key share
// one underlying promotion while each future receives its own [Pin] lease.
type PrefetchFuture struct {
	mgr       *Manager
	op        *prefetchOp
	done      <-chan struct{}
	pin       *Pin
	abandoned bool
}

// Ready reports whether the prefetch has completed without blocking.
func (f *PrefetchFuture) Ready() bool {
	if f == nil || f.done == nil {
		return false
	}
	select {
	case <-f.done:
		return true
	default:
		return false
	}
}

// Wait blocks until the prefetch completes or ctx is done, returning a pinned
// VRAM lease on success.
func (f *PrefetchFuture) Wait(ctx context.Context) (*Pin, error) {
	if f == nil || f.done == nil {
		return nil, ErrInvalidPin
	}
	if ctx == nil || ctx.Done() == nil {
		<-f.done
	} else {
		select {
		case <-f.done:
		default:
			select {
			case <-f.done:
			case <-ctx.Done():
				if f.mgr != nil && f.op != nil {
					f.mgr.abandonFuture(f)
				}
				return nil, ctx.Err()
			}
		}
	}
	if f.op != nil && f.op.err != nil {
		return nil, f.op.err
	}
	if f.pin == nil {
		return nil, ErrInvalidPin
	}
	return f.pin, nil
}

// Manager coordinates a three-tier KV-cache block hierarchy across GPU VRAM,
// host RAM, and NVMe SSD. Create it with [NewManager]; its zero value is not
// usable.
//
// If [Config.Mover] or [Config.NVMe] is nil, Manager creates and owns the
// default instance and closes it in [Manager.Close]. Caller-supplied instances
// remain owned by the caller.
type Manager struct {
	cfg           Config
	highWatermark float64
	lowWatermark  float64
	mover         DeviceMover
	ownMover      bool
	nvme          *NVMeStore
	ownNVMe       bool

	mu      sync.Mutex
	closed  bool
	blocks  map[BlockKey]*blockEntry
	nextGen uint64
	nextNVG uint64

	vramFree []int
	ramFree  []int
	nvmeFree []int
	ramSlabs [][]byte

	vramLRU *list.List
	ramLRU  *list.List
	nvmeLRU *list.List

	stats Stats

	dmaWakeCh      chan struct{}
	nvmeWakeCh     chan struct{}
	prefetchWakeCh chan struct{}
	prefetchQueue  []*prefetchOp

	dmaPending   bool
	dmaBusy      bool
	nvmePending  bool
	nvmeBusy     bool
	prefetchBusy bool

	vramWaiters  int
	ramWaiters   int
	ramInFlight  int
	dmaErrEpoch  uint64
	nvmeErrEpoch uint64
	lastDMAErr   error
	lastNVMeErr  error

	changed  chan struct{}
	stopCh   chan struct{}
	bgCtx    context.Context
	bgCancel context.CancelFunc
	wg       sync.WaitGroup
}

var closedChan = func() chan struct{} {
	ch := make(chan struct{})
	close(ch)
	return ch
}()

// NewManager initializes a three-tier KV-cache [Manager] and starts its
// background DMA spill, NVMe spill, and prefetch workers.
func NewManager(cfg Config) (*Manager, error) {
	if err := cfg.Validate(); err != nil {
		return nil, err
	}
	hw := cfg.HighWatermark
	lw := cfg.LowWatermark
	if hw == 0 && lw == 0 {
		hw = 0.8
		lw = 0.6
	} else if hw == 0 {
		hw = 0.8
	}
	if cfg.SpillQueueDepth == 0 {
		cfg.SpillQueueDepth = max(4, cfg.VRAMBlocks)
	}
	if cfg.PrefetchQueueDepth == 0 {
		cfg.PrefetchQueueDepth = max(16, cfg.VRAMBlocks*2)
	}

	mover := cfg.Mover
	ownMover := false
	if mover == nil {
		var err error
		mover, err = NewMemoryMover(MemoryMoverConfig{
			Slots:      cfg.VRAMBlocks,
			BlockBytes: cfg.BlockBytes,
		})
		if err != nil {
			return nil, err
		}
		ownMover = true
	}

	nvme := cfg.NVMe
	ownNVMe := false
	if nvme == nil {
		var err error
		nvme, err = NewNVMeStore(cfg.NVMeDir, cfg.NVMeBlocks, cfg.BlockBytes)
		if err != nil {
			if ownMover {
				_ = mover.Close()
			}
			return nil, err
		}
		ownNVMe = true
	}

	vramFree := make([]int, cfg.VRAMBlocks)
	for i := range vramFree {
		vramFree[i] = cfg.VRAMBlocks - 1 - i
	}
	ramFree := make([]int, cfg.RAMBlocks)
	for i := range ramFree {
		ramFree[i] = cfg.RAMBlocks - 1 - i
	}
	nvmeFree := make([]int, cfg.NVMeBlocks)
	for i := range nvmeFree {
		nvmeFree[i] = cfg.NVMeBlocks - 1 - i
	}

	bgCtx, bgCancel := context.WithCancel(context.Background())
	m := &Manager{
		cfg:            cfg,
		highWatermark:  hw,
		lowWatermark:   lw,
		mover:          mover,
		ownMover:       ownMover,
		nvme:           nvme,
		ownNVMe:        ownNVMe,
		blocks:         make(map[BlockKey]*blockEntry),
		vramFree:       vramFree,
		ramFree:        ramFree,
		nvmeFree:       nvmeFree,
		ramSlabs:       make([][]byte, cfg.RAMBlocks),
		vramLRU:        list.New(),
		ramLRU:         list.New(),
		nvmeLRU:        list.New(),
		dmaWakeCh:      make(chan struct{}, 1),
		nvmeWakeCh:     make(chan struct{}, 1),
		prefetchWakeCh: make(chan struct{}, 1),
		changed:        make(chan struct{}),
		stopCh:         make(chan struct{}),
		bgCtx:          bgCtx,
		bgCancel:       bgCancel,
	}

	m.wg.Add(3)
	go m.dmaSpillWorker()
	go m.nvmeSpillWorker()
	go m.prefetchWorker()
	return m, nil
}

// Mover returns the [DeviceMover] backing VRAM transfers.
func (m *Manager) Mover() DeviceMover { return m.mover }

// NVMe returns the [NVMeStore] backing tier-3 block storage.
func (m *Manager) NVMe() *NVMeStore { return m.nvme }

// Alloc allocates a free VRAM slot for key, pins it, and non-blockingly
// signals background spilling when VRAM occupancy reaches HighWatermark.
// Alloc never waits on DMA or NVMe I/O; if no VRAM slot is immediately free,
// it signals background spilling and returns [ErrVRAMExhausted].
func (m *Manager) Alloc(key BlockKey) (*Pin, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return nil, ErrClosed
	}
	if _, exists := m.blocks[key]; exists {
		return nil, fmt.Errorf("%w: %d", ErrDuplicateKey, key)
	}
	if len(m.vramFree) == 0 {
		if m.hasUnpinnedVRAMLocked() {
			m.wakeDMALocked()
		}
		return nil, ErrVRAMExhausted
	}
	slot := m.popVRAMSlotLocked()
	m.nextGen++
	entry := &blockEntry{
		key:        key,
		state:      stateVRAM,
		vramSlot:   slot,
		ramSlot:    -1,
		nvmeSlot:   -1,
		generation: m.nextGen,
		pinCount:   1,
	}
	entry.lruElem = m.vramLRU.PushFront(entry)
	m.blocks[key] = entry
	m.stats.VRAMUsed++
	m.stats.ActivePins++

	if m.needSpillLocked() && m.hasUnpinnedVRAMLocked() {
		m.wakeDMALocked()
	}
	return &Pin{
		Key:        key,
		VRAMSlot:   slot,
		Generation: entry.generation,
		mgr:        m,
	}, nil
}

// Pin takes an O(1) active VRAM lease on key and marks it most-recently used.
// If key is currently in RAM or NVMe (or in flight out of VRAM), Pin returns a
// [*NotInVRAMError] wrapping [ErrNotInVRAM] without blocking so the caller can
// schedule [Manager.Prefetch].
func (m *Manager) Pin(key BlockKey) (*Pin, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return nil, ErrClosed
	}
	entry, ok := m.blocks[key]
	if !ok {
		return nil, fmt.Errorf("%w: %d", ErrNotFound, key)
	}
	if entry.state != stateVRAM {
		return nil, &NotInVRAMError{Key: key, Tier: hintTier(entry.state)}
	}
	entry.pinCount++
	m.stats.ActivePins++
	m.vramLRU.MoveToFront(entry.lruElem)
	return &Pin{
		Key:        key,
		VRAMSlot:   entry.vramSlot,
		Generation: entry.generation,
		mgr:        m,
	}, nil
}

// Unpin releases a single-use VRAM lease returned by [Manager.Alloc],
// [Manager.Pin], or [PrefetchFuture.Wait]. It rejects nil, stale, forged, or
// already-released pins with [ErrInvalidPin]. Unpin never blocks on DMA or
// NVMe I/O.
func (m *Manager) Unpin(pin *Pin) error {
	if pin == nil || pin.mgr != m {
		return ErrInvalidPin
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return ErrClosed
	}
	if pin.unpinned.Load() {
		return ErrInvalidPin
	}
	entry, ok := m.blocks[pin.Key]
	if !ok || entry.state != stateVRAM || entry.vramSlot != pin.VRAMSlot || entry.generation != pin.Generation || entry.pinCount <= 0 {
		return ErrInvalidPin
	}
	pin.unpinned.Store(true)
	entry.pinCount--
	m.stats.ActivePins--

	if entry.pinCount == 0 && (m.needSpillLocked() || m.vramWaiters > 0) {
		m.wakeDMALocked()
	}
	return nil
}

// Prefetch asynchronously promotes key to GPU VRAM (`NVMe -> RAM -> VRAM` or
// `RAM -> VRAM`). Concurrent Prefetch calls for the same key coalesce onto one
// background transfer, and each returned [PrefetchFuture] yields its own [Pin]
// lease when Wait resolves. Prefetch never waits on DMA or NVMe I/O.
func (m *Manager) Prefetch(key BlockKey) (*PrefetchFuture, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return nil, ErrClosed
	}
	entry, ok := m.blocks[key]
	if !ok {
		return nil, fmt.Errorf("%w: %d", ErrNotFound, key)
	}
	if entry.state == stateVRAM {
		entry.pinCount++
		m.stats.ActivePins++
		m.vramLRU.MoveToFront(entry.lruElem)
		pin := &Pin{
			Key:        key,
			VRAMSlot:   entry.vramSlot,
			Generation: entry.generation,
			mgr:        m,
		}
		return &PrefetchFuture{
			mgr:  m,
			done: closedChan,
			pin:  pin,
		}, nil
	}
	if entry.prefetch != nil {
		fut := &PrefetchFuture{
			mgr:  m,
			op:   entry.prefetch,
			done: entry.prefetch.done,
		}
		entry.prefetch.futures = append(entry.prefetch.futures, fut)
		return fut, nil
	}
	if len(m.prefetchQueue) >= m.cfg.PrefetchQueueDepth {
		return nil, ErrQueueFull
	}
	op := &prefetchOp{
		key:   key,
		entry: entry,
		done:  make(chan struct{}),
	}
	fut := &PrefetchFuture{
		mgr:  m,
		op:   op,
		done: op.done,
	}
	op.futures = []*PrefetchFuture{fut}
	entry.prefetch = op
	m.prefetchQueue = append(m.prefetchQueue, op)
	m.wakePrefetchLocked()
	return fut, nil
}

// LookupTier reports the current authoritative storage tier for key.
func (m *Manager) LookupTier(key BlockKey) (Tier, bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	entry, ok := m.blocks[key]
	if !ok {
		return 0, false
	}
	return authoritativeTier(entry.state), true
}

// Stats returns a snapshot of current tier occupancy and transfer counters.
func (m *Manager) Stats() Stats {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.stats
}

// FlushBackground waits until all queued and in-flight background spill and
// prefetch work settles, or ctx is done.
func (m *Manager) FlushBackground(ctx context.Context) error {
	if ctx == nil {
		ctx = context.Background()
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.closed {
		return ErrClosed
	}
	if m.needSpillLocked() && m.hasUnpinnedVRAMLocked() {
		m.wakeDMALocked()
	}
	for m.dmaPending || m.dmaBusy || m.nvmePending || m.nvmeBusy || len(m.prefetchQueue) > 0 || m.prefetchBusy {
		ch := m.changed
		m.mu.Unlock()
		select {
		case <-ch:
		case <-ctx.Done():
			m.mu.Lock()
			return ctx.Err()
		case <-m.stopCh:
			m.mu.Lock()
			return ErrClosed
		}
		m.mu.Lock()
		if m.closed {
			return ErrClosed
		}
	}
	return nil
}

// Close shuts down background workers cleanly, waiting for all worker
// goroutines to exit, and closes any owned mover or NVMe store. Repeated calls
// are safe.
func (m *Manager) Close() error {
	if m == nil {
		return nil
	}
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return nil
	}
	m.closed = true
	m.bgCancel()
	close(m.stopCh)
	for _, op := range m.prefetchQueue {
		op.err = ErrClosed
		op.entry.prefetch = nil
		close(op.done)
	}
	m.prefetchQueue = nil
	m.broadcastLocked()
	m.mu.Unlock()

	m.wg.Wait()

	var errs []error
	if m.ownMover && m.mover != nil {
		if err := m.mover.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	if m.ownNVMe && m.nvme != nil {
		if err := m.nvme.Close(); err != nil {
			errs = append(errs, err)
		}
	}
	return errors.Join(errs...)
}

func (m *Manager) abandonFuture(f *PrefetchFuture) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if f.abandoned {
		return
	}
	f.abandoned = true
	if f.pin != nil && !f.pin.unpinned.Load() && !m.closed {
		pin := f.pin
		entry, ok := m.blocks[pin.Key]
		if ok && entry.state == stateVRAM && entry.vramSlot == pin.VRAMSlot && entry.generation == pin.Generation && entry.pinCount > 0 {
			pin.unpinned.Store(true)
			entry.pinCount--
			m.stats.ActivePins--
			if entry.pinCount == 0 && (m.needSpillLocked() || m.vramWaiters > 0) {
				m.wakeDMALocked()
			}
		}
	}
}

func authoritativeTier(s blockState) Tier {
	switch s {
	case stateVRAM, stateSpillingToRAM:
		return TierVRAM
	case stateRAM, stateSpillingToNVMe, statePrefetchingVRAM:
		return TierRAM
	default:
		return TierNVMe
	}
}

func hintTier(s blockState) Tier {
	switch s {
	case stateSpillingToRAM, stateRAM, statePrefetchingVRAM:
		return TierRAM
	default:
		return TierNVMe
	}
}

func (m *Manager) broadcastLocked() {
	close(m.changed)
	m.changed = make(chan struct{})
}

func (m *Manager) wakeDMALocked() {
	m.dmaPending = true
	select {
	case m.dmaWakeCh <- struct{}{}:
	default:
	}
}

func (m *Manager) wakeNVMeLocked() {
	m.nvmePending = true
	select {
	case m.nvmeWakeCh <- struct{}{}:
	default:
	}
}

func (m *Manager) wakePrefetchLocked() {
	select {
	case m.prefetchWakeCh <- struct{}{}:
	default:
	}
}

func (m *Manager) needSpillLocked() bool {
	return float64(m.stats.VRAMUsed)/float64(m.cfg.VRAMBlocks) >= m.highWatermark
}

func (m *Manager) aboveLowLocked() bool {
	frac := float64(m.stats.VRAMUsed) / float64(m.cfg.VRAMBlocks)
	if m.lowWatermark == m.highWatermark {
		return frac >= m.lowWatermark
	}
	return frac > m.lowWatermark
}

func (m *Manager) hasUnpinnedVRAMLocked() bool {
	return m.pickVRAMVictimLocked() != nil
}

func (m *Manager) pickVRAMVictimLocked() *blockEntry {
	for e := m.vramLRU.Back(); e != nil; e = e.Prev() {
		entry := e.Value.(*blockEntry)
		if entry.pinCount == 0 {
			return entry
		}
	}
	return nil
}

func (m *Manager) popVRAMSlotLocked() int {
	n := len(m.vramFree) - 1
	slot := m.vramFree[n]
	m.vramFree = m.vramFree[:n]
	return slot
}

func (m *Manager) popRAMSlotLocked() int {
	n := len(m.ramFree) - 1
	slot := m.ramFree[n]
	m.ramFree = m.ramFree[:n]
	return slot
}

func (m *Manager) popNVMeSlotLocked() int {
	n := len(m.nvmeFree) - 1
	slot := m.nvmeFree[n]
	m.nvmeFree = m.nvmeFree[:n]
	return slot
}

func (m *Manager) ramSlabLocked(slot int) []byte {
	if m.ramSlabs[slot] == nil {
		m.ramSlabs[slot] = make([]byte, m.cfg.BlockBytes)
	}
	return m.ramSlabs[slot]
}

// acquireRAMSlotLocked acquires a free RAM slot, triggering nvmeSpillWorker if
// RAM is currently full. Caller holds m.mu on entry and exit.
func (m *Manager) acquireRAMSlotLocked() (int, error) {
	if len(m.ramFree) > 0 {
		return m.popRAMSlotLocked(), nil
	}
	m.ramWaiters++
	defer func() { m.ramWaiters-- }()
	startErrEpoch := m.nvmeErrEpoch

	for len(m.ramFree) == 0 {
		if m.closed {
			return -1, ErrClosed
		}
		if m.nvmeErrEpoch != startErrEpoch {
			return -1, m.lastNVMeErr
		}
		if m.ramLRU.Len() == 0 && !m.nvmeBusy && !m.nvmePending && m.ramInFlight == 0 {
			return -1, errors.New("tier: no RAM victim available to spill to NVMe")
		}
		if m.ramLRU.Len() > 0 {
			m.wakeNVMeLocked()
		}
		ch := m.changed
		m.mu.Unlock()
		select {
		case <-ch:
		case <-m.stopCh:
			m.mu.Lock()
			return -1, ErrClosed
		}
		m.mu.Lock()
	}
	return m.popRAMSlotLocked(), nil
}

// acquireVRAMSlotLocked acquires a free VRAM slot for a prefetch, triggering
// dmaSpillWorker if VRAM is currently full. Caller holds m.mu on entry and exit.
func (m *Manager) acquireVRAMSlotLocked() (int, error) {
	if len(m.vramFree) > 0 {
		return m.popVRAMSlotLocked(), nil
	}
	m.vramWaiters++
	defer func() { m.vramWaiters-- }()
	startErrEpoch := m.dmaErrEpoch

	for len(m.vramFree) == 0 {
		if m.closed {
			return -1, ErrClosed
		}
		if m.dmaErrEpoch != startErrEpoch {
			return -1, m.lastDMAErr
		}
		if !m.hasUnpinnedVRAMLocked() && !m.dmaBusy && !m.dmaPending {
			return -1, ErrVRAMExhausted
		}
		if m.hasUnpinnedVRAMLocked() {
			m.wakeDMALocked()
		}
		ch := m.changed
		m.mu.Unlock()
		select {
		case <-ch:
		case <-m.stopCh:
			m.mu.Lock()
			return -1, ErrClosed
		}
		m.mu.Lock()
	}
	return m.popVRAMSlotLocked(), nil
}

// dmaSpillWorker demotes unpinned LRU VRAM blocks to RAM via asynchronous DMA.
// It never frees a VRAM slot until Completion.Wait finishes.
func (m *Manager) dmaSpillWorker() {
	defer m.wg.Done()
	for {
		select {
		case <-m.stopCh:
			return
		case <-m.dmaWakeCh:
		}
		m.runDMASpillPass()
	}
}

func (m *Manager) runDMASpillPass() {
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return
	}
	m.dmaBusy = true
	m.dmaPending = false
	defer func() {
		m.dmaBusy = false
		m.broadcastLocked()
		m.mu.Unlock()
	}()

	spilling := m.needSpillLocked() || m.vramWaiters > 0
	for spilling {
		if m.closed {
			return
		}
		if m.vramWaiters == 0 && !m.aboveLowLocked() {
			return
		}
		if m.pickVRAMVictimLocked() == nil {
			return
		}
		ramSlot, err := m.acquireRAMSlotLocked()
		if err != nil {
			if !errors.Is(err, ErrClosed) {
				m.dmaErrEpoch++
				m.lastDMAErr = err
			}
			return
		}
		// Re-select victim after potentially waiting for RAM slot.
		if m.closed || (m.vramWaiters == 0 && !m.aboveLowLocked()) {
			m.ramFree = append(m.ramFree, ramSlot)
			return
		}
		victim := m.pickVRAMVictimLocked()
		if victim == nil {
			m.ramFree = append(m.ramFree, ramSlot)
			return
		}

		// Transition to stateSpillingToRAM before releasing m.mu so neither
		// Alloc, Pin, nor another spill can touch this VRAM slot.
		m.vramLRU.Remove(victim.lruElem)
		victim.lruElem = nil
		victim.state = stateSpillingToRAM
		victim.ramSlot = ramSlot
		doneCh := make(chan struct{})
		victim.inflightDone = doneCh
		vramSlot := victim.vramSlot
		slab := m.ramSlabLocked(ramSlot)
		m.ramInFlight++
		m.mu.Unlock()

		comp, err := m.mover.CopyToHostAsync(m.bgCtx, vramSlot, slab)
		if err == nil {
			// Once a DMA has been submitted, wait for completion before
			// releasing either buffer so the DMA engine never writes into
			// reused memory.
			err = comp.Wait(context.Background())
		}

		m.mu.Lock()
		m.ramInFlight--
		close(doneCh)
		victim.inflightDone = nil

		if err != nil {
			// Roll back: VRAM remains authoritative and untouched.
			victim.state = stateVRAM
			victim.ramSlot = -1
			victim.lruElem = m.vramLRU.PushFront(victim)
			m.ramFree = append(m.ramFree, ramSlot)
			if !errors.Is(err, ErrClosed) && !errors.Is(err, context.Canceled) {
				m.stats.SpillErrors++
				m.dmaErrEpoch++
				m.lastDMAErr = err
			}
			m.broadcastLocked()
			return
		}

		// DMA finished cleanly: publish in RAM first, and ONLY NOW free VRAM slot.
		victim.state = stateRAM
		victim.vramSlot = -1
		victim.lruElem = m.ramLRU.PushFront(victim)
		m.vramFree = append(m.vramFree, vramSlot)
		m.stats.VRAMUsed--
		m.stats.RAMUsed++
		m.stats.SpillsVRAMToRAM++
		m.broadcastLocked()

		spilling = m.vramWaiters > 0 || m.aboveLowLocked()
	}
}

// nvmeSpillWorker demotes oldest RAM blocks to NVMe with CRC32C framing,
// releasing the RAM slab only after the NVMe write completes.
func (m *Manager) nvmeSpillWorker() {
	defer m.wg.Done()
	for {
		select {
		case <-m.stopCh:
			return
		case <-m.nvmeWakeCh:
		}
		m.runNVMeSpillPass()
	}
}

func (m *Manager) runNVMeSpillPass() {
	m.mu.Lock()
	if m.closed {
		m.mu.Unlock()
		return
	}
	m.nvmeBusy = true
	m.nvmePending = false
	defer func() {
		m.nvmeBusy = false
		m.broadcastLocked()
		m.mu.Unlock()
	}()

	for m.ramWaiters > len(m.ramFree) || (len(m.ramFree) == 0 && m.dmaPending) {
		if m.closed {
			return
		}
		elem := m.ramLRU.Back()
		if elem == nil {
			return
		}
		victim := elem.Value.(*blockEntry)

		nvmeSlot, ok := m.reserveNVMeSlotLocked()
		if !ok {
			m.nvmeErrEpoch++
			m.lastNVMeErr = errors.New("tier: NVMe slots exhausted")
			return
		}

		m.ramLRU.Remove(victim.lruElem)
		victim.lruElem = nil
		victim.state = stateSpillingToNVMe
		victim.nvmeSlot = nvmeSlot
		m.nextNVG++
		nvmeGen := m.nextNVG
		victim.nvmeGen = nvmeGen
		doneCh := make(chan struct{})
		victim.inflightDone = doneCh
		ramSlot := victim.ramSlot
		slab := m.ramSlabLocked(ramSlot)
		m.ramInFlight++
		m.mu.Unlock()

		err := m.nvme.WriteSlot(m.bgCtx, nvmeSlot, nvmeGen, slab)

		m.mu.Lock()
		m.ramInFlight--
		close(doneCh)
		victim.inflightDone = nil

		if err != nil {
			// Roll back: RAM remains authoritative and untouched.
			victim.state = stateRAM
			victim.nvmeSlot = -1
			victim.nvmeGen = 0
			victim.lruElem = m.ramLRU.PushFront(victim)
			m.nvmeFree = append(m.nvmeFree, nvmeSlot)
			if !errors.Is(err, ErrClosed) && !errors.Is(err, context.Canceled) {
				m.stats.SpillErrors++
				m.nvmeErrEpoch++
				m.lastNVMeErr = err
			}
			m.broadcastLocked()
			return
		}

		// NVMe write finished cleanly: publish in TierNVMe, then release RAM slab.
		victim.state = stateNVMe
		victim.ramSlot = -1
		victim.lruElem = m.nvmeLRU.PushFront(victim)
		m.ramFree = append(m.ramFree, ramSlot)
		m.stats.RAMUsed--
		m.stats.NVMeUsed++
		m.stats.SpillsRAMToNVMe++
		m.broadcastLocked()
	}
}

func (m *Manager) reserveNVMeSlotLocked() (int, bool) {
	if len(m.nvmeFree) > 0 {
		return m.popNVMeSlotLocked(), true
	}
	// Evict oldest resident NVMe block that does not have a pending prefetch.
	for elem := m.nvmeLRU.Back(); elem != nil; elem = elem.Prev() {
		evict := elem.Value.(*blockEntry)
		if evict.prefetch != nil {
			continue
		}
		m.nvmeLRU.Remove(elem)
		evict.lruElem = nil
		slot := evict.nvmeSlot
		evict.nvmeSlot = -1
		delete(m.blocks, evict.key)
		m.stats.NVMeUsed--
		m.stats.EvictionsFromNVMe++
		return slot, true
	}
	return -1, false
}

// prefetchWorker promotes queued blocks asynchronously along NVMe -> RAM -> VRAM.
// Resource acquisition follows a strict DAG (VRAM slot -> RAM slot) so it
// cannot deadlock with dmaSpillWorker or nvmeSpillWorker even at 1-slot tiers.
func (m *Manager) prefetchWorker() {
	defer m.wg.Done()
	for {
		m.mu.Lock()
		for len(m.prefetchQueue) == 0 && !m.closed {
			m.mu.Unlock()
			select {
			case <-m.stopCh:
				return
			case <-m.prefetchWakeCh:
			}
			m.mu.Lock()
		}
		if m.closed {
			m.mu.Unlock()
			return
		}
		op := m.prefetchQueue[0]
		copy(m.prefetchQueue, m.prefetchQueue[1:])
		m.prefetchQueue[len(m.prefetchQueue)-1] = nil
		m.prefetchQueue = m.prefetchQueue[:len(m.prefetchQueue)-1]
		m.prefetchBusy = true
		m.mu.Unlock()

		m.executePrefetch(op)

		m.mu.Lock()
		m.prefetchBusy = false
		m.broadcastLocked()
		m.mu.Unlock()
	}
}

func (m *Manager) executePrefetch(op *prefetchOp) {
	m.mu.Lock()
	defer m.mu.Unlock()

	entry := op.entry
	fail := func(err error) {
		op.err = err
		entry.prefetch = nil
		close(op.done)
		m.broadcastLocked()
	}

	if m.closed {
		fail(ErrClosed)
		return
	}

	// Keep RAM-resident target at MRU so nvmeSpillWorker prefers other blocks
	// while we acquire a VRAM slot.
	if entry.state == stateRAM && entry.lruElem != nil {
		m.ramLRU.MoveToFront(entry.lruElem)
	}

	// Step 1: Acquire a destination VRAM slot first (strict DAG order).
	reservedVRAM := -1
	if entry.state != stateVRAM {
		slot, err := m.acquireVRAMSlotLocked()
		if err != nil {
			fail(err)
			return
		}
		reservedVRAM = slot
	}

	// Step 2: Wait for any in-flight downward spill on this entry to settle.
	for entry.state == stateSpillingToRAM || entry.state == stateSpillingToNVMe {
		ch := entry.inflightDone
		m.mu.Unlock()
		select {
		case <-ch:
		case <-m.stopCh:
			m.mu.Lock()
			if reservedVRAM >= 0 {
				m.vramFree = append(m.vramFree, reservedVRAM)
			}
			fail(ErrClosed)
			return
		}
		m.mu.Lock()
	}

	if m.closed {
		if reservedVRAM >= 0 {
			m.vramFree = append(m.vramFree, reservedVRAM)
		}
		fail(ErrClosed)
		return
	}

	// If an in-flight spill rolled back to VRAM, we don't need our reserved slot.
	if entry.state == stateVRAM {
		if reservedVRAM >= 0 {
			m.vramFree = append(m.vramFree, reservedVRAM)
		}
		m.finishPrefetchLocked(op, entry)
		return
	}

	// Step 3: If currently on NVMe, stage NVMe -> RAM with CRC32C verification.
	if entry.state == stateNVMe {
		ramSlot, err := m.acquireRAMSlotLocked()
		if err != nil {
			if reservedVRAM >= 0 {
				m.vramFree = append(m.vramFree, reservedVRAM)
			}
			fail(err)
			return
		}
		if m.closed {
			m.ramFree = append(m.ramFree, ramSlot)
			if reservedVRAM >= 0 {
				m.vramFree = append(m.vramFree, reservedVRAM)
			}
			fail(ErrClosed)
			return
		}
		if entry.lruElem != nil {
			m.nvmeLRU.Remove(entry.lruElem)
			entry.lruElem = nil
		}
		entry.state = statePrefetchingRAM
		entry.ramSlot = ramSlot
		doneCh := make(chan struct{})
		entry.inflightDone = doneCh
		nvmeSlot := entry.nvmeSlot
		nvmeGen := entry.nvmeGen
		slab := m.ramSlabLocked(ramSlot)
		m.ramInFlight++
		m.mu.Unlock()

		err = m.nvme.ReadSlot(m.bgCtx, nvmeSlot, nvmeGen, slab)

		m.mu.Lock()
		m.ramInFlight--
		close(doneCh)
		entry.inflightDone = nil

		if err != nil {
			if errors.Is(err, ErrCorruptBlock) {
				m.stats.CorruptReads++
			}
			entry.state = stateNVMe
			entry.ramSlot = -1
			entry.lruElem = m.nvmeLRU.PushFront(entry)
			m.ramFree = append(m.ramFree, ramSlot)
			if reservedVRAM >= 0 {
				m.vramFree = append(m.vramFree, reservedVRAM)
			}
			fail(err)
			return
		}

		// Verified NVMe read succeeded: promote to RAM and free NVMe slot.
		entry.state = stateRAM
		entry.nvmeSlot = -1
		entry.nvmeGen = 0
		m.nvmeFree = append(m.nvmeFree, nvmeSlot)
		m.stats.NVMeUsed--
		m.stats.RAMUsed++
		m.stats.PrefetchesToRAM++
	}

	// Step 4: Promote RAM -> VRAM using reservedVRAM.
	if entry.lruElem != nil {
		m.ramLRU.Remove(entry.lruElem)
		entry.lruElem = nil
	}
	if reservedVRAM < 0 {
		slot, err := m.acquireVRAMSlotLocked()
		if err != nil {
			entry.lruElem = m.ramLRU.PushFront(entry)
			fail(err)
			return
		}
		reservedVRAM = slot
	}
	if m.closed {
		entry.lruElem = m.ramLRU.PushFront(entry)
		m.vramFree = append(m.vramFree, reservedVRAM)
		fail(ErrClosed)
		return
	}

	ramSlot := entry.ramSlot
	entry.state = statePrefetchingVRAM
	entry.vramSlot = reservedVRAM
	doneCh := make(chan struct{})
	entry.inflightDone = doneCh
	slab := m.ramSlabLocked(ramSlot)
	m.ramInFlight++
	m.mu.Unlock()

	comp, err := m.mover.CopyFromHostAsync(m.bgCtx, slab, reservedVRAM)
	if err == nil {
		err = comp.Wait(context.Background())
	}

	m.mu.Lock()
	m.ramInFlight--
	close(doneCh)
	entry.inflightDone = nil

	if err != nil {
		// Roll back: RAM remains authoritative and VRAM slot is returned.
		entry.state = stateRAM
		entry.vramSlot = -1
		entry.lruElem = m.ramLRU.PushFront(entry)
		m.vramFree = append(m.vramFree, reservedVRAM)
		fail(err)
		return
	}

	// H2D DMA finished: publish in VRAM, release RAM slab, bump generation.
	m.nextGen++
	entry.generation = m.nextGen
	entry.state = stateVRAM
	entry.ramSlot = -1
	entry.lruElem = m.vramLRU.PushFront(entry)
	m.ramFree = append(m.ramFree, ramSlot)
	m.stats.RAMUsed--
	m.stats.VRAMUsed++
	m.stats.PrefetchesToVRAM++

	m.finishPrefetchLocked(op, entry)
}

func (m *Manager) finishPrefetchLocked(op *prefetchOp, entry *blockEntry) {
	m.vramLRU.MoveToFront(entry.lruElem)
	for _, f := range op.futures {
		if f.abandoned {
			continue
		}
		entry.pinCount++
		m.stats.ActivePins++
		f.pin = &Pin{
			Key:        entry.key,
			VRAMSlot:   entry.vramSlot,
			Generation: entry.generation,
			mgr:        m,
		}
	}
	entry.prefetch = nil
	close(op.done)
	if m.needSpillLocked() && m.hasUnpinnedVRAMLocked() {
		m.wakeDMALocked()
	}
	m.broadcastLocked()
}
