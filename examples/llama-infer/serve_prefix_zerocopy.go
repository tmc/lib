//go:build !tpu

package main

import "sync"

// serveZeroCopyBlockTable tracks per-slot physical prefix KV block mappings
// for zero-copy shared prefix pages.
//
// Each serving slot s has maxBlocksPerSeq entries covering positions
// [0, maxBlocksPerSeq*blockSize). An entry >= 0 names a read-only physical
// block ID in the GPU prefix KV pool (kPool/vPool); an entry == -1 means that
// logical block resides in the slot's private writable KV cache (kCache/vCache).
//
// Safe for concurrent use.
type serveZeroCopyBlockTable struct {
	mu              sync.Mutex
	slots           int
	maxBlocksPerSeq int
	blockSize       int
	bytesPerBlock   int64

	table       []int32 // flat [slots * maxBlocksPerSeq], -1 = private slot KV
	slotBlocks  [][]int // per-slot pinned physical pool block IDs for release
	dirty       bool
	activeCount int
}

func newServeZeroCopyBlockTable(slots, maxSeqLen, blockSize int, bytesPerBlock int64) *serveZeroCopyBlockTable {
	if slots < 1 {
		slots = 1
	}
	if blockSize < 1 {
		blockSize = servePrefixBlockTokens
	}
	maxBlocks := max(1, (maxSeqLen+blockSize-1)/blockSize)
	table := make([]int32, slots*maxBlocks)
	for i := range table {
		table[i] = -1
	}
	return &serveZeroCopyBlockTable{
		slots:           slots,
		maxBlocksPerSeq: maxBlocks,
		blockSize:       blockSize,
		bytesPerBlock:   bytesPerBlock,
		table:           table,
		slotBlocks:      make([][]int, slots),
		dirty:           true,
	}
}

// mapPrefix binds slot's logical prefix blocks [0, len(poolBlocks)) directly to
// the physical pool block IDs in poolBlocks without copying KV data. If remap
// is non-nil (negative-control testing only), mapped table entries honor remap
// while slotBlocks retains the true pinned pool IDs for clean unpinning.
//
// Any prior mappings held by slot are returned in prevPinned so the caller can
// unpin them.
func (t *serveZeroCopyBlockTable) mapPrefix(slot int, poolBlocks []int, remap map[int]int) (sharedBlocks int, bytesAvoided int64, prevPinned []int) {
	if t == nil || slot < 0 || slot >= t.slots {
		return 0, 0, nil
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	prevPinned = t.clearSlotLocked(slot)
	n := min(len(poolBlocks), t.maxBlocksPerSeq)
	if n == 0 {
		return 0, 0, prevPinned
	}
	base := slot * t.maxBlocksPerSeq
	pinned := make([]int, n)
	for seqBlk := 0; seqBlk < n; seqBlk++ {
		poolBlk := poolBlocks[seqBlk]
		pinned[seqBlk] = poolBlk
		if remap != nil {
			if r, ok := remap[seqBlk]; ok {
				poolBlk = r
			}
		}
		t.table[base+seqBlk] = int32(poolBlk)
	}
	t.slotBlocks[slot] = pinned
	t.activeCount += n
	t.dirty = true
	return n, int64(n) * t.bytesPerBlock, prevPinned
}

// copyOnWritePartialBlock detaches a shared read-only prefix block at
// (slot, blockIdx) so the slot writes into its private writable KV block
// (table entry = -1). It returns the detached physical pool block ID and true
// when copy-on-write occurred, so the caller can decrement its refCount.
func (t *serveZeroCopyBlockTable) copyOnWritePartialBlock(slot, blockIdx int) (oldPoolBlk int, cow bool) {
	if t == nil || slot < 0 || slot >= t.slots || blockIdx < 0 || blockIdx >= t.maxBlocksPerSeq {
		return -1, false
	}
	t.mu.Lock()
	defer t.mu.Unlock()

	idx := slot*t.maxBlocksPerSeq + blockIdx
	if t.table[idx] < 0 {
		return -1, false
	}
	t.table[idx] = -1
	oldPoolBlk = -1
	if blockIdx < len(t.slotBlocks[slot]) {
		oldPoolBlk = t.slotBlocks[slot][blockIdx]
		t.slotBlocks[slot][blockIdx] = -1
	}
	if oldPoolBlk >= 0 {
		t.activeCount--
	}
	t.dirty = true
	return oldPoolBlk, oldPoolBlk >= 0
}

// releaseSlot clears all prefix block mappings for slot and returns the
// physical pool block IDs that must be unpinned in the prefix cache.
func (t *serveZeroCopyBlockTable) releaseSlot(slot int) []int {
	if t == nil || slot < 0 || slot >= t.slots {
		return nil
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.clearSlotLocked(slot)
}

func (t *serveZeroCopyBlockTable) clearSlotLocked(slot int) []int {
	pinned := t.slotBlocks[slot]
	if len(pinned) == 0 {
		return nil
	}
	base := slot * t.maxBlocksPerSeq
	for i := 0; i < len(pinned) && i < t.maxBlocksPerSeq; i++ {
		t.table[base+i] = -1
	}
	var out []int
	for _, blk := range pinned {
		if blk >= 0 {
			out = append(out, blk)
		}
	}
	t.slotBlocks[slot] = nil
	t.activeCount -= len(out)
	if t.activeCount < 0 {
		t.activeCount = 0
	}
	t.dirty = true
	return out
}

// isMapped reports whether logical block blockIdx of slot is currently backed
// by a shared read-only prefix pool block.
func (t *serveZeroCopyBlockTable) isMapped(slot, blockIdx int) bool {
	if t == nil || slot < 0 || slot >= t.slots || blockIdx < 0 || blockIdx >= t.maxBlocksPerSeq {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.table[slot*t.maxBlocksPerSeq+blockIdx] >= 0
}

// blockAt returns the block table entry for (slot, blockIdx), or -1 if private
// or out of bounds.
func (t *serveZeroCopyBlockTable) blockAt(slot, blockIdx int) int32 {
	if t == nil || slot < 0 || slot >= t.slots || blockIdx < 0 || blockIdx >= t.maxBlocksPerSeq {
		return -1
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.table[slot*t.maxBlocksPerSeq+blockIdx]
}

// hasAnyMapped reports whether at least one slot currently maps a shared prefix
// pool block.
func (t *serveZeroCopyBlockTable) hasAnyMapped() bool {
	if t == nil {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.activeCount > 0
}

// activeMappings returns the total number of active slot->pool block references.
func (t *serveZeroCopyBlockTable) activeMappings() int {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.activeCount
}

// snapshotIfDirty copies the flat block table into dst and clears the dirty
// flag if any mapping changed since the last snapshot.
func (t *serveZeroCopyBlockTable) snapshotIfDirty(dst []int32) bool {
	if t == nil || len(dst) < len(t.table) {
		return false
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if !t.dirty {
		return false
	}
	copy(dst, t.table)
	t.dirty = false
	return true
}

// tableLen returns the flat int32 element count (slots * maxBlocksPerSeq).
func (t *serveZeroCopyBlockTable) tableLen() int {
	if t == nil {
		return 0
	}
	return len(t.table)
}
