package batch

import (
	"fmt"
	"sync"

	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

// MemoryBudgetTracker tracks admission and allocation limits against KV pool blocks.
type MemoryBudgetTracker struct {
	mu          sync.Mutex
	pool        *cudakv.BlockAllocator
	allocations map[int64]uint64
}

// NewMemoryBudgetTracker returns a tracker of pool. A tracker of a nil
// pool refuses admission and binding rather than inventing pool ownership.
func NewMemoryBudgetTracker(pool *cudakv.BlockAllocator) *MemoryBudgetTracker {
	return &MemoryBudgetTracker{
		pool:        pool,
		allocations: make(map[int64]uint64),
	}
}

// CanAdmit checks if the block manager has sufficient free blocks to admit a request
// with promptTokens tokens and shared prefix blocks.
func (t *MemoryBudgetTracker) CanAdmit(promptTokens int, sharedBlocks []int) bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	pool := t.pool
	if pool == nil || pool.BlockSize() <= 0 || promptTokens <= 0 || pool.TotalBlocks() < 0 {
		return false
	}
	blockSize := pool.BlockSize()
	neededBlocks := (promptTokens-1)/blockSize + 1 - len(sharedBlocks)
	if len(sharedBlocks) > promptTokens/blockSize {
		return false
	}
	seen := map[int]bool{}
	for _, block := range sharedBlocks {
		n, err := pool.Holders(block)
		if err != nil || n <= 0 || seen[block] {
			return false
		}
		seen[block] = true
	}
	if neededBlocks <= 0 {
		return true
	}
	return pool.NumFreeBlocks() >= neededBlocks
}

// AllocSequence allocates initial physical KV blocks for seqID.
func (t *MemoryBudgetTracker) AllocSequence(seqID int64, shared []int, promptTokens int) ([]int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	pool := t.pool
	if pool == nil || pool.BlockSize() <= 0 || promptTokens <= 0 {
		return nil, fmt.Errorf("%w: actual initialized block allocator required", ErrCorruptBlockTable)
	}

	if err := pool.AllocSequence(seqID, shared, promptTokens); err != nil {
		return nil, fmt.Errorf("cudabatch: alloc sequence %d: %w", seqID, err)
	}
	t.allocations[seqID], _ = pool.AllocationGeneration(seqID)
	return pool.Table(seqID), nil
}

// AppendToken reserves room for an additional generated token.
func (t *MemoryBudgetTracker) AppendToken(seqID int64) error {
	t.mu.Lock()
	defer t.mu.Unlock()
	pool := t.pool
	if pool == nil {
		return ErrCorruptBlockTable
	}
	length, ok := pool.SequenceLength(seqID)
	if !ok || pool.ValidateSequence(seqID, t.allocations[seqID], pool.Table(seqID), length) != nil {
		return ErrCorruptBlockTable
	}

	if err := pool.AppendToken(seqID); err != nil {
		return fmt.Errorf("cudabatch: append token %d: %w", seqID, err)
	}
	return nil
}

// FreeSequence frees sequence blocks when all execution holders complete.
func (t *MemoryBudgetTracker) FreeSequence(seqID int64) {
	t.mu.Lock()
	defer t.mu.Unlock()
	pool := t.pool
	if pool == nil {
		return
	}
	length, ok := pool.SequenceLength(seqID)
	if !ok || pool.ValidateSequence(seqID, t.allocations[seqID], pool.Table(seqID), length) != nil {
		return
	}

	pool.FreeSequence(seqID)
	delete(t.allocations, seqID)
}

// RetainPrefix keeps the blocks holding the first tokens tokens of seqID
// alive past the sequence, for a continuation to share, and returns them.
// Only whole blocks are retained (see [cudakv.BlockAllocator.Share]): a
// partly filled block stays the sequence's own, since it may still write
// the rest of it. Release the blocks with ReleasePrefix.
func (t *MemoryBudgetTracker) RetainPrefix(seqID int64, tokens int) ([]int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	pool := t.pool
	if pool == nil {
		return nil, ErrCorruptBlockTable
	}
	blocks, err := pool.Share(seqID, tokens)
	if err != nil {
		return nil, fmt.Errorf("cudabatch: retain prefix of %d: %w", seqID, err)
	}
	if err := pool.Retain(blocks); err != nil {
		return nil, fmt.Errorf("cudabatch: retain prefix of %d: %w", seqID, err)
	}
	return blocks, nil
}

// ReleasePrefix releases blocks returned by RetainPrefix.
func (t *MemoryBudgetTracker) ReleasePrefix(blocks []int) error {
	if t.pool == nil || len(blocks) == 0 {
		return nil
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.pool.Release(blocks)
}
