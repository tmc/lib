package cudakv

import (
	"fmt"
	"maps"
	"slices"
)

// Reserve makes position pos of seqID ready to write and returns the
// block holding it and the slot within that block. pos may be any position
// the sequence already covers, or its length, in which case Reserve first
// extends it by one token as AppendToken does. The block must be writable
// by seqID: a block the sequence shares with another holder is read-only.
func (a *BlockAllocator) Reserve(seqID int64, pos int) (block, slot int, err error) {
	if err := a.admissionError(); err != nil {
		return 0, 0, err
	}
	n, ok := a.lens[seqID]
	if !ok {
		return 0, 0, fmt.Errorf("%s: sequence %d not found", pkgName, seqID)
	}
	if pos < 0 || pos > n {
		return 0, 0, fmt.Errorf("%s: sequence %d has %d tokens, cannot reserve position %d", pkgName, seqID, n, pos)
	}
	if pos == n {
		if err := a.AppendToken(seqID); err != nil {
			return 0, 0, err
		}
	}
	block = a.tables[seqID][pos/a.blockSize]
	if !a.Writable(seqID, block) {
		return 0, 0, fmt.Errorf("%s: sequence %d cannot write position %d: block %d is shared or not resident", pkgName, seqID, pos, block)
	}
	return block, pos % a.blockSize, nil
}

// Share returns the blocks holding the first tokens tokens of seqID,
// rounded down to whole blocks: the blocks another sequence may start on
// with AllocSequence. A partly filled block is never shared, since its owner
// may still write the rest of it. Share does not add holders.
func (a *BlockAllocator) Share(seqID int64, tokens int) ([]int, error) {
	if err := a.admissionError(); err != nil {
		return nil, err
	}
	n, ok := a.lens[seqID]
	if !ok || a.suspended[seqID] {
		return nil, fmt.Errorf("%s: sequence %d not found or not resident", pkgName, seqID)
	}
	if tokens < 0 || tokens > n {
		return nil, fmt.Errorf("%s: sequence %d has %d tokens, cannot share %d", pkgName, seqID, n, tokens)
	}
	return slices.Clone(a.tables[seqID][:tokens/a.blockSize]), nil
}

// Writable reports whether seqID may write block: the sequence is resident,
// block is in its table, and nothing else holds block.
func (a *BlockAllocator) Writable(seqID int64, block int) bool {
	if a.suspended[seqID] || block < 0 || block >= len(a.holders) || a.unavailable[block] || a.holders[block] != 1 {
		return false
	}
	return slices.Contains(a.tables[seqID], block)
}

// Check verifies the allocator's ownership invariants and reports the
// first violation:
//   - a block is on the free list exactly when nothing holds it;
//   - each resident sequence's table covers its length, in distinct, held
//     blocks;
//   - each block's holders are the tables it appears in plus its Retains;
//   - a block held more than once is full in every table it appears in, so
//     no two holders can both be writing it.
func (a *BlockAllocator) Check() error {
	if err := a.admissionError(); err != nil {
		return err
	}
	onFree := make([]bool, a.totalBlocks)
	for _, b := range a.free {
		if b < 0 || b >= a.totalBlocks || onFree[b] {
			return fmt.Errorf("%s: free list holds block %d twice or out of range", pkgName, b)
		}
		onFree[b] = true
	}
	for b, h := range a.holders {
		if (h == 0) != onFree[b] {
			return fmt.Errorf("%s: block %d has %d holders, on the free list %v", pkgName, b, h, onFree[b])
		}
	}
	tables := make([]int, a.totalBlocks)
	last := make([]int64, a.totalBlocks) // 1 + the index of the last sequence seen holding each block
	seqs := slices.Sorted(maps.Keys(a.tables))
	for k, seq := range seqs {
		table, n := a.tables[seq], a.lens[seq]
		if table == nil && a.suspended[seq] {
			continue // host resident
		}
		if len(table) != (n+a.blockSize-1)/a.blockSize {
			return fmt.Errorf("%s: sequence %d has %d blocks for %d tokens of %d", pkgName, seq, len(table), n, a.blockSize)
		}
		for _, b := range table {
			if b < 0 || b >= a.totalBlocks || a.holders[b] == 0 {
				return fmt.Errorf("%s: sequence %d holds free or out-of-range block %d", pkgName, seq, b)
			}
			if last[b] == int64(k)+1 {
				return fmt.Errorf("%s: sequence %d holds block %d twice", pkgName, seq, b)
			}
			last[b] = int64(k) + 1
			tables[b]++
		}
	}
	for b, n := range tables {
		if r := a.retained[b]; r < 0 || n+r != a.holders[b] {
			return fmt.Errorf("%s: block %d is in %d tables and retained %d times but has %d holders", pkgName, b, n, r, a.holders[b])
		}
	}
	for _, seq := range seqs {
		table, n := a.tables[seq], a.lens[seq]
		for i, b := range table {
			if a.holders[b] > 1 && (i+1)*a.blockSize > n {
				return fmt.Errorf("%s: block %d has %d holders but sequence %d has filled only %d of its %d slots", pkgName, b, a.holders[b], seq, n-i*a.blockSize, a.blockSize)
			}
		}
	}
	return nil
}
