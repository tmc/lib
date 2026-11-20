// SPDX-License-Identifier: Apache-2.0

package kv

import (
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"sync"
	"time"
)

// DefaultPrefixBlockSize is the token granularity of content-addressed prefix
// cache blocks used by paged KV prefill reuse.
const DefaultPrefixBlockSize = 16

// PrefixBlockMatch describes the longest complete-block prefix of a prompt
// that matched in a PrefixBlockCache while leaving at least one suffix token
// uncached to produce next-token logits.
type PrefixBlockMatch struct {
	Blocks       []int
	Hashes       []uint64
	CachedTokens int
	SuffixStart  int
}

// PrefixBlockWrite identifies a newly cached complete token block that the
// caller must copy from the sequence's KV cache slot into PoolSlot.
type PrefixBlockWrite struct {
	BlockIndex int
	PoolSlot   int
	Hash       uint64
}

var hashTokenBlockMask = ^uint64(0)

// HashTokenBlock returns the deterministic 64-bit cumulative hash
// H_b = Hash(parent, tokens) for a single token block. A zero parent
// represents the start of a sequence (block 0). The returned digest is
// never zero.
func HashTokenBlock(parent uint64, tokens []int32) uint64 {
	var stack [8 + DefaultPrefixBlockSize*4]byte
	need := 8 + 4*len(tokens)
	buf := stack[:]
	if need > len(stack) {
		buf = make([]byte, need)
	} else {
		buf = stack[:need]
	}
	binary.LittleEndian.PutUint64(buf[:8], parent)
	for i, tok := range tokens {
		binary.LittleEndian.PutUint32(buf[8+4*i:], uint32(tok))
	}
	sum := sha256.Sum256(buf)
	h := binary.LittleEndian.Uint64(sum[:8]) & hashTokenBlockMask
	if h == 0 {
		return 1
	}
	return h
}

// HashPrefixBlocks partitions tokens into complete blocks of blockSize tokens
// and returns the cumulative hash chain H_0, H_1, ..., H_{B-1}. Trailing
// tokens that do not fill a complete block are ignored.
func HashPrefixBlocks(tokens []int32, blockSize int) []uint64 {
	if blockSize <= 0 {
		blockSize = DefaultPrefixBlockSize
	}
	n := len(tokens) / blockSize
	if n == 0 {
		return nil
	}
	hashes := make([]uint64, n)
	var parent uint64
	for b := 0; b < n; b++ {
		start := b * blockSize
		parent = HashTokenBlock(parent, tokens[start:start+blockSize])
		hashes[b] = parent
	}
	return hashes
}

// MaxPrefillPrefixBlocks returns the maximum number of complete blockSize-token
// blocks B that may be reused from a prefix cache for a prompt of length
// promptTokens while maintaining the strict invariant B*blockSize < promptTokens.
func MaxPrefillPrefixBlocks(promptTokens, blockSize int) int {
	if blockSize <= 0 {
		blockSize = DefaultPrefixBlockSize
	}
	if promptTokens <= blockSize {
		return 0
	}
	return (promptTokens - 1) / blockSize
}

type prefixSlotEntry struct {
	valid      bool
	hash       uint64
	parentHash uint64
	parentSlot int
	parentGen  uint64
	gen        uint64
	tokens     []int32
	lastUsed   uint64
	lastAt     time.Time // lastUsed on the cache clock; zero without one
	activeRefs int       // active zero-copy slot readers pinning this physical pool block
}

// PrefixBlockCache is a concurrency-safe, content-addressed cache of
// fixed-size token blocks backed by a bounded pool of physical block slots
// [0, capacity). It evicts in LRU order unless SetEvictionOrder selects
// another order. [PrefixBlockCache.AttachBranch] and
// [PrefixBlockCache.EndBranch] keep per-block counts of the live branches
// that reference each block, which branch-aware orders read.
type PrefixBlockCache struct {
	mu          sync.Mutex
	blockSize   int
	capacity    int
	clock       uint64
	nextGen     uint64
	slots       []prefixSlotEntry
	byHash      map[uint64]int
	hitsTokens  uint64
	totalTokens uint64
	hitsPrompts uint64
	missPrompts uint64

	order    EvictionOrder            // nil: LRU
	now      func() time.Time         // nil: no idle times
	branches map[string]*prefixBranch // live branches by id
	refs     map[uint64]int           // live branches per block hash; no zeros
}

// NewPrefixBlockCache constructs a content-addressed LRU block cache with the
// given token blockSize and pool slot capacity.
func NewPrefixBlockCache(blockSize, capacity int) (*PrefixBlockCache, error) {
	if blockSize <= 0 {
		return nil, errors.New("cudakv: prefix block size must be positive")
	}
	if capacity <= 0 {
		return nil, errors.New("cudakv: prefix cache capacity must be positive")
	}
	slots := make([]prefixSlotEntry, capacity)
	for i := range slots {
		slots[i].parentSlot = -1
		slots[i].tokens = make([]int32, blockSize)
	}
	return &PrefixBlockCache{
		blockSize: blockSize,
		capacity:  capacity,
		slots:     slots,
		byHash:    make(map[uint64]int, capacity),
	}, nil
}

// SetEvictionOrder sets the order in which the cache evicts resident
// blocks. A nil order restores the default, LRU.
func (c *PrefixBlockCache) SetEvictionOrder(o EvictionOrder) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.order = o
}

// SetClock sets the clock that times block accesses, from which the cache
// computes each block's [BlockState] Idle. Without a clock every Idle is
// zero. Set it before the first access.
func (c *PrefixBlockCache) SetClock(now func() time.Time) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.now = now
}

// touchLocked records an access to entry.
func (c *PrefixBlockCache) touchLocked(entry *prefixSlotEntry) {
	c.clock++
	entry.lastUsed = c.clock
	if c.now != nil {
		entry.lastAt = c.now()
	}
}

// BlockSize returns the number of tokens per cached block.
func (c *PrefixBlockCache) BlockSize() int {
	if c == nil {
		return 0
	}
	return c.blockSize
}

// Capacity returns the total number of pool slots managed by the cache.
func (c *PrefixBlockCache) Capacity() int {
	if c == nil {
		return 0
	}
	return c.capacity
}

// Entries returns the number of valid blocks currently resident in the cache.
func (c *PrefixBlockCache) Entries() int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.byHash)
}

// ObservePrompt records len(tokens) in TotalTokens and, when enabled is true,
// matches the longest cached complete-block prefix satisfying
// CachedTokens < len(tokens).
func (c *PrefixBlockCache) ObservePrompt(tokens []int32, enabled bool) PrefixBlockMatch {
	if c == nil || len(tokens) == 0 {
		return PrefixBlockMatch{}
	}
	if !enabled {
		c.mu.Lock()
		c.totalTokens += uint64(len(tokens))
		c.missPrompts++
		c.mu.Unlock()
		return PrefixBlockMatch{}
	}
	return c.MatchPrompt(tokens)
}

// MatchPrompt looks up the longest prefix of complete blocks 0..B-1 such that
// B*BlockSize() < len(tokens). Each block must match both its cumulative
// 64-bit hash H_b and its exact token slice; a mismatch or corruption at block
// k stops matching at k while preserving blocks < k.
func (c *PrefixBlockCache) MatchPrompt(tokens []int32) PrefixBlockMatch {
	return c.matchPrompt(tokens, false)
}

// MatchAndPinPrompt behaves like MatchPrompt and atomically increments the
// active reference count of every matched physical pool slot under the cache
// lock, preventing LRU eviction or overwrite until the caller calls UnpinSlots.
func (c *PrefixBlockCache) MatchAndPinPrompt(tokens []int32) PrefixBlockMatch {
	return c.matchPrompt(tokens, true)
}

func (c *PrefixBlockCache) matchPrompt(tokens []int32, pin bool) PrefixBlockMatch {
	if c == nil || len(tokens) == 0 {
		return PrefixBlockMatch{}
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	c.totalTokens += uint64(len(tokens))
	maxBlocks := MaxPrefillPrefixBlocks(len(tokens), c.blockSize)
	if maxBlocks == 0 {
		c.missPrompts++
		return PrefixBlockMatch{}
	}

	var (
		blocks   []int
		hashes   []uint64
		parent   uint64
		prevSlot = -1
	)
	for b := 0; b < maxBlocks; b++ {
		start := b * c.blockSize
		blockTokens := tokens[start : start+c.blockSize]
		h := HashTokenBlock(parent, blockTokens)
		slotIdx, ok := c.byHash[h]
		if !ok || slotIdx < 0 || slotIdx >= len(c.slots) {
			break
		}
		entry := &c.slots[slotIdx]
		if !entry.valid || entry.hash != h {
			break
		}
		if !prefixHashOnlyMutant && (entry.parentHash != parent || !equalTokens(entry.tokens, blockTokens) || !c.validParentLineage(entry, prevSlot)) {
			break
		}
		c.touchLocked(entry)
		if pin {
			entry.activeRefs++
		}
		blocks = append(blocks, slotIdx)
		hashes = append(hashes, h)
		parent = h
		prevSlot = slotIdx
	}

	cachedTokens := len(blocks) * c.blockSize
	if cachedTokens > 0 {
		c.hitsTokens += uint64(cachedTokens)
		c.hitsPrompts++
	} else {
		c.missPrompts++
	}
	return PrefixBlockMatch{
		Blocks:       blocks,
		Hashes:       hashes,
		CachedTokens: cachedTokens,
		SuffixStart:  cachedTokens,
	}
}

// UnpinSlots decrements the active zero-copy reader reference count for each
// physical pool slot in poolSlots. When a slot's reference count reaches zero,
// its cached entry remains resident for future hits and becomes eligible for
// LRU eviction under memory pressure.
func (c *PrefixBlockCache) UnpinSlots(poolSlots []int) {
	if c == nil || len(poolSlots) == 0 {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for _, slotIdx := range poolSlots {
		if slotIdx < 0 || slotIdx >= len(c.slots) {
			continue
		}
		if c.slots[slotIdx].activeRefs > 0 {
			c.slots[slotIdx].activeRefs--
		}
	}
}

// ActiveRefs returns the number of active zero-copy readers pinning poolSlot.
func (c *PrefixBlockCache) ActiveRefs(poolSlot int) int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if poolSlot < 0 || poolSlot >= len(c.slots) {
		return 0
	}
	return c.slots[poolSlot].activeRefs
}

// PinnedSlots returns the number of physical pool slots currently pinned by at
// least one active zero-copy reader.
func (c *PrefixBlockCache) PinnedSlots() int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	n := 0
	for i := range c.slots {
		if c.slots[i].activeRefs > 0 {
			n++
		}
	}
	return n
}

// StoreBlocks inserts complete blocks from tokens[0 : upToTokens] into the
// cache and returns the newly assigned pool slots that the caller must populate
// from the sequence's KV cache. Blocks already resident with matching parent
// hash and tokens have their LRU timestamp refreshed and are not returned in
// the write list.
func (c *PrefixBlockCache) StoreBlocks(tokens []int32, upToTokens int) []PrefixBlockWrite {
	if c == nil || len(tokens) < c.blockSize {
		return nil
	}
	if upToTokens <= 0 || upToTokens > len(tokens) {
		upToTokens = len(tokens)
	}
	numBlocks := upToTokens / c.blockSize
	if numBlocks == 0 {
		return nil
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	pinned := make(map[int]bool, min(numBlocks, c.capacity))
	var (
		writes   []PrefixBlockWrite
		parent   uint64
		prevSlot = -1
	)
	for b := 0; b < numBlocks; b++ {
		start := b * c.blockSize
		blockTokens := tokens[start : start+c.blockSize]
		h := HashTokenBlock(parent, blockTokens)

		if slotIdx, ok := c.byHash[h]; ok && slotIdx >= 0 && slotIdx < len(c.slots) {
			entry := &c.slots[slotIdx]
			if entry.valid && entry.hash == h && entry.parentHash == parent && equalTokens(entry.tokens, blockTokens) {
				if c.validParentLineage(entry, prevSlot) {
					c.touchLocked(entry)
					pinned[slotIdx] = true
					prevSlot = slotIdx
					parent = h
					continue
				}
			}
			delete(c.byHash, h)
			if entry.activeRefs == 0 {
				entry.valid = false
			}
		}

		slotIdx := c.allocSlotLocked(pinned)
		if slotIdx < 0 {
			break
		}
		var parentGen uint64
		if prevSlot >= 0 {
			parentGen = c.slots[prevSlot].gen
		}
		entry := &c.slots[slotIdx]
		if entry.valid {
			delete(c.byHash, entry.hash)
		}
		c.nextGen++
		entry.valid = true
		entry.hash = h
		entry.parentHash = parent
		entry.parentSlot = prevSlot
		entry.parentGen = parentGen
		entry.gen = c.nextGen
		copy(entry.tokens, blockTokens)
		c.touchLocked(entry)
		c.byHash[h] = slotIdx
		pinned[slotIdx] = true
		writes = append(writes, PrefixBlockWrite{
			BlockIndex: b,
			PoolSlot:   slotIdx,
			Hash:       h,
		})
		parent = h
		prevSlot = slotIdx
	}
	return writes
}

func (c *PrefixBlockCache) validParentLineage(entry *prefixSlotEntry, prevSlot int) bool {
	if prevSlot < 0 {
		return entry.parentSlot == -1 && entry.parentGen == 0
	}
	if prevSlot >= len(c.slots) || !c.slots[prevSlot].valid {
		return false
	}
	return entry.parentSlot == prevSlot && entry.parentGen == c.slots[prevSlot].gen
}

func (c *PrefixBlockCache) allocSlotLocked(pinned map[int]bool) int {
	for i := range c.slots {
		if !c.slots[i].valid && !pinned[i] && c.slots[i].activeRefs == 0 {
			return i
		}
	}
	if c.order == nil {
		victim := -1
		var oldest uint64
		for i := range c.slots {
			if pinned[i] || c.slots[i].activeRefs > 0 {
				continue
			}
			if victim == -1 || c.slots[i].lastUsed < oldest {
				victim = i
				oldest = c.slots[i].lastUsed
			}
		}
		return victim
	}
	var now time.Time
	if c.now != nil {
		now = c.now()
	}
	victim := -1
	var first BlockState
	for i := range c.slots {
		if pinned[i] || c.slots[i].activeRefs > 0 {
			continue
		}
		st := c.blockStateLocked(i, now)
		if victim == -1 || c.order.Before(st, first) {
			victim = i
			first = st
		}
	}
	return victim
}

// blockStateLocked describes slot i at time now to an EvictionOrder.
func (c *PrefixBlockCache) blockStateLocked(i int, now time.Time) BlockState {
	e := &c.slots[i]
	st := BlockState{LastUsed: e.lastUsed, Refs: c.refs[e.hash]}
	if c.now != nil && !e.lastAt.IsZero() {
		st.Idle = max(0, now.Sub(e.lastAt))
	}
	return st
}

// LookupBlock returns the pool slot index currently holding cumulative hash,
// if present and valid.
func (c *PrefixBlockCache) LookupBlock(hash uint64) (int, bool) {
	if c == nil || hash == 0 {
		return -1, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	slotIdx, ok := c.byHash[hash]
	if !ok || slotIdx < 0 || slotIdx >= len(c.slots) || !c.slots[slotIdx].valid {
		return -1, false
	}
	return slotIdx, true
}

// HitsTokens returns the total number of prompt tokens served from the prefix
// cache across observed prompts.
func (c *PrefixBlockCache) HitsTokens() uint64 {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.hitsTokens
}

// TotalTokens returns the total number of prompt tokens across all prompts
// observed by the cache.
func (c *PrefixBlockCache) TotalTokens() uint64 {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.totalTokens
}

// HitRate returns HitsTokens / TotalTokens, or 0 when TotalTokens is 0.
func (c *PrefixBlockCache) HitRate() float64 {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.totalTokens == 0 {
		return 0
	}
	return float64(c.hitsTokens) / float64(c.totalTokens)
}

// PromptCounts returns the number of prompts with at least one cached block hit
// and the number of prompts with zero cached block hits.
func (c *PrefixBlockCache) PromptCounts() (hits, misses uint64) {
	if c == nil {
		return 0, 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.hitsPrompts, c.missPrompts
}

// Reset clears all cached blocks, branches and branch counts, and resets
// hit/total counters to zero. The eviction order and clock are kept.
func (c *PrefixBlockCache) Reset() {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.clock = 0
	c.nextGen = 0
	for i := range c.slots {
		c.slots[i].valid = false
		c.slots[i].hash = 0
		c.slots[i].parentHash = 0
		c.slots[i].parentSlot = -1
		c.slots[i].parentGen = 0
		c.slots[i].gen = 0
		c.slots[i].lastUsed = 0
		c.slots[i].lastAt = time.Time{}
		clear(c.slots[i].tokens)
		// Preserve activeRefs: any slot still pinned by an active zero-copy
		// reader cannot be reallocated until UnpinSlots brings activeRefs to 0.
	}
	clear(c.byHash)
	clear(c.branches)
	clear(c.refs)
	c.hitsTokens = 0
	c.totalTokens = 0
	c.hitsPrompts = 0
	c.missPrompts = 0
}

func equalTokens(a, b []int32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
