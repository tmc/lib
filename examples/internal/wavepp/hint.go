// SPDX-License-Identifier: Apache-2.0

package wavepp

import (
	"fmt"
	"slices"
	"sync"

	"github.com/tmc/lib/nvidia/x/nn/kv"
)

// HintWindow selects the cache namespace in a [ShardedHintIndex].
type HintWindow uint32

const (
	// HintWindowAttention indexes dense attention KV blocks (probed with
	// O(log N) gallop and bisect).
	HintWindowAttention HintWindow = iota
	// HintWindowRecurrent indexes sparse recurrent-state checkpoints (scanned
	// backward from the attention-limited endpoint).
	HintWindowRecurrent
)

// HintKey is a 128-bit chained prefix hash
// H_i = hash(B_i, extraKey_i, salt, H_{i-1}) (WavePP arXiv 2609.35263, §4.3 Eq. 5).
type HintKey struct {
	Hi uint64
	Lo uint64
}

const (
	hintPrime1 uint64 = 0x9e3779b97f4a7c15
	hintPrime2 uint64 = 0xbf58476d1ce4e5b9
	hintPrime3 uint64 = 0x94d049bb133111eb
	hintPrime4 uint64 = 0xd6e8feb86659fd93
	hintPrime5 uint64 = 0xa0761d6478bd642f
)

func mix64(x uint64) uint64 {
	x ^= x >> 30
	x *= hintPrime2
	x ^= x >> 27
	x *= hintPrime3
	return x ^ (x >> 31)
}

// ChainBlockHash computes H_i = hash(block, extraKey, salt, prev) using two
// independent 64-bit mixing lanes with cross-lane finalization.
func ChainBlockHash(prev HintKey, block []int32, extraKey, salt uint64) HintKey {
	h1 := prev.Hi ^ (salt * hintPrime1) ^ (extraKey * hintPrime4) ^ uint64(len(block))*hintPrime5
	h2 := prev.Lo ^ (salt * hintPrime4) ^ (extraKey * hintPrime1) ^ (uint64(len(block)) << 32)
	for i, tok := range block {
		v := uint64(uint32(tok))
		h1 ^= (v + uint64(i)*hintPrime1) * hintPrime2
		h1 = (h1<<27 | h1>>37) * hintPrime3
		h2 ^= (v ^ hintPrime5 + uint64(i)*hintPrime4) * hintPrime3
		h2 = (h2<<31 | h2>>33) * hintPrime2
	}
	lo := mix64(h2 ^ (h1 >> 17) ^ prev.Hi)
	hi := mix64(h1 ^ (lo >> 23) ^ prev.Lo)
	return HintKey{Hi: hi, Lo: lo}
}

// ChainPrefixHashes precomputes the chained block hashes for the reusable
// prefix of tokens (N = MaxReuseBlocks(len(tokens), blockSize) whole blocks,
// leaving at least one suffix token to compute). Callers may run this outside
// any coordinator or shard lock.
func ChainPrefixHashes(tokens []int32, blockSize int, extraKey, salt uint64) []HintKey {
	return ChainPrefixHashesInto(nil, tokens, blockSize, extraKey, salt)
}

// ChainPrefixHashesInto writes the chained block hashes for the reusable prefix
// of tokens into dst (reusing its backing array when cap(dst) >= N) and returns
// the resulting slice. Callers may run this outside any coordinator or shard
// lock without per-request heap allocations.
func ChainPrefixHashesInto(dst []HintKey, tokens []int32, blockSize int, extraKey, salt uint64) []HintKey {
	n := MaxReuseBlocks(len(tokens), blockSize)
	if n == 0 {
		return dst[:0]
	}
	return chainNBlockHashesInto(dst, tokens, blockSize, n, extraKey, salt)
}

// ChainAllBlockHashes precomputes the chained block hashes for every complete
// block in tokens (len(tokens) / blockSize blocks).
func ChainAllBlockHashes(tokens []int32, blockSize int, extraKey, salt uint64) []HintKey {
	if blockSize <= 0 || len(tokens) < blockSize {
		return nil
	}
	return chainNBlockHashesInto(nil, tokens, blockSize, len(tokens)/blockSize, extraKey, salt)
}

func chainNBlockHashesInto(dst []HintKey, tokens []int32, blockSize, n int, extraKey, salt uint64) []HintKey {
	if cap(dst) < n {
		dst = make([]HintKey, n)
	} else {
		dst = dst[:n]
	}
	var prev HintKey
	for i := range n {
		prev = ChainBlockHash(prev, tokens[i*blockSize:(i+1)*blockSize], extraKey, salt)
		dst[i] = prev
	}
	return dst
}

type hintShardKey struct {
	window HintWindow
	hash   HintKey
}

type hintShard struct {
	mu     sync.RWMutex
	counts map[hintShardKey]int
	_      [64]byte // pad to avoid false sharing across adjacent shards
}

// ShardedHintIndex maintains advisory block-presence reference counts
// partitioned across power-of-two shards (WavePP §4.3). It holds no KV blocks
// and takes no cache pins or capacity reservations. Because locks are acquired
// per probe rather than across a whole lookup, returned endpoints are advisory
// hints that can be stale under concurrent eviction and must always be
// validated by an authoritative admission walk.
type ShardedHintIndex struct {
	mask   uint64
	shards []hintShard
}

// DefaultHintShards is the default shard count used when ShardedHintIndex is
// constructed with a non-positive shard count.
const DefaultHintShards = 64

// NewShardedHintIndex constructs a ShardedHintIndex with numShards rounded up
// to a power of two (defaulting to DefaultHintShards when numShards <= 0).
func NewShardedHintIndex(numShards int) *ShardedHintIndex {
	if numShards <= 0 {
		numShards = DefaultHintShards
	}
	p := 1
	for p < numShards {
		p <<= 1
	}
	shards := make([]hintShard, p)
	for i := range shards {
		shards[i].counts = make(map[hintShardKey]int)
	}
	return &ShardedHintIndex{
		mask:   uint64(p - 1),
		shards: shards,
	}
}

// NumShards returns the number of lock shards.
func (idx *ShardedHintIndex) NumShards() int {
	if idx == nil {
		return 0
	}
	return len(idx.shards)
}

func (idx *ShardedHintIndex) shardFor(window HintWindow, key HintKey) *hintShard {
	h := key.Lo ^ (key.Hi >> 13) ^ uint64(window)*hintPrime1
	return &idx.shards[h&idx.mask]
}

// Add increments the presence count for (window, key).
func (idx *ShardedHintIndex) Add(window HintWindow, key HintKey) {
	sh := idx.shardFor(window, key)
	k := hintShardKey{window: window, hash: key}
	sh.mu.Lock()
	sh.counts[k]++
	sh.mu.Unlock()
}

// Remove decrements the presence count for (window, key), deleting the entry
// once its count reaches zero.
func (idx *ShardedHintIndex) Remove(window HintWindow, key HintKey) {
	sh := idx.shardFor(window, key)
	k := hintShardKey{window: window, hash: key}
	sh.mu.Lock()
	if n := sh.counts[k]; n <= 1 {
		delete(sh.counts, k)
	} else {
		sh.counts[k] = n - 1
	}
	sh.mu.Unlock()
}

// Has reports whether (window, key) currently has a positive count in its shard.
func (idx *ShardedHintIndex) Has(window HintWindow, key HintKey) bool {
	sh := idx.shardFor(window, key)
	k := hintShardKey{window: window, hash: key}
	sh.mu.RLock()
	ok := sh.counts[k] > 0
	sh.mu.RUnlock()
	return ok
}

// Len returns the number of distinct keys currently stored across all shards.
func (idx *ShardedHintIndex) Len() int {
	if idx == nil {
		return 0
	}
	total := 0
	for i := range idx.shards {
		sh := &idx.shards[i]
		sh.mu.RLock()
		total += len(sh.counts)
		sh.mu.RUnlock()
	}
	return total
}

// TotalCount returns the sum of reference counts for window across all shards.
func (idx *ShardedHintIndex) TotalCount(window HintWindow) int {
	if idx == nil {
		return 0
	}
	total := 0
	for i := range idx.shards {
		sh := &idx.shards[i]
		sh.mu.RLock()
		for k, n := range sh.counts {
			if k.window == window {
				total += n
			}
		}
		sh.mu.RUnlock()
	}
	return total
}

// ProbeAttention estimates the longest contiguous cached attention prefix in
// hashes using O(log N) gallop + bisect probing (WavePP §4.3 Fig. 4).
// It returns (endpoint, shardProbes).
func (idx *ShardedHintIndex) ProbeAttention(hashes []HintKey) (endpoint int, probes int) {
	n := len(hashes)
	if idx == nil || n == 0 {
		return 0, 0
	}
	probes = 1
	if !idx.Has(HintWindowAttention, hashes[0]) {
		return 0, probes
	}
	if n == 1 {
		return 1, probes
	}

	lo := 1     // confirmed hit at 1-indexed depth lo
	hi := n + 1 // exclusive upper bound (first miss, or n+1)
	for step := 2; ; step *= 2 {
		d := min(step, n)
		probes++
		if idx.Has(HintWindowAttention, hashes[d-1]) {
			lo = d
			if d == n {
				return n, probes
			}
			continue
		}
		hi = d
		break
	}
	for lo+1 < hi {
		mid := lo + (hi-lo)/2
		probes++
		if idx.Has(HintWindowAttention, hashes[mid-1]) {
			lo = mid
		} else {
			hi = mid
		}
	}
	return lo, probes
}

// ProbeRecurrent scans backward from min(maxEndpoint, len(hashes)) to find the
// highest sparse recurrent-state checkpoint <= maxEndpoint (WavePP §4.3).
// It returns (endpoint, shardProbes).
func (idx *ShardedHintIndex) ProbeRecurrent(hashes []HintKey, maxEndpoint int) (endpoint int, probes int) {
	if idx == nil || maxEndpoint <= 0 || len(hashes) == 0 {
		return 0, 0
	}
	e := min(maxEndpoint, len(hashes))
	for ; e >= 1; e-- {
		probes++
		if idx.Has(HintWindowRecurrent, hashes[e-1]) {
			return e, probes
		}
	}
	return 0, probes
}

// ProbeStage combines O(log N) attention gallop+bisect with an optional reverse
// sparse recurrent-state scan.
func (idx *ShardedHintIndex) ProbeStage(hashes []HintKey, hasRecurrent bool) (endpoint int, probes int) {
	endpoint, probes = idx.ProbeAttention(hashes)
	if hasRecurrent && endpoint > 0 {
		recEnd, recProbes := idx.ProbeRecurrent(hashes, endpoint)
		return recEnd, probes + recProbes
	}
	return endpoint, probes
}

// HintEndpoint computes an advisory all-stage minimum reuse endpoint for tokens
// using the per-stage [ShardedHintIndex] without acquiring the coordinator
// mutex or pinning any cache blocks (WavePP §4.3). Returns (-1, 0) if the
// coordinator was configured with HintShards == 0.
func (c *Coordinator) HintEndpoint(tokens []int32) (int, int) {
	if c == nil || !c.initialized || len(c.hintIndices) == 0 {
		return -1, 0
	}
	hashes := ChainPrefixHashes(tokens, c.blockSize, 0, c.hintSalt)
	return c.HintEndpointFromHashes(hashes)
}

// HintEndpointFromHashes computes an advisory all-stage minimum reuse endpoint
// from precomputed chained prefix hashes without acquiring the coordinator
// mutex. Later stages cap their probes to the running minimum across earlier
// stages so a cache-poor stage immediately bounds deeper searches.
func (c *Coordinator) HintEndpointFromHashes(hashes []HintKey) (int, int) {
	if c == nil || !c.initialized || len(c.hintIndices) == 0 {
		return -1, 0
	}
	curMin := len(hashes)
	totalProbes := 0
	for s, hidx := range c.hintIndices {
		if curMin == 0 {
			break
		}
		ep, probes := hidx.ProbeStage(hashes[:curMin], c.stageHasRecurrent[s])
		totalProbes += probes
		if ep < curMin {
			curMin = ep
		}
	}
	return curMin, totalProbes
}

// HintIndexLen returns the number of entries currently stored in stage s's
// sharded hint index, or 0 if hint indexing is disabled or stage is out of range.
func (c *Coordinator) HintIndexLen(stage int) int {
	if c == nil || stage < 0 || stage >= len(c.hintIndices) {
		return 0
	}
	return c.hintIndices[stage].Len()
}

// HintIndex returns stage s's underlying [ShardedHintIndex], or nil if hint
// indexing is disabled or stage is out of range.
func (c *Coordinator) HintIndex(stage int) *ShardedHintIndex {
	if c == nil || stage < 0 || stage >= len(c.hintIndices) {
		return nil
	}
	return c.hintIndices[stage]
}

func (c *Coordinator) hintAddLocked(stage int, entry *cachedBlock) {
	if len(c.hintIndices) == 0 || entry == nil || !entry.hasHint {
		return
	}
	c.hintIndices[stage].Add(HintWindowAttention, entry.hintKey)
	if entry.hasRecurrentPt {
		c.hintIndices[stage].Add(HintWindowRecurrent, entry.hintKey)
	}
}

func (c *Coordinator) hintRemoveLocked(stage int, entry *cachedBlock) {
	if len(c.hintIndices) == 0 || entry == nil || !entry.hasHint {
		return
	}
	c.hintIndices[stage].Remove(HintWindowAttention, entry.hintKey)
	if entry.hasRecurrentPt {
		c.hintIndices[stage].Remove(HintWindowRecurrent, entry.hintKey)
	}
}

// AdmitWithHint runs the full authoritative WavePP admission protocol for reqID
// using an advisory hintEndpoint (typically obtained from [Coordinator.HintEndpoint]
// outside the coordinator lock). When hintEndpoint >= 0, the authoritative
// RadixTree walk is bounded to at most hintEndpoint blocks, avoiding unnecessary
// traversal when a cache-poor stage caps reuse.
//
// A stale hintEndpoint (whether over-estimating after concurrent eviction or
// under-estimating after concurrent insertion) is always safe: every stage
// still validates actual block residency, retains leases, runs monotone
// reconciliation to e* = min_s e_s, and escrows N_suf(e*) suffix blocks.
func (c *Coordinator) AdmitWithHint(reqID int64, tokens []int32, hintEndpoint int) (*Admission, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.checkInitLocked(); err != nil {
		return nil, err
	}
	maxBlocks := MaxReuseBlocks(len(tokens), c.blockSize)
	bounded := false
	if hintEndpoint >= 0 {
		bounded = true
		if hintEndpoint < maxBlocks {
			maxBlocks = hintEndpoint
		}
	}
	if err := c.beginAdmitBoundedLocked(reqID, tokens, maxBlocks); err != nil {
		c.stats.AdmissionRejects++
		return nil, err
	}
	req := c.reqs[reqID]

	// Authoritative per-stage lease and monotone reconciliation loop.
	// Never trust hintEndpoint without verifying residency and pinning on every stage.
	limit := maxBlocks + 1
	converged := false
	for r := 1; r <= limit; r++ {
		for s := range c.stages {
			if _, err := c.leaseStageLocked(req, s); err != nil {
				c.abortAdmitLocked(reqID)
				c.stats.AdmissionRejects++
				return nil, err
			}
		}
		_, done, err := c.reconcileRoundLocked(req)
		if err != nil {
			c.abortAdmitLocked(reqID)
			c.stats.AdmissionRejects++
			return nil, err
		}
		if done {
			converged = true
			break
		}
	}
	if !converged {
		c.abortAdmitLocked(reqID)
		c.stats.AdmissionRejects++
		return nil, fmt.Errorf("wavepp: request %d failed to reconcile within %d rounds", reqID, limit)
	}
	for s := range c.stages {
		if err := c.escrowStageLocked(req, s); err != nil {
			c.abortAdmitLocked(reqID)
			c.stats.AdmissionRejects++
			return nil, err
		}
	}
	adm, err := c.commitAdmitLocked(req)
	if err != nil {
		c.abortAdmitLocked(reqID)
		c.stats.AdmissionRejects++
		return nil, err
	}
	if bounded {
		c.stats.HintBoundedAdmits++
		if hintEndpoint > adm.Endpoint {
			c.stats.HintStaleOver++
		}
	}
	return adm, nil
}

// beginAdmitBoundedLocked is the shared implementation of beginAdmitLocked with
// an optional upper bound maxBlocks on how far the authoritative RadixTree walk
// traverses.
func (c *Coordinator) beginAdmitBoundedLocked(reqID int64, tokens []int32, maxBlocks int) error {
	if len(tokens) == 0 {
		return fmt.Errorf("wavepp: empty token slice for request %d", reqID)
	}
	if _, exists := c.reqs[reqID]; exists {
		return fmt.Errorf("wavepp: request %d already active", reqID)
	}
	if c.maxConcurrentLeases > 0 && c.activeLeaseRequestsLocked() >= c.maxConcurrentLeases {
		return ErrAdmissionCap
	}

	var lids []int
	var node *kv.RadixNode
	if len(tokens) >= 2 && maxBlocks > 0 {
		walkLen := min(len(tokens)-1, maxBlocks*c.blockSize)
		if walkLen > 0 {
			_, lids, node = c.tree.Acquire(tokens[:walkLen])
		}
	}
	eCand := len(lids)

	// Headroom budget check with single-oversized-request bypass when idle.
	oversized := false
	if c.waveTokenBudget > 0 {
		headroom := 2 * len(c.stages) * c.waveTokenBudget
		suffixToks := len(tokens) - eCand*c.blockSize
		if len(c.reqs) == 0 {
			oversized = suffixToks > headroom
		} else if c.inFlightSuffixTokensLocked()+suffixToks > headroom {
			c.tree.Release(node)
			return ErrAdmissionCap
		}
	}

	// Substitute any admitted request's escrowed victims that overlap lids on
	// any stage BEFORE exposing treePins[lid] > 0.
	if len(lids) > 0 {
		for s := range c.stages {
			if _, err := c.substituteVictimsLocked(s, lids, nil); err != nil {
				c.tree.Release(node)
				return err
			}
		}
	}

	for _, lid := range lids {
		c.incTreePinLocked(lid)
	}

	p := len(c.stages)
	req := &requestState{
		id:              reqID,
		tokens:          slices.Clone(tokens),
		phase:           phasePending,
		candEndpoint:    eCand,
		oversizedBypass: oversized,
		radixNode:       node,
		radixLIDs:       slices.Clone(lids),
		stageEndpoints:  make([]int, p),
		stageLeased:     make([]bool, p),
		leasedLIDs:      make([][]int, p),
		leasedPhys:      make([][]int, p),
		escrows:         make([]stageEscrow, p),
		stageEscrowed:   make([]bool, p),
		materialized:    make([]bool, p),
		waves:           make([]int, p),
		matTables:       make([][]int, p),
	}
	c.reqs[reqID] = req
	return nil
}
