//go:build !tpu

package main

import (
	"fmt"
	"net/http"
	"sync/atomic"

	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

const (
	// servePrefixBlockTokens is the fixed token granularity of each cached
	// prefix block in the serving KV pool.
	servePrefixBlockTokens = cudakv.DefaultPrefixBlockSize
	// servePrefixPoolBlocks is the default capacity of the serving prefix
	// cache block pool (256 * 16 = 4096 cached tokens across all layers).
	servePrefixPoolBlocks = 256
)

type servingPrometheusPrefixMetrics interface {
	servePrefixTokenCounters() (hitsTokens, totalTokens uint64, hitRate float64)
	servePrefixTierCounters() (slotTokens, poolTokens uint64)
}

// tierCounters returns the prompt tokens each tier served: L1 slot
// reuse and the L2 block pool. Unlike hitsTokens, they count what was
// served even under servePrefixCounterMutant.
func (s *servePrefixCacheState) tierCounters() (slot, pool uint64) {
	if s == nil {
		return 0, 0
	}
	return s.slotTokens.Load(), s.poolTokens.Load()
}

type servingPrometheusZeroCopyMetrics interface {
	servePrefixZeroCopyCounters() (blocksShared, copyBytesAvoided uint64)
}

// servePrefixCacheState coordinates content-addressed 16-token block lookups,
// LRU pool slot assignments, and atomic Prometheus token counters.
type servePrefixCacheState struct {
	cache                *cudakv.PrefixBlockCache
	bytesPerBlock        int64
	hitsTokens           atomic.Uint64
	totalTokens          atomic.Uint64
	hitsPrompts          atomic.Uint64
	missPrompts          atomic.Uint64
	zerocopyBlocksShared atomic.Uint64
	copyBytesAvoided     atomic.Uint64
	slotTokens           atomic.Uint64 // hitsTokens served by L1 slot reuse
	poolTokens           atomic.Uint64 // hitsTokens served by the L2 block pool
}

func newServePrefixCacheState(capacity int, bytesPerBlock int64) *servePrefixCacheState {
	if capacity <= 0 {
		capacity = servePrefixPoolBlocks
	}
	c, err := cudakv.NewPrefixBlockCache(servePrefixBlockTokens, capacity)
	if err != nil {
		panic("serve prefix cache: " + err.Error())
	}
	return &servePrefixCacheState{
		cache:         c,
		bytesPerBlock: bytesPerBlock,
	}
}

// observePromptWithSlot evaluates both L1 in-place slot KV reuse
// (slotCachedTokens) and the L2 16-token block pool for tokens, selects
// whichever tier matches more tokens (preferring L1 on ties for zero-copy
// reuse), and records the prompt's token and hit/miss counters once.
func (s *servePrefixCacheState) observePromptWithSlot(tokens []int32, slotCachedTokens int, enabled bool) (cachedTokens int, usePool bool, l2Match cudakv.PrefixBlockMatch) {
	return s.observePromptSlot(tokens, slotCachedTokens, enabled, false)
}

// observePromptZeroCopyWithSlot behaves like observePromptWithSlot and, when
// the L2 block pool wins, atomically pins the matched physical pool blocks
// under the cache lock so zero-copy slot readers can reference them directly
// until unpinBlocks is called.
func (s *servePrefixCacheState) observePromptZeroCopyWithSlot(tokens []int32, slotCachedTokens int, enabled bool) (cachedTokens int, usePool bool, l2Match cudakv.PrefixBlockMatch) {
	return s.observePromptSlot(tokens, slotCachedTokens, enabled, true)
}

func (s *servePrefixCacheState) observePromptSlot(tokens []int32, slotCachedTokens int, enabled, pinL2 bool) (cachedTokens int, usePool bool, l2Match cudakv.PrefixBlockMatch) {
	if !enabled || s == nil || len(tokens) == 0 {
		return 0, false, cudakv.PrefixBlockMatch{}
	}
	if pinL2 {
		l2Match = s.cache.MatchAndPinPrompt(tokens)
	} else {
		l2Match = s.cache.MatchPrompt(tokens)
	}
	cachedTokens = slotCachedTokens
	if l2Match.CachedTokens > slotCachedTokens && len(l2Match.Blocks) > 0 {
		cachedTokens = l2Match.CachedTokens
		usePool = true
	} else if pinL2 && len(l2Match.Blocks) > 0 {
		// L1 in-place reuse won; release the L2 pins we just acquired.
		s.cache.UnpinSlots(l2Match.Blocks)
	}
	s.totalTokens.Add(uint64(len(tokens)))
	hits := cachedTokens
	if servePrefixCounterMutant {
		hits = len(tokens) - 1
	}
	switch {
	case usePool:
		s.poolTokens.Add(uint64(cachedTokens))
	case cachedTokens > 0:
		s.slotTokens.Add(uint64(cachedTokens))
	}
	if hits > 0 {
		s.hitsTokens.Add(uint64(hits))
		s.hitsPrompts.Add(1)
	} else {
		s.missPrompts.Add(1)
	}
	return cachedTokens, usePool, l2Match
}

func (s *servePrefixCacheState) unpinBlocks(poolSlots []int) {
	if s == nil || len(poolSlots) == 0 {
		return
	}
	s.cache.UnpinSlots(poolSlots)
}

func (s *servePrefixCacheState) recordZeroCopyHit(blocks int, bytesAvoided int64) {
	if s == nil || blocks <= 0 {
		return
	}
	s.zerocopyBlocksShared.Add(uint64(blocks))
	if bytesAvoided > 0 {
		s.copyBytesAvoided.Add(uint64(bytesAvoided))
	} else if s.bytesPerBlock > 0 {
		s.copyBytesAvoided.Add(uint64(blocks) * uint64(s.bytesPerBlock))
	}
}

func (s *servePrefixCacheState) zeroCopyCounters() (blocksShared, copyBytesAvoided uint64) {
	if s == nil {
		return 0, 0
	}
	return s.zerocopyBlocksShared.Load(), s.copyBytesAvoided.Load()
}

func (s *servePrefixCacheState) storeBlocks(tokens []int32, upToTokens int) []cudakv.PrefixBlockWrite {
	if s == nil {
		return nil
	}
	return s.cache.StoreBlocks(tokens, upToTokens)
}

func (s *servePrefixCacheState) counters() (hits, total uint64, rate float64) {
	if s == nil {
		return 0, 0, 0
	}
	hits = s.hitsTokens.Load()
	total = s.totalTokens.Load()
	if total > 0 {
		rate = float64(hits) / float64(total)
	}
	return hits, total, rate
}

// prefixCacheMetrics reports L2 block-pool occupancy (Entries and Bytes; L1
// in-place slot KV reuse resides in existing sequence slots at zero extra pool
// bytes) alongside unified L1+L2 prompt hit, miss, and saved-token counters.
func (s *servePrefixCacheState) prefixCacheMetrics() PrefixCacheMetrics {
	if s == nil {
		return PrefixCacheMetrics{}
	}
	entries := s.cache.Entries()
	return PrefixCacheMetrics{
		Entries:     entries,
		Bytes:       int64(entries) * s.bytesPerBlock,
		Hits:        int64(s.hitsPrompts.Load()),
		Misses:      int64(s.missPrompts.Load()),
		SavedTokens: int64(s.hitsTokens.Load()),
	}
}

func (s *servePrefixCacheState) reset() {
	if s == nil {
		return
	}
	s.cache.Reset()
	s.hitsTokens.Store(0)
	s.slotTokens.Store(0)
	s.poolTokens.Store(0)
	s.totalTokens.Store(0)
	s.hitsPrompts.Store(0)
	s.missPrompts.Store(0)
	s.zerocopyBlocksShared.Store(0)
	s.copyBytesAvoided.Store(0)
}

func (s *TelemetryServer) prefixCacheEnabled() bool {
	if s == nil || s.settings == nil {
		return false
	}
	return s.settings.Snapshot().Prefill.PrefixCache
}

func (s *TelemetryServer) prefixCacheTelemetryReason() string {
	if s != nil {
		if _, ok := s.continuousEngine.(servingPrometheusPrefixMetrics); ok {
			return "in-place slot KV reuse and 16-token content-addressed KV block pool serve matched prompt prefixes"
		}
	}
	return "bounded snapshots are captured from and restored into active KV buffers"
}

func (s *TelemetryServer) prefixTokenCounters() (hits, total uint64, rate float64) {
	if s == nil || !s.prefixCacheEnabled() {
		return 0, 0, 0
	}
	if src, ok := s.continuousEngine.(servingPrometheusPrefixMetrics); ok {
		return src.servePrefixTokenCounters()
	}
	return s.prefixState.counters()
}

func (s *TelemetryServer) prefixZeroCopyCounters() (blocksShared, copyBytesAvoided uint64) {
	if s == nil || !s.prefixCacheEnabled() {
		return 0, 0
	}
	if src, ok := s.continuousEngine.(servingPrometheusZeroCopyMetrics); ok {
		return src.servePrefixZeroCopyCounters()
	}
	return s.prefixState.zeroCopyCounters()
}

func (s *TelemetryServer) handlePrometheusMetrics(w http.ResponseWriter, r *http.Request) {
	if !s.prefixCacheEnabled() {
		http.NotFound(w, r)
		return
	}
	if r.Method != http.MethodGet && r.Method != http.MethodHead {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	hits, total, rate := s.prefixTokenCounters()
	zcBlocks, zcBytes := s.prefixZeroCopyCounters()
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	fmt.Fprintf(w, "# HELP prefix_cache_hits_tokens Total prompt tokens served from the 16-token block KV prefix cache.\n")
	fmt.Fprintf(w, "# TYPE prefix_cache_hits_tokens counter\n")
	fmt.Fprintf(w, "prefix_cache_hits_tokens %d\n", hits)
	fmt.Fprintf(w, "# HELP prefix_cache_total_tokens Total prompt tokens evaluated by the serving prefill path.\n")
	fmt.Fprintf(w, "# TYPE prefix_cache_total_tokens counter\n")
	fmt.Fprintf(w, "prefix_cache_total_tokens %d\n", total)
	if src, ok := s.continuousEngine.(servingPrometheusPrefixMetrics); ok {
		slot, pool := src.servePrefixTierCounters()
		fmt.Fprintf(w, "# HELP prefix_cache_slot_hits_tokens Prompt tokens served by in-place slot KV reuse (L1).\n")
		fmt.Fprintf(w, "# TYPE prefix_cache_slot_hits_tokens counter\n")
		fmt.Fprintf(w, "prefix_cache_slot_hits_tokens %d\n", slot)
		fmt.Fprintf(w, "# HELP prefix_cache_pool_hits_tokens Prompt tokens served from the 16-token block pool (L2).\n")
		fmt.Fprintf(w, "# TYPE prefix_cache_pool_hits_tokens counter\n")
		fmt.Fprintf(w, "prefix_cache_pool_hits_tokens %d\n", pool)
	}
	fmt.Fprintf(w, "# HELP prefix_cache_hit_rate Ratio of prompt tokens served from the prefix cache.\n")
	fmt.Fprintf(w, "# TYPE prefix_cache_hit_rate gauge\n")
	fmt.Fprintf(w, "prefix_cache_hit_rate %.6f\n", rate)
	fmt.Fprintf(w, "# HELP prefix_cache_zerocopy_blocks_shared Total 16-token cached prefix KV blocks mapped zero-copy into slot block tables without device copy.\n")
	fmt.Fprintf(w, "# TYPE prefix_cache_zerocopy_blocks_shared counter\n")
	fmt.Fprintf(w, "prefix_cache_zerocopy_blocks_shared %d\n", zcBlocks)
	fmt.Fprintf(w, "# HELP prefix_cache_copy_bytes_avoided Total KV cache bytes avoided copying via zero-copy shared prefix pages.\n")
	fmt.Fprintf(w, "# TYPE prefix_cache_copy_bytes_avoided counter\n")
	fmt.Fprintf(w, "prefix_cache_copy_bytes_avoided %d\n", zcBytes)
}
