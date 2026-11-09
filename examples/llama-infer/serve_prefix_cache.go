//go:build !tpu

package main

import (
	"fmt"
	"net/http"
	"sync/atomic"

	"github.com/tmc/lib/nvidia/x/cudakv"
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
}

// servePrefixCacheState coordinates content-addressed 16-token block lookups,
// LRU pool slot assignments, and atomic Prometheus token counters.
type servePrefixCacheState struct {
	cache         *cudakv.PrefixBlockCache
	bytesPerBlock int64
	hitsTokens    atomic.Uint64
	totalTokens   atomic.Uint64
	hitsPrompts   atomic.Uint64
	missPrompts   atomic.Uint64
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

func (s *servePrefixCacheState) observePrompt(tokens []int32, enabled bool) cudakv.PrefixBlockMatch {
	if !enabled || s == nil || len(tokens) == 0 {
		return cudakv.PrefixBlockMatch{}
	}
	match := s.cache.MatchPrompt(tokens)
	s.totalTokens.Add(uint64(len(tokens)))
	if match.CachedTokens > 0 {
		s.hitsTokens.Add(uint64(match.CachedTokens))
		s.hitsPrompts.Add(1)
	} else {
		s.missPrompts.Add(1)
	}
	return match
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
	s.totalTokens.Store(0)
	s.hitsPrompts.Store(0)
	s.missPrompts.Store(0)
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
			return "16-token content-addressed KV block pool copies matched prefixes into active sequence slots"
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
	w.Header().Set("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
	fmt.Fprintf(w, "# HELP prefix_cache_hits_tokens Total prompt tokens served from the 16-token block KV prefix cache.\n")
	fmt.Fprintf(w, "# TYPE prefix_cache_hits_tokens counter\n")
	fmt.Fprintf(w, "prefix_cache_hits_tokens %d\n", hits)
	fmt.Fprintf(w, "# HELP prefix_cache_total_tokens Total prompt tokens evaluated by the serving prefill path.\n")
	fmt.Fprintf(w, "# TYPE prefix_cache_total_tokens counter\n")
	fmt.Fprintf(w, "prefix_cache_total_tokens %d\n", total)
	fmt.Fprintf(w, "# HELP prefix_cache_hit_rate Ratio of prompt tokens served from the prefix cache.\n")
	fmt.Fprintf(w, "# TYPE prefix_cache_hit_rate gauge\n")
	fmt.Fprintf(w, "prefix_cache_hit_rate %.6f\n", rate)
}
