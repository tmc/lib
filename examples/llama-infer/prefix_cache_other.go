//go:build !darwin

package main

import (
	"encoding/binary"
	"sync"
	"time"
)

// PrefixCacheMetrics reports cache activity from KV prefix restores and
// in-place slot KV reuse. On the continuous serving backend, Entries and Bytes
// reflect the dedicated 16-token L2 block pool occupancy (in-place L1 slot
// reuse occupies existing sequence KV slots and adds zero pool bytes), while
// Hits, Misses, and SavedTokens aggregate both L1 slot reuse and L2 pool hits.
type PrefixCacheMetrics struct {
	Entries     int
	Bytes       int64
	Hits        int64
	Misses      int64
	SavedTokens int64
}

type prefixSnapshot struct {
	tokens   int
	current  int32
	k        [][]float32
	v        [][]float32
	bytes    int64
	lastUsed time.Time
	lastSeq  uint64
}

type prefixCache struct {
	mu sync.Mutex

	entries  map[string]*prefixSnapshot
	maxBytes int64
	maxItems int
	bytes    int64
	clock    uint64
	hits     int64
	misses   int64
	saved    int64
}

func newPrefixCache(maxBytes int64, maxItems int) *prefixCache {
	return &prefixCache{
		entries:  make(map[string]*prefixSnapshot),
		maxBytes: maxBytes,
		maxItems: maxItems,
	}
}

func prefixKey(tokens []int32) string {
	data := make([]byte, 4*len(tokens))
	for i, token := range tokens {
		binary.LittleEndian.PutUint32(data[4*i:], uint32(token))
	}
	return string(data)
}

func (c *prefixCache) load(tokens []int32) (*prefixSnapshot, int, bool) {
	if c == nil || len(tokens) == 0 {
		return nil, 0, false
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	if len(c.entries) == 0 {
		c.misses++
		return nil, 0, false
	}
	fullKey := prefixKey(tokens)
	for count := len(tokens); count > 0; count-- {
		entry := c.entries[fullKey[:4*count]]
		if entry == nil {
			continue
		}
		c.clock++
		entry.lastSeq = c.clock
		entry.lastUsed = time.Now()
		c.hits++
		c.saved += int64(count)
		return entry, count, true
	}
	c.misses++
	return nil, 0, false
}

func (c *prefixCache) store(tokens []int32, snapshot *prefixSnapshot) {
	if c == nil || len(tokens) == 0 || snapshot == nil || snapshot.bytes <= 0 || c.maxItems <= 0 || c.maxBytes <= 0 || snapshot.bytes > c.maxBytes {
		return
	}
	key := prefixKey(tokens)
	c.mu.Lock()
	defer c.mu.Unlock()
	if previous := c.entries[key]; previous != nil {
		delete(c.entries, key)
		c.bytes -= previous.bytes
	}
	for (len(c.entries) >= c.maxItems || c.bytes+snapshot.bytes > c.maxBytes) && len(c.entries) > 0 {
		var oldestKey string
		var oldest *prefixSnapshot
		for candidateKey, candidate := range c.entries {
			if oldest == nil || candidate.lastSeq < oldest.lastSeq || (candidate.lastSeq == oldest.lastSeq && candidate.lastUsed.Before(oldest.lastUsed)) {
				oldestKey, oldest = candidateKey, candidate
			}
		}
		delete(c.entries, oldestKey)
		c.bytes -= oldest.bytes
	}
	if len(c.entries) >= c.maxItems || c.bytes+snapshot.bytes > c.maxBytes {
		return
	}
	c.clock++
	snapshot.lastSeq = c.clock
	snapshot.lastUsed = time.Now()
	c.entries[key] = snapshot
	c.bytes += snapshot.bytes
}

func (c *prefixCache) metrics() PrefixCacheMetrics {
	if c == nil {
		return PrefixCacheMetrics{}
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return PrefixCacheMetrics{
		Entries:     len(c.entries),
		Bytes:       c.bytes,
		Hits:        c.hits,
		Misses:      c.misses,
		SavedTokens: c.saved,
	}
}

func (c *prefixCache) reset() {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	c.entries = make(map[string]*prefixSnapshot)
	c.bytes = 0
	c.hits = 0
	c.misses = 0
	c.saved = 0
}
