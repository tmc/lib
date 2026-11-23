// SPDX-License-Identifier: Apache-2.0

package semcache

import (
	"container/list"
	"errors"
	"fmt"
	"math"
	"sync"
	"sync/atomic"
	"time"
)

// DefaultThreshold is the default strict cosine similarity threshold (>98%).
const DefaultThreshold = 0.98

// Scope partitions cache entries by model and system instructions so different
// models or system prompts never cross-hit.
type Scope struct {
	Model      string
	SystemHash string
}

// Config configures a [Cache].
type Config struct {
	// Threshold is the minimum cosine similarity required for a hit using a
	// strict comparison (sim > Threshold). Zero defaults to [DefaultThreshold]
	// (0.98). Valid values lie in (0, 1).
	Threshold float64

	// MaxEntries is the maximum number of entries retained before LRU eviction.
	// Must be positive.
	MaxEntries int

	// TTL is the entry time-to-live. Entries expire once now.Sub(StoredAt) >= TTL.
	// Zero disables TTL expiration. Negative values are rejected.
	TTL time.Duration

	// Now returns the current time for TTL tracking. Defaults to [time.Now].
	Now func() time.Time
}

// Entry is a cached prompt-response record returned by [Cache.Lookup].
type Entry struct {
	Scope       Scope
	Prompt      string
	Response    []byte
	ContentType string
	StoredAt    time.Time
	Hits        uint64
}

// Stats holds cumulative cache and gateway counters.
type Stats struct {
	Lookups       uint64
	Hits          uint64
	Misses        uint64
	Bypasses      uint64
	Stores        uint64
	Evictions     uint64
	Expirations   uint64
	EmbedErrors   uint64
	UpstreamSaved uint64
}

type cacheItem struct {
	scope       Scope
	prompt      string
	vec         []float32 // pre-normalized unit vector
	vecNorm     float64   // L2 norm of quantized float32 vec
	response    []byte
	contentType string
	storedAt    time.Time
	hits        uint64
	lruElem     *list.Element
	scopeIdx    int
	removed     bool
}

// lookupPolicy controls internal lookup matching behavior. The zero value is
// production behavior; non-zero flags are used by internal mutant tests.
type lookupPolicy struct {
	inclusive   bool // mutant: compare sim >= Threshold instead of sim > Threshold
	rawDot      bool // mutant: skip normalization and use raw dot product
	ignoreScope bool // mutant: scan across all scopes instead of matching Scope
}

// Cache is a thread-safe, scope-partitioned semantic prompt cache with LRU
// eviction and TTL expiration.
// The zero value is not usable; construct one with [NewCache].
type Cache struct {
	threshold  float64
	maxEntries int
	ttl        time.Duration
	now        func() time.Time

	mu      sync.RWMutex
	lru     *list.List // front = MRU, back = LRU
	byScope map[Scope][]*cacheItem

	lookups     atomic.Uint64
	hits        atomic.Uint64
	misses      atomic.Uint64
	stores      atomic.Uint64
	evictions   atomic.Uint64
	expirations atomic.Uint64
}

// NewCache validates cfg and returns a new [Cache].
func NewCache(cfg Config) (*Cache, error) {
	threshold := cfg.Threshold
	if threshold == 0 {
		threshold = DefaultThreshold
	}
	if math.IsNaN(threshold) || math.IsInf(threshold, 0) || threshold <= 0 || threshold >= 1 {
		return nil, fmt.Errorf("semcache: threshold %v must be in (0, 1)", threshold)
	}
	if cfg.MaxEntries <= 0 {
		return nil, fmt.Errorf("semcache: max entries %d must be positive", cfg.MaxEntries)
	}
	if cfg.TTL < 0 {
		return nil, errors.New("semcache: ttl must be non-negative")
	}
	nowFn := cfg.Now
	if nowFn == nil {
		nowFn = time.Now
	}

	return &Cache{
		threshold:  threshold,
		maxEntries: cfg.MaxEntries,
		ttl:        cfg.TTL,
		now:        nowFn,
		lru:        list.New(),
		byScope:    make(map[Scope][]*cacheItem),
	}, nil
}

// Threshold returns the cache's configured strict cosine similarity threshold.
func (c *Cache) Threshold() float64 {
	return c.threshold
}

// Store normalizes embedding and inserts a response under scope.
// If the cache is full, expired entries are swept first and then the
// least-recently-used entry is evicted. Invalid embeddings or vectors whose
// dimension disagrees with live entries in scope return an error without
// modifying the cache.
func (c *Cache) Store(scope Scope, prompt string, embedding []float32, response []byte, contentType string) error {
	unit, err := Normalize(embedding)
	if err != nil {
		return fmt.Errorf("semcache: store: %w", err)
	}
	unitNorm := l2Norm(unit)
	respCopy := append([]byte(nil), response...)

	c.mu.Lock()
	defer c.mu.Unlock()

	now := c.now()
	if c.ttl > 0 {
		c.sweepScopeLocked(scope, now)
	}
	if existing := c.byScope[scope]; len(existing) > 0 && len(existing[0].vec) != len(unit) {
		return fmt.Errorf("semcache: store len %d vs %d: %w", len(unit), len(existing[0].vec), ErrDimensionMismatch)
	}

	if c.lru.Len() >= c.maxEntries {
		if c.ttl > 0 {
			c.sweepAllLocked(now)
		}
		for c.lru.Len() >= c.maxEntries {
			back := c.lru.Back()
			if back == nil {
				break
			}
			c.removeItemLocked(back.Value.(*cacheItem))
			c.evictions.Add(1)
		}
	}

	item := &cacheItem{
		scope:       scope,
		prompt:      prompt,
		vec:         unit,
		vecNorm:     unitNorm,
		response:    respCopy,
		contentType: contentType,
		storedAt:    now,
	}
	item.lruElem = c.lru.PushFront(item)
	items := c.byScope[scope]
	item.scopeIdx = len(items)
	c.byScope[scope] = append(items, item)

	c.stores.Add(1)
	return nil
}

// Lookup searches entries in scope for the highest-similarity non-expired entry
// whose cosine similarity strictly exceeds the cache threshold. On a hit, the
// matched entry is promoted to most-recently-used and a defensive copy is
// returned.
func (c *Cache) Lookup(scope Scope, embedding []float32) (Entry, float64, bool, error) {
	return c.lookupWithPolicy(scope, embedding, lookupPolicy{})
}

func (c *Cache) lookupWithPolicy(scope Scope, embedding []float32, policy lookupPolicy) (Entry, float64, bool, error) {
	var query []float32
	var queryNorm float64
	if policy.rawDot {
		if len(embedding) == 0 {
			return Entry{}, 0, false, fmt.Errorf("semcache: lookup: %w", ErrEmptyVector)
		}
		query = embedding
		queryNorm = 1
	} else {
		var err error
		query, err = Normalize(embedding)
		if err != nil {
			return Entry{}, 0, false, fmt.Errorf("semcache: lookup: %w", err)
		}
		queryNorm = l2Norm(query)
	}

	now := c.now()

	c.mu.RLock()
	best, bestSim, sawExpired, err := c.scanLocked(scope, query, queryNorm, now, policy)
	c.mu.RUnlock()
	if err != nil {
		return Entry{}, 0, false, err
	}

	if best == nil && !sawExpired {
		c.lookups.Add(1)
		c.misses.Add(1)
		return Entry{}, 0, false, nil
	}

	c.mu.Lock()
	defer c.mu.Unlock()

	now = c.now()
	if sawExpired && c.ttl > 0 {
		if policy.ignoreScope {
			c.sweepAllLocked(now)
		} else {
			c.sweepScopeLocked(scope, now)
		}
	}

	if best != nil && (best.removed || c.isExpired(best, now)) {
		// Entry was concurrently evicted or expired between RUnlock and Lock;
		// re-scan under write lock to avoid spurious misses.
		best, bestSim, _, err = c.scanLocked(scope, query, queryNorm, now, policy)
		if err != nil {
			return Entry{}, 0, false, err
		}
	}

	c.lookups.Add(1)
	if best == nil {
		c.misses.Add(1)
		return Entry{}, 0, false, nil
	}

	c.lru.MoveToFront(best.lruElem)
	best.hits++
	entry := Entry{
		Scope:       best.scope,
		Prompt:      best.prompt,
		Response:    append([]byte(nil), best.response...),
		ContentType: best.contentType,
		StoredAt:    best.storedAt,
		Hits:        best.hits,
	}
	c.hits.Add(1)
	return entry, bestSim, true, nil
}

func (c *Cache) scanLocked(scope Scope, query []float32, queryNorm float64, now time.Time, policy lookupPolicy) (*cacheItem, float64, bool, error) {
	var best *cacheItem
	var bestSim float64
	var sawExpired bool

	scanSlice := func(items []*cacheItem) error {
		for _, item := range items {
			if c.isExpired(item, now) {
				sawExpired = true
				continue
			}
			if len(item.vec) != len(query) {
				return fmt.Errorf("semcache: lookup len %d vs %d: %w", len(query), len(item.vec), ErrDimensionMismatch)
			}
			var sim float64
			if policy.rawDot {
				sim = dotProduct(query, item.vec)
			} else {
				sim = clampCosine(dotProduct(query, item.vec) / (queryNorm * item.vecNorm))
			}
			matched := sim > c.threshold
			if policy.inclusive {
				matched = sim >= c.threshold
			}
			if !matched {
				continue
			}
			if best == nil || sim > bestSim || (sim == bestSim && item.storedAt.After(best.storedAt)) {
				best = item
				bestSim = sim
			}
		}
		return nil
	}

	if policy.ignoreScope {
		for _, items := range c.byScope {
			if err := scanSlice(items); err != nil {
				return nil, 0, sawExpired, err
			}
		}
	} else {
		if err := scanSlice(c.byScope[scope]); err != nil {
			return nil, 0, sawExpired, err
		}
	}

	return best, bestSim, sawExpired, nil
}

// Sweep proactively removes all expired entries across all scopes and returns
// the number of entries expired.
func (c *Cache) Sweep() int {
	if c.ttl == 0 {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.sweepAllLocked(c.now())
}

// Len returns the number of entries currently stored in the cache.
func (c *Cache) Len() int {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.lru.Len()
}

// Clear removes all entries from the cache without resetting cumulative stats.
func (c *Cache) Clear() {
	c.mu.Lock()
	defer c.mu.Unlock()
	for e := c.lru.Front(); e != nil; e = e.Next() {
		e.Value.(*cacheItem).removed = true
	}
	c.lru.Init()
	clear(c.byScope)
}

// Stats returns a point-in-time snapshot of cache counters.
func (c *Cache) Stats() Stats {
	return Stats{
		Lookups:     c.lookups.Load(),
		Hits:        c.hits.Load(),
		Misses:      c.misses.Load(),
		Stores:      c.stores.Load(),
		Evictions:   c.evictions.Load(),
		Expirations: c.expirations.Load(),
	}
}

func (c *Cache) isExpired(item *cacheItem, now time.Time) bool {
	return c.ttl > 0 && now.Sub(item.storedAt) >= c.ttl
}

func (c *Cache) sweepScopeLocked(scope Scope, now time.Time) int {
	items := c.byScope[scope]
	removed := 0
	// Iterate backwards because removeItemLocked swaps with the tail.
	for i := len(items) - 1; i >= 0; i-- {
		item := items[i]
		if c.isExpired(item, now) {
			c.removeItemLocked(item)
			c.expirations.Add(1)
			removed++
			items = c.byScope[scope]
		}
	}
	return removed
}

func (c *Cache) sweepAllLocked(now time.Time) int {
	removed := 0
	for e := c.lru.Back(); e != nil; {
		prev := e.Prev()
		item := e.Value.(*cacheItem)
		if c.isExpired(item, now) {
			c.removeItemLocked(item)
			c.expirations.Add(1)
			removed++
		}
		e = prev
	}
	return removed
}

func (c *Cache) removeItemLocked(item *cacheItem) {
	if item.removed {
		return
	}
	item.removed = true
	if item.lruElem != nil {
		c.lru.Remove(item.lruElem)
		item.lruElem = nil
	}
	items := c.byScope[item.scope]
	idx := item.scopeIdx
	last := len(items) - 1
	if idx >= 0 && idx <= last && items[idx] == item {
		if idx != last {
			moved := items[last]
			items[idx] = moved
			moved.scopeIdx = idx
		}
		items[last] = nil
		items = items[:last]
		if len(items) == 0 {
			delete(c.byScope, item.scope)
		} else {
			c.byScope[item.scope] = items
		}
	}
	item.scopeIdx = -1
}
