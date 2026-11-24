package hotreload

import (
	"context"
	"errors"
	"fmt"
	"sort"
	"sync"
)

// ErrPaneNotFound is returned by [LazyPaneCache.Get] when no pane or provider
// is registered for the requested (generation_id, pane_name) pair.
var ErrPaneNotFound = errors.New("hotreload: pane not found")

// PaneKey identifies a rendered pane for a specific generation.
type PaneKey struct {
	GenerationID int
	Name         string
}

// PaneComputeFunc computes a [Pane] on demand.
type PaneComputeFunc func(ctx context.Context) (Pane, error)

type paneInflight struct {
	done chan struct{}
	pane Pane
	err  error
}

// LazyPaneCache computes expensive panes (such as PTX, SASS, Tile IR, and
// line-level diffs) on demand or asynchronously with singleflight deduplication
// and caching keyed by (generation_id, pane_name).
type LazyPaneCache struct {
	mu        sync.Mutex
	maxGens   int
	genOrder  []int
	genSet    map[int]struct{}
	cached    map[PaneKey]Pane
	providers map[PaneKey]PaneComputeFunc
	inflight  map[PaneKey]*paneInflight
}

// NewLazyPaneCache creates a [LazyPaneCache] that retains up to maxGens
// generations. If maxGens <= 0, it defaults to 32.
func NewLazyPaneCache(maxGens int) *LazyPaneCache {
	if maxGens <= 0 {
		maxGens = 32
	}
	return &LazyPaneCache{
		maxGens:   maxGens,
		genSet:    make(map[int]struct{}),
		cached:    make(map[PaneKey]Pane),
		providers: make(map[PaneKey]PaneComputeFunc),
		inflight:  make(map[PaneKey]*paneInflight),
	}
}

// Register binds an on-demand compute function for (genID, name).
// Calling Register replaces any prior provider or cached value for that key.
func (c *LazyPaneCache) Register(genID int, name string, fn PaneComputeFunc) {
	if genID <= 0 || name == "" || fn == nil {
		return
	}
	key := PaneKey{GenerationID: genID, Name: name}
	c.mu.Lock()
	c.trackGenLocked(genID)
	delete(c.cached, key)
	c.providers[key] = fn
	c.mu.Unlock()
}

// Put stores an already-computed pane in the cache.
func (c *LazyPaneCache) Put(genID int, p Pane) {
	if genID <= 0 || p.Name == "" {
		return
	}
	p.Bytes = len(p.Text)
	key := PaneKey{GenerationID: genID, Name: p.Name}
	c.mu.Lock()
	c.trackGenLocked(genID)
	c.cached[key] = p
	c.mu.Unlock()
}

// Get returns the cached pane for (genID, name), computing it on demand with
// singleflight deduplication if only a provider is registered.
func (c *LazyPaneCache) Get(ctx context.Context, genID int, name string) (Pane, error) {
	if genID <= 0 || name == "" {
		return Pane{}, ErrPaneNotFound
	}
	key := PaneKey{GenerationID: genID, Name: name}

	c.mu.Lock()
	if p, ok := c.cached[key]; ok {
		c.mu.Unlock()
		return p, nil
	}
	if call, ok := c.inflight[key]; ok {
		c.mu.Unlock()
		select {
		case <-call.done:
			return call.pane, call.err
		case <-ctx.Done():
			return Pane{}, ctx.Err()
		}
	}
	fn, ok := c.providers[key]
	if !ok {
		c.mu.Unlock()
		return Pane{}, fmt.Errorf("%w: gen=%d name=%s", ErrPaneNotFound, genID, name)
	}
	call := &paneInflight{done: make(chan struct{})}
	c.inflight[key] = call
	c.mu.Unlock()

	p, err := fn(ctx)
	if err == nil {
		p.Name = name
		p.Bytes = len(p.Text)
		if p.Diff == "" && p.Text != "" {
			if prev, ok := c.prevCachedText(genID, name); ok {
				p.Diff = ComputeLineDiff(prev, p.Text)
			}
		}
	}

	c.mu.Lock()
	if err == nil {
		c.cached[key] = p
	}
	delete(c.inflight, key)
	call.pane, call.err = p, err
	close(call.done)
	c.mu.Unlock()

	return p, err
}

// Prefetch starts asynchronous computation of (genID, name) in the background
// if it is not already cached or in flight.
func (c *LazyPaneCache) Prefetch(ctx context.Context, genID int, name string) {
	if genID <= 0 || name == "" {
		return
	}
	key := PaneKey{GenerationID: genID, Name: name}
	c.mu.Lock()
	_, isCached := c.cached[key]
	_, isInflight := c.inflight[key]
	_, hasProvider := c.providers[key]
	c.mu.Unlock()
	if isCached || isInflight || !hasProvider {
		return
	}
	go func() {
		_, _ = c.Get(ctx, genID, name)
	}()
}

// Names returns all pane names registered or cached for genID in sorted order.
func (c *LazyPaneCache) Names(genID int) []string {
	c.mu.Lock()
	seen := make(map[string]struct{})
	for k := range c.cached {
		if k.GenerationID == genID {
			seen[k.Name] = struct{}{}
		}
	}
	for k := range c.providers {
		if k.GenerationID == genID {
			seen[k.Name] = struct{}{}
		}
	}
	c.mu.Unlock()
	out := make([]string, 0, len(seen))
	for name := range seen {
		out = append(out, name)
	}
	sort.Strings(out)
	return out
}

func (c *LazyPaneCache) prevCachedText(genID int, name string) (string, bool) {
	c.mu.Lock()
	defer c.mu.Unlock()
	bestGen := -1
	var bestText string
	for k, p := range c.cached {
		if k.Name == name && k.GenerationID < genID && k.GenerationID > bestGen {
			bestGen = k.GenerationID
			bestText = p.Text
		}
	}
	if bestGen < 0 {
		return "", false
	}
	return bestText, true
}

func (c *LazyPaneCache) trackGenLocked(genID int) {
	if _, ok := c.genSet[genID]; ok {
		return
	}
	c.genSet[genID] = struct{}{}
	c.genOrder = append(c.genOrder, genID)
	for len(c.genOrder) > c.maxGens {
		evict := c.genOrder[0]
		c.genOrder = c.genOrder[1:]
		delete(c.genSet, evict)
		for k := range c.cached {
			if k.GenerationID == evict {
				delete(c.cached, k)
			}
		}
		for k := range c.providers {
			if k.GenerationID == evict {
				delete(c.providers, k)
			}
		}
	}
}
