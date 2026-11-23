// SPDX-License-Identifier: Apache-2.0

package grammar

import (
	"fmt"
	"math/bits"
	"sort"
	"sync"
	"sync/atomic"
)

type trieEdge struct {
	b    byte
	next uint32
}

type trieNode struct {
	edgeStart uint32
	edgeCount uint16
	tokStart  uint32
	tokCount  uint32
}

// TokenTrie indexes a tokenizer vocabulary into a compact byte-prefix trie
// for pruned token bitmask generation over a [CFGMatcher].
//
// Tokens are indexed strictly by their raw UTF-8 byte sequences, so BPE tokens
// that split a single multi-byte UTF-8 codepoint across 2 to 4 tokens are
// handled seamlessly. The designated EOS token (if >= 0) is tracked separately
// and never matched as literal text; instead [CFGMatcher.FillBitmask] admits it
// if and only if [CFGMatcher.CanFinish] is true.
//
// A TokenTrie is immutable once built and safe for concurrent use.
type TokenTrie struct {
	vocabSize  int
	eosTokenID int
	maxDepth   int
	nodes      []trieNode
	edges      []trieEdge
	tokIDs     []int
	tokens     [][]byte
}

// BuildTokenTrie constructs a compact [TokenTrie] over token IDs [0, vocabSize)
// using v. Pass eosTokenID < 0 if the vocabulary has no designated EOS token.
// Empty/control tokens (where v(id) returns nil or length 0) and eosTokenID are
// omitted from the byte trie.
func BuildTokenTrie(v Vocab, vocabSize, eosTokenID int) (*TokenTrie, error) {
	if v == nil {
		return nil, fmt.Errorf("cudagrammar: nil vocab")
	}
	if vocabSize <= 0 {
		return nil, fmt.Errorf("cudagrammar: non-positive vocab size %d", vocabSize)
	}
	if eosTokenID >= vocabSize {
		return nil, fmt.Errorf("cudagrammar: eos token id %d out of range [0, %d)", eosTokenID, vocabSize)
	}

	type buildNode struct {
		children map[byte]uint32
		tokens   []int
	}
	bnodes := []buildNode{{}}
	rawTokens := make([][]byte, vocabSize)
	maxDepth := 0

	for id := 0; id < vocabSize; id++ {
		if id == eosTokenID {
			continue
		}
		b := v(id)
		if len(b) == 0 {
			continue
		}
		cp := make([]byte, len(b))
		copy(cp, b)
		rawTokens[id] = cp
		if len(cp) > maxDepth {
			maxDepth = len(cp)
		}

		cur := uint32(0)
		for _, ch := range cp {
			if bnodes[cur].children == nil {
				bnodes[cur].children = make(map[byte]uint32)
			}
			nxt, ok := bnodes[cur].children[ch]
			if !ok {
				nxt = uint32(len(bnodes))
				bnodes = append(bnodes, buildNode{})
				bnodes[cur].children[ch] = nxt
			}
			cur = nxt
		}
		bnodes[cur].tokens = append(bnodes[cur].tokens, id)
	}

	// Flatten into compact CSR arrays with sorted per-node edges.
	nodes := make([]trieNode, len(bnodes))
	var edges []trieEdge
	var tokIDs []int

	var keys []byte
	for i := range bnodes {
		bn := &bnodes[i]
		n := &nodes[i]

		if len(bn.tokens) > 0 {
			n.tokStart = uint32(len(tokIDs))
			n.tokCount = uint32(len(bn.tokens))
			tokIDs = append(tokIDs, bn.tokens...)
		}

		if len(bn.children) > 0 {
			keys = keys[:0]
			for k := range bn.children {
				keys = append(keys, k)
			}
			sort.Slice(keys, func(a, b int) bool { return keys[a] < keys[b] })
			n.edgeStart = uint32(len(edges))
			n.edgeCount = uint16(len(keys))
			for _, k := range keys {
				edges = append(edges, trieEdge{b: k, next: bn.children[k]})
			}
		}
	}

	return &TokenTrie{
		vocabSize:  vocabSize,
		eosTokenID: eosTokenID,
		maxDepth:   maxDepth,
		nodes:      nodes,
		edges:      edges,
		tokIDs:     tokIDs,
		tokens:     rawTokens,
	}, nil
}

// BuildVocabularyTrie constructs a [TokenTrie] from a [Vocabulary].
func BuildVocabularyTrie(v *Vocabulary, eosTokenID int) (*TokenTrie, error) {
	if v == nil || v.Size() == 0 {
		return nil, fmt.Errorf("cudagrammar: empty vocabulary")
	}
	return BuildTokenTrie(v.Vocab(), v.Size(), eosTokenID)
}

// VocabSize returns the number of token IDs covered by t.
func (t *TokenTrie) VocabSize() int {
	if t == nil {
		return 0
	}
	return t.vocabSize
}

// EOSTokenID returns the designated EOS token ID, or a negative value if unset.
func (t *TokenTrie) EOSTokenID() int {
	if t == nil {
		return -1
	}
	return t.eosTokenID
}

// Words returns the number of uint32 bitmask words required for this vocabulary.
func (t *TokenTrie) Words() int {
	if t == nil || t.vocabSize <= 0 {
		return 0
	}
	return (t.vocabSize + 31) / 32
}

// NumNodes returns the number of prefix nodes in the trie.
func (t *TokenTrie) NumNodes() int {
	if t == nil {
		return 0
	}
	return len(t.nodes)
}

// TokenBytes returns a copy of the raw UTF-8 bytes for token id, or nil if id
// is out of bounds, empty, or the EOS token.
func (t *TokenTrie) TokenBytes(id int) []byte {
	if t == nil || id < 0 || id >= len(t.tokens) || len(t.tokens[id]) == 0 {
		return nil
	}
	out := make([]byte, len(t.tokens[id]))
	copy(out, t.tokens[id])
	return out
}

// Vocab returns a [Vocab] function backed by t's stored token bytes.
func (t *TokenTrie) Vocab() Vocab {
	return func(id int) []byte {
		if t == nil || id < 0 || id >= len(t.tokens) {
			return nil
		}
		return t.tokens[id]
	}
}

type trieDFSScratch struct {
	cols  []*earleyCol
	ws    *earleyWorkspace
	chart []*earleyCol
}

var dfsScratchPool = sync.Pool{
	New: func() any {
		return &trieDFSScratch{
			ws: newEarleyWorkspace(64),
		}
	},
}

func (s *trieDFSScratch) ensureDepth(depth int) {
	for len(s.cols) < depth {
		s.cols = append(s.cols, newEarleyCol())
	}
}

// FillBitmask fills dst[:trie.Words()] with a packed 32-bit bitmask of every
// vocabulary token admitted by m at its current state, returning the number of
// allowed tokens.
//
// FillBitmask walks trie with incremental Earley column push/pop so rejected
// byte prefixes prune entire subtrees in O(1) without mutating m. When
// trie.EOSTokenID() >= 0, the EOS token bit is explicitly set when m.CanFinish()
// is true (and m has not already called Finish) and cleared whenever
// !m.CanFinish().
func (m *CFGMatcher) FillBitmask(trie *TokenTrie, dst []uint32) (int, error) {
	if m == nil || len(m.chart) == 0 {
		return 0, fmt.Errorf("cudagrammar: nil matcher")
	}
	if trie == nil || trie.vocabSize <= 0 {
		return 0, fmt.Errorf("cudagrammar: nil or empty token trie")
	}
	words := trie.Words()
	if len(dst) < words {
		return 0, fmt.Errorf("cudagrammar: bitmask buffer too small: got %d words, need %d", len(dst), words)
	}
	clear(dst[:words])

	if m.finished {
		return 0, nil
	}

	scratch := dfsScratchPool.Get().(*trieDFSScratch)
	defer dfsScratchPool.Put(scratch)

	baseLen := len(m.chart)
	needCap := baseLen + trie.maxDepth
	if cap(scratch.chart) < needCap {
		scratch.chart = make([]*earleyCol, baseLen, needCap)
	} else {
		scratch.chart = scratch.chart[:baseLen]
	}
	copy(scratch.chart, m.chart)
	scratch.ensureDepth(trie.maxDepth)

	g := m.cfg
	var dfsErr error

	var walk func(nodeIdx uint32, depth int)
	walk = func(nodeIdx uint32, depth int) {
		if dfsErr != nil {
			return
		}
		curCol := scratch.chart[len(scratch.chart)-1]
		if curCol.nextBytes.empty() {
			return
		}
		n := &trie.nodes[nodeIdx]
		eStart := n.edgeStart
		eEnd := eStart + uint32(n.edgeCount)
		for ei := eStart; ei < eEnd; ei++ {
			edge := trie.edges[ei]
			if !curCol.nextBytes.has(edge.b) {
				continue
			}
			nextCol := scratch.cols[depth]
			ok, err := g.stepCol(scratch.chart, edge.b, nextCol, scratch.ws)
			if err != nil {
				dfsErr = err
				return
			}
			if !ok {
				continue
			}
			child := &trie.nodes[edge.next]
			if child.tokCount > 0 {
				tEnd := child.tokStart + child.tokCount
				for ti := child.tokStart; ti < tEnd; ti++ {
					id := trie.tokIDs[ti]
					dst[id/32] |= uint32(1) << uint(id%32)
				}
			}
			if child.edgeCount > 0 && !nextCol.nextBytes.empty() {
				scratch.chart = append(scratch.chart, nextCol)
				walk(edge.next, depth+1)
				scratch.chart = scratch.chart[:len(scratch.chart)-1]
			}
		}
	}

	walk(0, 0)
	// Clear references to m.chart pointers before returning scratch to pool.
	clear(scratch.chart)
	if dfsErr != nil {
		return 0, dfsErr
	}

	// Explicit EOS admission: set iff m.CanFinish(), cleared otherwise.
	if trie.eosTokenID >= 0 {
		w := trie.eosTokenID / 32
		bit := uint32(1) << uint(trie.eosTokenID%32)
		if m.CanFinish() {
			dst[w] |= bit
		} else {
			dst[w] &^= bit
		}
	}

	allowed := 0
	for i := 0; i < words; i++ {
		allowed += bits.OnesCount32(dst[i])
	}
	return allowed, nil
}

// Bitmask computes and returns a packed [Bitmask] of tokens admitted from m's
// current state over trie.
func (m *CFGMatcher) Bitmask(trie *TokenTrie) (*Bitmask, error) {
	if trie == nil || trie.vocabSize <= 0 {
		return nil, fmt.Errorf("cudagrammar: nil or empty token trie")
	}
	bm := NewBitmask(trie.VocabSize())
	if _, err := m.FillBitmask(trie, bm.Words); err != nil {
		return nil, err
	}
	return bm, nil
}

// MaskCache caches computed token bitmasks keyed by the canonical reachable
// parser state fingerprint so repeated identical parser states (such as inside
// JSON strings, numbers, whitespace, or repeated structures) reuse masks in
// O(VocabSize/32) memory copies.
//
// MaskCache is safe for concurrent use.
type MaskCache struct {
	mu         sync.RWMutex
	maxEntries int
	entries    map[maskCacheKey]maskCacheEntry
	order      []maskCacheKey
	hits       atomic.Int64
	misses     atomic.Int64
}

type maskCacheKey struct {
	cfg   *CFG
	trie  *TokenTrie
	state string
}

type maskCacheEntry struct {
	words   []uint32
	allowed int
}

const defaultMaskCacheEntries = 4096

// NewMaskCache allocates a [MaskCache] holding up to maxEntries cached masks.
// If maxEntries <= 0, a default capacity of 4096 is used.
func NewMaskCache(maxEntries int) *MaskCache {
	if maxEntries <= 0 {
		maxEntries = defaultMaskCacheEntries
	}
	return &MaskCache{
		maxEntries: maxEntries,
		entries:    make(map[maskCacheKey]maskCacheEntry),
	}
}

// Hits returns the cumulative number of cache hits.
func (c *MaskCache) Hits() int64 {
	if c == nil {
		return 0
	}
	return c.hits.Load()
}

// Misses returns the cumulative number of cache misses.
func (c *MaskCache) Misses() int64 {
	if c == nil {
		return 0
	}
	return c.misses.Load()
}

// Len returns the current number of cached state masks.
func (c *MaskCache) Len() int {
	if c == nil {
		return 0
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	return len(c.entries)
}

// Clear empties all cached masks without resetting hit/miss counters.
func (c *MaskCache) Clear() {
	if c == nil {
		return
	}
	c.mu.Lock()
	clear(c.entries)
	c.order = c.order[:0]
	c.mu.Unlock()
}

// FillBitmaskCached fills dst[:trie.Words()] using cache when non-nil, falling
// back to [CFGMatcher.FillBitmask] on a miss and storing the result.
func (m *CFGMatcher) FillBitmaskCached(trie *TokenTrie, cache *MaskCache, dst []uint32) (allowed int, hit bool, err error) {
	if cache == nil {
		allowed, err = m.FillBitmask(trie, dst)
		return allowed, false, err
	}
	if m == nil || len(m.chart) == 0 {
		return 0, false, fmt.Errorf("cudagrammar: nil matcher")
	}
	if trie == nil || trie.vocabSize <= 0 {
		return 0, false, fmt.Errorf("cudagrammar: nil or empty token trie")
	}
	words := trie.Words()
	if len(dst) < words {
		return 0, false, fmt.Errorf("cudagrammar: bitmask buffer too small: got %d words, need %d", len(dst), words)
	}

	key := maskCacheKey{
		cfg:   m.cfg,
		trie:  trie,
		state: m.stateKey(),
	}

	cache.mu.RLock()
	entry, ok := cache.entries[key]
	cache.mu.RUnlock()
	if ok {
		copy(dst[:words], entry.words)
		cache.hits.Add(1)
		return entry.allowed, true, nil
	}

	allowed, err = m.FillBitmask(trie, dst)
	if err != nil {
		return 0, false, err
	}
	cache.misses.Add(1)

	saved := make([]uint32, words)
	copy(saved, dst[:words])

	cache.mu.Lock()
	if _, exists := cache.entries[key]; !exists {
		if len(cache.entries) >= cache.maxEntries && len(cache.order) > 0 {
			evict := cache.order[0]
			cache.order = cache.order[1:]
			delete(cache.entries, evict)
		}
		cache.entries[key] = maskCacheEntry{words: saved, allowed: allowed}
		cache.order = append(cache.order, key)
	}
	cache.mu.Unlock()

	return allowed, false, nil
}

// BitmaskCached computes a [Bitmask] using cache when non-nil.
func (m *CFGMatcher) BitmaskCached(trie *TokenTrie, cache *MaskCache) (*Bitmask, bool, error) {
	if trie == nil || trie.vocabSize <= 0 {
		return nil, false, fmt.Errorf("cudagrammar: nil or empty token trie")
	}
	bm := NewBitmask(trie.VocabSize())
	_, hit, err := m.FillBitmaskCached(trie, cache, bm.Words)
	if err != nil {
		return nil, false, err
	}
	return bm, hit, nil
}
