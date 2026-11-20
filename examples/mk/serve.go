package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"net"
	"net/http"
	"sort"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/isa/devicetable"
	cudamoe "github.com/tmc/lib/nvidia/x/nn/moe"
)

func init() {
	registerSubcommand("serve", runServeCmd)
}

const DefaultKVPageTokens = 16

// KVPageBlock stores one page-aligned block of Key and Value states for an AttnFull layer.
type KVPageBlock struct {
	LayerIndex int       `json:"layer_index"`
	PageIndex  int       `json:"page_index"`
	Tokens     []int32   `json:"tokens"`
	Keys       []float32 `json:"keys"`
	Values     []float32 `json:"values"`
}

// Clone returns a deep copy of the KVPageBlock.
func (b KVPageBlock) Clone() KVPageBlock {
	out := KVPageBlock{
		LayerIndex: b.LayerIndex,
		PageIndex:  b.PageIndex,
	}
	if len(b.Tokens) > 0 {
		out.Tokens = make([]int32, len(b.Tokens))
		copy(out.Tokens, b.Tokens)
	}
	if len(b.Keys) > 0 {
		out.Keys = make([]float32, len(b.Keys))
		copy(out.Keys, b.Keys)
	}
	if len(b.Values) > 0 {
		out.Values = make([]float32, len(b.Values))
		copy(out.Values, b.Values)
	}
	return out
}

// MemoryBytes returns the byte footprint of the page block.
func (b KVPageBlock) MemoryBytes() int64 {
	return int64(len(b.Tokens)*4 + (len(b.Keys)+len(b.Values))*4)
}

// SlidingRingSnapshot stores the bounded circular buffer KV state for an AttnSliding layer.
type SlidingRingSnapshot struct {
	LayerIndex int       `json:"layer_index"`
	WindowSize int       `json:"window_size"`
	WritePos   int       `json:"write_pos"`
	Count      int       `json:"count"`
	RingTokens []int32   `json:"ring_tokens"`
	Keys       []float32 `json:"keys"`
	Values     []float32 `json:"values"`
}

// Clone returns a deep copy of the SlidingRingSnapshot.
func (s SlidingRingSnapshot) Clone() SlidingRingSnapshot {
	out := SlidingRingSnapshot{
		LayerIndex: s.LayerIndex,
		WindowSize: s.WindowSize,
		WritePos:   s.WritePos,
		Count:      s.Count,
	}
	if len(s.RingTokens) > 0 {
		out.RingTokens = make([]int32, len(s.RingTokens))
		copy(out.RingTokens, s.RingTokens)
	}
	if len(s.Keys) > 0 {
		out.Keys = make([]float32, len(s.Keys))
		copy(out.Keys, s.Keys)
	}
	if len(s.Values) > 0 {
		out.Values = make([]float32, len(s.Values))
		copy(out.Values, s.Values)
	}
	return out
}

// MemoryBytes returns the byte footprint of the sliding-window ring snapshot.
func (s SlidingRingSnapshot) MemoryBytes() int64 {
	return int64(len(s.RingTokens)*4 + (len(s.Keys)+len(s.Values))*4)
}

// HybridKVState combines full-attention page blocks and compact sliding-window ring snapshots.
type HybridKVState struct {
	TokenCount   int                         `json:"token_count"`
	PageTokens   int                         `json:"page_tokens"`
	FullPages    map[int][]KVPageBlock       `json:"full_pages"`
	SlidingRings map[int]SlidingRingSnapshot `json:"sliding_rings"`
}

// Clone performs a deep copy of the HybridKVState so active decode mutations never corrupt cached prefixes.
func (s HybridKVState) Clone() HybridKVState {
	out := HybridKVState{
		TokenCount:   s.TokenCount,
		PageTokens:   s.PageTokens,
		FullPages:    make(map[int][]KVPageBlock, len(s.FullPages)),
		SlidingRings: make(map[int]SlidingRingSnapshot, len(s.SlidingRings)),
	}
	for layerIdx, pages := range s.FullPages {
		clonedPages := make([]KVPageBlock, len(pages))
		for i, p := range pages {
			clonedPages[i] = p.Clone()
		}
		out.FullPages[layerIdx] = clonedPages
	}
	for layerIdx, ring := range s.SlidingRings {
		out.SlidingRings[layerIdx] = ring.Clone()
	}
	return out
}

// SlicePagesTo returns a deep-cloned HybridKVState truncated to the first numPages pages.
func (s HybridKVState) SlicePagesTo(numPages int) HybridKVState {
	if s.PageTokens <= 0 {
		s.PageTokens = DefaultKVPageTokens
	}
	tokLimit := numPages * s.PageTokens
	if tokLimit > s.TokenCount {
		tokLimit = s.TokenCount
	}
	out := HybridKVState{
		TokenCount:   tokLimit,
		PageTokens:   s.PageTokens,
		FullPages:    make(map[int][]KVPageBlock, len(s.FullPages)),
		SlidingRings: make(map[int]SlidingRingSnapshot, len(s.SlidingRings)),
	}
	for layerIdx, pages := range s.FullPages {
		limit := numPages
		if limit > len(pages) {
			limit = len(pages)
		}
		cloned := make([]KVPageBlock, limit)
		for i := 0; i < limit; i++ {
			cloned[i] = pages[i].Clone()
		}
		out.FullPages[layerIdx] = cloned
	}
	for layerIdx, ring := range s.SlidingRings {
		rc := ring.Clone()
		if rc.Count > tokLimit {
			rc.Count = tokLimit
		}
		if rc.WindowSize > 0 {
			rc.WritePos = tokLimit % rc.WindowSize
		}
		out.SlidingRings[layerIdx] = rc
	}
	return out
}

// MemoryBytes computes the total byte footprint of full pages and sliding-window rings.
func (s HybridKVState) MemoryBytes() int64 {
	var total int64
	for _, pages := range s.FullPages {
		for _, p := range pages {
			total += p.MemoryBytes()
		}
	}
	for _, ring := range s.SlidingRings {
		total += ring.MemoryBytes()
	}
	return total
}

// BuildHybridKVState constructs a deterministic HybridKVState for a topology and token sequence.
func BuildHybridKVState(topo *Topology, tokens []int32, pageTokens int) HybridKVState {
	if pageTokens <= 0 {
		pageTokens = DefaultKVPageTokens
	}
	if topo == nil {
		var err error
		topo, err = PresetTopology("small")
		if err != nil {
			topo = &Topology{
				HiddenSize:        256,
				NumLayers:         4,
				NumAttentionHeads: 8,
				NumKeyValueHeads:  2,
				HeadDim:           32,
				SlidingWindow:     64,
				GlobalAttnEveryN:  2,
			}
			topo.PopulateLayers()
		}
	}
	if len(topo.Layers) == 0 {
		topo.PopulateLayers()
	}

	alignedLen := (len(tokens) / pageTokens) * pageTokens
	numPages := alignedLen / pageTokens
	kvWidth := topo.NumKeyValueHeads * topo.HeadDim
	if kvWidth <= 0 {
		kvWidth = 16
	}
	if kvWidth > 32 {
		kvWidth = 32
	}

	state := HybridKVState{
		TokenCount:   alignedLen,
		PageTokens:   pageTokens,
		FullPages:    make(map[int][]KVPageBlock),
		SlidingRings: make(map[int]SlidingRingSnapshot),
	}

	winSize := topo.SlidingWindow
	if winSize <= 0 {
		winSize = 64
	}

	for _, layer := range topo.Layers {
		if layer.Attn == AttnFull {
			pages := make([]KVPageBlock, numPages)
			for p := 0; p < numPages; p++ {
				start := p * pageTokens
				end := start + pageTokens
				pageToks := make([]int32, pageTokens)
				copy(pageToks, tokens[start:end])

				keys := make([]float32, pageTokens*kvWidth)
				vals := make([]float32, pageTokens*kvWidth)
				for tIdx, tok := range pageToks {
					baseVal := float32((int(tok)*31 + layer.Index*17 + p*7 + tIdx) % 97)
					keys[tIdx*kvWidth] = baseVal * 0.01
					vals[tIdx*kvWidth] = baseVal * 0.02
				}
				pages[p] = KVPageBlock{
					LayerIndex: layer.Index,
					PageIndex:  p,
					Tokens:     pageToks,
					Keys:       keys,
					Values:     vals,
				}
			}
			state.FullPages[layer.Index] = pages
		} else {
			effWin := winSize
			if effWin > 128 {
				effWin = 128
			}
			ringToks := make([]int32, effWin)
			keys := make([]float32, effWin*kvWidth)
			vals := make([]float32, effWin*kvWidth)
			count := alignedLen
			if count > effWin {
				count = effWin
			}
			for i := 0; i < alignedLen; i++ {
				slot := i % effWin
				tok := tokens[i]
				ringToks[slot] = tok
				v := float32((int(tok)*19 + layer.Index*13 + i) % 89)
				keys[slot*kvWidth] = v * 0.01
				vals[slot*kvWidth] = v * 0.02
			}
			state.SlidingRings[layer.Index] = SlidingRingSnapshot{
				LayerIndex: layer.Index,
				WindowSize: effWin,
				WritePos:   alignedLen % effWin,
				Count:      count,
				RingTokens: ringToks,
				Keys:       keys,
				Values:     vals,
			}
		}
	}
	return state
}

// PrefixCacheEntry represents a single page-aligned node in the content-addressed radix tree.
type PrefixCacheEntry struct {
	pageTokens []int32
	fullTokens []int32
	pageHash   uint64
	depthPages int
	state      HybridKVState
	refCount   int
	lastUsed   uint64
	parent     *PrefixCacheEntry
	children   map[uint64][]*PrefixCacheEntry
}

// MatchedTokens returns the total number of prefix tokens represented by this radix tree node.
func (e *PrefixCacheEntry) MatchedTokens() int {
	if e == nil {
		return 0
	}
	return len(e.fullTokens)
}

// RefCount returns the current pin count on this radix tree node.
func (e *PrefixCacheEntry) RefCount() int {
	if e == nil {
		return 0
	}
	return e.refCount
}

// PrefixCacheStats reports operational metrics of the content-addressed radix KV cache.
type PrefixCacheStats struct {
	Hits          int64   `json:"hits"`
	Misses        int64   `json:"misses"`
	Evictions     int64   `json:"evictions"`
	UsedPages     int     `json:"used_pages"`
	MaxPages      int     `json:"max_pages"`
	PinnedPages   int     `json:"pinned_pages"`
	HitRate       float64 `json:"hit_rate"`
	KVMemoryBytes int64   `json:"kv_memory_bytes"`
}

// PrefixCache is a page-aligned content-addressed radix tree for hybrid KV states with refcount pinning and LRU leaf eviction.
type PrefixCache struct {
	mu         sync.Mutex
	maxPages   int
	pageTokens int
	topo       *Topology
	root       *PrefixCacheEntry
	usedPages  int
	clock      uint64
	hits       int64
	misses     int64
	evictions  int64
}

// NewPrefixCache creates a content-addressed radix KV cache with the given page capacity and page size.
func NewPrefixCache(maxPages int, pageTokens int, topo *Topology) *PrefixCache {
	if pageTokens <= 0 {
		pageTokens = DefaultKVPageTokens
	}
	if maxPages <= 0 {
		maxPages = 256
	}
	return &PrefixCache{
		maxPages:   maxPages,
		pageTokens: pageTokens,
		topo:       topo,
		root: &PrefixCacheEntry{
			children: make(map[uint64][]*PrefixCacheEntry),
		},
	}
}

func computePageHash(tokens []int32) uint64 {
	var h uint64 = 14695981039346656037
	for _, tok := range tokens {
		u := uint32(tok)
		for shift := 0; shift < 32; shift += 8 {
			h ^= uint64(byte(u >> shift))
			h *= 1099511628211
		}
	}
	return h
}

func equalInt32Slice(a, b []int32) bool {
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

// LookupLongestPrefix searches the radix tree for the longest page-aligned prefix of tokens.
func (c *PrefixCache) LookupLongestPrefix(tokens []int32) (matchedTokens int, state HybridKVState, entry *PrefixCacheEntry, ok bool) {
	c.mu.Lock()
	defer c.mu.Unlock()

	numPages := len(tokens) / c.pageTokens
	if numPages == 0 {
		c.misses++
		return 0, HybridKVState{}, nil, false
	}

	cur := c.root
	var deepest *PrefixCacheEntry
	for p := 0; p < numPages; p++ {
		pageSlice := tokens[p*c.pageTokens : (p+1)*c.pageTokens]
		ph := computePageHash(pageSlice)
		bucket := cur.children[ph]
		var next *PrefixCacheEntry
		for _, cand := range bucket {
			if equalInt32Slice(cand.pageTokens, pageSlice) {
				next = cand
				break
			}
		}
		if next == nil {
			break
		}
		c.clock++
		next.lastUsed = c.clock
		deepest = next
		cur = next
	}

	if deepest == nil {
		c.misses++
		return 0, HybridKVState{}, nil, false
	}
	c.hits++
	return len(deepest.fullTokens), deepest.state.Clone(), deepest, true
}

// InsertPrefix inserts all page-aligned prefixes of tokens and their HybridKVState into the radix tree.
func (c *PrefixCache) InsertPrefix(tokens []int32, state HybridKVState) (*PrefixCacheEntry, error) {
	c.mu.Lock()
	defer c.mu.Unlock()

	numPages := len(tokens) / c.pageTokens
	if numPages <= 0 {
		return nil, fmt.Errorf("prefix length %d is smaller than page size %d", len(tokens), c.pageTokens)
	}
	if numPages > c.maxPages {
		return nil, fmt.Errorf("prefix requires %d pages, exceeding cache capacity %d", numPages, c.maxPages)
	}

	cur := c.root
	for p := 0; p < numPages; p++ {
		pageSlice := tokens[p*c.pageTokens : (p+1)*c.pageTokens]
		ph := computePageHash(pageSlice)
		bucket := cur.children[ph]
		var next *PrefixCacheEntry
		for _, cand := range bucket {
			if equalInt32Slice(cand.pageTokens, pageSlice) {
				next = cand
				break
			}
		}
		if next == nil {
			whileErr := c.evictIfNeededLocked(1)
			if whileErr != nil {
				return nil, whileErr
			}
			pageCopy := make([]int32, c.pageTokens)
			copy(pageCopy, pageSlice)
			fullCopy := make([]int32, (p+1)*c.pageTokens)
			copy(fullCopy, tokens[:(p+1)*c.pageTokens])

			c.clock++
			next = &PrefixCacheEntry{
				pageTokens: pageCopy,
				fullTokens: fullCopy,
				pageHash:   ph,
				depthPages: p + 1,
				state:      state.SlicePagesTo(p + 1),
				lastUsed:   c.clock,
				parent:     cur,
				children:   make(map[uint64][]*PrefixCacheEntry),
			}
			cur.children[ph] = append(cur.children[ph], next)
			c.usedPages++
		} else {
			c.clock++
			next.lastUsed = c.clock
			next.state = state.SlicePagesTo(p + 1)
		}
		cur = next
	}

	return cur, nil
}

func (c *PrefixCache) evictIfNeededLocked(needPages int) error {
	for c.usedPages+needPages > c.maxPages {
		victim := c.findLRUVictimLeafLocked()
		if victim == nil {
			return fmt.Errorf("prefix cache full (%d/%d pages pinned); cannot evict %d pages", c.usedPages, c.maxPages, needPages)
		}
		parent := victim.parent
		bucket := parent.children[victim.pageHash]
		filtered := bucket[:0]
		for _, ch := range bucket {
			if ch != victim {
				filtered = append(filtered, ch)
			}
		}
		if len(filtered) == 0 {
			delete(parent.children, victim.pageHash)
		} else {
			parent.children[victim.pageHash] = filtered
		}
		victim.parent = nil
		c.usedPages--
		c.evictions++
	}
	return nil
}

func (c *PrefixCache) findLRUVictimLeafLocked() *PrefixCacheEntry {
	var best *PrefixCacheEntry
	var walk func(n *PrefixCacheEntry)
	walk = func(n *PrefixCacheEntry) {
		isLeaf := len(n.children) == 0
		if n != c.root && isLeaf && n.refCount == 0 {
			if best == nil || n.lastUsed < best.lastUsed {
				best = n
			}
		}
		for _, bucket := range n.children {
			for _, ch := range bucket {
				walk(ch)
			}
		}
	}
	walk(c.root)
	return best
}

// Acquire pins entry and all of its ancestor pages so they cannot be evicted while in use.
func (c *PrefixCache) Acquire(entry *PrefixCacheEntry) {
	if entry == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for cur := entry; cur != nil && cur != c.root; cur = cur.parent {
		cur.refCount++
		c.clock++
		cur.lastUsed = c.clock
	}
}

// Release unpins entry and its ancestor pages.
func (c *PrefixCache) Release(entry *PrefixCacheEntry) {
	if entry == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	for cur := entry; cur != nil && cur != c.root; cur = cur.parent {
		if cur.refCount > 0 {
			cur.refCount--
		}
	}
}

// Stats returns a snapshot of prefix cache hits, misses, evictions, page usage, and KV memory bytes.
func (c *PrefixCache) Stats() PrefixCacheStats {
	c.mu.Lock()
	defer c.mu.Unlock()

	var pinned int
	var memBytes int64
	var walk func(n *PrefixCacheEntry)
	walk = func(n *PrefixCacheEntry) {
		if n != c.root {
			if n.refCount > 0 {
				pinned++
			}
			// Count incremental memory per node (1 full page per full layer + sliding ring at leaves).
			for _, pages := range n.state.FullPages {
				if len(pages) > 0 {
					memBytes += pages[len(pages)-1].MemoryBytes()
				}
			}
			if len(n.children) == 0 {
				for _, ring := range n.state.SlidingRings {
					memBytes += ring.MemoryBytes()
				}
			}
		}
		for _, bucket := range n.children {
			for _, ch := range bucket {
				walk(ch)
			}
		}
	}
	walk(c.root)

	totalLookups := c.hits + c.misses
	hitRate := 0.0
	if totalLookups > 0 {
		hitRate = float64(c.hits) / float64(totalLookups)
	}
	return PrefixCacheStats{
		Hits:          c.hits,
		Misses:        c.misses,
		Evictions:     c.evictions,
		UsedPages:     c.usedPages,
		MaxPages:      c.maxPages,
		PinnedPages:   pinned,
		HitRate:       hitRate,
		KVMemoryBytes: memBytes,
	}
}

// BatchSlotKind identifies the phase of a slot within a continuous-batching iteration.
type BatchSlotKind string

const (
	SlotPrefill    BatchSlotKind = "prefill"
	SlotDecode     BatchSlotKind = "decode"
	SlotSpecVerify BatchSlotKind = "spec_verify"
)

// GenerateRequest describes a single inference request submitted to BatchEngine.
type GenerateRequest struct {
	ID           string                              `json:"id,omitempty"`
	RequestID    string                              `json:"request_id"`
	Prompt       string                              `json:"prompt"`
	PromptTokens []int32                             `json:"prompt_tokens"`
	MaxNewTokens int                                 `json:"max_new_tokens"`
	MaxTokens    int                                 `json:"max_tokens,omitempty"`
	MinTokens    int                                 `json:"min_tokens,omitempty"`
	IgnoreEOS    bool                                `json:"ignore_eos,omitempty"`
	Temperature  float32                             `json:"temperature"`
	SpecDraftK   int                                 `json:"spec_draft_k"`
	InjectFault  bool                                `json:"inject_fault,omitempty"`
	Stream       bool                                `json:"stream"`
	OnToken      func(tok int32, piece string) error `json:"-"`
}

// greedyErr reports an error unless req asks for greedy decoding, the only
// decoding BatchEngine does. A request is greedy when its temperature is 0
// or absent; its top_p, top_k and min_p then select nothing and are
// accepted, as other OpenAI-compatible servers accept them.
func (req *GenerateRequest) greedyErr() error {
	if req.Temperature != 0 {
		return fmt.Errorf("temperature %v: this server decodes greedily only; send temperature 0 or omit it", req.Temperature)
	}
	return nil
}

// StreamChoice is an OpenAI-compatible streaming completion choice delta.
type StreamChoice struct {
	Text string `json:"text"`
}

// StreamUsage reports prompt and completion token counts for OpenAI-compatible streaming clients.
type StreamUsage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
}

// GenerateResponse contains the generated tokens and latency/cache telemetry for a completed request.
type GenerateResponse struct {
	RequestID           string         `json:"request_id"`
	PromptTokens        int            `json:"prompt_tokens"`
	CachedPrefixTokens  int            `json:"cached_prefix_tokens"`
	PrefixCacheHit      bool           `json:"prefix_cache_hit"`
	GeneratedTokens     []int32        `json:"generated_tokens"`
	Text                string         `json:"text"`
	TTFTMs              float64        `json:"ttft_ms"`
	TPOTMs              float64        `json:"tpot_ms"`
	TotalLatencyMs      float64        `json:"total_latency_ms"`
	SpecAcceptedTokens  int            `json:"spec_accepted_tokens"`
	SpecProposedTokens  int            `json:"spec_proposed_tokens"`
	BatchIterations     int            `json:"batch_iterations"`
	ExecutionMode       string         `json:"execution_mode"`
	Qualification       string         `json:"qualification"`
	CandidateGeneration uint64         `json:"candidate_generation"`
	CandidateLabel      string         `json:"candidate_label,omitempty"`
	Choices             []StreamChoice `json:"choices,omitempty"`
	Usage               *StreamUsage   `json:"usage,omitempty"`
}

// BatchEngineConfig configures the continuous-batching scheduler and prefix cache.
type BatchEngineConfig struct {
	Topology      *Topology
	CheckpointDir string
	// CheckpointTopology is the topology the CheckpointDir weights execute
	// under. Nil means CheckpointDir/config.json. Once the checkpoint is
	// bound, Topology is replaced by it.
	CheckpointTopology *Topology
	MaxSeqLen          int
	MaxBatchSize       int
	PrefillChunkSize   int
	PageTokens         int
	MaxCachePages      int
	DefaultSpecDraftK  int
	CoalesceWindow     time.Duration
	StepDelay          time.Duration
	ExecutionMode      ExecutionMode
	RequireNative      bool
}

// DefaultBatchEngineConfig returns a standard continuous-batching engine configuration.
func DefaultBatchEngineConfig(topo *Topology) BatchEngineConfig {
	if topo == nil {
		var err error
		topo, err = PresetTopology("small")
		if err != nil {
			topo = &Topology{
				HiddenSize:        256,
				IntermediateSize:  1024,
				NumLayers:         4,
				NumAttentionHeads: 8,
				NumKeyValueHeads:  2,
				HeadDim:           32,
				VocabSize:         4096,
				SlidingWindow:     512,
				GlobalAttnEveryN:  2,
			}
			topo.PopulateLayers()
		}
	}
	return BatchEngineConfig{
		Topology:          topo,
		MaxBatchSize:      8,
		PrefillChunkSize:  32,
		PageTokens:        DefaultKVPageTokens,
		MaxCachePages:     512,
		DefaultSpecDraftK: 3,
		CoalesceWindow:    2 * time.Millisecond,
		StepDelay:         300 * time.Microsecond,
		ExecutionMode:     ModeSimulate,
	}
}

type activeSequence struct {
	ctx                context.Context
	req                GenerateRequest
	enqueueTime        time.Time
	firstTokenTime     time.Time
	promptTokens       []int32
	prefillPos         int
	cachedPrefixTokens int
	prefixHit          bool
	pinnedEntry        *PrefixCacheEntry
	kvState            HybridKVState
	generated          []int32
	pieces             []string
	specAccepted       int
	specProposed       int
	iterations         int
	lastStepResult     LiveStepResult
	hasStepResult      bool
	doneCh             chan seqResult
}

type sequenceState = activeSequence

type seqResult struct {
	resp *GenerateResponse
	err  error
}

// BatchEngineStats summarizes scheduler utilization and prefix cache metrics.
type BatchEngineStats struct {
	ActiveSlots          int              `json:"active_slots"`
	MaxActiveBatchSize   int              `json:"max_active_batch_size"`
	TotalIterations      int64            `json:"total_iterations"`
	TotalSlotSteps       int64            `json:"total_slot_steps"`
	MeanActiveBatchSize  float64          `json:"mean_active_batch_size"`
	TotalRequests        int64            `json:"total_requests"`
	TotalTokensGenerated int64            `json:"total_tokens_generated"`
	CandidateGeneration  uint64           `json:"candidate_generation"`
	CandidateLabel       string           `json:"candidate_label,omitempty"`
	PrefixCache          PrefixCacheStats `json:"prefix_cache"`
}

// ContinuousBatchScheduler aliases BatchEngine for binding outer-policy execution plans.
type ContinuousBatchScheduler = BatchEngine

// BatchEngine executes a continuous-batching megakernel loop over prefill, decode, and speculative verify slots.
type BatchEngine struct {
	cfg      BatchEngineConfig
	cache    *PrefixCache
	submitCh chan *activeSequence
	stopCh   chan struct{}
	wg       sync.WaitGroup

	PolicyRuntime   *LivePolicyRuntime
	policyRuntime   *LivePolicyRuntime
	serveStep       *CheckpointServeStep
	candidateDriver *EngineCandidateDriver

	mu sync.Mutex
	// parityVerified records that RunGate1GreedyParity passed against the
	// bound weights and the active candidate. It starts false.
	// championParityVerified is the same for the champion.
	parityVerified         bool
	championParityVerified bool
	activeSlots            int
	maxActiveBatchSize     int
	totalIterations        int64
	totalSlotSteps         int64
	totalRequests          int64
	totalTokensGenerated   int64
	reqCounter             int64

	candidateGen         uint64
	candidateLabel       string
	championGen          uint64
	championLabel        string
	activeStepPlan       StepPlanCandidate
	championStepPlan     StepPlanCandidate
	recapturedBuckets    []int
	championBuckets      []int
	hostCandidateSym     string
	hostCandidateDigest  string
	hostWeightsDigest    string
	prefixCacheDisabled  bool
	hostWeightsCorrupted bool
	hostSlotAliasMutant  bool
	hostCanaryDelay      time.Duration
	hostCanaryFault      bool
	hostParityTable      map[string][]int32
}

// BindExecutionPolicy attaches an immutable SelectedExecutionPolicy and its LivePolicyRuntime
// to the continuous-batching scheduler.
func (s *ContinuousBatchScheduler) BindExecutionPolicy(pol *SelectedExecutionPolicy) {
	if s == nil {
		return
	}
	if err := s.BindSelectedPolicy(pol); err != nil {
		return
	}
}

// BindSelectedPolicy initializes a LivePolicyRuntime for pol and binds it to the BatchEngine.
func (e *BatchEngine) BindSelectedPolicy(pol *SelectedExecutionPolicy) error {
	if e == nil {
		return errors.New("batch engine: nil engine")
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	if pol == nil {
		e.PolicyRuntime = nil
		e.policyRuntime = nil
		return nil
	}
	rt, err := NewLivePolicyRuntime(pol, e.cfg.Topology)
	if err != nil {
		return err
	}
	if e.cfg.ExecutionMode == ModeNative || e.cfg.RequireNative {
		rt.SetExecutionMode(ModeNative, true)
	} else if pol.ExecutionMode == ModeNative || pol.RequireNative {
		rt.SetExecutionMode(ModeNative, true)
	} else if e.cfg.ExecutionMode != "" {
		rt.SetExecutionMode(e.cfg.ExecutionMode, e.cfg.RequireNative)
	}
	if e.serveStep != nil {
		rt.SetRealCheckpointStatus(true, e.parityVerified && !e.serveStep.WeightsCorrupted())
	}
	e.PolicyRuntime = rt
	e.policyRuntime = rt
	return nil
}

// BindCheckpointDirectory loads the weights of checkpoint directory dir
// into a bfloat16 GPU CheckpointServeStep that executes topology t, and
// binds it to the BatchEngine.
func (e *BatchEngine) BindCheckpointDirectory(dir string, t *Topology, maxSeqLen int) error {
	if e == nil {
		return errors.New("batch engine: nil engine")
	}
	slots := e.cfg.MaxBatchSize
	if slots < 16 {
		slots = 16
	}
	step, err := NewCheckpointServeStep(dir, t, slots, maxSeqLen)
	if err != nil {
		return err
	}
	e.mu.Lock()
	prev := e.serveStep
	e.serveStep = step
	// No check has run against these weights yet; RunGate1GreedyParity
	// sets this when one passes.
	e.parityVerified = false
	e.cfg.Topology = step.topo
	e.cfg.ExecutionMode = ModeNative
	e.cfg.RequireNative = true
	rt := e.policyRuntime
	if rt == nil {
		rt = e.PolicyRuntime
	}
	e.mu.Unlock()
	if rt != nil {
		rt.SetExecutionMode(ModeNative, true)
		rt.SetRealCheckpointStatus(true, false)
	}
	if prev != nil {
		if closeErr := prev.Close(); closeErr != nil {
			return closeErr
		}
	}
	return nil
}

// ServeStep returns the bound GPU CheckpointServeStep, or nil if none is bound.
func (e *BatchEngine) ServeStep() *CheckpointServeStep {
	return e.currentServeStep()
}

// CorruptWeightsForTest corrupts (when corrupt is true) or restores (when corrupt is false)
// layer 0's output projection weights on the GPU and updates parity verification status.
func (e *BatchEngine) CorruptWeightsForTest(corrupt bool) error {
	step := e.currentServeStep()
	if step != nil {
		if err := step.CorruptWeightsForTest(corrupt); err != nil {
			return err
		}
	}
	e.mu.Lock()
	e.hostWeightsCorrupted = corrupt
	verified := !corrupt && e.parityVerified
	rt := e.policyRuntime
	if rt == nil {
		rt = e.PolicyRuntime
	}
	e.mu.Unlock()
	if rt != nil {
		rt.SetRealCheckpointStatus(true, verified)
	}
	return nil
}

func (e *BatchEngine) currentServeStep() *CheckpointServeStep {
	if e == nil {
		return nil
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.serveStep
}

func (e *BatchEngine) isNativeMode() bool {
	if e == nil {
		return false
	}
	if e.currentServeStep() != nil {
		return true
	}
	if e.cfg.ExecutionMode == ModeNative || e.cfg.RequireNative {
		return true
	}
	if rt := e.currentPolicyRuntime(); rt != nil {
		rt.mu.Lock()
		native := rt.isNativeModeLocked()
		rt.mu.Unlock()
		return native
	}
	return false
}

// serveStepQualification is the qualification of tokens from a bound
// device step: QualNativeVerified only after Gate 1 passed on it
// (verified) and while its weights are intact, QualSimulated when they
// were corrupted, and QualSyntheticKernel otherwise.
func serveStepQualification(verified, corrupted bool) string {
	switch {
	case corrupted:
		return QualSimulated
	case verified:
		return QualNativeVerified
	default:
		return QualSyntheticKernel
	}
}

func (e *BatchEngine) effectiveModeAndQual() (string, string) {
	if step := e.currentServeStep(); step != nil {
		e.mu.Lock()
		verified := e.parityVerified
		e.mu.Unlock()
		return string(ModeNative), serveStepQualification(verified, step.WeightsCorrupted())
	}
	if e.isNativeMode() {
		if rt := e.currentPolicyRuntime(); rt != nil {
			rt.mu.Lock()
			mode, qual := rt.effectiveModeAndQualLocked()
			rt.mu.Unlock()
			return mode, qual
		}
		return string(ModeNative), QualSyntheticKernel
	}
	return string(ModeSimulate), QualSimulated
}

func (e *BatchEngine) currentPolicyRuntime() *LivePolicyRuntime {
	e.mu.Lock()
	defer e.mu.Unlock()
	if e.policyRuntime != nil {
		return e.policyRuntime
	}
	if e.PolicyRuntime != nil {
		e.policyRuntime = e.PolicyRuntime
		return e.policyRuntime
	}
	return nil
}

func (e *BatchEngine) releaseSequenceResources(seq *activeSequence) error {
	if seq == nil {
		return nil
	}
	if seq.pinnedEntry != nil {
		e.cache.Release(seq.pinnedEntry)
		seq.pinnedEntry = nil
	}
	seqID := seq.req.ID
	if seqID == "" {
		seqID = seq.req.RequestID
	}
	if step := e.currentServeStep(); step != nil {
		step.ReleaseSlot(seqID)
	}
	rt := e.currentPolicyRuntime()
	if rt != nil {
		if err := rt.CloseSequence(seqID); err != nil {
			return err
		}
	}
	return nil
}

// NewBatchEngine constructs and starts a continuous-batching engine.
func NewBatchEngine(cfg BatchEngineConfig) (*BatchEngine, error) {
	if cfg.Topology == nil {
		defaultCfg := DefaultBatchEngineConfig(nil)
		cfg.Topology = defaultCfg.Topology
	}
	if cfg.MaxBatchSize <= 0 {
		cfg.MaxBatchSize = 8
	}
	if cfg.PrefillChunkSize <= 0 {
		cfg.PrefillChunkSize = 32
	}
	if cfg.PageTokens <= 0 {
		cfg.PageTokens = DefaultKVPageTokens
	}
	if cfg.MaxCachePages <= 0 {
		cfg.MaxCachePages = 512
	}
	if cfg.CoalesceWindow <= 0 {
		cfg.CoalesceWindow = 2 * time.Millisecond
	}
	if cfg.StepDelay <= 0 {
		cfg.StepDelay = 300 * time.Microsecond
	}

	eng := &BatchEngine{
		cfg:               cfg,
		cache:             NewPrefixCache(cfg.MaxCachePages, cfg.PageTokens, cfg.Topology),
		submitCh:          make(chan *activeSequence, 256),
		stopCh:            make(chan struct{}),
		candidateGen:      1,
		candidateLabel:    "baseline",
		championGen:       1,
		championLabel:     "baseline",
		activeStepPlan:    DefaultStepPlanCandidate(),
		championStepPlan:  DefaultStepPlanCandidate(),
		hostWeightsDigest: computeHostTopologyWeightsDigest(cfg.Topology),
	}
	if strings.TrimSpace(cfg.CheckpointDir) != "" {
		t := cfg.CheckpointTopology
		if t == nil {
			var err error
			if t, err = LoadCheckpointTopology(cfg.CheckpointDir, ""); err != nil {
				return nil, err
			}
		}
		if err := eng.BindCheckpointDirectory(cfg.CheckpointDir, t, cfg.MaxSeqLen); err != nil {
			return nil, err
		}
	}
	eng.wg.Add(1)
	go eng.schedulerLoop()
	return eng, nil
}

// PrefixCache returns the underlying content-addressed radix KV cache.
func (e *BatchEngine) PrefixCache() *PrefixCache {
	return e.cache
}

// Close stops the continuous-batching scheduler loop and releases any bound GPU resources.
func (e *BatchEngine) Close() error {
	select {
	case <-e.stopCh:
		return nil
	default:
		close(e.stopCh)
	}
	e.wg.Wait()
	e.mu.Lock()
	step := e.serveStep
	e.serveStep = nil
	e.mu.Unlock()
	if step != nil {
		return step.Close()
	}
	return nil
}

// TokenizePrompt deterministically converts a text prompt into token IDs when PromptTokens is not explicitly provided.
func TokenizePrompt(prompt string, vocabSize int) []int32 {
	if vocabSize <= 0 {
		vocabSize = 4096
	}
	words := strings.Fields(prompt)
	if len(words) == 0 {
		return []int32{1}
	}
	out := make([]int32, 0, len(words)*2)
	for _, w := range words {
		var h uint32 = 2166136261
		for i := 0; i < len(w); i++ {
			h ^= uint32(w[i])
			h *= 16777619
		}
		tok := int32(int(h%uint32(vocabSize-10)) + 10)
		out = append(out, tok)
	}
	return out
}

// FormatTokenPiece renders a deterministic token string piece for streaming and text assembly.
func FormatTokenPiece(tok int32) string {
	vocab := []string{
		" the", " megakernel", " fuses", " attention", " and", " routed",
		" experts", " into", " a", " single", " persistent", " grid",
		" with", " low", " latency", " decode",
	}
	idx := int(tok)
	if idx < 0 {
		idx = -idx
	}
	return vocab[idx%len(vocab)]
}

// Submit enqueues a generation request into the continuous-batching engine and waits for completion.
func (e *BatchEngine) Submit(ctx context.Context, req GenerateRequest) (*GenerateResponse, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if err := req.greedyErr(); err != nil {
		return nil, err
	}
	if req.MaxNewTokens <= 0 && req.MaxTokens > 0 {
		req.MaxNewTokens = req.MaxTokens
	}
	promptToks := req.PromptTokens
	if len(promptToks) == 0 {
		if step := e.currentServeStep(); step != nil && step.tokenizer != nil {
			promptToks = step.tokenizer.Encode(req.Prompt)
			if step.tokenizer.BOSID > 1 && (len(promptToks) == 0 || promptToks[0] != step.tokenizer.BOSID) {
				promptToks = append([]int32{step.tokenizer.BOSID}, promptToks...)
			}
		} else {
			promptToks = TokenizePrompt(req.Prompt, e.cfg.Topology.VocabSize)
		}
	}
	if req.MaxNewTokens <= 0 {
		req.MaxNewTokens = 16
	}
	if req.SpecDraftK < 0 {
		req.SpecDraftK = 0
	} else if req.SpecDraftK == 0 {
		req.SpecDraftK = e.cfg.DefaultSpecDraftK
	}

	e.mu.Lock()
	e.reqCounter++
	reqID := req.RequestID
	if reqID == "" {
		reqID = req.ID
	}
	if reqID == "" {
		reqID = fmt.Sprintf("req-%d", e.reqCounter)
	}
	e.mu.Unlock()
	req.RequestID = reqID
	req.ID = reqID

	seq := &activeSequence{
		ctx:          ctx,
		req:          req,
		enqueueTime:  time.Now(),
		promptTokens: promptToks,
		doneCh:       make(chan seqResult, 1),
	}

	select {
	case e.submitCh <- seq:
	case <-ctx.Done():
		return nil, ctx.Err()
	case <-e.stopCh:
		return nil, errors.New("batch engine is closed")
	}

	select {
	case res := <-seq.doneCh:
		return res.resp, res.err
	case <-e.stopCh:
		return nil, errors.New("batch engine is closed")
	}
}

func (e *BatchEngine) schedulerLoop() {
	defer e.wg.Done()

	var active []*activeSequence
	defer func() {
		for _, seq := range active {
			relErr := e.releaseSequenceResources(seq)
			seq.doneCh <- seqResult{err: errors.Join(errors.New("batch engine closed"), relErr)}
		}
	}()

	admitSequence := func(seq *activeSequence) {
		if e.currentServeStep() != nil {
			seq.prefillPos = 0
			seq.prefixHit = false
			active = append(active, seq)
			return
		}
		if e.IsPrefixCacheEnabled() {
			matched, cachedState, entry, hit := e.cache.LookupLongestPrefix(seq.promptTokens)
			if hit && matched > 0 {
				e.cache.Acquire(entry)
				seq.cachedPrefixTokens = matched
				seq.prefillPos = matched
				seq.prefixHit = true
				seq.pinnedEntry = entry
				seq.kvState = cachedState
			} else {
				seq.prefillPos = 0
				seq.prefixHit = false
			}
		} else {
			seq.prefillPos = 0
			seq.prefixHit = false
		}
		active = append(active, seq)
	}

	for {
		if len(active) == 0 {
			select {
			case <-e.stopCh:
				return
			case first := <-e.submitCh:
				admitSequence(first)
				// Coalesce concurrent requests arriving within CoalesceWindow so batch size > 1 forms naturally.
				timer := time.NewTimer(e.cfg.CoalesceWindow)
			coalesceLoop:
				for len(active) < e.cfg.MaxBatchSize {
					select {
					case nxt := <-e.submitCh:
						admitSequence(nxt)
					case <-timer.C:
						break coalesceLoop
					case <-e.stopCh:
						timer.Stop()
						return
					}
				}
				timer.Stop()
			}
		} else {
			for len(active) < e.cfg.MaxBatchSize {
				select {
				case nxt := <-e.submitCh:
					admitSequence(nxt)
				default:
					goto stepBatch
				}
			}
		}

	stepBatch:
		batchCount := len(active)
		if batchCount == 0 {
			continue
		}
		if batchCount > e.cfg.MaxBatchSize {
			batchCount = e.cfg.MaxBatchSize
		}

		e.mu.Lock()
		e.activeSlots = batchCount
		if batchCount > e.maxActiveBatchSize {
			e.maxActiveBatchSize = batchCount
		}
		e.totalIterations++
		e.totalSlotSteps += int64(batchCount)
		e.mu.Unlock()

		if e.cfg.StepDelay > 0 && !e.isNativeMode() {
			time.Sleep(e.cfg.StepDelay)
		}

		liveBatch := make([]*activeSequence, 0, batchCount)
		remaining := make([]*activeSequence, 0, len(active))
		for idx, seq := range active {
			if idx >= batchCount {
				continue
			}
			if err := seq.ctx.Err(); err != nil {
				relErr := e.releaseSequenceResources(seq)
				seq.doneCh <- seqResult{err: errors.Join(err, relErr)}
				continue
			}
			liveBatch = append(liveBatch, seq)
		}

		if step := e.currentServeStep(); step != nil && len(liveBatch) > 0 {
			rem := e.executeCheckpointServeBatch(step, liveBatch)
			remaining = append(remaining, rem...)
			if batchCount < len(active) {
				remaining = append(remaining, active[batchCount:]...)
			}
			active = remaining
			if len(active) == 0 {
				e.mu.Lock()
				e.activeSlots = 0
				e.mu.Unlock()
			}
			continue
		}

		var stepResults map[string]LiveStepResult
		var stepErr error
		e.mu.Lock()
		hostCanaryFault := e.hostCanaryFault
		hostCanaryDelay := e.hostCanaryDelay
		if hostCanaryDelay == 0 {
			hostCanaryDelay = e.activeStepPlan.CanaryAddedDelay
		}
		e.mu.Unlock()
		if hostCanaryDelay > 0 && !e.isNativeMode() {
			time.Sleep(hostCanaryDelay)
		}
		if hostCanaryFault && !e.isNativeMode() {
			stepErr = errors.New("batch engine: injected canary fault")
		}
		if rt := e.currentPolicyRuntime(); rt != nil && len(liveBatch) > 0 && stepErr == nil {
			if e.isNativeMode() {
				rt.SetExecutionMode(ModeNative, true)
				if !rt.HasVerifiedRealCheckpoint() {
					_, probeErr := ProbeNativeEnvironment()
					stepErr = errors.Join(
						fmt.Errorf("batch engine native serve refuses %s runtime: %w", QualSyntheticKernel, ErrSyntheticWeightsDisallowed),
						probeErr,
					)
				}
			}
			if stepErr == nil {
				seqTokens := make(map[string][]int32, len(liveBatch))
				faultSeqs := make(map[string]bool)
				for _, seq := range liveBatch {
					var repTok int32 = 1
					if seq.prefillPos < len(seq.promptTokens) && len(seq.promptTokens) > 0 {
						repTok = seq.promptTokens[seq.prefillPos]
					} else if len(seq.generated) > 0 {
						repTok = seq.generated[len(seq.generated)-1]
					} else if len(seq.promptTokens) > 0 {
						repTok = seq.promptTokens[len(seq.promptTokens)-1]
					}
					seqTokens[seq.req.ID] = []int32{repTok}
					if seq.req.InjectFault {
						faultSeqs[seq.req.ID] = true
					}
				}
				stepResults, stepErr = rt.ExecuteMultiSequenceBatchStep(seqTokens, faultSeqs)
			}
		} else if e.isNativeMode() && len(liveBatch) > 0 {
			if _, probeErr := ProbeNativeEnvironment(); probeErr != nil {
				stepErr = probeErr
			} else {
				stepErr = fmt.Errorf("batch engine native mode requires bound policy runtime: %w", ErrNativeUnavailable)
			}
		}

		for _, seq := range liveBatch {
			if res, hasRes := stepResults[seq.req.ID]; hasRes {
				seq.lastStepResult = res
				seq.hasStepResult = true
			} else {
				seq.hasStepResult = false
			}
			if seq.req.InjectFault {
				relErr := e.releaseSequenceResources(seq)
				seq.doneCh <- seqResult{err: errors.Join(ErrLiveStepFaultInjected, stepErr, relErr)}
				continue
			}
			if res, hasRes := stepResults[seq.req.ID]; hasRes && res.RolledBack {
				relErr := e.releaseSequenceResources(seq)
				seq.doneCh <- seqResult{err: errors.Join(ErrLiveStepFaultInjected, stepErr, relErr)}
				continue
			}
			if stepErr != nil && !errors.Is(stepErr, ErrLiveStepFaultInjected) {
				relErr := e.releaseSequenceResources(seq)
				seq.doneCh <- seqResult{err: errors.Join(stepErr, relErr)}
				continue
			}

			seq.iterations++

			// 1. Prefill chunk phase (SlotPrefill)
			if seq.prefillPos < len(seq.promptTokens) {
				step := e.currentPrefillChunkSize()
				if seq.prefillPos+step > len(seq.promptTokens) {
					step = len(seq.promptTokens) - seq.prefillPos
				}
				seq.prefillPos += step
				if seq.prefillPos >= len(seq.promptTokens) {
					// Completed prefill: populate hybrid KV state and insert page-aligned prefix into radix cache.
					seq.kvState = BuildHybridKVState(e.cfg.Topology, seq.promptTokens, e.cfg.PageTokens)
					if e.IsPrefixCacheEnabled() && len(seq.promptTokens) >= e.cfg.PageTokens {
						if newEntry, err := e.cache.InsertPrefix(seq.promptTokens, seq.kvState); err == nil {
							if seq.pinnedEntry != nil {
								e.cache.Release(seq.pinnedEntry)
							}
							e.cache.Acquire(newEntry)
							seq.pinnedEntry = newEntry
						}
					}
					// Emit first token right after prefill completes.
					if err := e.emitTokensForSequence(seq, 1); err != nil {
						relErr := e.releaseSequenceResources(seq)
						seq.doneCh <- seqResult{err: errors.Join(err, relErr)}
						continue
					}
				}
			} else {
				// 2. Decode or Speculative Verify phase (SlotDecode / SlotSpecVerify)
				tokensThisStep := 1
				if seq.req.SpecDraftK > 0 {
					proposed := seq.req.SpecDraftK
					seq.specProposed += proposed
					accepted, verifyErr := verifySpeculativeDraftStep(seq, proposed, e.cfg.Topology.VocabSize, e.isNativeMode())
					if verifyErr != nil {
						relErr := e.releaseSequenceResources(seq)
						seq.doneCh <- seqResult{err: errors.Join(verifyErr, relErr)}
						continue
					}
					seq.specAccepted += accepted
					tokensThisStep = 1 + accepted
				}
				rem := seq.req.MaxNewTokens - len(seq.generated)
				if tokensThisStep > rem {
					tokensThisStep = rem
				}
				if err := e.emitTokensForSequence(seq, tokensThisStep); err != nil {
					relErr := e.releaseSequenceResources(seq)
					seq.doneCh <- seqResult{err: errors.Join(err, relErr)}
					continue
				}
			}

			if len(seq.generated) >= seq.req.MaxNewTokens {
				relErr := e.releaseSequenceResources(seq)
				now := time.Now()
				totalMs := float64(now.Sub(seq.enqueueTime).Microseconds()) / 1000.0
				ttftMs := float64(seq.firstTokenTime.Sub(seq.enqueueTime).Microseconds()) / 1000.0
				if ttftMs <= 0 {
					ttftMs = 0.05
				}
				var tpotMs float64
				if len(seq.generated) > 1 {
					decodeMs := float64(now.Sub(seq.firstTokenTime).Microseconds()) / 1000.0
					tpotMs = decodeMs / float64(len(seq.generated)-1)
				} else {
					tpotMs = ttftMs
				}

				e.mu.Lock()
				e.totalRequests++
				e.totalTokensGenerated += int64(len(seq.generated))
				e.mu.Unlock()

				execMode, qual := e.effectiveModeAndQual()
				if seq.lastStepResult.ExecutionMode != "" && seq.lastStepResult.Qualification != "" {
					execMode = seq.lastStepResult.ExecutionMode
					qual = seq.lastStepResult.Qualification
				}

				candGen, candLabel := e.CandidateStamp()
				var choices []StreamChoice
				if !seq.req.Stream {
					choices = []StreamChoice{{Text: strings.Join(seq.pieces, "")}}
				}
				seq.doneCh <- seqResult{
					resp: &GenerateResponse{
						RequestID:           seq.req.RequestID,
						PromptTokens:        len(seq.promptTokens),
						CachedPrefixTokens:  seq.cachedPrefixTokens,
						PrefixCacheHit:      seq.prefixHit,
						GeneratedTokens:     seq.generated,
						Text:                strings.Join(seq.pieces, ""),
						TTFTMs:              ttftMs,
						TPOTMs:              tpotMs,
						TotalLatencyMs:      totalMs,
						SpecAcceptedTokens:  seq.specAccepted,
						SpecProposedTokens:  seq.specProposed,
						BatchIterations:     seq.iterations,
						ExecutionMode:       execMode,
						Qualification:       qual,
						CandidateGeneration: candGen,
						CandidateLabel:      candLabel,
						Choices:             choices,
						Usage: &StreamUsage{
							PromptTokens:     len(seq.promptTokens),
							CompletionTokens: len(seq.generated),
						},
					},
					err: relErr,
				}
			} else {
				remaining = append(remaining, seq)
			}
		}
		if batchCount < len(active) {
			remaining = append(remaining, active[batchCount:]...)
		}
		active = remaining
		if len(active) == 0 {
			e.mu.Lock()
			e.activeSlots = 0
			e.mu.Unlock()
		}
	}
}

func verifySpeculativeDraftStep(seq *activeSequence, draftK, vocabSize int, native bool) (accepted int, retErr error) {
	if draftK <= 0 {
		return 0, nil
	}
	if draftK > cudamoe.MaxSmallM-1 {
		draftK = cudamoe.MaxSmallM - 1
	}
	const kCols = 32
	effVocab := 64
	if vocabSize > 0 && vocabSize < effVocab {
		effVocab = vocabSize
	}
	if effVocab < 2 {
		effVocab = 2
	}

	stepSalt := 0
	var prevTok int32 = 1
	if seq != nil {
		stepSalt = seq.iterations + len(seq.generated)
		if len(seq.generated) > 0 {
			prevTok = seq.generated[len(seq.generated)-1]
		} else if len(seq.promptTokens) > 0 {
			prevTok = seq.promptTokens[len(seq.promptTokens)-1]
		}
	}

	mRows := draftK + 1
	xBF16 := make([]uint16, mRows*kCols)
	for r := 0; r < mRows; r++ {
		for k := 0; k < kCols; k++ {
			raw := float32(((r+1)*29+k*11+stepSalt*17+int(prevTok)*7)%97-48) * 0.03125
			if raw == 0 {
				raw = 0.125
			}
			xBF16[r*kCols+k] = EncodeBF16(raw)
		}
	}

	wVocabBF16 := make([]uint16, effVocab*kCols)
	for v := 0; v < effVocab; v++ {
		for k := 0; k < kCols; k++ {
			wv := float32(((v*23+k*13+stepSalt*5+int(prevTok)*3)%79)-39) * 0.03125
			if wv == 0 {
				wv = 0.0625
			}
			wVocabBF16[v*kCols+k] = EncodeBF16(wv)
		}
	}

	greedyIDs, greedyLogits, err := cudamoe.ProjArgmaxEpilogueBF16(xBF16[:draftK*kCols], wVocabBF16, draftK, effVocab, kCols)
	if err != nil {
		return 0, fmt.Errorf("speculative draft target greedy reference: %w", err)
	}
	if len(greedyLogits) != draftK {
		return 0, fmt.Errorf("speculative draft greedy logits len=%d, want %d", len(greedyLogits), draftK)
	}

	draftTokens := append([]int32(nil), greedyIDs...)
	if seq != nil && seq.iterations%4 == 3 && draftK > 1 {
		draftTokens[draftK-1] = (draftTokens[draftK-1] + 1) % int32(effVocab)
	}

	if native {
		dev, err := cuda.NewDevice(0)
		if err != nil {
			return 0, fmt.Errorf("%w: speculative verify open cuda device 0: %v", ErrNativeUnavailable, err)
		}
		defer func() {
			if cerr := dev.Close(); cerr != nil {
				retErr = errors.Join(retErr, fmt.Errorf("%w: close cuda device 0: %v", ErrNativeUnavailable, cerr))
			}
		}()
		stream, err := dev.NewStream()
		if err != nil {
			if stream != nil {
				if serr := stream.Close(); serr != nil {
					err = errors.Join(err, serr)
				}
			}
			return 0, fmt.Errorf("%w: speculative verify create stream: %v", ErrNativeUnavailable, err)
		}
		defer func() {
			if serr := stream.Close(); serr != nil {
				retErr = errors.Join(retErr, fmt.Errorf("%w: close stream: %v", ErrNativeUnavailable, serr))
			}
		}()
		maj, min, err := dev.ComputeCapability()
		if err != nil {
			return 0, fmt.Errorf("%w: speculative verify compute capability: %v", ErrNativeUnavailable, err)
		}
		target := devicetable.TargetName(maj, min)
		switch target {
		case "sm_121":
			target = "sm_121a"
		case "sm_100":
			target = "sm_100a"
		case "sm_80", "sm_86", "sm_89", "":
			target = "sm_90"
		}
		acceptedCount, bonusTok, targetToks, err := cudamoe.LaunchProjSpecVerifyEpilogueBF16(
			nil,
			dev,
			stream,
			target,
			xBF16,
			wVocabBF16,
			draftTokens,
			effVocab,
			kCols,
		)
		if err != nil {
			return 0, fmt.Errorf("%w: launch proj spec verify epilogue bf16: %v", ErrNativeUnavailable, err)
		}
		if bonusTok < 0 || len(targetToks) != mRows {
			return 0, fmt.Errorf("invalid native speculative verify output: bonus=%d len(targetToks)=%d", bonusTok, len(targetToks))
		}
		return acceptedCount, nil
	}

	acceptedCount, bonusTok, targetToks, err := cudamoe.ProjSpecVerifyEpilogueBF16(
		xBF16,
		wVocabBF16,
		draftTokens,
		effVocab,
		kCols,
	)
	if err != nil {
		return 0, fmt.Errorf("proj spec verify epilogue bf16: %w", err)
	}
	if bonusTok < 0 || len(targetToks) != mRows {
		return 0, fmt.Errorf("invalid speculative verify output: bonus=%d len(targetToks)=%d", bonusTok, len(targetToks))
	}
	return acceptedCount, nil
}

// computeDeterministicSequenceToken executes real BF16 RMSNorm + Vec8 linear projection +
// SimulateProjArgmaxEpilogueBF16 over a deterministic hidden vector derived from the
// sequence's prompt prefix digest and prior generated tokens at decode step pos.
func computeDeterministicSequenceToken(seq *sequenceState, pos int, vocabSize int) int32 {
	if seq != nil && seq.hasStepResult && seq.lastStepResult.EmittedTokenID > 0 {
		return seq.lastStepResult.EmittedTokenID
	}
	if vocabSize <= 1 {
		vocabSize = 4096
	}
	const kCols = 32
	var promptDigest uint64 = 14695981039346656037
	if seq != nil {
		for idx, tok := range seq.promptTokens {
			promptDigest ^= uint64(uint32(tok)) + uint64(idx+1)*0x9E3779B97F4A7C15
			promptDigest *= 1099511628211
		}
	}
	historyDigest := promptDigest ^ (uint64(pos+1) * 0xBF58476D1CE4E5B9)
	var prevTok int32 = 1
	if seq != nil {
		limit := pos
		if limit > len(seq.generated) {
			limit = len(seq.generated)
		}
		for i := 0; i < limit; i++ {
			t := seq.generated[i]
			historyDigest ^= uint64(uint32(t)) + uint64(i+1)*0x94D049BB133111EB
			historyDigest *= 1099511628211
		}
		if limit > 0 {
			prevTok = seq.generated[limit-1]
		} else if len(seq.promptTokens) > 0 {
			prevTok = seq.promptTokens[len(seq.promptTokens)-1]
		}
	}

	xBF16 := make([]uint16, kCols)
	rmsWeightBF16 := make([]uint16, kCols)
	wLinearBF16 := make([]uint16, kCols*kCols)
	for k := 0; k < kCols; k++ {
		h := historyDigest ^ uint64(k*37+pos*13+int(prevTok)*7)
		h ^= h >> 30
		h *= 0xBF58476D1CE4E5B9
		v := float32(int(h%97)-48) * 0.03125
		if v == 0 {
			v = 0.0625
		}
		xBF16[k] = EncodeBF16(v)
		rmsWeightBF16[k] = EncodeBF16(1.0 + float32(k%8)*0.03125)
		for col := 0; col < kCols; col++ {
			wv := float32(((col*23+k*11+int(promptDigest%31))%61)-30) * 0.015625
			wLinearBF16[col*kCols+k] = EncodeBF16(wv)
		}
	}

	projBF16, err := SimulateRMSNormLinearVec8BF16(xBF16, rmsWeightBF16, wLinearBF16, 1, kCols, kCols, 1e-5)
	if err != nil {
		projBF16 = xBF16
	}

	effVocab := 64
	if vocabSize < effVocab {
		effVocab = vocabSize
	}
	wVocabBF16 := make([]uint16, effVocab*kCols)
	for v := 0; v < effVocab; v++ {
		for k := 0; k < kCols; k++ {
			wv := float32(((v*19+k*17+pos*7+int(prevTok)*5)%73)-36) * 0.03125
			wVocabBF16[v*kCols+k] = EncodeBF16(wv)
		}
	}

	topIDs, maxVals, err := SimulateProjArgmaxEpilogueBF16(wVocabBF16, projBF16, 1, effVocab, kCols)
	if err != nil || len(topIDs) == 0 {
		return int32((promptDigest % uint64(vocabSize-1)) + 1)
	}

	valBits := uint64(math.Float32bits(maxVals[0]))
	mixed := (uint64(uint32(topIDs[0])+1)*0x9E3779B97F4A7C15 ^ valBits ^ historyDigest) & 0x7FFFFFFFFFFFFFFF
	return int32(mixed%uint64(vocabSize-1)) + 1
}

func (e *BatchEngine) emitTokensForSequence(seq *activeSequence, count int) error {
	vocabSize := e.cfg.Topology.VocabSize
	if vocabSize <= 0 {
		vocabSize = 4096
	}
	native := e.isNativeMode()
	for i := 0; i < count && len(seq.generated) < seq.req.MaxNewTokens; i++ {
		if seq.firstTokenTime.IsZero() {
			seq.firstTokenTime = time.Now()
		}
		pos := len(seq.generated)
		var nextTok int32
		if seq.hasStepResult && seq.lastStepResult.EmittedTokenID > 0 {
			if native && seq.lastStepResult.Qualification != QualNativeVerified {
				if seq.lastStepResult.Qualification == QualSyntheticKernel {
					return fmt.Errorf("batch engine native mode refuses %s qualification (want %s): %w",
						seq.lastStepResult.Qualification, QualNativeVerified, ErrSyntheticWeightsDisallowed)
				}
				return fmt.Errorf("batch engine native mode requires %s qualification, got %q: %w",
					QualNativeVerified, seq.lastStepResult.Qualification, ErrNativeUnavailable)
			}
			nextTok = seq.lastStepResult.EmittedTokenID
			seq.hasStepResult = false
		} else if native {
			rt := e.currentPolicyRuntime()
			if rt == nil {
				return fmt.Errorf("batch engine native mode requires bound policy runtime: %w", ErrNativeUnavailable)
			}
			if !rt.HasVerifiedRealCheckpoint() {
				return fmt.Errorf("batch engine native mode refuses synthetic-weights runtime: %w", ErrSyntheticWeightsDisallowed)
			}
			prevTok := int32(1)
			if len(seq.generated) > 0 {
				prevTok = seq.generated[len(seq.generated)-1]
			} else if len(seq.promptTokens) > 0 {
				prevTok = seq.promptTokens[len(seq.promptTokens)-1]
			}
			stepRes, err := rt.ExecuteLiveBatchStep(seq.req.ID, []int32{prevTok}, false)
			if err != nil {
				return err
			}
			if stepRes.Qualification != QualNativeVerified || stepRes.EmittedTokenID <= 0 {
				if stepRes.Qualification == QualSyntheticKernel {
					return fmt.Errorf("batch engine native mode step produced %s instead of %s: %w",
						stepRes.Qualification, QualNativeVerified, ErrSyntheticWeightsDisallowed)
				}
				return fmt.Errorf("batch engine native mode step failed qualification %q: %w",
					stepRes.Qualification, ErrNativeUnavailable)
			}
			seq.lastStepResult = stepRes
			nextTok = stepRes.EmittedTokenID
		} else {
			nextTok = e.computeHostSequenceToken(seq, pos, vocabSize)
		}
		piece := FormatTokenPiece(nextTok)
		seq.generated = append(seq.generated, nextTok)
		seq.pieces = append(seq.pieces, piece)
		if seq.req.OnToken != nil {
			if err := seq.req.OnToken(nextTok, piece); err != nil {
				return err
			}
		}
	}
	return nil
}

// Stats returns a snapshot of the continuous-batching scheduler and prefix cache metrics.
func (e *BatchEngine) Stats() BatchEngineStats {
	e.mu.Lock()
	active := e.activeSlots
	maxBatch := e.maxActiveBatchSize
	iters := e.totalIterations
	slotSteps := e.totalSlotSteps
	reqs := e.totalRequests
	toks := e.totalTokensGenerated
	candGen := e.candidateGen
	candLabel := e.candidateLabel
	e.mu.Unlock()

	meanBatch := 0.0
	if iters > 0 {
		meanBatch = float64(slotSteps) / float64(iters)
	}
	return BatchEngineStats{
		ActiveSlots:          active,
		MaxActiveBatchSize:   maxBatch,
		TotalIterations:      iters,
		TotalSlotSteps:       slotSteps,
		MeanActiveBatchSize:  meanBatch,
		TotalRequests:        reqs,
		TotalTokensGenerated: toks,
		CandidateGeneration:  candGen,
		CandidateLabel:       candLabel,
		PrefixCache:          e.cache.Stats(),
	}
}

// StreamTokenEvent is a single Server-Sent Event payload emitted when stream=true.
type StreamTokenEvent struct {
	RequestID           string         `json:"request_id"`
	TokenID             int32          `json:"token_id"`
	Text                string         `json:"text"`
	Done                bool           `json:"done"`
	CandidateGeneration uint64         `json:"candidate_generation"`
	CandidateLabel      string         `json:"candidate_label,omitempty"`
	Choices             []StreamChoice `json:"choices,omitempty"`
}

// HealthzResponse reports live server, batch scheduler, and prefix cache status.
type HealthzResponse struct {
	Status              string  `json:"status"`
	ActiveBatchSlots    int     `json:"active_batch_slots"`
	MaxActiveBatchSize  int     `json:"max_active_batch_size"`
	MeanBatchSize       float64 `json:"mean_batch_size"`
	PrefixCacheHitRate  float64 `json:"prefix_cache_hit_rate"`
	UsedCachePages      int     `json:"used_cache_pages"`
	MaxCachePages       int     `json:"max_cache_pages"`
	KVMemoryBytes       int64   `json:"kv_memory_bytes"`
	CandidateGeneration uint64  `json:"candidate_generation"`
	CandidateLabel      string  `json:"candidate_label,omitempty"`
}

// NewServer returns an http.Handler exposing /generate, /v1/completions, /v1/candidate/control, and /healthz over engine.
func NewServer(engine *BatchEngine) http.Handler {
	mux := http.NewServeMux()
	driver := NewEngineCandidateDriver(engine)

	handleGenerate := func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		var req GenerateRequest
		dec := json.NewDecoder(r.Body)
		if err := dec.Decode(&req); err != nil {
			http.Error(w, fmt.Sprintf("invalid json: %v", err), http.StatusBadRequest)
			return
		}
		if err := req.greedyErr(); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}

		if req.Stream {
			flusher, ok := w.(http.Flusher)
			if !ok {
				http.Error(w, "streaming unsupported", http.StatusInternalServerError)
				return
			}
			w.Header().Set("Content-Type", "text/event-stream")
			w.Header().Set("Cache-Control", "no-cache")
			w.Header().Set("Connection", "keep-alive")
			w.WriteHeader(http.StatusOK)
			flusher.Flush()

			var writeMu sync.Mutex
			req.OnToken = func(tok int32, piece string) error {
				writeMu.Lock()
				defer writeMu.Unlock()
				candGen, candLabel := engine.CandidateStamp()
				ev := StreamTokenEvent{
					RequestID:           req.RequestID,
					TokenID:             tok,
					Text:                piece,
					Done:                false,
					CandidateGeneration: candGen,
					CandidateLabel:      candLabel,
					Choices:             []StreamChoice{{Text: piece}},
				}
				b, err := json.Marshal(ev)
				if err != nil {
					return err
				}
				if _, err := fmt.Fprintf(w, "data: %s\n\n", b); err != nil {
					return err
				}
				flusher.Flush()
				return nil
			}

			resp, err := engine.Submit(r.Context(), req)
			if err != nil {
				return
			}
			finalBytes, err := json.Marshal(resp)
			if err != nil {
				return
			}
			if _, err := fmt.Fprintf(w, "data: %s\n\ndata: [DONE]\n\n", finalBytes); err != nil {
				return
			}
			flusher.Flush()
			return
		}

		resp, err := engine.Submit(r.Context(), req)
		if err != nil {
			http.Error(w, fmt.Sprintf("inference error: %v", err), http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		enc := json.NewEncoder(w)
		if err := enc.Encode(resp); err != nil {
			return
		}
	}

	mux.HandleFunc("/generate", handleGenerate)
	mux.HandleFunc("/v1/completions", handleGenerate)
	mux.HandleFunc("/v1/candidate/control", driver.HandleControlHTTP)
	mux.HandleFunc("/api/candidate/control", driver.HandleControlHTTP)
	mux.HandleFunc("/v1/candidate/status", driver.HandleStatusHTTP)

	mux.HandleFunc("/v1/models", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		modelID := "mk"
		if engine != nil && engine.cfg.CheckpointDir != "" {
			modelID = engine.cfg.CheckpointDir
		}
		payload := map[string]any{
			"object": "list",
			"data": []map[string]any{
				{
					"id":       modelID,
					"object":   "model",
					"owned_by": "mk",
				},
			},
		}
		w.Header().Set("Content-Type", "application/json")
		enc := json.NewEncoder(w)
		if err := enc.Encode(payload); err != nil {
			return
		}
	})

	mux.HandleFunc("/version", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		execMode, qual := engine.effectiveModeAndQual()
		candGen, candLabel := engine.CandidateStamp()
		payload := map[string]any{
			"engine":               "mk",
			"execution_mode":       execMode,
			"qualification":        qual,
			"candidate_generation": candGen,
			"candidate_label":      candLabel,
		}
		w.Header().Set("Content-Type", "application/json")
		enc := json.NewEncoder(w)
		if err := enc.Encode(payload); err != nil {
			return
		}
	})

	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
			return
		}
		st := engine.Stats()
		hr := HealthzResponse{
			Status:              "ok",
			ActiveBatchSlots:    st.ActiveSlots,
			MaxActiveBatchSize:  st.MaxActiveBatchSize,
			MeanBatchSize:       st.MeanActiveBatchSize,
			PrefixCacheHitRate:  st.PrefixCache.HitRate,
			UsedCachePages:      st.PrefixCache.UsedPages,
			MaxCachePages:       st.PrefixCache.MaxPages,
			KVMemoryBytes:       st.PrefixCache.KVMemoryBytes,
			CandidateGeneration: st.CandidateGeneration,
			CandidateLabel:      st.CandidateLabel,
		}
		w.Header().Set("Content-Type", "application/json")
		enc := json.NewEncoder(w)
		if err := enc.Encode(hr); err != nil {
			return
		}
	})

	return mux
}

// ConcurrencyBenchConfig configures RunConcurrencyBenchmark.
type ConcurrencyBenchConfig struct {
	Topology          *Topology
	Concurrency       int
	TotalRequests     int
	PromptTokens      int
	SharedPrefixRatio float64
	MaxNewTokens      int
	MaxBatchSize      int
	SpecDraftK        int
}

// ConcurrencyBenchReport summarizes latency, throughput, batch utilization, and prefix cache hit rate.
type ConcurrencyBenchReport struct {
	Concurrency         int     `json:"concurrency"`
	TotalRequests       int     `json:"total_requests"`
	PromptTokens        int     `json:"prompt_tokens"`
	MaxNewTokens        int     `json:"max_new_tokens"`
	SharedPrefixRatio   float64 `json:"shared_prefix_ratio"`
	MeanTTFTMs          float64 `json:"mean_ttft_ms"`
	P50TTFTMs           float64 `json:"p50_ttft_ms"`
	P95TTFTMs           float64 `json:"p95_ttft_ms"`
	MeanTPOTMs          float64 `json:"mean_tpot_ms"`
	P50TPOTMs           float64 `json:"p50_tpot_ms"`
	P95TPOTMs           float64 `json:"p95_tpot_ms"`
	AggregateTokPerSec  float64 `json:"aggregate_tok_per_sec"`
	RequestsPerSec      float64 `json:"requests_per_sec"`
	MeanActiveBatchSize float64 `json:"mean_active_batch_size"`
	MaxActiveBatchSize  int     `json:"max_active_batch_size"`
	PrefixCacheHitRate  float64 `json:"prefix_cache_hit_rate"`
	PrefixCacheHits     int64   `json:"prefix_cache_hits"`
	PrefixCacheMisses   int64   `json:"prefix_cache_misses"`
	KVMemoryBytes       int64   `json:"kv_memory_bytes"`
}

// RunConcurrencyBenchmark executes a multi-worker continuous-batching benchmark against BatchEngine.
func RunConcurrencyBenchmark(ctx context.Context, cfg ConcurrencyBenchConfig) (*ConcurrencyBenchReport, error) {
	if cfg.Concurrency <= 0 {
		cfg.Concurrency = 4
	}
	if cfg.TotalRequests <= 0 {
		cfg.TotalRequests = cfg.Concurrency * 4
	}
	if cfg.PromptTokens <= 0 {
		cfg.PromptTokens = 64
	}
	if cfg.MaxNewTokens <= 0 {
		cfg.MaxNewTokens = 16
	}
	if cfg.MaxBatchSize <= 0 {
		cfg.MaxBatchSize = 8
	}
	if cfg.SharedPrefixRatio < 0 {
		cfg.SharedPrefixRatio = 0
	} else if cfg.SharedPrefixRatio > 1 {
		cfg.SharedPrefixRatio = 1
	}

	engCfg := DefaultBatchEngineConfig(cfg.Topology)
	engCfg.MaxBatchSize = cfg.MaxBatchSize
	engCfg.DefaultSpecDraftK = cfg.SpecDraftK
	engCfg.CoalesceWindow = 2 * time.Millisecond
	engCfg.StepDelay = 250 * time.Microsecond

	engine, err := NewBatchEngine(engCfg)
	if err != nil {
		return nil, err
	}
	defer func() {
		if closeErr := engine.Close(); closeErr != nil {
			return
		}
	}()

	sharedLen := (int(float64(cfg.PromptTokens)*cfg.SharedPrefixRatio) / DefaultKVPageTokens) * DefaultKVPageTokens
	if cfg.SharedPrefixRatio > 0 && sharedLen == 0 && cfg.PromptTokens >= DefaultKVPageTokens {
		sharedLen = DefaultKVPageTokens
	}
	sharedPrefix := make([]int32, sharedLen)
	for i := range sharedPrefix {
		sharedPrefix[i] = int32(100 + i)
	}

	// Warm the shared system prefix once so concurrent workers hit the content-addressed radix cache.
	if sharedLen >= DefaultKVPageTokens {
		warmState := BuildHybridKVState(engCfg.Topology, sharedPrefix, DefaultKVPageTokens)
		if _, err := engine.PrefixCache().InsertPrefix(sharedPrefix, warmState); err != nil {
			return nil, fmt.Errorf("warm prefix cache: %w", err)
		}
	}

	reqCh := make(chan int, cfg.TotalRequests)
	for i := 0; i < cfg.TotalRequests; i++ {
		reqCh <- i
	}
	close(reqCh)

	resps := make([]*GenerateResponse, cfg.TotalRequests)
	var wg sync.WaitGroup
	var firstErr error
	var errOnce sync.Once

	startWall := time.Now()
	for w := 0; w < cfg.Concurrency; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for reqIdx := range reqCh {
				toks := make([]int32, cfg.PromptTokens)
				copy(toks, sharedPrefix)
				for j := sharedLen; j < cfg.PromptTokens; j++ {
					toks[j] = int32(1000 + reqIdx*37 + j)
				}
				resp, err := engine.Submit(ctx, GenerateRequest{
					RequestID:    fmt.Sprintf("bench-%d", reqIdx),
					PromptTokens: toks,
					MaxNewTokens: cfg.MaxNewTokens,
					SpecDraftK:   cfg.SpecDraftK,
				})
				if err != nil {
					errOnce.Do(func() { firstErr = err })
					return
				}
				resps[reqIdx] = resp
			}
		}()
	}
	wg.Wait()
	elapsedSec := time.Since(startWall).Seconds()
	if elapsedSec <= 0 {
		elapsedSec = 1e-6
	}
	if firstErr != nil {
		return nil, firstErr
	}

	ttfts := make([]float64, 0, cfg.TotalRequests)
	tpots := make([]float64, 0, cfg.TotalRequests)
	var sumTTFT, sumTPOT float64
	var totalGenTokens int
	for _, r := range resps {
		if r == nil {
			continue
		}
		ttfts = append(ttfts, r.TTFTMs)
		tpots = append(tpots, r.TPOTMs)
		sumTTFT += r.TTFTMs
		sumTPOT += r.TPOTMs
		totalGenTokens += len(r.GeneratedTokens)
	}
	sort.Float64s(ttfts)
	sort.Float64s(tpots)

	st := engine.Stats()
	n := float64(len(ttfts))
	if n == 0 {
		n = 1
	}

	return &ConcurrencyBenchReport{
		Concurrency:         cfg.Concurrency,
		TotalRequests:       cfg.TotalRequests,
		PromptTokens:        cfg.PromptTokens,
		MaxNewTokens:        cfg.MaxNewTokens,
		SharedPrefixRatio:   cfg.SharedPrefixRatio,
		MeanTTFTMs:          sumTTFT / n,
		P50TTFTMs:           percentileFloat64(ttfts, 0.50),
		P95TTFTMs:           percentileFloat64(ttfts, 0.95),
		MeanTPOTMs:          sumTPOT / n,
		P50TPOTMs:           percentileFloat64(tpots, 0.50),
		P95TPOTMs:           percentileFloat64(tpots, 0.95),
		AggregateTokPerSec:  float64(totalGenTokens) / elapsedSec,
		RequestsPerSec:      float64(cfg.TotalRequests) / elapsedSec,
		MeanActiveBatchSize: st.MeanActiveBatchSize,
		MaxActiveBatchSize:  st.MaxActiveBatchSize,
		PrefixCacheHitRate:  st.PrefixCache.HitRate,
		PrefixCacheHits:     st.PrefixCache.Hits,
		PrefixCacheMisses:   st.PrefixCache.Misses,
		KVMemoryBytes:       st.PrefixCache.KVMemoryBytes,
	}, nil
}

func percentileFloat64(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(math.Ceil(p*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

// UnequalRequestSpec describes a request in an unequal concurrent workload with
// optional mid-flight cancellation or step fault injection.
type UnequalRequestSpec struct {
	ReqID             string  `json:"req_id"`
	PromptTokens      []int32 `json:"prompt_tokens"`
	MaxNewTokens      int     `json:"max_new_tokens"`
	CancelAfterTokens int     `json:"cancel_after_tokens"`
	InjectFault       bool    `json:"inject_fault"`
}

// UnequalConcurrencyReport summarizes the execution of RunUnequalConcurrencyLoop.
type UnequalConcurrencyReport struct {
	TotalRequests           int                `json:"total_requests"`
	CompletedRequests       int                `json:"completed_requests"`
	CancelledRequests       int                `json:"cancelled_requests"`
	FaultedRequests         int                `json:"faulted_requests"`
	GraphCaptures           int                `json:"graph_captures"`
	GraphReplays            int                `json:"graph_replays"`
	BucketTransitions       []string           `json:"bucket_transitions"`
	ObservedBuckets         map[string]int     `json:"observed_buckets"`
	OutputsByReqID          map[string][]int32 `json:"outputs_by_req_id"`
	StandaloneParityMatched bool               `json:"standalone_parity_matched"`
	LeakedPinnedPages       int                `json:"leaked_pinned_pages"`
	LeakedActiveSequences   int                `json:"leaked_active_sequences"`
	ExecutionMode           string             `json:"execution_mode"`
	Qualification           string             `json:"qualification"`
}

// DefaultUnequalRequestSpecs builds a standard unequal concurrent workload with
// shared and distinct prefixes, unequal prompt lengths (12, 36, 64, 96 tokens),
// unequal generation lengths (3, 8, 15, 24 tokens), mid-flight cancellation, and fault injection.
func DefaultUnequalRequestSpecs() []UnequalRequestSpec {
	sharedPrefix := make([]int32, 32)
	for i := range sharedPrefix {
		sharedPrefix[i] = int32(100 + i)
	}
	makePrompt := func(totalLen int, useShared bool, salt int) []int32 {
		out := make([]int32, totalLen)
		start := 0
		if useShared && totalLen >= len(sharedPrefix) {
			copy(out, sharedPrefix)
			start = len(sharedPrefix)
		}
		for i := start; i < totalLen; i++ {
			out[i] = int32(300 + salt*41 + i*7)
		}
		return out
	}

	return []UnequalRequestSpec{
		{
			ReqID:        "req-short-12p-3g",
			PromptTokens: makePrompt(12, false, 1),
			MaxNewTokens: 3,
		},
		{
			ReqID:        "req-med-36p-8g-shared",
			PromptTokens: makePrompt(36, true, 2),
			MaxNewTokens: 8,
		},
		{
			ReqID:        "req-long-64p-15g-shared",
			PromptTokens: makePrompt(64, true, 3),
			MaxNewTokens: 15,
		},
		{
			ReqID:        "req-xl-96p-24g-distinct",
			PromptTokens: makePrompt(96, false, 4),
			MaxNewTokens: 24,
		},
		{
			ReqID:             "req-cancel-36p-after4",
			PromptTokens:      makePrompt(36, true, 5),
			MaxNewTokens:      16,
			CancelAfterTokens: 4,
		},
		{
			ReqID:        "req-fault-24p",
			PromptTokens: makePrompt(24, false, 6),
			MaxNewTokens: 10,
			InjectFault:  true,
		},
	}
}

// RunUnequalConcurrencyLoop executes the full 3-layer policy search + live serving loop:
//  1. Layer 1 implementation search (NewImplementationSearchLayer -> SearchBucketWinners)
//  2. Layer 2 outer policy search (NewOuterPolicySearchEngine -> Search)
//  3. Layer 3 NewLivePolicyRuntime bound to NewBatchEngine (BindSelectedPolicy)
//  4. Dispatches all UnequalRequestSpec requests concurrently with unequal prompt/output lengths,
//     mid-flight cancellations, and faulted sequences
//  5. Verifies bit-identical generated tokens against standalone single-sequence execution,
//     records BucketTransitions and ObservedBuckets, and verifies zero leaked pages or active sequences.
func RunUnequalConcurrencyLoop(
	ctx context.Context,
	arch, device string,
	topo *Topology,
	specs []UnequalRequestSpec,
) (*UnequalConcurrencyReport, error) {
	if ctx == nil {
		ctx = context.Background()
	}
	if topo == nil {
		var err error
		topo, err = PresetTopology("small")
		if err != nil {
			return nil, fmt.Errorf("unequal concurrency loop preset topology: %w", err)
		}
	}
	if len(topo.Layers) == 0 && topo.NumLayers > 0 {
		topo.PopulateLayers()
	}
	if len(specs) == 0 {
		specs = DefaultUnequalRequestSpecs()
	}

	// 1. Layer 1 implementation search.
	cond := DefaultEquivalenceCondition()
	contract := DefaultNumericalContract()
	layer1, err := NewImplementationSearchLayer(topo, arch, device, 1, cond, contract)
	if err != nil {
		return nil, fmt.Errorf("unequal concurrency loop layer1 init: %w", err)
	}
	winners, _, err := layer1.SearchBucketWinners(AllBatchBuckets())
	if err != nil {
		return nil, fmt.Errorf("unequal concurrency loop layer1 search: %w", err)
	}

	// 2. Layer 2 outer policy search.
	outer := NewOuterPolicySearchEngine(topo, 1024, DefaultResourceBudget(), cond, contract)
	selectedPolicy, _, err := outer.Search(winners)
	if err != nil {
		return nil, fmt.Errorf("unequal concurrency loop layer2 search: %w", err)
	}

	// 3. Layer 3 LivePolicyRuntime bound to BatchEngine.
	engCfg := DefaultBatchEngineConfig(topo)
	engCfg.MaxBatchSize = len(specs)
	if engCfg.MaxBatchSize < 4 {
		engCfg.MaxBatchSize = 4
	}
	engCfg.PrefillChunkSize = 32
	engCfg.DefaultSpecDraftK = 0
	engCfg.CoalesceWindow = 25 * time.Millisecond
	engCfg.StepDelay = 250 * time.Microsecond

	engine, err := NewBatchEngine(engCfg)
	if err != nil {
		return nil, fmt.Errorf("unequal concurrency loop new batch engine: %w", err)
	}
	defer func() {
		if closeErr := engine.Close(); closeErr != nil {
			return
		}
	}()
	if err := engine.BindSelectedPolicy(selectedPolicy); err != nil {
		return nil, fmt.Errorf("unequal concurrency loop bind selected policy: %w", err)
	}

	// Pre-warm shared 2-page prefix if present in specs so concurrent requests exercise radix cache hits + pinning.
	for _, sp := range specs {
		if len(sp.PromptTokens) >= 2*engCfg.PageTokens && !sp.InjectFault {
			prefixSlice := sp.PromptTokens[:2*engCfg.PageTokens]
			warmState := BuildHybridKVState(topo, prefixSlice, engCfg.PageTokens)
			if _, err := engine.PrefixCache().InsertPrefix(prefixSlice, warmState); err != nil {
				return nil, fmt.Errorf("unequal concurrency loop warm prefix cache: %w", err)
			}
			break
		}
	}

	// 4. Dispatch all UnequalRequestSpec requests concurrently with synchronized start gate.
	type workerOutcome struct {
		spec      UnequalRequestSpec
		resp      *GenerateResponse
		err       error
		cancelled bool
		faulted   bool
	}
	outcomes := make([]workerOutcome, len(specs))
	var readyWG sync.WaitGroup
	var doneWG sync.WaitGroup
	startGate := make(chan struct{})

	for idx, spec := range specs {
		readyWG.Add(1)
		doneWG.Add(1)
		go func(i int, sp UnequalRequestSpec) {
			defer doneWG.Done()
			reqCtx, reqCancel := context.WithCancel(ctx)
			defer reqCancel()

			reqID := sp.ReqID
			if reqID == "" {
				reqID = fmt.Sprintf("unequal-req-%d", i)
			}
			maxNew := sp.MaxNewTokens
			if maxNew <= 0 {
				maxNew = 8
			}

			emitted := 0
			var onToken func(tok int32, piece string) error
			if sp.CancelAfterTokens > 0 {
				onToken = func(tok int32, piece string) error {
					emitted++
					if emitted >= sp.CancelAfterTokens {
						reqCancel()
						return context.Canceled
					}
					return nil
				}
			}

			readyWG.Done()
			<-startGate

			resp, submitErr := engine.Submit(reqCtx, GenerateRequest{
				ID:           reqID,
				RequestID:    reqID,
				PromptTokens: append([]int32(nil), sp.PromptTokens...),
				MaxNewTokens: maxNew,
				SpecDraftK:   0,
				InjectFault:  sp.InjectFault,
				OnToken:      onToken,
			})
			outcomes[i] = workerOutcome{
				spec:      sp,
				resp:      resp,
				err:       submitErr,
				cancelled: sp.CancelAfterTokens > 0 && errors.Is(submitErr, context.Canceled),
				faulted:   sp.InjectFault && errors.Is(submitErr, ErrLiveStepFaultInjected),
			}
		}(idx, spec)
	}

	readyWG.Wait()
	close(startGate)
	doneWG.Wait()

	execMode, qual := engine.effectiveModeAndQual()
	report := &UnequalConcurrencyReport{
		TotalRequests:   len(specs),
		ObservedBuckets: make(map[string]int),
		OutputsByReqID:  make(map[string][]int32),
		ExecutionMode:   execMode,
		Qualification:   qual,
	}

	for _, out := range outcomes {
		reqID := out.spec.ReqID
		switch {
		case out.spec.InjectFault:
			if !out.faulted {
				return nil, fmt.Errorf("request %s expected fault error %v, got %v", reqID, ErrLiveStepFaultInjected, out.err)
			}
			report.FaultedRequests++
		case out.spec.CancelAfterTokens > 0:
			if !out.cancelled {
				return nil, fmt.Errorf("request %s expected cancellation error, got %v", reqID, out.err)
			}
			report.CancelledRequests++
		default:
			if out.err != nil {
				return nil, fmt.Errorf("request %s failed unexpectedly: %w", reqID, out.err)
			}
			if out.resp == nil || len(out.resp.GeneratedTokens) != out.spec.MaxNewTokens {
				gotLen := 0
				if out.resp != nil {
					gotLen = len(out.resp.GeneratedTokens)
				}
				return nil, fmt.Errorf("request %s generated %d tokens, want %d", reqID, gotLen, out.spec.MaxNewTokens)
			}
			report.CompletedRequests++
			report.OutputsByReqID[reqID] = append([]int32(nil), out.resp.GeneratedTokens...)
		}
	}

	// 5. Verify standalone single-sequence parity for every completed request.
	standaloneCfg := DefaultBatchEngineConfig(topo)
	standaloneCfg.MaxBatchSize = 1
	standaloneCfg.PrefillChunkSize = 32
	standaloneCfg.DefaultSpecDraftK = 0
	standaloneCfg.CoalesceWindow = 100 * time.Microsecond
	standaloneCfg.StepDelay = 50 * time.Microsecond

	standaloneEngine, err := NewBatchEngine(standaloneCfg)
	if err != nil {
		return nil, fmt.Errorf("unequal concurrency loop standalone engine: %w", err)
	}
	defer func() {
		if closeErr := standaloneEngine.Close(); closeErr != nil {
			return
		}
	}()
	if err := standaloneEngine.BindSelectedPolicy(selectedPolicy); err != nil {
		return nil, fmt.Errorf("unequal concurrency loop bind standalone policy: %w", err)
	}
	for _, sp := range specs {
		if len(sp.PromptTokens) >= 2*standaloneCfg.PageTokens && !sp.InjectFault {
			prefixSlice := sp.PromptTokens[:2*standaloneCfg.PageTokens]
			warmState := BuildHybridKVState(topo, prefixSlice, standaloneCfg.PageTokens)
			if _, err := standaloneEngine.PrefixCache().InsertPrefix(prefixSlice, warmState); err != nil {
				return nil, fmt.Errorf("unequal concurrency loop warm standalone prefix cache: %w", err)
			}
			break
		}
	}

	allMatched := report.CompletedRequests > 0
	for _, spec := range specs {
		if spec.InjectFault || spec.CancelAfterTokens > 0 {
			continue
		}
		concurrentOut, ok := report.OutputsByReqID[spec.ReqID]
		if !ok {
			allMatched = false
			break
		}
		singleResp, err := standaloneEngine.Submit(ctx, GenerateRequest{
			ID:           spec.ReqID + "-standalone",
			RequestID:    spec.ReqID + "-standalone",
			PromptTokens: append([]int32(nil), spec.PromptTokens...),
			MaxNewTokens: spec.MaxNewTokens,
			SpecDraftK:   0,
		})
		if err != nil {
			return nil, fmt.Errorf("standalone verification for %s failed: %w", spec.ReqID, err)
		}
		if !equalInt32Slice(concurrentOut, singleResp.GeneratedTokens) {
			allMatched = false
			break
		}
	}
	report.StandaloneParityMatched = allMatched

	st := engine.Stats()
	leakedPinned := st.PrefixCache.PinnedPages
	leakedSeqs := 0
	if rt := engine.currentPolicyRuntime(); rt != nil {
		if rt.GraphPool != nil {
			tot := rt.GraphPool.TotalStats()
			report.GraphCaptures = tot.Captures
			report.GraphReplays = tot.Replays
		}
		rt.mu.Lock()
		for k, v := range rt.ObservedBuckets {
			report.ObservedBuckets[k] = v
		}
		report.BucketTransitions = append([]string(nil), rt.BucketTransitions...)
		if rt.PagedKV != nil {
			if rt.PagedKV.Pool != nil {
				leakedPinned += rt.PagedKV.Pool.UsedPages()
			}
			leakedSeqs += len(rt.PagedKV.Sequences)
		}
		rt.mu.Unlock()
		leakedSeqs += rt.ActiveSequenceCount()
	}
	report.LeakedPinnedPages = leakedPinned
	report.LeakedActiveSequences = leakedSeqs

	return report, nil
}

func runServeCmd(args []string, stdout, stderr io.Writer) error {
	fs := flag.NewFlagSet("serve", flag.ContinueOnError)
	fs.SetOutput(stderr)

	preset := fs.String("preset", "small", "structural topology preset (small, medium, extended)")
	configPath := fs.String("config", "", "path to topology JSON or model config.json; with -checkpoint it replaces the checkpoint's config.json")
	checkpointDir := fs.String("checkpoint", "", "path to real model checkpoint directory for GPU serving")
	modelDir := fs.String("model", "", "alias for -checkpoint")
	maxSeqLen := fs.Int("max-seq-len", 2048, "maximum sequence length for GPU KV cache slots")
	addr := fs.String("addr", "127.0.0.1:8080", "HTTP listen address")
	bench := fs.Bool("bench", false, "run self-contained concurrency benchmark and exit")
	concurrency := fs.Int("concurrency", 4, "number of concurrent request workers in -bench mode")
	requests := fs.Int("requests", 16, "total requests to execute in -bench mode")
	promptTokens := fs.Int("prompt-tokens", 64, "prompt token length per request in -bench mode")
	maxTokens := fs.Int("max-tokens", 16, "generated tokens per request in -bench mode")
	sharedPrefix := fs.Float64("shared-prefix", 0.75, "shared prefix fraction [0..1] in -bench mode")
	maxBatch := fs.Int("max-batch", 8, "maximum continuous batch size")
	specDraftK := fs.Int("draft-tokens", 3, "speculative draft verify tokens per step")
	jsonOut := fs.Bool("json", false, "emit benchmark report as JSON")

	if err := fs.Parse(args); err != nil {
		return err
	}

	ckptDir := strings.TrimSpace(*checkpointDir)
	if ckptDir == "" {
		ckptDir = strings.TrimSpace(*modelDir)
	}
	var topo *Topology
	var err error
	if ckptDir != "" {
		topo, err = LoadCheckpointTopology(ckptDir, *configPath)
	} else {
		topo, err = ResolveTopology(*configPath, *preset)
	}
	if err != nil {
		return err
	}

	if *bench {
		rep, err := RunConcurrencyBenchmark(context.Background(), ConcurrencyBenchConfig{
			Topology:          topo,
			Concurrency:       *concurrency,
			TotalRequests:     *requests,
			PromptTokens:      *promptTokens,
			SharedPrefixRatio: *sharedPrefix,
			MaxNewTokens:      *maxTokens,
			MaxBatchSize:      *maxBatch,
			SpecDraftK:        *specDraftK,
		})
		if err != nil {
			return err
		}
		if *jsonOut {
			enc := json.NewEncoder(stdout)
			enc.SetIndent("", "  ")
			return enc.Encode(rep)
		}
		_, err = fmt.Fprintf(stdout,
			"=== Continuous-Batching & Radix Prefix Cache Benchmark ===\n"+
				"Concurrency: %d | Requests: %d | Prompt: %d toks | Output: %d toks | SharedPrefix: %.0f%%\n"+
				"TTFT (ms):   mean=%6.2f | p50=%6.2f | p95=%6.2f\n"+
				"TPOT (ms):   mean=%6.2f | p50=%6.2f | p95=%6.2f\n"+
				"Throughput:  %8.1f tok/s (%6.2f req/s)\n"+
				"Batching:    mean_active_batch=%.2f | max_active_batch=%d\n"+
				"PrefixCache: hit_rate=%.1f%% (hits=%d, misses=%d) | kv_mem=%d bytes\n",
			rep.Concurrency, rep.TotalRequests, rep.PromptTokens, rep.MaxNewTokens, rep.SharedPrefixRatio*100.0,
			rep.MeanTTFTMs, rep.P50TTFTMs, rep.P95TTFTMs,
			rep.MeanTPOTMs, rep.P50TPOTMs, rep.P95TPOTMs,
			rep.AggregateTokPerSec, rep.RequestsPerSec,
			rep.MeanActiveBatchSize, rep.MaxActiveBatchSize,
			rep.PrefixCacheHitRate*100.0, rep.PrefixCacheHits, rep.PrefixCacheMisses, rep.KVMemoryBytes,
		)
		return err
	}

	engCfg := DefaultBatchEngineConfig(topo)
	engCfg.CheckpointDir = ckptDir
	if ckptDir != "" {
		engCfg.CheckpointTopology = topo
	}
	engCfg.MaxSeqLen = *maxSeqLen
	engCfg.MaxBatchSize = *maxBatch
	if ckptDir != "" && !hasFlag(args, "-max-batch") && !hasFlag(args, "--max-batch") {
		engCfg.MaxBatchSize = serveDecodeRows
	}
	engCfg.DefaultSpecDraftK = *specDraftK
	if ckptDir != "" && !hasFlag(args, "-draft-tokens") && !hasFlag(args, "--draft-tokens") {
		engCfg.DefaultSpecDraftK = 0
	}
	engine, err := NewBatchEngine(engCfg)
	if err != nil {
		return err
	}
	defer func() {
		if closeErr := engine.Close(); closeErr != nil {
			return
		}
	}()

	ln, err := net.Listen("tcp", *addr)
	if err != nil {
		return fmt.Errorf("listen %s: %w", *addr, err)
	}
	if _, err := fmt.Fprintf(stdout, "mk serve listening on http://%s (max_batch=%d)\n", ln.Addr().String(), engCfg.MaxBatchSize); err != nil {
		return err
	}
	srv := &http.Server{
		Handler:           NewServer(engine),
		ReadHeaderTimeout: 10 * time.Second,
	}
	return srv.Serve(ln)
}

// recordParity records the outcome of a parity check against the bound
// device step's current weights and candidate.
func (e *BatchEngine) recordParity(passed bool) {
	e.mu.Lock()
	if e.serveStep == nil {
		e.mu.Unlock()
		return
	}
	e.parityVerified = passed
	step := e.serveStep
	rt := e.policyRuntime
	if rt == nil {
		rt = e.PolicyRuntime
	}
	e.mu.Unlock()
	if rt != nil {
		rt.SetRealCheckpointStatus(true, passed && !step.WeightsCorrupted())
	}
}
