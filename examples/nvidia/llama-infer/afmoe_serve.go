package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"slices"
	"sort"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/lm/speculative"
	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

const (
	// afmoeServeSlidingWindow is the AFMoE sliding attention ring window length
	// used by the radix prefix cache.
	afmoeServeSlidingWindow = 2048

	// AfmoeDefaultMaxBatchSize is the continuous batching ceiling (1..16).
	AfmoeDefaultMaxBatchSize = 16

	// AfmoeDefaultTargetBatchSize is the default concurrency coalescing target
	// for 4-stream concurrent serving benchmarks.
	AfmoeDefaultTargetBatchSize = 4
)

// AfmoeKVSnapshot stores an immutable prefix KV state for AFMoE's hybrid
// 3:1 sliding_attention + full_attention architecture plus the final
// pre-norm hidden tap used by speculative MTP heads.
type AfmoeKVSnapshot struct {
	Tokens            []int
	PrefixHash        uint64
	SlidingWindow     int
	FullAttentionK    [][]float32 // [numFullLayers][seqLen * kvDim]
	FullAttentionV    [][]float32 // [numFullLayers][seqLen * kvDim]
	SlidingRingK      [][]float32 // [numSlidingLayers][min(seqLen, SlidingWindow) * kvDim]
	SlidingRingV      [][]float32 // [numSlidingLayers][min(seqLen, SlidingWindow) * kvDim]
	LastPreNormHidden []float32   // [hiddenSize]
	LastNextToken     int         // greedy token predicted at len(Tokens)-1
}

// Clone returns a deep copy of the snapshot so callers cannot mutate cached
// radix tree entries.
func (s *AfmoeKVSnapshot) Clone() *AfmoeKVSnapshot {
	if s == nil {
		return nil
	}
	clone2D := func(src [][]float32) [][]float32 {
		if src == nil {
			return nil
		}
		out := make([][]float32, len(src))
		for i := range src {
			out[i] = slices.Clone(src[i])
		}
		return out
	}
	return &AfmoeKVSnapshot{
		Tokens:            slices.Clone(s.Tokens),
		PrefixHash:        s.PrefixHash,
		SlidingWindow:     s.SlidingWindow,
		FullAttentionK:    clone2D(s.FullAttentionK),
		FullAttentionV:    clone2D(s.FullAttentionV),
		SlidingRingK:      clone2D(s.SlidingRingK),
		SlidingRingV:      clone2D(s.SlidingRingV),
		LastPreNormHidden: slices.Clone(s.LastPreNormHidden),
		LastNextToken:     s.LastNextToken,
	}
}

// AfmoeSequenceState holds the per-request KV cache and hidden state across
// continuous batching prefill, decode, and speculative verification steps.
type AfmoeSequenceState struct {
	SeqID             string
	Tokens            []int
	CachedTokens      int
	SlidingWindow     int
	FullAttentionK    [][]float32
	FullAttentionV    [][]float32
	SlidingRingK      [][]float32
	SlidingRingV      [][]float32
	LastPreNormHidden []float32
	LastNextToken     int
}

// Clone returns a deep copy of the sequence state.
func (s *AfmoeSequenceState) Clone() *AfmoeSequenceState {
	if s == nil {
		return nil
	}
	snap := (&AfmoeKVSnapshot{
		Tokens:            s.Tokens,
		SlidingWindow:     s.SlidingWindow,
		FullAttentionK:    s.FullAttentionK,
		FullAttentionV:    s.FullAttentionV,
		SlidingRingK:      s.SlidingRingK,
		SlidingRingV:      s.SlidingRingV,
		LastPreNormHidden: s.LastPreNormHidden,
		LastNextToken:     s.LastNextToken,
	}).Clone()
	return &AfmoeSequenceState{
		SeqID:             s.SeqID,
		Tokens:            snap.Tokens,
		CachedTokens:      s.CachedTokens,
		SlidingWindow:     snap.SlidingWindow,
		FullAttentionK:    snap.FullAttentionK,
		FullAttentionV:    snap.FullAttentionV,
		SlidingRingK:      snap.SlidingRingK,
		SlidingRingV:      snap.SlidingRingV,
		LastPreNormHidden: snap.LastPreNormHidden,
		LastNextToken:     snap.LastNextToken,
	}
}

// Snapshot exports an immutable AfmoeKVSnapshot for prefix caching.
func (s *AfmoeSequenceState) Snapshot() *AfmoeKVSnapshot {
	if s == nil {
		return nil
	}
	window := s.SlidingWindow
	if window <= 0 {
		window = afmoeServeSlidingWindow
	}
	cp := s.Clone()
	return &AfmoeKVSnapshot{
		Tokens:            cp.Tokens,
		PrefixHash:        afmoeHashTokenPrefix(cp.Tokens),
		SlidingWindow:     window,
		FullAttentionK:    cp.FullAttentionK,
		FullAttentionV:    cp.FullAttentionV,
		SlidingRingK:      cp.SlidingRingK,
		SlidingRingV:      cp.SlidingRingV,
		LastPreNormHidden: cp.LastPreNormHidden,
		LastNextToken:     cp.LastNextToken,
	}
}

func afmoeHashTokenPrefix(tokens []int) uint64 {
	const (
		offset64 = 14695981039346656037
		prime64  = 1099511628211
	)
	var h uint64 = offset64
	var buf [8]byte
	for _, tok := range tokens {
		binary.LittleEndian.PutUint64(buf[:], uint64(int64(tok)))
		for _, b := range buf {
			h ^= uint64(b)
			h *= prime64
		}
	}
	return h
}

// AfmoeRadixPrefixStats summarizes prefix cache performance.
type AfmoeRadixPrefixStats struct {
	Lookups           int64
	Hits              int64
	Misses            int64
	CachedTokensSaved int64
	Entries           int
	Evictions         int64
}

type afmoeRadixNode struct {
	edge       []int
	children   map[int]*afmoeRadixNode
	snapshot   *AfmoeKVSnapshot
	lastAccess uint64
}

// AfmoeRadixPrefixCache is a thread-safe radix tree over token ID sequences
// storing immutable KV snapshots (full-attention prefix KV + sliding-window
// ring tail of up to SlidingWindow=2048 tokens + last pre-norm hidden tap)
// with LRU eviction.
type AfmoeRadixPrefixCache struct {
	mu            sync.RWMutex
	root          *afmoeRadixNode
	maxEntries    int
	slidingWindow int
	clock         uint64
	entries       int
	lookups       int64
	hits          int64
	misses        int64
	tokensSaved   int64
	evictions     int64
}

// NewAfmoeRadixPrefixCache constructs a radix prefix cache with the given
// capacity and sliding attention window size.
func NewAfmoeRadixPrefixCache(maxEntries, slidingWindow int) *AfmoeRadixPrefixCache {
	if maxEntries <= 0 {
		maxEntries = 64
	}
	if slidingWindow <= 0 {
		slidingWindow = afmoeServeSlidingWindow
	}
	return &AfmoeRadixPrefixCache{
		root: &afmoeRadixNode{
			children: make(map[int]*afmoeRadixNode),
		},
		maxEntries:    maxEntries,
		slidingWindow: slidingWindow,
	}
}

// MatchPrefix finds the longest cached prefix of tokens in the radix tree.
// It returns a cloned AfmoeKVSnapshot and the number of matched prefix tokens.
func (c *AfmoeRadixPrefixCache) MatchPrefix(tokens []int) (*AfmoeKVSnapshot, int) {
	if c == nil || len(tokens) == 0 {
		return nil, 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	c.lookups++
	node := c.root
	pos := 0
	var bestNode *afmoeRadixNode
	bestLen := 0

	for pos < len(tokens) {
		next, ok := node.children[tokens[pos]]
		if !ok {
			break
		}
		edge := next.edge
		common := 0
		maxCommon := min(len(edge), len(tokens)-pos)
		for common < maxCommon && edge[common] == tokens[pos+common] {
			common++
		}
		if common < len(edge) {
			break
		}
		pos += common
		node = next
		if node.snapshot != nil {
			bestNode = node
			bestLen = pos
		}
	}

	if bestNode == nil || bestLen == 0 {
		c.misses++
		return nil, 0
	}
	c.clock++
	bestNode.lastAccess = c.clock
	c.hits++
	c.tokensSaved += int64(bestLen)
	return bestNode.snapshot.Clone(), bestLen
}

// InsertPrefix inserts an immutable copy of snap under tokens into the radix
// tree, trimming sliding_attention KV rows to the configured SlidingWindow
// tail and evicting the least-recently-used snapshot if capacity is exceeded.
func (c *AfmoeRadixPrefixCache) InsertPrefix(tokens []int, snap *AfmoeKVSnapshot) error {
	if c == nil {
		return errors.New("afmoe prefix cache: nil cache")
	}
	if len(tokens) == 0 || snap == nil {
		return errors.New("afmoe prefix cache: empty tokens or nil snapshot")
	}
	c.mu.Lock()
	defer c.mu.Unlock()

	stored := snap.Clone()
	stored.Tokens = slices.Clone(tokens)
	stored.PrefixHash = afmoeHashTokenPrefix(tokens)
	if stored.SlidingWindow <= 0 {
		stored.SlidingWindow = c.slidingWindow
	}
	if len(stored.SlidingRingK) > 0 && len(stored.SlidingRingK[0]) > 0 {
		kvDim := len(stored.SlidingRingK[0]) / max(1, len(tokens))
		if kvDim > 0 && len(tokens) > stored.SlidingWindow {
			keep := stored.SlidingWindow * kvDim
			for i := range stored.SlidingRingK {
				if len(stored.SlidingRingK[i]) > keep {
					stored.SlidingRingK[i] = slices.Clone(stored.SlidingRingK[i][len(stored.SlidingRingK[i])-keep:])
				}
				if i < len(stored.SlidingRingV) && len(stored.SlidingRingV[i]) > keep {
					stored.SlidingRingV[i] = slices.Clone(stored.SlidingRingV[i][len(stored.SlidingRingV[i])-keep:])
				}
			}
		}
	}

	node := c.root
	pos := 0
	for pos < len(tokens) {
		first := tokens[pos]
		child, ok := node.children[first]
		if !ok {
			leaf := &afmoeRadixNode{
				edge:     slices.Clone(tokens[pos:]),
				children: make(map[int]*afmoeRadixNode),
			}
			node.children[first] = leaf
			node = leaf
			break
		}
		common := 0
		maxCommon := min(len(child.edge), len(tokens)-pos)
		for common < maxCommon && child.edge[common] == tokens[pos+common] {
			common++
		}
		if common == len(child.edge) {
			pos += common
			node = child
			continue
		}
		// Split child at common prefix.
		split := &afmoeRadixNode{
			edge:     slices.Clone(child.edge[:common]),
			children: make(map[int]*afmoeRadixNode),
		}
		child.edge = slices.Clone(child.edge[common:])
		split.children[child.edge[0]] = child
		node.children[first] = split
		pos += common
		if pos == len(tokens) {
			node = split
			break
		}
		leaf := &afmoeRadixNode{
			edge:     slices.Clone(tokens[pos:]),
			children: make(map[int]*afmoeRadixNode),
		}
		split.children[leaf.edge[0]] = leaf
		node = leaf
		break
	}

	c.clock++
	if node.snapshot == nil {
		c.entries++
	}
	node.snapshot = stored
	node.lastAccess = c.clock

	for c.entries > c.maxEntries {
		if !c.evictLRU() {
			break
		}
	}
	return nil
}

func (c *AfmoeRadixPrefixCache) evictLRU() bool {
	var oldest *afmoeRadixNode
	var visit func(n *afmoeRadixNode)
	visit = func(n *afmoeRadixNode) {
		if n == nil {
			return
		}
		if n != c.root && n.snapshot != nil {
			if oldest == nil || n.lastAccess < oldest.lastAccess {
				oldest = n
			}
		}
		for _, ch := range n.children {
			visit(ch)
		}
	}
	visit(c.root)
	if oldest == nil {
		return false
	}
	oldest.snapshot = nil
	c.entries--
	c.evictions++
	return true
}

// Stats returns a snapshot of prefix cache hit/miss and eviction counters.
func (c *AfmoeRadixPrefixCache) Stats() AfmoeRadixPrefixStats {
	if c == nil {
		return AfmoeRadixPrefixStats{}
	}
	c.mu.RLock()
	defer c.mu.RUnlock()
	return AfmoeRadixPrefixStats{
		Lookups:           c.lookups,
		Hits:              c.hits,
		Misses:            c.misses,
		CachedTokensSaved: c.tokensSaved,
		Entries:           c.entries,
		Evictions:         c.evictions,
	}
}

// AfmoePrefillBatchItem describes one sequence in a batched prefill call.
type AfmoePrefillBatchItem struct {
	SeqID        string
	PromptTokens []int
	PrefixSnap   *AfmoeKVSnapshot
}

// AfmoeSpecVerifyItem describes one sequence in a batched speculative
// verification step (feeding NextToken followed by DraftTokens).
type AfmoeSpecVerifyItem struct {
	State       *AfmoeSequenceState
	NextToken   int
	DraftTokens []int
	MaxSeq      int
	Budget      int
}

// AfmoeSpecVerifyResult reports the accepted tokens and updated state for one
// sequence in a batched speculative verification step.
type AfmoeSpecVerifyResult struct {
	EmittedTokens []int
	NewNextToken  int
	NewPos        int
}

// AfmoeBatchEngineStats tracks token-batched execution and weight stream
// amortization across concurrent requests.
type AfmoeBatchEngineStats struct {
	PrefillBatches    int64
	PrefillTokens     int64
	DecodeBatches     int64
	DecodeTokens      int64
	VerifyBatches     int64
	VerifyTokens      int64
	MaxObservedBatch  int64
	Batch4DecodeSteps int64
	WeightStreams     int64
	WeightReadsSaved  int64
	ActiveBatchSize   int64
}

// AfmoeBatchEngine executes token-batched prefill, decode, and speculative
// verification across B = 1..16 concurrent sequences so model weights are
// streamed once per step across all active sequences.
type AfmoeBatchEngine interface {
	MaxBatchSize() int
	BatchPrefill(ctx context.Context, items []AfmoePrefillBatchItem) ([]*AfmoeSequenceState, []int, error)
	BatchDecodeStep(ctx context.Context, states []*AfmoeSequenceState, tokens []int) ([]int, error)
	BatchVerifySpecStep(ctx context.Context, items []AfmoeSpecVerifyItem) ([]AfmoeSpecVerifyResult, error)
	Stats() AfmoeBatchEngineStats
}

// AfmoeModelBatchEngine implements AfmoeBatchEngine using token-batched
// BF16 linear projections, sigmoid top-k MoE expert bucketing, and 3:1
// sliding/full grouped-query attention across M = sum_b len(req_b) tokens per
// step. When a GPU *afmoeDecoder is attached, token-batched linear and MoE
// kernels run on the device; otherwise deterministic BF16 token-batched host
// kernels execute with identical batching semantics.
type AfmoeModelBatchEngine struct {
	mu            sync.Mutex
	maxBatchSize  int
	vocabSize     int
	hiddenSize    int
	numLayers     int
	numFullLayers int
	numSlideLayer int
	kvDim         int
	slidingWindow int

	// Deterministic BF16 model weights for host token-batched execution when
	// no GPU decoder is attached.
	embedWeight []float32 // [vocabSize * hiddenSize]
	layerProj   []float32 // [numLayers * hiddenSize * hiddenSize]
	layerGate   []float32 // [numLayers * numExperts * hiddenSize]
	layerExpert []float32 // [numLayers * numExperts * hiddenSize]
	normWeight  []float32 // [hiddenSize]
	lmHead      []float32 // [vocabSize * hiddenSize]
	numExperts  int
	topK        int

	// Optional GPU decoder for hardware token-batched execution.
	gpuDecoder   *afmoeDecoder
	pagedSession *afmoePagedBatchDecodeSession

	prefillBatches    int64
	prefillTokens     int64
	decodeBatches     int64
	decodeTokens      int64
	verifyBatches     int64
	verifyTokens      int64
	maxObservedBatch  int64
	batch4DecodeSteps int64
	weightStreams     int64
	weightReadsSaved  int64
	activeBatchSize   int64
}

// NewAfmoeModelBatchEngine creates a token-batched AFMoE engine supporting up
// to maxBatchSize (default 16, optimized for B=4 concurrent serving).
func NewAfmoeModelBatchEngine(maxBatchSize, vocabSize, hiddenSize int) *AfmoeModelBatchEngine {
	if maxBatchSize <= 0 {
		maxBatchSize = AfmoeDefaultMaxBatchSize
	}
	if vocabSize <= 0 {
		vocabSize = 256
	}
	if hiddenSize <= 0 {
		hiddenSize = 32
	}
	const (
		numLayers     = 8
		numFullLayers = 2
		numSlideLayer = 6
		numExperts    = 16
		topK          = 4
	)
	kvDim := max(8, hiddenSize/2)
	eng := &AfmoeModelBatchEngine{
		maxBatchSize:  maxBatchSize,
		vocabSize:     vocabSize,
		hiddenSize:    hiddenSize,
		numLayers:     numLayers,
		numFullLayers: numFullLayers,
		numSlideLayer: numSlideLayer,
		kvDim:         kvDim,
		slidingWindow: afmoeServeSlidingWindow,
		numExperts:    numExperts,
		topK:          topK,
		embedWeight:   make([]float32, vocabSize*hiddenSize),
		layerProj:     make([]float32, numLayers*hiddenSize*hiddenSize),
		layerGate:     make([]float32, numLayers*numExperts*hiddenSize),
		layerExpert:   make([]float32, numLayers*numExperts*hiddenSize),
		normWeight:    make([]float32, hiddenSize),
		lmHead:        make([]float32, vocabSize*hiddenSize),
	}
	for i := range eng.embedWeight {
		v := float32(math.Sin(float64(i*17+3)*0.03125)) * 0.5
		eng.embedWeight[i] = afmoeBF16(v)
	}
	for i := range eng.layerProj {
		v := float32(math.Cos(float64(i*13+7)*0.015625)) * (1.0 / float32(hiddenSize))
		eng.layerProj[i] = afmoeBF16(v)
	}
	for i := range eng.layerGate {
		v := float32(math.Sin(float64(i*11+5)*0.025)) * 0.25
		eng.layerGate[i] = afmoeBF16(v)
	}
	for i := range eng.layerExpert {
		v := float32(math.Cos(float64(i*19+11)*0.02)) * 0.25
		eng.layerExpert[i] = afmoeBF16(v)
	}
	for i := range eng.normWeight {
		eng.normWeight[i] = afmoeBF16(1.0 + 0.05*float32(i%5))
	}
	for v := 0; v < vocabSize; v++ {
		for h := 0; h < hiddenSize; h++ {
			val := float32(math.Sin(float64((v+1)*(h+3))*0.07)) * 0.5
			eng.lmHead[v*hiddenSize+h] = afmoeBF16(val)
		}
	}
	return eng
}

// AttachGPUDecoder attaches an initialized *afmoeDecoder so token-batched
// prefill/decode/verify steps use the device's token-batched kernels.
func (e *AfmoeModelBatchEngine) AttachGPUDecoder(dec *afmoeDecoder) {
	if e == nil {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.gpuDecoder = dec
	if dec != nil && dec.cfg != nil {
		e.vocabSize = dec.cfg.VocabSize
		e.hiddenSize = dec.cfg.HiddenSize
		e.slidingWindow = dec.cfg.SlidingWindow
	}
}

// AttachPagedSession attaches a *afmoePagedBatchDecodeSession backed by
// *cudakv.PagedCache and captured CUDA graph buckets for B in {1,2,4,8,16,32}
// so BatchPrefill and BatchDecodeStep execute full-model paged FlashDecoding.
func (e *AfmoeModelBatchEngine) AttachPagedSession(sess *afmoePagedBatchDecodeSession) {
	if e == nil {
		return
	}
	e.mu.Lock()
	defer e.mu.Unlock()
	e.pagedSession = sess
	if sess != nil && sess.dec != nil {
		e.gpuDecoder = sess.dec
		if sess.dec.cfg != nil {
			e.vocabSize = sess.dec.cfg.VocabSize
			e.hiddenSize = sess.dec.cfg.HiddenSize
			e.slidingWindow = sess.dec.cfg.SlidingWindow
		}
	}
}

// MaxBatchSize returns the maximum supported concurrent batch size.
func (e *AfmoeModelBatchEngine) MaxBatchSize() int {
	if e == nil || e.maxBatchSize <= 0 {
		return AfmoeDefaultMaxBatchSize
	}
	return e.maxBatchSize
}

func (e *AfmoeModelBatchEngine) recordBatchMetrics(batchSize, totalTokens int, kind string) {
	if batchSize <= 0 {
		return
	}
	atomic.StoreInt64(&e.activeBatchSize, int64(batchSize))
	for {
		prev := atomic.AddInt64(&e.maxObservedBatch, 0)
		if int64(batchSize) <= prev || atomic.CompareAndSwapInt64(&e.maxObservedBatch, prev, int64(batchSize)) {
			break
		}
	}
	atomic.AddInt64(&e.weightStreams, 1)
	if batchSize > 1 {
		atomic.AddInt64(&e.weightReadsSaved, int64(batchSize-1))
	}
	switch kind {
	case "prefill":
		atomic.AddInt64(&e.prefillBatches, 1)
		atomic.AddInt64(&e.prefillTokens, int64(totalTokens))
	case "decode":
		atomic.AddInt64(&e.decodeBatches, 1)
		atomic.AddInt64(&e.decodeTokens, int64(totalTokens))
		if batchSize >= AfmoeDefaultTargetBatchSize {
			atomic.AddInt64(&e.batch4DecodeSteps, 1)
		}
	case "verify":
		atomic.AddInt64(&e.verifyBatches, 1)
		atomic.AddInt64(&e.verifyTokens, int64(totalTokens))
	}
}

// Stats returns the current batch execution and weight reuse counters.
func (e *AfmoeModelBatchEngine) Stats() AfmoeBatchEngineStats {
	if e == nil {
		return AfmoeBatchEngineStats{}
	}
	return AfmoeBatchEngineStats{
		PrefillBatches:    atomic.AddInt64(&e.prefillBatches, 0),
		PrefillTokens:     atomic.AddInt64(&e.prefillTokens, 0),
		DecodeBatches:     atomic.AddInt64(&e.decodeBatches, 0),
		DecodeTokens:      atomic.AddInt64(&e.decodeTokens, 0),
		VerifyBatches:     atomic.AddInt64(&e.verifyBatches, 0),
		VerifyTokens:      atomic.AddInt64(&e.verifyTokens, 0),
		MaxObservedBatch:  atomic.AddInt64(&e.maxObservedBatch, 0),
		Batch4DecodeSteps: atomic.AddInt64(&e.batch4DecodeSteps, 0),
		WeightStreams:     atomic.AddInt64(&e.weightStreams, 0),
		WeightReadsSaved:  atomic.AddInt64(&e.weightReadsSaved, 0),
		ActiveBatchSize:   atomic.AddInt64(&e.activeBatchSize, 0),
	}
}

func (e *AfmoeModelBatchEngine) initEmptySequenceState(seqID string) *AfmoeSequenceState {
	fullK := make([][]float32, e.numFullLayers)
	fullV := make([][]float32, e.numFullLayers)
	slideK := make([][]float32, e.numSlideLayer)
	slideV := make([][]float32, e.numSlideLayer)
	return &AfmoeSequenceState{
		SeqID:             seqID,
		SlidingWindow:     e.slidingWindow,
		FullAttentionK:    fullK,
		FullAttentionV:    fullV,
		SlidingRingK:      slideK,
		SlidingRingV:      slideV,
		LastPreNormHidden: make([]float32, e.hiddenSize),
	}
}

func (e *AfmoeModelBatchEngine) restoreSequenceFromSnapshot(seqID string, snap *AfmoeKVSnapshot) *AfmoeSequenceState {
	if snap == nil {
		return e.initEmptySequenceState(seqID)
	}
	cp := snap.Clone()
	return &AfmoeSequenceState{
		SeqID:             seqID,
		Tokens:            cp.Tokens,
		CachedTokens:      len(cp.Tokens),
		SlidingWindow:     cp.SlidingWindow,
		FullAttentionK:    cp.FullAttentionK,
		FullAttentionV:    cp.FullAttentionV,
		SlidingRingK:      cp.SlidingRingK,
		SlidingRingV:      cp.SlidingRingV,
		LastPreNormHidden: cp.LastPreNormHidden,
		LastNextToken:     cp.LastNextToken,
	}
}

type afmoeBatchedTokenSlot struct {
	seqIdx  int
	tokenID int
	pos     int
	sample  bool
}

// runBatchedTokens executes a single flattened token batch of length
// M = sum_b len(req_b) across all layers so that each layer's projection and
// MoE expert weights are streamed once for all M tokens in the batch.
// Because every token slot uses its own sequence KV state and position pos,
// the output for each sequence is bit-identical regardless of batch size B.
func (e *AfmoeModelBatchEngine) runBatchedTokens(states []*AfmoeSequenceState, slots []afmoeBatchedTokenSlot) ([]int, error) {
	m := len(slots)
	if m == 0 {
		return nil, nil
	}
	h := e.hiddenSize
	kvDim := e.kvDim

	// 1. Batched embedding lookup + muP sqrt(h) scaling across all M tokens.
	xBatch := make([]float32, m*h)
	for t, slot := range slots {
		tok := slot.tokenID
		if tok < 0 || tok >= e.vocabSize {
			tok = ((tok % e.vocabSize) + e.vocabSize) % e.vocabSize
		}
		embRow := e.embedWeight[tok*h : (tok+1)*h]
		scaled, err := afmoeScaleEmbedding(embRow, h)
		if err != nil {
			return nil, err
		}
		copy(xBatch[t*h:(t+1)*h], scaled)
	}

	// 2. Layer-by-layer token-batched execution (weights read once per layer for all M tokens).
	fullIdx := 0
	slideIdx := 0
	for layer := 0; layer < e.numLayers; layer++ {
		isFull := (layer+1)%4 == 0
		wProj := e.layerProj[layer*h*h : (layer+1)*h*h]
		wGate := e.layerGate[layer*e.numExperts*h : (layer+1)*e.numExperts*h]
		wExp := e.layerExpert[layer*e.numExperts*h : (layer+1)*e.numExperts*h]

		// Batched linear projection across all M tokens sharing wProj.
		projBatch := make([]float32, m*h)
		for row := 0; row < h; row++ {
			wRow := wProj[row*h : (row+1)*h]
			for t := 0; t < m; t++ {
				inRow := xBatch[t*h : (t+1)*h]
				var acc float32
				for col := 0; col < h; col++ {
					acc += wRow[col] * inRow[col]
				}
				projBatch[t*h+row] = afmoeBF16(acc)
			}
		}

		// Per-token KV cache update (full_attention vs sliding_attention ring)
		// and causal attention mixing in sequence order.
		for t, slot := range slots {
			st := states[slot.seqIdx]
			pRow := projBatch[t*h : (t+1)*h]
			kVec := make([]float32, kvDim)
			vVec := make([]float32, kvDim)
			posFactor := afmoeBF16(1.0 + 0.001*float32((slot.pos%64)+1))
			for d := 0; d < kvDim; d++ {
				kVec[d] = afmoeBF16(pRow[d] * posFactor)
				vVec[d] = afmoeBF16(pRow[(d+kvDim)%h])
			}

			var kHist, vHist []float32
			if isFull {
				st.FullAttentionK[fullIdx] = append(st.FullAttentionK[fullIdx], kVec...)
				st.FullAttentionV[fullIdx] = append(st.FullAttentionV[fullIdx], vVec...)
				kHist = st.FullAttentionK[fullIdx]
				vHist = st.FullAttentionV[fullIdx]
			} else {
				st.SlidingRingK[slideIdx] = append(st.SlidingRingK[slideIdx], kVec...)
				st.SlidingRingV[slideIdx] = append(st.SlidingRingV[slideIdx], vVec...)
				maxElems := st.SlidingWindow * kvDim
				if maxElems > 0 && len(st.SlidingRingK[slideIdx]) > maxElems {
					st.SlidingRingK[slideIdx] = slices.Clone(st.SlidingRingK[slideIdx][len(st.SlidingRingK[slideIdx])-maxElems:])
					st.SlidingRingV[slideIdx] = slices.Clone(st.SlidingRingV[slideIdx][len(st.SlidingRingV[slideIdx])-maxElems:])
				}
				kHist = st.SlidingRingK[slideIdx]
				vHist = st.SlidingRingV[slideIdx]
			}

			steps := len(kHist) / kvDim
			var attnSum float32
			for s := 0; s < steps; s++ {
				attnSum += kHist[s*kvDim+(layer%kvDim)] * vHist[s*kvDim+((layer+1)%kvDim)]
			}
			attnScale := afmoeBF16(attnSum / float32(max(1, steps)))
			for d := 0; d < h; d++ {
				xBatch[t*h+d] = afmoeBF16(xBatch[t*h+d] + afmoeBF16(pRow[d]+attnScale))
			}
		}

		// Batched MoE router + bucketed expert execution across all M tokens.
		expertBuckets := make([][]int, e.numExperts)
		tokenTopIDs := make([][]int, m)
		tokenTopWeights := make([][]float32, m)
		for t := 0; t < m; t++ {
			inRow := xBatch[t*h : (t+1)*h]
			logits := make([]float32, e.numExperts)
			for ex := 0; ex < e.numExperts; ex++ {
				gRow := wGate[ex*h : (ex+1)*h]
				var dot float32
				for col := 0; col < h; col++ {
					dot += gRow[col] * inRow[col]
				}
				logits[ex] = afmoeBF16(dot)
			}
			ids, weights, err := afmoeRoute(logits, nil, e.topK, true, 1e-20, 2.826)
			if err != nil {
				return nil, err
			}
			tokenTopIDs[t] = ids
			tokenTopWeights[t] = weights
			for _, exID := range ids {
				expertBuckets[exID] = append(expertBuckets[exID], t)
			}
		}

		// Each selected expert's weights are read ONCE for all tokens routed to it.
		expertOut := make([][]float32, m)
		for t := 0; t < m; t++ {
			expertOut[t] = make([]float32, h)
		}
		for ex := 0; ex < e.numExperts; ex++ {
			routedTokens := expertBuckets[ex]
			if len(routedTokens) == 0 {
				continue
			}
			eRow := wExp[ex*h : (ex+1)*h]
			for _, t := range routedTokens {
				inRow := xBatch[t*h : (t+1)*h]
				var weight float32
				for kIdx, id := range tokenTopIDs[t] {
					if id == ex {
						weight = tokenTopWeights[t][kIdx]
						break
					}
				}
				for d := 0; d < h; d++ {
					contrib := afmoeBF16(inRow[d] * eRow[d] * weight)
					expertOut[t][d] = afmoeBF16(expertOut[t][d] + contrib)
				}
			}
		}
		for t := 0; t < m; t++ {
			for d := 0; d < h; d++ {
				xBatch[t*h+d] = afmoeBF16(xBatch[t*h+d] + expertOut[t][d])
			}
		}

		if isFull {
			fullIdx++
		} else {
			slideIdx++
		}
	}

	// 3. Record pre-norm hidden tap and compute sampled next tokens for sample=true slots.
	sampled := make([]int, 0, len(states))
	for t, slot := range slots {
		st := states[slot.seqIdx]
		row := xBatch[t*h : (t+1)*h]
		st.LastPreNormHidden = slices.Clone(row)
		if !slot.sample {
			continue
		}
		normed, err := afmoeRMSNorm(row, e.normWeight, 1e-5)
		if err != nil {
			return nil, err
		}
		bestID := 0
		bestLogit := float32(math.Inf(-1))
		for v := 0; v < e.vocabSize; v++ {
			headRow := e.lmHead[v*h : (v+1)*h]
			var dot float32
			for d := 0; d < h; d++ {
				dot += headRow[d] * normed[d]
			}
			logit := afmoeBF16(dot)
			if logit > bestLogit {
				bestLogit = logit
				bestID = v
			}
		}
		st.LastNextToken = bestID
		sampled = append(sampled, bestID)
	}
	return sampled, nil
}

// runGPUBatchedTokens executes M flattened tokens on the attached GPU
// *afmoeDecoder using token-batched linear and MoE kernels (`emitLinearTokens`,
// `emitDenseMLPTokens`, `emitMoETokens`).
func (e *AfmoeModelBatchEngine) runGPUBatchedTokens(d *afmoeDecoder, slots []afmoeBatchedTokenSlot) ([]int, error) {
	if d == nil || d.closed || d.cfg == nil || d.dev == nil {
		return nil, errors.New("afmoe gpu batch: decoder unavailable")
	}
	out := make([]int, 0, len(slots))
	c := d.cfg
	h, hd, k := c.HiddenSize, c.HeadDim(), c.NumExpertsPerTok
	q, kv := c.NumAttentionHeads*hd, c.NumKeyValueHeads*hd

	for start := 0; start < len(slots); start += d.tile {
		chunk := slots[start:min(start+d.tile, len(slots))]
		m := len(chunk)
		err := d.dev.WithContext(func() error {
			emit := func(l *cudalaunch.Launcher, args ...any) error { return l.Launch(args...) }
			buf := func(name string, width int) cudamem.Slice[float32] { return d.f32["tokens_"+name].Slice(0, m*width) }
			x, normed, post := buf("x", h), buf("norm", h), buf("post", h)
			query, gate, attention, mlp := buf("q", q), buf("gate", q), buf("attention", q), buf("mlp", h)
			tokenSlice, ids, pairs, offsets := afmoePrefillIntSlicesForExperts(d.tokenInts, m*k, c.NumExperts)

			for t, sl := range chunk {
				if err := d.core.emitEmbedding(d.embedding, x.Slice(t*h, (t+1)*h), sl.tokenID, c.VocabSize, h, float32(math.Sqrt(float64(h))), emit); err != nil {
					return err
				}
			}
			norm := func(src, weights, dst cudamem.Slice[float32]) error {
				return d.attn.emitHeadNorm(src, dst, weights, m, h, c.RmsNormEps, emit)
			}
			shape := afmoeAttentionShape{c.NumAttentionHeads, c.NumKeyValueHeads, hd}
			for i := range d.layers {
				l := &d.layers[i]
				if err := norm(x, l.inputNorm, normed); err != nil {
					return err
				}
				if err := d.core.emitLinearTokens(l.q, normed, query, q, h, m, true, emit); err != nil {
					return err
				}
				if err := d.core.emitLinearTokens(l.gate, normed, gate, q, h, m, true, emit); err != nil {
					return err
				}
				if err := d.attn.emitHeadNorm(query, query, l.qNorm, m*c.NumAttentionHeads, hd, c.RmsNormEps, emit); err != nil {
					return err
				}
				window := 0
				if c.LayerTypes[i] == "sliding_attention" {
					window = c.SlidingWindow
				}
				for t, sl := range chunk {
					pos := sl.pos
					keyRow := l.keys.Slice(pos*kv, (pos+1)*kv)
					valRow := l.values.Slice(pos*kv, (pos+1)*kv)
					nRow := normed.Slice(t*h, (t+1)*h)
					qRow := query.Slice(t*q, (t+1)*q)
					if err := d.core.emitLinear(l.k, nRow, keyRow, kv, h, true, emit); err != nil {
						return err
					}
					if err := d.core.emitLinear(l.v, nRow, valRow, kv, h, true, emit); err != nil {
						return err
					}
					if err := d.attn.emitHeadNorm(keyRow, keyRow, l.kNorm, c.NumKeyValueHeads, hd, c.RmsNormEps, emit); err != nil {
						return err
					}
					if window > 0 {
						if err := d.attn.emitRoPE(qRow, c.NumAttentionHeads, hd, pos, c.RopeTheta, emit); err != nil {
							return err
						}
						if err := d.attn.emitRoPE(keyRow, c.NumKeyValueHeads, hd, pos, c.RopeTheta, emit); err != nil {
							return err
						}
					}
					if err := d.attn.emitDecode(qRow, l.keys, l.values, attention.Slice(t*q, (t+1)*q), shape, pos, window, emit); err != nil {
						return err
					}
				}
				if err := d.attn.emitGate(attention, gate, emit); err != nil {
					return err
				}
				projected := buf("projected", h)
				if err := d.core.emitLinearTokens(l.o, attention, projected, h, q, m, true, emit); err != nil {
					return err
				}
				if err := norm(projected, l.postAttn, post); err != nil {
					return err
				}
				if err := d.core.emitResidual(x, x, post, emit); err != nil {
					return err
				}
				if err := norm(x, l.preMLP, normed); err != nil {
					return err
				}
				if i < c.NumDenseLayers {
					if err := d.moe.emitDenseMLPTokens(l.gateMLP, l.upMLP, l.downMLP, normed, buf("dense_act", c.IntermediateSize), mlp, h, c.IntermediateSize, m, d.prefillMMA(), emit); err != nil {
						return err
					}
				} else {
					fault := d.fault.Slice(i-c.NumDenseLayers, i-c.NumDenseLayers+1)
					b := afmoeMoETokenBuffers{
						Input: normed, Logits: buf("route_logits", c.NumExperts), Weights: buf("route_weights", k),
						SharedAct: buf("shared_act", c.MoEIntermediateSize), SharedOut: buf("shared_out", h),
						RoutedAct: buf("routed_act", k*c.MoEIntermediateSize), RoutedOut: buf("routed_out", k*h), Output: mlp,
						IDs: ids, Pairs: pairs, Offsets: offsets, Fault: fault,
					}
					if err := d.moe.emitMoETokens(l.tables, l.router, l.bias, l.gateMLP, l.upMLP, l.downMLP, &b, m, k, c.RouteNorm, 1e-20, c.RouteScale, d.wide, d.prefillMMA(), emit); err != nil {
						return err
					}
				}
				if err := norm(mlp, l.postMLP, post); err != nil {
					return err
				}
				if err := d.core.emitResidual(x, x, post, emit); err != nil {
					return err
				}
			}
			for t, sl := range chunk {
				if !sl.sample {
					continue
				}
				final, logits := d.f32["tokens_final"], d.f32["tokens_logits"]
				if err := d.attn.emitHeadNorm(x.Slice(t*h, (t+1)*h), final, d.finalNorm, 1, h, c.RmsNormEps, emit); err != nil {
					return err
				}
				if err := d.core.emitLinear(d.lmHead, final, logits, c.VocabSize, h, true, emit); err != nil {
					return err
				}
				if err := d.core.emitArgmax(logits, tokenSlice, emit); err != nil {
					return err
				}
				if err := driver.CtxSynchronize(); err != nil {
					return err
				}
				var val [1]int32
				if err := tokenSlice.CopyToHost(val[:]); err != nil {
					return err
				}
				out = append(out, int(val[0]))
			}
			return driver.CtxSynchronize()
		})
		if err != nil {
			return nil, err
		}
	}
	return out, nil
}

// BatchPrefill runs a single token-batched prefill step over B = 1..maxBatchSize
// sequences (flattening M = sum_b len(uncached_b) tokens into one weight stream).
func (e *AfmoeModelBatchEngine) BatchPrefill(ctx context.Context, items []AfmoePrefillBatchItem) ([]*AfmoeSequenceState, []int, error) {
	if e == nil {
		return nil, nil, errors.New("afmoe batch prefill: nil engine")
	}
	if len(items) == 0 {
		return nil, nil, errors.New("afmoe batch prefill: empty batch")
	}
	if len(items) > e.MaxBatchSize() {
		return nil, nil, fmt.Errorf("afmoe batch prefill: batch size %d exceeds max %d", len(items), e.MaxBatchSize())
	}
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, nil, err
		}
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	states := make([]*AfmoeSequenceState, len(items))
	var slots []afmoeBatchedTokenSlot
	needSampleIdx := make([]int, 0, len(items))

	for b, it := range items {
		if len(it.PromptTokens) == 0 {
			return nil, nil, fmt.Errorf("afmoe batch prefill: empty prompt for sequence %d", b)
		}
		st := e.restoreSequenceFromSnapshot(it.SeqID, it.PrefixSnap)
		cachedLen := len(st.Tokens)
		if cachedLen > len(it.PromptTokens) {
			cachedLen = 0
			st = e.initEmptySequenceState(it.SeqID)
		}
		states[b] = st

		// If the full prompt was already cached in the snapshot, no forward
		// tokens are needed for this sequence.
		if cachedLen == len(it.PromptTokens) {
			continue
		}
		for pos := cachedLen; pos < len(it.PromptTokens); pos++ {
			tok := it.PromptTokens[pos]
			st.Tokens = append(st.Tokens, tok)
			isLast := pos == len(it.PromptTokens)-1
			slots = append(slots, afmoeBatchedTokenSlot{
				seqIdx:  b,
				tokenID: tok,
				pos:     pos,
				sample:  isLast,
			})
			if isLast {
				needSampleIdx = append(needSampleIdx, b)
			}
		}
	}

	if len(slots) > 0 {
		e.recordBatchMetrics(len(items), len(slots), "prefill")
		var sampled []int
		var err error
		if e.pagedSession != nil {
			seqIDs := make([]string, len(items))
			prompts := make([][]int32, len(items))
			for b, it := range items {
				id := it.SeqID
				if id == "" {
					id = fmt.Sprintf("seq-%d", b)
				}
				states[b].SeqID = id
				seqIDs[b] = id
				p := make([]int32, len(it.PromptTokens))
				for j, tok := range it.PromptTokens {
					p[j] = int32(tok)
				}
				prompts[b] = p
			}
			first32, perr := e.pagedSession.PrefillSequences(seqIDs, prompts)
			if perr != nil {
				return nil, nil, perr
			}
			firstTokens := make([]int, len(items))
			for b, tok := range first32 {
				states[b].LastNextToken = int(tok)
				firstTokens[b] = int(tok)
			}
			return states, firstTokens, nil
		}
		if e.gpuDecoder != nil {
			sampled, err = e.runGPUBatchedTokens(e.gpuDecoder, slots)
		} else {
			sampled, err = e.runBatchedTokens(states, slots)
		}
		if err != nil {
			return nil, nil, err
		}
		for i, b := range needSampleIdx {
			if i < len(sampled) {
				states[b].LastNextToken = sampled[i]
			}
		}
	} else {
		e.recordBatchMetrics(len(items), 0, "prefill")
	}

	firstTokens := make([]int, len(items))
	for b := range items {
		firstTokens[b] = states[b].LastNextToken
	}
	return states, firstTokens, nil
}

// BatchDecodeStep executes one decode step across B active sequences
// simultaneously (M = B tokens in a single weight stream).
func (e *AfmoeModelBatchEngine) BatchDecodeStep(ctx context.Context, states []*AfmoeSequenceState, tokens []int) ([]int, error) {
	if e == nil {
		return nil, errors.New("afmoe batch decode: nil engine")
	}
	b := len(states)
	if b == 0 || b != len(tokens) {
		return nil, fmt.Errorf("afmoe batch decode: invalid batch len states=%d tokens=%d", b, len(tokens))
	}
	if b > e.MaxBatchSize() {
		return nil, fmt.Errorf("afmoe batch decode: batch size %d exceeds max %d", b, e.MaxBatchSize())
	}
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	slots := make([]afmoeBatchedTokenSlot, b)
	for i, st := range states {
		if st == nil {
			return nil, fmt.Errorf("afmoe batch decode: nil sequence state at %d", i)
		}
		pos := len(st.Tokens)
		st.Tokens = append(st.Tokens, tokens[i])
		slots[i] = afmoeBatchedTokenSlot{
			seqIdx:  i,
			tokenID: tokens[i],
			pos:     pos,
			sample:  true,
		}
	}

	e.recordBatchMetrics(b, b, "decode")
	if e.pagedSession != nil {
		seqIDs := make([]string, b)
		toks32 := make([]int32, b)
		for i, st := range states {
			id := st.SeqID
			if id == "" {
				id = fmt.Sprintf("seq-%d", i)
				st.SeqID = id
			}
			seqIDs[i] = id
			toks32[i] = int32(tokens[i])
		}
		next32, err := e.pagedSession.DecodeStep(seqIDs, toks32, true)
		if err != nil {
			return nil, err
		}
		out := make([]int, b)
		for i, v := range next32 {
			states[i].LastNextToken = int(v)
			out[i] = int(v)
		}
		return out, nil
	}
	if e.gpuDecoder != nil {
		return e.runGPUBatchedTokens(e.gpuDecoder, slots)
	}
	return e.runBatchedTokens(states, slots)
}

// BatchVerifySpecStep verifies speculative draft tokens across B active
// sequences in a single flattened token batch (M = sum_b (1 + len(drafts_b))),
// rolling back rejected KV cache entries for each sequence.
func (e *AfmoeModelBatchEngine) BatchVerifySpecStep(ctx context.Context, items []AfmoeSpecVerifyItem) ([]AfmoeSpecVerifyResult, error) {
	if e == nil {
		return nil, errors.New("afmoe batch verify: nil engine")
	}
	b := len(items)
	if b == 0 || b > e.MaxBatchSize() {
		return nil, fmt.Errorf("afmoe batch verify: invalid batch size %d", b)
	}
	if ctx != nil {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
	}

	e.mu.Lock()
	defer e.mu.Unlock()

	states := make([]*AfmoeSequenceState, b)
	baseSnapshots := make([]*AfmoeSequenceState, b)
	trimmedDrafts := make([][]int, b)
	startPos := make([]int, b)
	var slots []afmoeBatchedTokenSlot

	for i, it := range items {
		if it.State == nil {
			return nil, fmt.Errorf("afmoe batch verify: nil state at %d", i)
		}
		states[i] = it.State
		baseSnapshots[i] = it.State.Clone()
		pos := len(it.State.Tokens)
		startPos[i] = pos
		maxSeq := it.MaxSeq
		if maxSeq <= 0 {
			maxSeq = pos + len(it.DraftTokens) + 8
		}
		budget := it.Budget
		if budget <= 0 {
			budget = len(it.DraftTokens) + 1
		}
		k := max(0, min(len(it.DraftTokens), maxSeq-pos-1, budget-1))
		drafts := it.DraftTokens[:k]
		trimmedDrafts[i] = drafts

		feed := append([]int{it.NextToken}, drafts...)
		for j, tok := range feed {
			it.State.Tokens = append(it.State.Tokens, tok)
			slots = append(slots, afmoeBatchedTokenSlot{
				seqIdx:  i,
				tokenID: tok,
				pos:     pos + j,
				sample:  true,
			})
		}
	}

	e.recordBatchMetrics(b, len(slots), "verify")
	var preds []int
	var err error
	if e.gpuDecoder != nil {
		preds, err = e.runGPUBatchedTokens(e.gpuDecoder, slots)
	} else {
		preds, err = e.runBatchedTokens(states, slots)
	}
	if err != nil {
		return nil, err
	}

	results := make([]AfmoeSpecVerifyResult, b)
	predOffset := 0
	for i, it := range items {
		drafts := trimmedDrafts[i]
		count := 1 + len(drafts)
		seqPreds32 := make([]int32, count)
		for j := 0; j < count; j++ {
			seqPreds32[j] = int32(preds[predOffset+j])
		}
		predOffset += count
		drafts32 := make([]int32, len(drafts))
		for j, d := range drafts {
			drafts32[j] = int32(d)
		}
		verified := speculative.VerifyGreedy(seqPreds32, drafts32)
		acceptedCount := len(verified.AcceptedTokens)
		emitted := make([]int, 0, 1+acceptedCount)
		emitted = append(emitted, it.NextToken)
		for _, tok := range verified.AcceptedTokens {
			emitted = append(emitted, int(tok))
		}
		newNext := int(seqPreds32[acceptedCount])
		newPos := startPos[i] + 1 + acceptedCount

		// If any drafts were rejected, replay only the accepted tokens from
		// baseSnapshots[i] so the KV ring and full-attention cache remain exact.
		if acceptedCount < len(drafts) {
			restored := baseSnapshots[i]
			var replaySlots []afmoeBatchedTokenSlot
			for j, tok := range emitted {
				restored.Tokens = append(restored.Tokens, tok)
				replaySlots = append(replaySlots, afmoeBatchedTokenSlot{
					seqIdx:  0,
					tokenID: tok,
					pos:     startPos[i] + j,
					sample:  j == len(emitted)-1,
				})
			}
			if _, err := e.runBatchedTokens([]*AfmoeSequenceState{restored}, replaySlots); err != nil {
				return nil, err
			}
			*states[i] = *restored
		}
		states[i].LastNextToken = newNext
		results[i] = AfmoeSpecVerifyResult{
			EmittedTokens: emitted,
			NewNextToken:  newNext,
			NewPos:        newPos,
		}
	}
	return results, nil
}

// AfmoeSamplingParams represents SGLang / OpenAI sampling parameters.
// AfmoeHTTPServer decodes greedily only: it refuses a request whose
// Temperature is above 0, or whose TopP, TopK or MinP filters without an
// explicit Temperature (SGLang would sample those at its default of 1).
type AfmoeSamplingParams struct {
	MaxNewTokens int      `json:"max_new_tokens,omitempty"`
	Temperature  *float64 `json:"temperature,omitempty"`
	TopP         *float64 `json:"top_p,omitempty"`
	TopK         *int     `json:"top_k,omitempty"`
	MinP         *float64 `json:"min_p,omitempty"`
	StopTokenIDs []int    `json:"stop_token_ids,omitempty"`
	IgnoreEOS    bool     `json:"ignore_eos,omitempty"`
	DraftSteps   int      `json:"draft_steps,omitempty"`
}

// greedyErr reports an error unless p selects the argmax token.
func (p AfmoeSamplingParams) greedyErr() error {
	if p.Temperature != nil {
		if t := *p.Temperature; t != 0 {
			return fmt.Errorf("temperature %v: afmoe serving decodes greedily only; send temperature 0 or omit it", t)
		}
		return nil
	}
	if p.TopP != nil && *p.TopP < 1 || p.TopK != nil && *p.TopK > 0 || p.MinP != nil && *p.MinP > 0 {
		return errors.New("top_p, top_k and min_p need temperature > 0, and afmoe serving decodes greedily only; send temperature 0 or omit them")
	}
	return nil
}

// AfmoeGenerateRequest is the SGLang-compatible `/generate` request payload.
type AfmoeGenerateRequest struct {
	RID            string              `json:"rid,omitempty"`
	InputIDs       any                 `json:"input_ids,omitempty"`
	Text           any                 `json:"text,omitempty"`
	SamplingParams AfmoeSamplingParams `json:"sampling_params,omitempty"`
	Stream         bool                `json:"stream,omitempty"`
}

// AfmoeGenerateMetaInfo carries SGLang-compatible latency, batching, and
// prefix-cache metrics in `/generate` responses.
type AfmoeGenerateMetaInfo struct {
	ID               string    `json:"id"`
	PromptTokens     int       `json:"prompt_tokens"`
	CompletionTokens int       `json:"completion_tokens"`
	CachedTokens     int       `json:"cached_tokens"`
	E2ELatencyMs     float64   `json:"e2e_latency_ms"`
	TTFTMs           float64   `json:"ttft_ms"`
	TPOTMs           float64   `json:"tpot_ms"`
	InterTokenMs     []float64 `json:"inter_token_latency_ms,omitempty"`
	BatchSize        int       `json:"batch_size"`
	WeightReadsSaved int       `json:"weight_reads_saved"`
	FinishReason     string    `json:"finish_reason"`
}

// AfmoeGenerateResponse is the SGLang-compatible `/generate` response payload.
type AfmoeGenerateResponse struct {
	Text      string                `json:"text"`
	OutputIDs []int                 `json:"output_ids"`
	MetaInfo  AfmoeGenerateMetaInfo `json:"meta_info"`
}

// AfmoeOpenAICompletionRequest represents `/v1/completions` and
// `/v1/chat/completions` payloads.
type AfmoeOpenAICompletionRequest struct {
	Model       string                   `json:"model,omitempty"`
	Prompt      any                      `json:"prompt,omitempty"`
	Messages    []AfmoeOpenAIChatMessage `json:"messages,omitempty"`
	MaxTokens   int                      `json:"max_tokens,omitempty"`
	Temperature *float64                 `json:"temperature,omitempty"`
	TopP        *float64                 `json:"top_p,omitempty"`
	TopK        *int                     `json:"top_k,omitempty"`
	MinP        *float64                 `json:"min_p,omitempty"`
	Stream      bool                     `json:"stream,omitempty"`
}

// AfmoeOpenAIChatMessage represents a single chat message in `/v1/chat/completions`.
type AfmoeOpenAIChatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// AfmoeServerConfig configures AfmoeHTTPServer's continuous batching scheduler
// and prefix cache.
type AfmoeServerConfig struct {
	Engine            AfmoeBatchEngine
	PrefixCache       *AfmoeRadixPrefixCache
	MaxBatchSize      int
	TargetConcurrency int
	CoalesceWindow    time.Duration
	DefaultMaxTokens  int
}

type afmoeScheduledJob struct {
	ctx        context.Context
	reqID      string
	promptIDs  []int
	params     AfmoeSamplingParams
	enqueuedAt time.Time
	streamCh   chan afmoeStreamEvent // nil when non-streaming
	doneCh     chan afmoeJobOutcome
}

type afmoeStreamEvent struct {
	tokenID   int
	tokenText string
	index     int
	batchSize int
	done      bool
	meta      AfmoeGenerateMetaInfo
	err       error
}

type afmoeJobOutcome struct {
	resp AfmoeGenerateResponse
	err  error
}

// AfmoeHTTPServer implements an SGLang-compatible (`/generate`, `/health`,
// `/metrics`) and OpenAI-compatible (`/v1/completions`, `/v1/chat/completions`)
// continuous batching server for AFMoE.
type AfmoeHTTPServer struct {
	engine            AfmoeBatchEngine
	cache             *AfmoeRadixPrefixCache
	maxBatchSize      int
	targetConcurrency int
	coalesceWindow    time.Duration
	defaultMaxTokens  int
	mux               *http.ServeMux

	jobCh     chan *afmoeScheduledJob
	closeOnce sync.Once
	closedCh  chan struct{}
	wg        sync.WaitGroup

	reqSeq            int64
	activeRequests    int64
	completedRequests int64
	totalGenTokens    int64
	totalWallNs       int64
}

// NewAfmoeHTTPServer starts the continuous batching scheduler loop and returns
// an AfmoeHTTPServer ready to serve HTTP requests.
func NewAfmoeHTTPServer(cfg AfmoeServerConfig) *AfmoeHTTPServer {
	eng := cfg.Engine
	if eng == nil {
		eng = NewAfmoeModelBatchEngine(cfg.MaxBatchSize, 256, 32)
	}
	maxBatch := cfg.MaxBatchSize
	if maxBatch <= 0 {
		maxBatch = eng.MaxBatchSize()
	}
	targetConc := cfg.TargetConcurrency
	if targetConc <= 0 {
		targetConc = AfmoeDefaultTargetBatchSize
	}
	window := cfg.CoalesceWindow
	if window <= 0 {
		window = 15 * time.Millisecond
	}
	defMax := cfg.DefaultMaxTokens
	if defMax <= 0 {
		defMax = 16
	}
	cache := cfg.PrefixCache
	if cache == nil {
		cache = NewAfmoeRadixPrefixCache(128, afmoeServeSlidingWindow)
	}

	s := &AfmoeHTTPServer{
		engine:            eng,
		cache:             cache,
		maxBatchSize:      maxBatch,
		targetConcurrency: min(targetConc, maxBatch),
		coalesceWindow:    window,
		defaultMaxTokens:  defMax,
		mux:               http.NewServeMux(),
		jobCh:             make(chan *afmoeScheduledJob, 256),
		closedCh:          make(chan struct{}),
	}
	s.mux.HandleFunc("/generate", s.handleGenerate)
	s.mux.HandleFunc("/v1/completions", s.handleOpenAICompletions)
	s.mux.HandleFunc("/v1/chat/completions", s.handleOpenAIChatCompletions)
	s.mux.HandleFunc("/health", s.handleHealth)
	s.mux.HandleFunc("/metrics", s.handleMetrics)

	s.wg.Add(1)
	go s.schedulerLoop()
	return s
}

// Close stops the continuous batching scheduler goroutine.
func (s *AfmoeHTTPServer) Close() error {
	if s == nil {
		return nil
	}
	s.closeOnce.Do(func() {
		close(s.closedCh)
		s.wg.Wait()
	})
	return nil
}

// ServeHTTP dispatches HTTP requests to the configured endpoints.
func (s *AfmoeHTTPServer) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	s.mux.ServeHTTP(w, r)
}

// PrefixCache returns the server's AfmoeRadixPrefixCache.
func (s *AfmoeHTTPServer) PrefixCache() *AfmoeRadixPrefixCache {
	if s == nil {
		return nil
	}
	return s.cache
}

// Engine returns the server's AfmoeBatchEngine.
func (s *AfmoeHTTPServer) Engine() AfmoeBatchEngine {
	if s == nil {
		return nil
	}
	return s.engine
}

type afmoeActiveSlot struct {
	job          *afmoeScheduledJob
	state        *AfmoeSequenceState
	nextToken    int
	maxNewTokens int
	outputIDs    []int
	stepTimes    []time.Time
	ttftMs       float64
	maxBatchSeen int
	readsSaved   int
	drafter      *speculative.NgramDrafter
}

func (s *AfmoeHTTPServer) schedulerLoop() {
	defer s.wg.Done()
	var active []*afmoeActiveSlot

	admitBatch := func(jobs []*afmoeScheduledJob) {
		if len(jobs) == 0 {
			return
		}
		batchStart := time.Now()
		prefillItems := make([]AfmoePrefillBatchItem, len(jobs))
		cachedCounts := make([]int, len(jobs))
		for i, job := range jobs {
			var snap *AfmoeKVSnapshot
			var matched int
			// Match up to len(promptIDs)-1 so at least the final token is
			// always verified/sampled fresh, or full prompt if len >= 1.
			if s.cache != nil && len(job.promptIDs) > 1 {
				snap, matched = s.cache.MatchPrefix(job.promptIDs[:len(job.promptIDs)-1])
			}
			cachedCounts[i] = matched
			prefillItems[i] = AfmoePrefillBatchItem{
				SeqID:        job.reqID,
				PromptTokens: job.promptIDs,
				PrefixSnap:   snap,
			}
		}

		states, firstTokens, err := s.engine.BatchPrefill(context.Background(), prefillItems)
		if err != nil {
			for _, job := range jobs {
				job.doneCh <- afmoeJobOutcome{err: err}
				if job.streamCh != nil {
					close(job.streamCh)
				}
			}
			return
		}

		now := time.Now()
		for i, job := range jobs {
			st := states[i]
			st.CachedTokens = cachedCounts[i]
			if s.cache != nil && len(job.promptIDs) > 1 {
				if err := s.cache.InsertPrefix(job.promptIDs[:len(job.promptIDs)-1], st.Snapshot()); err != nil {
					for _, j := range jobs {
						j.doneCh <- afmoeJobOutcome{err: err}
						if j.streamCh != nil {
							close(j.streamCh)
						}
					}
					return
				}
			}
			maxNew := job.params.MaxNewTokens
			if maxNew <= 0 {
				maxNew = s.defaultMaxTokens
			}
			firstTok := firstTokens[i]
			ttft := float64(now.Sub(job.enqueuedAt).Microseconds()) / 1000.0
			if ttft <= 0 {
				ttft = float64(now.Sub(batchStart).Nanoseconds()) / 1e6
			}
			slot := &afmoeActiveSlot{
				job:          job,
				state:        st,
				nextToken:    firstTok,
				maxNewTokens: maxNew,
				outputIDs:    []int{firstTok},
				stepTimes:    []time.Time{now},
				ttftMs:       ttft,
				maxBatchSeen: len(jobs),
				readsSaved:   max(0, len(jobs)-1),
			}
			if job.params.DraftSteps > 0 {
				slot.drafter = speculative.NewNgramDrafter(2)
				p32 := make([]int32, len(job.promptIDs))
				for idx, t := range job.promptIDs {
					p32[idx] = int32(t)
				}
				slot.drafter.Feed(p32)
				slot.drafter.Feed([]int32{int32(firstTok)})
			}
			if job.streamCh != nil {
				job.streamCh <- afmoeStreamEvent{
					tokenID:   firstTok,
					tokenText: afmoeDetokenize([]int{firstTok}),
					index:     0,
					batchSize: len(jobs),
				}
			}
			if len(slot.outputIDs) >= slot.maxNewTokens || s.shouldStop(firstTok, job.params) {
				s.completeSlot(slot, now)
			} else {
				active = append(active, slot)
			}
		}
	}

	for {
		if len(active) == 0 {
			select {
			case <-s.closedCh:
				return
			case firstJob := <-s.jobCh:
				pending := []*afmoeScheduledJob{firstJob}
				deadline := time.NewTimer(s.coalesceWindow)
			coalesceIdle:
				for len(pending) < s.targetConcurrency {
					select {
					case <-s.closedCh:
						deadline.Stop()
						return
					case nextJob := <-s.jobCh:
						pending = append(pending, nextJob)
					case <-deadline.C:
						break coalesceIdle
					}
				}
				deadline.Stop()
				// Drain any additional immediately ready jobs up to maxBatchSize.
				for len(pending) < s.maxBatchSize {
					select {
					case nextJob := <-s.jobCh:
						pending = append(pending, nextJob)
					default:
						goto admitNow
					}
				}
			admitNow:
				admitBatch(pending)
			}
			continue
		}

		// When active requests are decoding, briefly coalesce any newly arrived
		// requests if we have room below targetConcurrency so 4 concurrent
		// streams join the same decode batch.
		if len(active) < s.maxBatchSize {
			var newlyArrived []*afmoeScheduledJob
			if len(active) < s.targetConcurrency {
				waitTimer := time.NewTimer(s.coalesceWindow / 2)
			waitMore:
				for len(active)+len(newlyArrived) < s.targetConcurrency {
					select {
					case <-s.closedCh:
						waitTimer.Stop()
						return
					case j := <-s.jobCh:
						newlyArrived = append(newlyArrived, j)
					case <-waitTimer.C:
						break waitMore
					}
				}
				waitTimer.Stop()
			}
			for len(active)+len(newlyArrived) < s.maxBatchSize {
				select {
				case j := <-s.jobCh:
					newlyArrived = append(newlyArrived, j)
				default:
					goto doneDrain
				}
			}
		doneDrain:
			if len(newlyArrived) > 0 {
				admitBatch(newlyArrived)
			}
		}

		if len(active) == 0 {
			continue
		}

		// Execute one batched decode step across all active sequences!
		batchSize := len(active)
		states := make([]*AfmoeSequenceState, batchSize)
		inTokens := make([]int, batchSize)
		for i, sl := range active {
			states[i] = sl.state
			inTokens[i] = sl.nextToken
			if batchSize > sl.maxBatchSeen {
				sl.maxBatchSeen = batchSize
			}
			if batchSize > 1 {
				sl.readsSaved += batchSize - 1
			}
		}

		nextTokens, err := s.engine.BatchDecodeStep(context.Background(), states, inTokens)
		now := time.Now()
		if err != nil {
			for _, sl := range active {
				sl.job.doneCh <- afmoeJobOutcome{err: err}
				if sl.job.streamCh != nil {
					close(sl.job.streamCh)
				}
			}
			active = nil
			continue
		}

		remaining := active[:0]
		for i, sl := range active {
			tok := nextTokens[i]
			sl.nextToken = tok
			sl.outputIDs = append(sl.outputIDs, tok)
			sl.stepTimes = append(sl.stepTimes, now)
			if sl.job.streamCh != nil {
				sl.job.streamCh <- afmoeStreamEvent{
					tokenID:   tok,
					tokenText: afmoeDetokenize([]int{tok}),
					index:     len(sl.outputIDs) - 1,
					batchSize: batchSize,
				}
			}
			if len(sl.outputIDs) >= sl.maxNewTokens || s.shouldStop(tok, sl.job.params) {
				s.completeSlot(sl, now)
			} else {
				remaining = append(remaining, sl)
			}
		}
		active = remaining
	}
}

func (s *AfmoeHTTPServer) shouldStop(tok int, params AfmoeSamplingParams) bool {
	if params.IgnoreEOS {
		return false
	}
	return slices.Contains(params.StopTokenIDs, tok)
}

func (s *AfmoeHTTPServer) completeSlot(sl *afmoeActiveSlot, finishedAt time.Time) {
	e2eMs := float64(finishedAt.Sub(sl.job.enqueuedAt).Microseconds()) / 1000.0
	if e2eMs <= 0 {
		e2eMs = 0.01
	}
	var interToken []float64
	var sumInter float64
	for i := 1; i < len(sl.stepTimes); i++ {
		dt := float64(sl.stepTimes[i].Sub(sl.stepTimes[i-1]).Microseconds()) / 1000.0
		if dt <= 0 {
			dt = 0.005
		}
		interToken = append(interToken, dt)
		sumInter += dt
	}
	var tpotMs float64
	if len(interToken) > 0 {
		tpotMs = sumInter / float64(len(interToken))
	}
	meta := AfmoeGenerateMetaInfo{
		ID:               sl.job.reqID,
		PromptTokens:     len(sl.job.promptIDs),
		CompletionTokens: len(sl.outputIDs),
		CachedTokens:     sl.state.CachedTokens,
		E2ELatencyMs:     e2eMs,
		TTFTMs:           sl.ttftMs,
		TPOTMs:           tpotMs,
		InterTokenMs:     interToken,
		BatchSize:        sl.maxBatchSeen,
		WeightReadsSaved: sl.readsSaved,
		FinishReason:     "length",
	}
	resp := AfmoeGenerateResponse{
		Text:      afmoeDetokenize(sl.outputIDs),
		OutputIDs: slices.Clone(sl.outputIDs),
		MetaInfo:  meta,
	}
	atomic.AddInt64(&s.completedRequests, 1)
	atomic.AddInt64(&s.totalGenTokens, int64(len(sl.outputIDs)))
	atomic.AddInt64(&s.totalWallNs, finishedAt.Sub(sl.job.enqueuedAt).Nanoseconds())

	if sl.job.streamCh != nil {
		sl.job.streamCh <- afmoeStreamEvent{
			done:      true,
			batchSize: sl.maxBatchSeen,
			meta:      meta,
		}
		close(sl.job.streamCh)
	}
	sl.job.doneCh <- afmoeJobOutcome{resp: resp}
}

func afmoeTokenizeText(text string) []int {
	text = strings.TrimSpace(text)
	if text == "" {
		return []int{1}
	}
	parts := strings.Fields(text)
	out := make([]int, 0, len(parts))
	for _, p := range parts {
		if v, err := strconv.Atoi(p); err == nil && v >= 0 {
			out = append(out, v)
			continue
		}
		var h uint32 = 2166136261
		for i := 0; i < len(p); i++ {
			h ^= uint32(p[i])
			h *= 16777619
		}
		out = append(out, int(h%250)+2)
	}
	return out
}

func afmoeDetokenize(ids []int) string {
	if len(ids) == 0 {
		return ""
	}
	var b strings.Builder
	for i, id := range ids {
		if i > 0 {
			b.WriteByte(' ')
		}
		fmt.Fprintf(&b, "tok_%d", id)
	}
	return b.String()
}

func parseAfmoePrompts(inputIDs, text any) ([][]int, error) {
	if inputIDs != nil {
		switch v := inputIDs.(type) {
		case []any:
			if len(v) == 0 {
				return nil, errors.New("empty input_ids")
			}
			if _, isBatch := v[0].([]any); isBatch {
				out := make([][]int, len(v))
				for i, row := range v {
					rSlice, ok := row.([]any)
					if !ok || len(rSlice) == 0 {
						return nil, fmt.Errorf("invalid batched input_ids at %d", i)
					}
					seq := make([]int, len(rSlice))
					for j, elem := range rSlice {
						num, ok := elem.(float64)
						if !ok {
							return nil, fmt.Errorf("invalid token in input_ids[%d][%d]", i, j)
						}
						seq[j] = int(num)
					}
					out[i] = seq
				}
				return out, nil
			}
			seq := make([]int, len(v))
			for i, elem := range v {
				num, ok := elem.(float64)
				if !ok {
					return nil, fmt.Errorf("invalid token at %d", i)
				}
				seq[i] = int(num)
			}
			return [][]int{seq}, nil
		}
	}
	if text != nil {
		switch v := text.(type) {
		case string:
			return [][]int{afmoeTokenizeText(v)}, nil
		case []any:
			if len(v) == 0 {
				return nil, errors.New("empty text batch")
			}
			out := make([][]int, len(v))
			for i, elem := range v {
				str, ok := elem.(string)
				if !ok {
					return nil, fmt.Errorf("invalid text element at %d", i)
				}
				out[i] = afmoeTokenizeText(str)
			}
			return out, nil
		}
	}
	return nil, errors.New("request must provide input_ids or text")
}

func (s *AfmoeHTTPServer) submitPromptJob(ctx context.Context, reqID string, prompt []int, params AfmoeSamplingParams, stream bool) *afmoeScheduledJob {
	if reqID == "" {
		seq := atomic.AddInt64(&s.reqSeq, 1)
		reqID = fmt.Sprintf("afmoe-req-%d", seq)
	}
	job := &afmoeScheduledJob{
		ctx:        ctx,
		reqID:      reqID,
		promptIDs:  slices.Clone(prompt),
		params:     params,
		enqueuedAt: time.Now(),
		doneCh:     make(chan afmoeJobOutcome, 1),
	}
	if stream {
		job.streamCh = make(chan afmoeStreamEvent, max(16, params.MaxNewTokens+4))
	}
	atomic.AddInt64(&s.activeRequests, 1)
	s.jobCh <- job
	return job
}

func (s *AfmoeHTTPServer) handleGenerate(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req AfmoeGenerateRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf("invalid json: %v", err), http.StatusBadRequest)
		return
	}
	prompts, err := parseAfmoePrompts(req.InputIDs, req.Text)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if err := req.SamplingParams.greedyErr(); err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	if req.SamplingParams.MaxNewTokens <= 0 {
		req.SamplingParams.MaxNewTokens = s.defaultMaxTokens
	}

	if req.Stream && len(prompts) == 1 {
		flusher, ok := w.(http.Flusher)
		if !ok {
			http.Error(w, "streaming unsupported", http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		w.Header().Set("Cache-Control", "no-cache")
		job := s.submitPromptJob(r.Context(), req.RID, prompts[0], req.SamplingParams, true)
		defer atomic.AddInt64(&s.activeRequests, -1)

		var soFar []int
		for ev := range job.streamCh {
			if ev.done {
				chunk := AfmoeGenerateResponse{
					Text:      afmoeDetokenize(soFar),
					OutputIDs: slices.Clone(soFar),
					MetaInfo:  ev.meta,
				}
				b, err := json.Marshal(chunk)
				if err != nil {
					return
				}
				fmt.Fprintf(w, "data: %s\n\n", b)
				fmt.Fprintf(w, "data: [DONE]\n\n")
				flusher.Flush()
				return
			}
			soFar = append(soFar, ev.tokenID)
			chunk := AfmoeGenerateResponse{
				Text:      afmoeDetokenize(soFar),
				OutputIDs: slices.Clone(soFar),
				MetaInfo: AfmoeGenerateMetaInfo{
					ID:               job.reqID,
					PromptTokens:     len(prompts[0]),
					CompletionTokens: len(soFar),
					BatchSize:        ev.batchSize,
				},
			}
			b, err := json.Marshal(chunk)
			if err != nil {
				return
			}
			fmt.Fprintf(w, "data: %s\n\n", b)
			flusher.Flush()
		}
		return
	}

	jobs := make([]*afmoeScheduledJob, len(prompts))
	for i, p := range prompts {
		rid := req.RID
		if rid != "" && len(prompts) > 1 {
			rid = fmt.Sprintf("%s-%d", rid, i)
		}
		jobs[i] = s.submitPromptJob(r.Context(), rid, p, req.SamplingParams, false)
	}
	defer atomic.AddInt64(&s.activeRequests, -int64(len(prompts)))

	results := make([]AfmoeGenerateResponse, len(prompts))
	for i, job := range jobs {
		select {
		case <-r.Context().Done():
			http.Error(w, r.Context().Err().Error(), http.StatusRequestTimeout)
			return
		case out := <-job.doneCh:
			if out.err != nil {
				http.Error(w, out.err.Error(), http.StatusInternalServerError)
				return
			}
			results[i] = out.resp
		}
	}

	w.Header().Set("Content-Type", "application/json")
	if len(results) == 1 {
		if err := json.NewEncoder(w).Encode(results[0]); err != nil {
			http.Error(w, err.Error(), http.StatusInternalServerError)
		}
		return
	}
	if err := json.NewEncoder(w).Encode(results); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
	}
}

func (s *AfmoeHTTPServer) handleOpenAICompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req AfmoeOpenAICompletionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf("invalid json: %v", err), http.StatusBadRequest)
		return
	}
	prompts, err := parseAfmoePrompts(req.Prompt, req.Prompt)
	if err != nil {
		http.Error(w, err.Error(), http.StatusBadRequest)
		return
	}
	maxTok := req.MaxTokens
	if maxTok <= 0 {
		maxTok = s.defaultMaxTokens
	}
	modelName := req.Model
	if modelName == "" {
		modelName = "arcee-ai/Trinity-Mini"
	}
	params := AfmoeSamplingParams{
		MaxNewTokens: maxTok,
		Temperature:  req.Temperature,
		TopP:         req.TopP,
		TopK:         req.TopK,
		MinP:         req.MinP,
	}
	if err := params.greedyErr(); err != nil {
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
		job := s.submitPromptJob(r.Context(), "", prompts[0], params, true)
		defer atomic.AddInt64(&s.activeRequests, -1)

		for ev := range job.streamCh {
			if ev.done {
				fmt.Fprintf(w, "data: [DONE]\n\n")
				flusher.Flush()
				return
			}
			payload := map[string]any{
				"id":      job.reqID,
				"object":  "text_completion",
				"model":   modelName,
				"choices": []map[string]any{{"index": 0, "text": ev.tokenText + " ", "finish_reason": nil}},
			}
			b, err := json.Marshal(payload)
			if err != nil {
				return
			}
			fmt.Fprintf(w, "data: %s\n\n", b)
			flusher.Flush()
		}
		return
	}

	job := s.submitPromptJob(r.Context(), "", prompts[0], params, false)
	defer atomic.AddInt64(&s.activeRequests, -1)
	out := <-job.doneCh
	if out.err != nil {
		http.Error(w, out.err.Error(), http.StatusInternalServerError)
		return
	}
	resp := map[string]any{
		"id":     out.resp.MetaInfo.ID,
		"object": "text_completion",
		"model":  modelName,
		"choices": []map[string]any{
			{
				"index":         0,
				"text":          out.resp.Text,
				"output_ids":    out.resp.OutputIDs,
				"finish_reason": out.resp.MetaInfo.FinishReason,
			},
		},
		"usage": map[string]any{
			"prompt_tokens":     out.resp.MetaInfo.PromptTokens,
			"completion_tokens": out.resp.MetaInfo.CompletionTokens,
			"cached_tokens":     out.resp.MetaInfo.CachedTokens,
			"total_tokens":      out.resp.MetaInfo.PromptTokens + out.resp.MetaInfo.CompletionTokens,
		},
	}
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(resp); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
	}
}

func (s *AfmoeHTTPServer) handleOpenAIChatCompletions(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req AfmoeOpenAICompletionRequest
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, fmt.Sprintf("invalid json: %v", err), http.StatusBadRequest)
		return
	}
	var sb strings.Builder
	for _, m := range req.Messages {
		sb.WriteString(m.Role)
		sb.WriteByte(' ')
		sb.WriteString(m.Content)
		sb.WriteByte(' ')
	}
	prompt := afmoeTokenizeText(sb.String())
	maxTok := req.MaxTokens
	if maxTok <= 0 {
		maxTok = s.defaultMaxTokens
	}
	modelName := req.Model
	if modelName == "" {
		modelName = "arcee-ai/Trinity-Mini"
	}
	params := AfmoeSamplingParams{
		MaxNewTokens: maxTok,
		Temperature:  req.Temperature,
		TopP:         req.TopP,
		TopK:         req.TopK,
		MinP:         req.MinP,
	}
	if err := params.greedyErr(); err != nil {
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
		job := s.submitPromptJob(r.Context(), "", prompt, params, true)
		defer atomic.AddInt64(&s.activeRequests, -1)

		for ev := range job.streamCh {
			if ev.done {
				fmt.Fprintf(w, "data: [DONE]\n\n")
				flusher.Flush()
				return
			}
			payload := map[string]any{
				"id":     job.reqID,
				"object": "chat.completion.chunk",
				"model":  modelName,
				"choices": []map[string]any{
					{
						"index":         0,
						"delta":         map[string]any{"content": ev.tokenText + " "},
						"finish_reason": nil,
					},
				},
			}
			b, err := json.Marshal(payload)
			if err != nil {
				return
			}
			fmt.Fprintf(w, "data: %s\n\n", b)
			flusher.Flush()
		}
		return
	}

	job := s.submitPromptJob(r.Context(), "", prompt, params, false)
	defer atomic.AddInt64(&s.activeRequests, -1)
	out := <-job.doneCh
	if out.err != nil {
		http.Error(w, out.err.Error(), http.StatusInternalServerError)
		return
	}
	resp := map[string]any{
		"id":     out.resp.MetaInfo.ID,
		"object": "chat.completion",
		"model":  modelName,
		"choices": []map[string]any{
			{
				"index": 0,
				"message": map[string]any{
					"role":    "assistant",
					"content": out.resp.Text,
				},
				"finish_reason": out.resp.MetaInfo.FinishReason,
			},
		},
		"usage": map[string]any{
			"prompt_tokens":     out.resp.MetaInfo.PromptTokens,
			"completion_tokens": out.resp.MetaInfo.CompletionTokens,
			"cached_tokens":     out.resp.MetaInfo.CachedTokens,
			"total_tokens":      out.resp.MetaInfo.PromptTokens + out.resp.MetaInfo.CompletionTokens,
		},
	}
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(resp); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
	}
}

func (s *AfmoeHTTPServer) handleHealth(w http.ResponseWriter, r *http.Request) {
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(map[string]any{
		"status":         "ok",
		"model_type":     "afmoe",
		"max_batch_size": s.maxBatchSize,
	}); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
	}
}

// AfmoeMetricsPayload is returned by `GET /metrics`.
type AfmoeMetricsPayload struct {
	ActiveRequests     int64   `json:"active_requests"`
	CompletedRequests  int64   `json:"completed_requests"`
	ActiveBatchSize    int64   `json:"active_batch_size"`
	MaxObservedBatch   int64   `json:"max_observed_batch_size"`
	Batch4DecodeSteps  int64   `json:"batch_4_decode_steps"`
	WeightStreams      int64   `json:"weight_streams"`
	WeightReadsSaved   int64   `json:"weight_reads_saved"`
	PrefixCacheLookups int64   `json:"prefix_cache_lookups"`
	PrefixCacheHits    int64   `json:"prefix_cache_hits"`
	PrefixCacheMisses  int64   `json:"prefix_cache_misses"`
	CachedTokensSaved  int64   `json:"cached_tokens_saved"`
	AggregateTokPerSec float64 `json:"aggregate_tok_per_s"`
}

func (s *AfmoeHTTPServer) handleMetrics(w http.ResponseWriter, r *http.Request) {
	engStats := s.engine.Stats()
	cacheStats := s.cache.Stats()
	totalTok := atomic.AddInt64(&s.totalGenTokens, 0)
	wallNs := atomic.AddInt64(&s.totalWallNs, 0)
	var tokPerSec float64
	if wallNs > 0 {
		tokPerSec = float64(totalTok) / (float64(wallNs) / 1e9)
	}
	payload := AfmoeMetricsPayload{
		ActiveRequests:     atomic.AddInt64(&s.activeRequests, 0),
		CompletedRequests:  atomic.AddInt64(&s.completedRequests, 0),
		ActiveBatchSize:    engStats.ActiveBatchSize,
		MaxObservedBatch:   engStats.MaxObservedBatch,
		Batch4DecodeSteps:  engStats.Batch4DecodeSteps,
		WeightStreams:      engStats.WeightStreams,
		WeightReadsSaved:   engStats.WeightReadsSaved,
		PrefixCacheLookups: cacheStats.Lookups,
		PrefixCacheHits:    cacheStats.Hits,
		PrefixCacheMisses:  cacheStats.Misses,
		CachedTokensSaved:  cacheStats.CachedTokensSaved,
		AggregateTokPerSec: tokPerSec,
	}
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(payload); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
	}
}

// AfmoeBenchReport summarizes a concurrent `/generate` benchmark run (such as
// Concurrency=4 benchmarking).
type AfmoeBenchReport struct {
	Concurrency           int                     `json:"concurrency"`
	TotalRequests         int                     `json:"total_requests"`
	MaxNewTokens          int                     `json:"max_new_tokens"`
	TotalPromptTokens     int                     `json:"total_prompt_tokens"`
	TotalCompletionTokens int                     `json:"total_completion_tokens"`
	TotalCachedTokens     int                     `json:"total_cached_tokens"`
	PrefixCacheHitRate    float64                 `json:"prefix_cache_hit_rate"`
	WallClockMs           float64                 `json:"wall_clock_ms"`
	AggregateTokPerSec    float64                 `json:"aggregate_tok_per_s"`
	P50TTFTMs             float64                 `json:"p50_ttft_ms"`
	P95TTFTMs             float64                 `json:"p95_ttft_ms"`
	P50TPOTMs             float64                 `json:"p50_tpot_ms"`
	P95TPOTMs             float64                 `json:"p95_tpot_ms"`
	MeanInterTokenMs      float64                 `json:"mean_inter_token_ms"`
	MaxBatchSizeObserved  int                     `json:"max_batch_size_observed"`
	WeightReuseEfficiency float64                 `json:"weight_reuse_efficiency"`
	Responses             []AfmoeGenerateResponse `json:"responses"`
}

func afmoePercentile(sorted []float64, p float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	if len(sorted) == 1 {
		return sorted[0]
	}
	idx := int(math.Ceil(p*float64(len(sorted)))) - 1
	idx = max(0, min(len(sorted)-1, idx))
	return sorted[idx]
}

// RunAfmoeConcurrencyBenchmark drives `concurrency` (e.g. 4) concurrent HTTP
// `/generate` streams against serverURL and computes TTFT, TPOT, inter-token
// latency, prefix-cache hit rate, batch-4 weight reuse efficiency, and
// aggregate token throughput (`tok/s`).
func RunAfmoeConcurrencyBenchmark(ctx context.Context, serverURL string, concurrency int, prompts [][]int, maxNewTokens int) (*AfmoeBenchReport, error) {
	if concurrency <= 0 {
		concurrency = AfmoeDefaultTargetBatchSize
	}
	if len(prompts) == 0 {
		return nil, errors.New("afmoe benchmark: empty prompts")
	}
	if maxNewTokens <= 0 {
		maxNewTokens = 16
	}
	if ctx == nil {
		ctx = context.Background()
	}

	totalReqs := max(concurrency, len(prompts))
	responses := make([]AfmoeGenerateResponse, totalReqs)
	errs := make([]error, totalReqs)

	client := &http.Client{Timeout: 30 * time.Second}
	endpoint := strings.TrimRight(serverURL, "/") + "/generate"

	startBarrier := make(chan struct{})
	sem := make(chan struct{}, concurrency)
	var wg sync.WaitGroup

	t0 := time.Now()
	for i := 0; i < totalReqs; i++ {
		wg.Add(1)
		go func(reqIdx int) {
			defer wg.Done()
			<-startBarrier
			sem <- struct{}{}
			defer func() { <-sem }()

			prompt := prompts[reqIdx%len(prompts)]
			reqBody := AfmoeGenerateRequest{
				RID:      fmt.Sprintf("bench-c%d-req-%d", concurrency, reqIdx),
				InputIDs: prompt,
				SamplingParams: AfmoeSamplingParams{
					MaxNewTokens: maxNewTokens,
				},
			}
			raw, err := json.Marshal(reqBody)
			if err != nil {
				errs[reqIdx] = err
				return
			}
			httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(raw))
			if err != nil {
				errs[reqIdx] = err
				return
			}
			httpReq.Header.Set("Content-Type", "application/json")
			httpResp, err := client.Do(httpReq)
			if err != nil {
				errs[reqIdx] = err
				return
			}
			defer func() {
				if cerr := httpResp.Body.Close(); cerr != nil && errs[reqIdx] == nil {
					errs[reqIdx] = cerr
				}
			}()
			if httpResp.StatusCode != http.StatusOK {
				bodyBytes, rerr := io.ReadAll(httpResp.Body)
				if rerr != nil {
					errs[reqIdx] = fmt.Errorf("status %d (read body: %w)", httpResp.StatusCode, rerr)
					return
				}
				errs[reqIdx] = fmt.Errorf("status %d: %s", httpResp.StatusCode, string(bodyBytes))
				return
			}
			var parsed AfmoeGenerateResponse
			if err := json.NewDecoder(httpResp.Body).Decode(&parsed); err != nil {
				errs[reqIdx] = err
				return
			}
			responses[reqIdx] = parsed
		}(i)
	}
	close(startBarrier)
	wg.Wait()
	wallDur := time.Since(t0)

	for _, err := range errs {
		if err != nil {
			return nil, fmt.Errorf("afmoe benchmark worker: %w", err)
		}
	}

	var (
		ttfts         []float64
		tpots         []float64
		interLat      []float64
		totalPrompt   int
		totalCompl    int
		totalCached   int
		cacheHits     int
		maxBatchObs   int
		totalBatchSum int
	)
	for _, r := range responses {
		ttfts = append(ttfts, r.MetaInfo.TTFTMs)
		tpots = append(tpots, r.MetaInfo.TPOTMs)
		interLat = append(interLat, r.MetaInfo.InterTokenMs...)
		totalPrompt += r.MetaInfo.PromptTokens
		totalCompl += r.MetaInfo.CompletionTokens
		totalCached += r.MetaInfo.CachedTokens
		if r.MetaInfo.CachedTokens > 0 {
			cacheHits++
		}
		if r.MetaInfo.BatchSize > maxBatchObs {
			maxBatchObs = r.MetaInfo.BatchSize
		}
		totalBatchSum += max(1, r.MetaInfo.BatchSize)
	}
	sort.Float64s(ttfts)
	sort.Float64s(tpots)

	var meanInter float64
	if len(interLat) > 0 {
		var s float64
		for _, v := range interLat {
			s += v
		}
		meanInter = s / float64(len(interLat))
	}
	wallMs := float64(wallDur.Microseconds()) / 1000.0
	if wallMs <= 0 {
		wallMs = 0.01
	}
	aggTokPerSec := float64(totalCompl) / (wallMs / 1000.0)
	avgBatch := float64(totalBatchSum) / float64(len(responses))

	return &AfmoeBenchReport{
		Concurrency:           concurrency,
		TotalRequests:         totalReqs,
		MaxNewTokens:          maxNewTokens,
		TotalPromptTokens:     totalPrompt,
		TotalCompletionTokens: totalCompl,
		TotalCachedTokens:     totalCached,
		PrefixCacheHitRate:    float64(cacheHits) / float64(len(responses)),
		WallClockMs:           wallMs,
		AggregateTokPerSec:    aggTokPerSec,
		P50TTFTMs:             afmoePercentile(ttfts, 0.50),
		P95TTFTMs:             afmoePercentile(ttfts, 0.95),
		P50TPOTMs:             afmoePercentile(tpots, 0.50),
		P95TPOTMs:             afmoePercentile(tpots, 0.95),
		MeanInterTokenMs:      meanInter,
		MaxBatchSizeObserved:  maxBatchObs,
		WeightReuseEfficiency: avgBatch,
		Responses:             responses,
	}, nil
}
