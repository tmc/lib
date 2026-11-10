package model

import (
	"context"
	"crypto/sha256"
	"encoding/binary"
	"errors"
	"fmt"
	"slices"
	"sync"

	"github.com/tmc/lib/nvidia/x/cudakv"
	"github.com/tmc/lib/nvidia/x/egraph/specdecode"
)

// SequencePhase identifies the execution regime of an in-flight sequence in
// [ContinuousBatchScheduler].
type SequencePhase string

const (
	// PhaseChunkedPrefill indicates a sequence processing a slice of its prompt
	// tokens within the step budget.
	PhaseChunkedPrefill SequencePhase = "chunked_prefill"

	// PhaseDecode indicates a sequence generating a single autoregressive token.
	PhaseDecode SequencePhase = "decode"

	// PhaseSpeculativeVerify indicates a sequence verifying a speculative draft
	// token tree alongside its root/bonus token.
	PhaseSpeculativeVerify SequencePhase = "speculative_verify"
)

// RadixNode is a prefix-tree node in [RadixKVTree] mapping a token slice edge
// to shared physical KV page IDs. Every edge is a whole number of pages, and
// children are keyed by their first page of tokens.
type RadixNode struct {
	Tokens     []int
	PageIDs    []int
	PrefixHash [32]byte
	RefCount   int
	LastAccess uint64
	Parent     *RadixNode
	Children   map[string]*RadixNode

	key string // key in Parent.Children
}

// RadixKVTree is a reference-counted prefix-hash radix tree that maps token
// prefixes to shared physical KV cache page IDs and evicts zero-reference leaf
// nodes in LRU order when physical pages are needed.
//
// The pages belong to a [cudakv.BlockAllocator]. The tree holds each page it
// records once, and each sequence of a [ContinuousBatchScheduler] holds the
// pages of its table, so a page returns to the pool when the last of them
// lets go. A page held by more than one is read-only.
type RadixKVTree struct {
	mu        sync.Mutex
	pageSize  int
	blocks    *cudakv.BlockAllocator
	root      *RadixNode
	clock     uint64
	cacheHits int
}

// NewRadixKVTree creates a [RadixKVTree] managing totalPages physical KV pages
// with pageSize tokens per page.
func NewRadixKVTree(totalPages, pageSize int) (*RadixKVTree, error) {
	if totalPages <= 0 {
		return nil, fmt.Errorf("radix kv tree: totalPages %d <= 0", totalPages)
	}
	if pageSize <= 0 {
		pageSize = 16
	}
	return &RadixKVTree{
		pageSize: pageSize,
		blocks:   cudakv.NewBlockAllocator(pageSize, totalPages),
		root: &RadixNode{
			Children: make(map[string]*RadixNode),
		},
	}, nil
}

// PrefixHash computes a deterministic SHA-256 digest over a token prefix.
func PrefixHash(tokens []int) [32]byte {
	h := sha256.New()
	var buf [8]byte
	for _, tok := range tokens {
		binary.LittleEndian.PutUint64(buf[:], uint64(tok))
		_, _ = h.Write(buf[:])
	}
	var sum [32]byte
	copy(sum[:], h.Sum(nil))
	return sum
}

// PageSize returns the number of tokens stored per physical KV page.
func (t *RadixKVTree) PageSize() int {
	if t == nil {
		return 0
	}
	return t.pageSize
}

// FreePages returns the number of unallocated physical KV pages in the pool.
func (t *RadixKVTree) FreePages() int {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.blocks.NumFreeBlocks()
}

// UsedPages returns the number of physical KV pages held by radix tree nodes
// or by sequences.
func (t *RadixKVTree) UsedPages() int {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.blocks.TotalBlocks() - t.blocks.NumFreeBlocks()
}

// CacheHits returns the cumulative count of prefix KV pages reused by
// sequences admitted to a [ContinuousBatchScheduler].
func (t *RadixKVTree) CacheHits() int {
	if t == nil {
		return 0
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.cacheHits
}

// MatchPrefix walks the radix tree for the longest page-aligned prefix of
// tokens, splitting an edge at a page boundary if the match ends inside it, and
// returns the number of matched prefix tokens, the shared physical KV page IDs,
// and the deepest matched [RadixNode].
func (t *RadixKVTree) MatchPrefix(tokens []int) (matchedTokens int, pageIDs []int, node *RadixNode) {
	if t == nil || len(tokens) == 0 {
		return 0, nil, nil
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.matchPrefixLocked(tokens)
}

func (t *RadixKVTree) matchPrefixLocked(tokens []int) (int, []int, *RadixNode) {
	cur := t.root
	t.clock++
	cur.LastAccess = t.clock

	var (
		matched int
		pages   []int
		prefix  []int
	)
	rem := tokens
	for len(rem) >= t.pageSize {
		child, ok := cur.Children[pageKey(rem[:t.pageSize])]
		if !ok {
			break
		}
		// Only whole pages are shared: a page holding a token past the
		// common prefix belongs to the other sequence.
		common := commonPrefixLen(rem, child.Tokens)
		common -= common % t.pageSize
		if common == 0 {
			break
		}
		if common < len(child.Tokens) {
			child = t.splitNodeLocked(cur, child, common)
		}
		t.clock++
		child.LastAccess = t.clock
		prefix = append(prefix, child.Tokens...)
		pages = append(pages, child.PageIDs...)
		matched += len(child.Tokens)
		rem = rem[len(child.Tokens):]
		cur = child
	}
	return matched, pages, cur
}

func (t *RadixKVTree) splitNodeLocked(parent, child *RadixNode, splitToks int) *RadixNode {
	splitPages := splitToks / t.pageSize

	midTokens := slices.Clone(child.Tokens[:splitToks])
	midPages := slices.Clone(child.PageIDs[:splitPages])

	var pathToks []int
	for p := parent; p != nil && p != t.root; p = p.Parent {
		pathToks = append(slices.Clone(p.Tokens), pathToks...)
	}
	pathToks = append(pathToks, midTokens...)

	mid := &RadixNode{
		Tokens:     midTokens,
		PageIDs:    midPages,
		PrefixHash: PrefixHash(pathToks),
		RefCount:   child.RefCount,
		LastAccess: child.LastAccess,
		Children:   make(map[string]*RadixNode, 1),
	}

	child.Tokens = slices.Clone(child.Tokens[splitToks:])
	child.PageIDs = slices.Clone(child.PageIDs[splitPages:])
	t.linkLocked(parent, mid)
	t.linkLocked(mid, child)
	return mid
}

// linkLocked makes child a child of parent, keyed by its first page.
func (t *RadixKVTree) linkLocked(parent, child *RadixNode) {
	child.key = pageKey(child.Tokens[:t.pageSize])
	child.Parent = parent
	parent.Children[child.key] = child
}

// pageKey returns the child key for an edge whose first page is page.
func pageKey(page []int) string {
	b := make([]byte, 0, 1+8*len(page))
	b = append(b, 'p')
	for _, tok := range page {
		b = binary.LittleEndian.AppendUint64(b, uint64(tok))
	}
	return string(b)
}

// InsertPrefix records that pages hold the KV of tokens, one page for each
// page of tokens, and returns the node that ends the recorded prefix. Only
// whole pages are recorded: a trailing partial page stays with its writer.
// Pages for a prefix the tree already records are ignored.
//
// The KV must already be written, or its writes scheduled ahead of any
// reader: [RadixKVTree.MatchPrefix] hands the pages to other sequences,
// which read them and never write them. The tree holds each page it records
// until it evicts the node. The returned node is not retained.
func (t *RadixKVTree) InsertPrefix(tokens, pages []int) (*RadixNode, error) {
	if t == nil {
		return nil, errors.New("radix kv tree: nil tree")
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.insertLocked(tokens, pages)
}

func (t *RadixKVTree) insertLocked(tokens, pages []int) (*RadixNode, error) {
	n := min(len(tokens)/t.pageSize, len(pages))
	tokens = tokens[:n*t.pageSize]
	matched, _, cur := t.matchPrefixLocked(tokens)
	if matched == len(tokens) {
		return cur, nil
	}
	added := pages[matched/t.pageSize : n]
	if err := t.blocks.Retain(added); err != nil {
		return nil, fmt.Errorf("radix kv tree: insert: %w", err)
	}
	leaf := &RadixNode{
		Tokens:     slices.Clone(tokens[matched:]),
		PageIDs:    slices.Clone(added),
		PrefixHash: PrefixHash(tokens),
		LastAccess: t.clock,
		Children:   make(map[string]*RadixNode),
	}
	t.linkLocked(cur, leaf)
	return leaf, nil
}

// Retain increments the reference count for node and all of its ancestors.
func (t *RadixKVTree) Retain(node *RadixNode) {
	if t == nil || node == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.retainLocked(node)
}

func (t *RadixKVTree) retainLocked(node *RadixNode) {
	t.clock++
	for p := node; p != nil && p != t.root; p = p.Parent {
		p.RefCount++
		p.LastAccess = t.clock
	}
}

// Release decrements the reference count for node and all of its ancestors,
// making zero-reference leaves eligible for future LRU eviction.
func (t *RadixKVTree) Release(node *RadixNode) {
	if t == nil || node == nil {
		return
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	t.releaseLocked(node)
}

func (t *RadixKVTree) releaseLocked(node *RadixNode) {
	t.clock++
	for p := node; p != nil && p != t.root; p = p.Parent {
		if p.RefCount > 0 {
			p.RefCount--
		}
		p.LastAccess = t.clock
	}
}

// EvictLRU evicts zero-reference leaf nodes in least-recently-used order until
// at least neededPages physical KV pages have been returned to the free pool.
// Evicting a node frees only the pages no sequence still holds.
func (t *RadixKVTree) EvictLRU(neededPages int) (int, error) {
	if t == nil {
		return 0, errors.New("radix kv tree: nil tree")
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.evictLRULocked(neededPages)
}

func (t *RadixKVTree) evictLRULocked(neededPages int) (int, error) {
	freed := 0
	for freed < neededPages {
		victim := t.findLRUZeroRefLeafLocked(t.root)
		if victim == nil {
			break
		}
		before := t.blocks.NumFreeBlocks()
		if err := t.blocks.Release(victim.PageIDs); err != nil {
			return freed, fmt.Errorf("radix kv tree: evict: %w", err)
		}
		freed += t.blocks.NumFreeBlocks() - before
		delete(victim.Parent.Children, victim.key)
		victim.Parent = nil
	}
	if freed < neededPages {
		return freed, fmt.Errorf("radix kv tree: evicted %d pages, still short of %d needed (active pinned refs prevent eviction)", freed, neededPages)
	}
	return freed, nil
}

// reserveLocked evicts until needed pages are free.
func (t *RadixKVTree) reserveLocked(needed int) error {
	if short := needed - t.blocks.NumFreeBlocks(); short > 0 {
		if _, err := t.evictLRULocked(short); err != nil {
			return fmt.Errorf("radix kv tree: out of physical KV pages: need %d, have %d free: %w", needed, t.blocks.NumFreeBlocks(), err)
		}
	}
	return nil
}

// allocSequence gives sequence key a page table covering tokens. It shares
// the pages of the longest recorded prefix of tokens[:limit], retains that
// prefix's node, and returns the shared pages and the node.
func (t *RadixKVTree) allocSequence(key int64, tokens []int, limit int) ([]int, *RadixNode, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	_, shared, node := t.matchPrefixLocked(tokens[:limit])
	t.retainLocked(node) // so that making room cannot evict the prefix
	needed := (len(tokens)+t.pageSize-1)/t.pageSize - len(shared)
	err := t.reserveLocked(needed)
	if err == nil {
		err = t.blocks.AllocSequence(key, shared, len(tokens))
	}
	if err != nil {
		t.releaseLocked(node)
		return nil, nil, err
	}
	t.cacheHits += len(shared)
	return shared, node, nil
}

// reserve returns the page sequence key writes position pos into,
// extending the sequence by a page when pos starts one.
func (t *RadixKVTree) reserve(key int64, pos int) (int, error) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if n, _ := t.blocks.SequenceLength(key); pos == n && n%t.pageSize == 0 {
		if err := t.reserveLocked(1); err != nil {
			return 0, err
		}
	}
	page, _, err := t.blocks.Reserve(key, pos)
	return page, err
}

// publish records the whole pages of the first written tokens of sequence
// key, so later sequences can share them.
func (t *RadixKVTree) publish(key int64, tokens []int, written int) error {
	t.mu.Lock()
	defer t.mu.Unlock()
	pages, err := t.blocks.Share(key, written)
	if err != nil {
		return err
	}
	_, err = t.insertLocked(tokens[:written], pages)
	return err
}

// table returns sequence key's page table.
func (t *RadixKVTree) table(key int64) []int {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.blocks.Table(key)
}

// freeSequence drops sequence key's hold on its pages.
func (t *RadixKVTree) freeSequence(key int64) {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.blocks.FreeSequence(key)
}

func (t *RadixKVTree) findLRUZeroRefLeafLocked(cur *RadixNode) *RadixNode {
	if cur == nil {
		return nil
	}
	var best *RadixNode
	for _, child := range cur.Children {
		if len(child.Children) == 0 {
			if child.RefCount == 0 && t.freesPageLocked(child) {
				if best == nil || child.LastAccess < best.LastAccess {
					best = child
				}
			}
			continue
		}
		if cand := t.findLRUZeroRefLeafLocked(child); cand != nil {
			if best == nil || cand.LastAccess < best.LastAccess {
				best = cand
			}
		}
	}
	return best
}

// freesPageLocked reports whether evicting n would free a page: whether
// the tree is the only holder of one of n's pages. Evicting a node whose
// pages sequences still hold would free nothing and lose the prefix.
func (t *RadixKVTree) freesPageLocked(n *RadixNode) bool {
	for _, p := range n.PageIDs {
		if h, _ := t.blocks.Holders(p); h == 1 {
			return true
		}
	}
	return false
}

func commonPrefixLen(a, b []int) int {
	n := min(len(a), len(b))
	for i := range n {
		if a[i] != b[i] {
			return i
		}
	}
	return n
}

// InFlightSequence describes a single active request managed by
// [ContinuousBatchScheduler].
type InFlightSequence struct {
	ID             string
	Phase          SequencePhase
	PromptTokens   []int
	PrefillOffset  int
	ChunkBudget    int
	DecodeToken    int
	DraftTokens    []int
	AcceptanceRate float64
	PageIDs        []int
	CachedPages    int
	RadixNode      *RadixNode

	key int64 // the sequence's ID in the tree's page allocator
}

// PackedRow represents one token slot inside a scheduled megakernel batch step.
// Padded rows (`RowIndex >= ActiveTokens`) have `Valid == false`,
// `WriteKV == false`, and `KVPageID == -1` so padded rows never corrupt
// physical KV cache pages.
type PackedRow struct {
	RowIndex int
	Valid    bool
	SeqID    string
	Phase    SequencePhase
	Token    int
	TokenPos int
	KVPageID int
	WriteKV  bool
}

// ScheduledBatchStep records the packed token rows, active-row bitmask, padded
// bucket selection, and megakernel table entry for one continuous-batching step.
type ScheduledBatchStep struct {
	ActiveTokens    int
	BucketM         int
	PaddedRows      int
	ActiveRowMask   uint64
	Rows            []PackedRow
	BucketEntry     *specdecode.BucketMegakernelEntry
	Transition      specdecode.BucketTransition
	PrefixCacheHits int
}

// RowIsActive reports whether row idx is masked active in s.ActiveRowMask.
func (s *ScheduledBatchStep) RowIsActive(idx int) bool {
	if s == nil || idx < 0 || idx >= 64 {
		return false
	}
	return (s.ActiveRowMask & (uint64(1) << uint(idx))) != 0
}

// ContinuousBatchScheduler packs heterogeneous in-flight sequences (chunked
// prefill, single-token decode, and speculative draft trees) into an active
// token step of size M_active, routes M_active to the minimal padded bucket
// B in {1, 2, 4, 8} (B >= M_active) in a [specdecode.MultiBucketMegakernelTable],
// and masks padded rows so they cannot write to physical KV pages.
type ContinuousBatchScheduler struct {
	mu            sync.Mutex
	tree          *RadixKVTree
	table         *specdecode.MultiBucketMegakernelTable
	maxStepTokens int
	sequences     []*InFlightSequence
	lastKey       int64
}

// NewContinuousBatchScheduler constructs a [ContinuousBatchScheduler] backed by
// tree and table. When maxStepTokens <= 0, it defaults to the largest bucket M
// in table (typically 8).
func NewContinuousBatchScheduler(
	tree *RadixKVTree,
	table *specdecode.MultiBucketMegakernelTable,
	maxStepTokens int,
) (*ContinuousBatchScheduler, error) {
	if tree == nil {
		return nil, errors.New("continuous batch scheduler: nil RadixKVTree")
	}
	if table == nil {
		return nil, errors.New("continuous batch scheduler: nil MultiBucketMegakernelTable")
	}
	if maxStepTokens <= 0 {
		for _, e := range table.Entries() {
			if e.Spec.BucketM > maxStepTokens {
				maxStepTokens = e.Spec.BucketM
			}
		}
		if maxStepTokens <= 0 {
			maxStepTokens = 8
		}
	}
	return &ContinuousBatchScheduler{
		tree:          tree,
		table:         table,
		maxStepTokens: maxStepTokens,
	}, nil
}

// Admit registers seq in the scheduler, resolving its prompt tokens through the
// [RadixKVTree] to reuse shared prefix KV pages and allocate pages for any
// uncached suffix. Only whole pages whose KV has been written, or whose
// writes an earlier step scheduled, are shared, and a prefilling sequence
// never shares the page holding its last prompt token. Shared pages are
// read-only: [ContinuousBatchScheduler.ScheduleStep] refuses to write them.
func (s *ContinuousBatchScheduler) Admit(seq *InFlightSequence) error {
	if s == nil {
		return errors.New("continuous batch scheduler: nil scheduler")
	}
	if seq == nil || seq.ID == "" {
		return errors.New("continuous batch scheduler: sequence ID required")
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	for _, existing := range s.sequences {
		if existing.ID == seq.ID {
			return fmt.Errorf("continuous batch scheduler: duplicate sequence ID %q", seq.ID)
		}
	}

	// A sequence that prefills computes at least its last prompt token,
	// whose logits it needs, so it shares only pages before that token.
	// Any other sequence's prompt KV is taken as written.
	prefill := seq.Phase == PhaseChunkedPrefill || seq.Phase == "" && seq.PrefillOffset < len(seq.PromptTokens)
	limit := len(seq.PromptTokens)
	if prefill && limit > 0 {
		limit--
	}
	s.lastKey++
	seq.key = s.lastKey
	shared, node, err := s.tree.allocSequence(seq.key, seq.PromptTokens, limit)
	if err != nil {
		return fmt.Errorf("continuous batch scheduler admit %s: %w", seq.ID, err)
	}
	seq.PageIDs = s.tree.table(seq.key)
	seq.CachedPages = len(shared)
	seq.RadixNode = node
	written := len(seq.PromptTokens)
	if prefill {
		seq.PrefillOffset = max(seq.PrefillOffset, len(shared)*s.tree.PageSize())
		written = seq.PrefillOffset
	}
	if err := s.tree.publish(seq.key, seq.PromptTokens, written); err != nil {
		s.tree.Release(node)
		s.tree.freeSequence(seq.key)
		return fmt.Errorf("continuous batch scheduler admit %s: %w", seq.ID, err)
	}
	if seq.Phase == "" {
		if seq.PrefillOffset < len(seq.PromptTokens) {
			seq.Phase = PhaseChunkedPrefill
		} else if len(seq.DraftTokens) > 0 {
			seq.Phase = PhaseSpeculativeVerify
		} else {
			seq.Phase = PhaseDecode
		}
	}
	s.sequences = append(s.sequences, seq)
	return nil
}

// Complete finishes seqID, releasing its pinned [RadixNode] reference count so
// its KV pages can be shared by future prefixes or evicted under memory pressure.
func (s *ContinuousBatchScheduler) Complete(seqID string) error {
	if s == nil {
		return errors.New("continuous batch scheduler: nil scheduler")
	}
	s.mu.Lock()
	defer s.mu.Unlock()

	for i, seq := range s.sequences {
		if seq.ID == seqID {
			if seq.RadixNode != nil {
				s.tree.Release(seq.RadixNode)
				seq.RadixNode = nil
			}
			s.tree.freeSequence(seq.key)
			s.sequences = append(s.sequences[:i], s.sequences[i+1:]...)
			return nil
		}
	}
	return fmt.Errorf("continuous batch scheduler: sequence %q not found", seqID)
}

// Check verifies the scheduler's page ownership: the page allocator's
// invariants hold (see [cudakv.BlockAllocator.Check]), each sequence's
// PageIDs is its page table, and every page is held exactly once by each
// radix tree node and each sequence that has it, so no page leaks and none
// is freed while in use.
func (s *ContinuousBatchScheduler) Check() error {
	if s == nil {
		return errors.New("continuous batch scheduler: nil scheduler")
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	t := s.tree
	t.mu.Lock()
	defer t.mu.Unlock()
	if err := t.blocks.Check(); err != nil {
		return fmt.Errorf("continuous batch scheduler: %w", err)
	}
	holds := make([]int, t.blocks.TotalBlocks())
	var walk func(n *RadixNode)
	walk = func(n *RadixNode) {
		for _, p := range n.PageIDs {
			holds[p]++
		}
		for _, c := range n.Children {
			walk(c)
		}
	}
	walk(t.root)
	for _, seq := range s.sequences {
		table := t.blocks.Table(seq.key)
		if !slices.Equal(seq.PageIDs, table) {
			return fmt.Errorf("continuous batch scheduler: sequence %s has pages %v, table %v", seq.ID, seq.PageIDs, table)
		}
		for _, p := range table {
			holds[p]++
		}
	}
	for p, want := range holds {
		if got, _ := t.blocks.Holders(p); got != want {
			return fmt.Errorf("continuous batch scheduler: page %d has %d holders, want %d", p, got, want)
		}
	}
	return nil
}

// SelectMinimalBucket returns the smallest bucket B in {1, 2, 4, 8} (or from
// the table's configured buckets) satisfying B >= activeM.
func (s *ContinuousBatchScheduler) SelectMinimalBucket(activeM int) (*specdecode.BucketMegakernelEntry, int, error) {
	if s == nil || s.table == nil {
		return nil, 0, errors.New("continuous batch scheduler: nil table")
	}
	if activeM <= 0 {
		return nil, 0, fmt.Errorf("continuous batch scheduler: activeM %d <= 0", activeM)
	}
	entries := s.table.Entries()
	if len(entries) == 0 {
		return nil, 0, errors.New("continuous batch scheduler: multi-bucket table has no entries")
	}
	for _, e := range entries {
		if e.Spec.BucketM >= activeM {
			return e, e.Spec.BucketM, nil
		}
	}
	last := entries[len(entries)-1]
	if activeM > last.Spec.BucketM {
		return nil, 0, fmt.Errorf("continuous batch scheduler: activeM %d exceeds max bucket M=%d", activeM, last.Spec.BucketM)
	}
	return last, last.Spec.BucketM, nil
}

// ScheduleStep packs active sequences into an execution step of size M_active,
// routes M_active through the [specdecode.MultiBucketMegakernelTable] to select
// the minimal padded bucket B >= M_active, and populates the active-row mask
// so padded rows [M_active, B) have WriteKV=false and KVPageID=-1.
func (s *ContinuousBatchScheduler) ScheduleStep(ctx context.Context) (*ScheduledBatchStep, error) {
	if s == nil {
		return nil, errors.New("continuous batch scheduler: nil scheduler")
	}
	if ctx == nil {
		ctx = context.Background()
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if len(s.sequences) == 0 {
		return nil, errors.New("continuous batch scheduler: no active sequences to schedule")
	}

	var (
		validRows  []PackedRow
		totalHits  int
		acceptSum  float64
		acceptCnt  int
		stepBudget = s.maxStepTokens
	)

	// pageForPos returns the page seq writes position pos into, extending
	// seq's table when pos starts a page. It refuses a page seq shares.
	pageForPos := func(seq *InFlightSequence, pos int) (int, error) {
		page, err := s.tree.reserve(seq.key, pos)
		if err != nil {
			return 0, fmt.Errorf("continuous batch scheduler: sequence %s position %d: %w", seq.ID, pos, err)
		}
		seq.PageIDs = s.tree.table(seq.key)
		return page, nil
	}

	for _, seq := range s.sequences {
		if len(validRows) >= stepBudget {
			break
		}
		remBudget := stepBudget - len(validRows)
		totalHits += seq.CachedPages

		switch seq.Phase {
		case PhaseDecode:
			pos := len(seq.PromptTokens)
			page, err := pageForPos(seq, pos)
			if err != nil {
				return nil, err
			}
			validRows = append(validRows, PackedRow{
				RowIndex: len(validRows),
				Valid:    true,
				SeqID:    seq.ID,
				Phase:    PhaseDecode,
				Token:    seq.DecodeToken,
				TokenPos: pos,
				KVPageID: page,
				WriteKV:  true,
			})

		case PhaseSpeculativeVerify:
			// The root is always verified; token ID 0 is a valid root.
			toks := append([]int{seq.DecodeToken}, seq.DraftTokens...)
			if len(toks) > remBudget {
				toks = toks[:remBudget]
			}
			basePos := len(seq.PromptTokens)
			for i, tok := range toks {
				pos := basePos + i
				page, err := pageForPos(seq, pos)
				if err != nil {
					return nil, err
				}
				validRows = append(validRows, PackedRow{
					RowIndex: len(validRows),
					Valid:    true,
					SeqID:    seq.ID,
					Phase:    PhaseSpeculativeVerify,
					Token:    tok,
					TokenPos: pos,
					KVPageID: page,
					WriteKV:  true,
				})
			}
			if seq.AcceptanceRate > 0 {
				acceptSum += seq.AcceptanceRate
				acceptCnt++
			}

		case PhaseChunkedPrefill:
			remPrompt := len(seq.PromptTokens) - seq.PrefillOffset
			if remPrompt <= 0 {
				seq.Phase = PhaseDecode
				pos := len(seq.PromptTokens)
				page, err := pageForPos(seq, pos)
				if err != nil {
					return nil, err
				}
				validRows = append(validRows, PackedRow{
					RowIndex: len(validRows),
					Valid:    true,
					SeqID:    seq.ID,
					Phase:    PhaseDecode,
					Token:    seq.DecodeToken,
					TokenPos: pos,
					KVPageID: page,
					WriteKV:  true,
				})
				continue
			}
			chunk := seq.ChunkBudget
			if chunk <= 0 || chunk > remPrompt {
				chunk = remPrompt
			}
			if chunk > remBudget {
				chunk = remBudget
			}
			for i := range chunk {
				pos := seq.PrefillOffset + i
				tok := seq.PromptTokens[pos]
				page, err := pageForPos(seq, pos)
				if err != nil {
					return nil, err
				}
				validRows = append(validRows, PackedRow{
					RowIndex: len(validRows),
					Valid:    true,
					SeqID:    seq.ID,
					Phase:    PhaseChunkedPrefill,
					Token:    tok,
					TokenPos: pos,
					KVPageID: page,
					WriteKV:  true,
				})
			}
			seq.PrefillOffset += chunk
			if err := s.tree.publish(seq.key, seq.PromptTokens, seq.PrefillOffset); err != nil {
				return nil, fmt.Errorf("continuous batch scheduler: sequence %s: %w", seq.ID, err)
			}
			if seq.PrefillOffset >= len(seq.PromptTokens) {
				seq.Phase = PhaseDecode
			}
		}
	}

	activeM := len(validRows)
	if activeM == 0 {
		return nil, errors.New("continuous batch scheduler: step packed 0 active tokens")
	}

	minEntry, bucketM, err := s.SelectMinimalBucket(activeM)
	if err != nil {
		return nil, err
	}

	// Route through the MultiBucketMegakernelTable controller so adaptive
	// bucket telemetry and hot-swap hooks stay synchronized with B >= M_active.
	avgAccept := 0.85
	if acceptCnt > 0 {
		avgAccept = acceptSum / float64(acceptCnt)
	}
	if activeM <= 2 && acceptCnt == 0 {
		avgAccept = 0.25
	}
	_, trans, obsErr := s.table.ObserveAndSelect(ctx, activeM-1, avgAccept)
	if obsErr != nil {
		return nil, fmt.Errorf("continuous batch scheduler bucket route: %w", obsErr)
	}
	if ctrl := s.table.Controller(); ctrl != nil && trans.NewBucket.BucketM != bucketM {
		if switched, sErr := ctrl.SwitchBucket(ctx, minEntry.Spec); sErr == nil {
			trans = switched
		}
	}

	rows := make([]PackedRow, bucketM)
	var mask uint64
	for i := range bucketM {
		if i < activeM {
			rows[i] = validRows[i]
			rows[i].RowIndex = i
			if i < 64 {
				mask |= uint64(1) << uint(i)
			}
		} else {
			rows[i] = PackedRow{
				RowIndex: i,
				Valid:    false,
				SeqID:    "",
				Token:    0,
				TokenPos: -1,
				KVPageID: -1,
				WriteKV:  false,
			}
		}
	}

	return &ScheduledBatchStep{
		ActiveTokens:    activeM,
		BucketM:         bucketM,
		PaddedRows:      bucketM - activeM,
		ActiveRowMask:   mask,
		Rows:            rows,
		BucketEntry:     minEntry,
		Transition:      trans,
		PrefixCacheHits: totalHits,
	}, nil
}
