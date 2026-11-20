// SPDX-License-Identifier: Apache-2.0

package wavepp

import (
	"errors"
	"fmt"
	"slices"
	"sync"

	"github.com/tmc/lib/nvidia/x/nn/kv"
)

var (
	// ErrUninitialized reports a call on a zero-value Coordinator.
	ErrUninitialized = errors.New("wavepp: coordinator not initialized")
	// ErrInsufficientCapacity reports that at least one stage could not escrow
	// the suffix blocks required for admission.
	ErrInsufficientCapacity = errors.New("wavepp: insufficient stage capacity for escrow")
	// ErrCapacityFloor reports that an operation would drop unreserved free
	// blocks below a stage's CapacityFloor.
	ErrCapacityFloor = errors.New("wavepp: stage capacity floor violated")
	// ErrNoVictimReplacement reports that a matched victim block had no
	// unpinned replacement above CapacityFloor.
	ErrNoVictimReplacement = errors.New("wavepp: no replacement victim available")
	// ErrAdmissionCap reports that MaxConcurrentLeases or wave token headroom
	// blocked admission while other requests are active.
	ErrAdmissionCap = errors.New("wavepp: admission lease cap reached")
	// ErrEndpointMismatch reports that a stage's reuse endpoint disagreed with
	// the request's committed endpoint.
	ErrEndpointMismatch = errors.New("wavepp: stage reuse endpoint mismatch")
	// ErrRequestNotFound reports an unknown request ID.
	ErrRequestNotFound = errors.New("wavepp: request not found")
)

// StageConfig configures one pipeline stage's independent KV block pool.
type StageConfig struct {
	// Layers is the number of transformer layers hosted on this stage.
	// Optional metadata (defaults to 1 if zero); unequal layer counts produce
	// unequal TotalBlocks across stages.
	Layers int
	// TotalBlocks is the physical block capacity of this stage's BlockAllocator.
	// Ignored if Allocator is non-nil.
	TotalBlocks int
	// Allocator is an optional pre-created *kv.BlockAllocator for this stage.
	// If nil, NewCoordinator creates kv.NewBlockAllocator(cfg.BlockSize, TotalBlocks).
	Allocator *kv.BlockAllocator
	// CapacityFloor is the minimum number of unreserved free blocks that must
	// remain on this stage after admission and victim substitution.
	CapacityFloor int
	// EvictionOrder selects eviction priority among unpinned cached blocks.
	// Defaults to kv.LRUOrder{}.
	EvictionOrder kv.EvictionOrder
	// MaxEndpoint optionally caps the largest reuse endpoint <= candidate this
	// stage can pin (for example, sparse recurrent-state checkpoints).
	MaxEndpoint func(reqID int64, candidate int) int
	// RecurrentCheckpoints optionally reports whether a 1-indexed block depth
	// stores a sparse recurrent-state checkpoint on this stage. When non-nil
	// and Config.HintShards > 0, the stage's ShardedHintIndex also indexes
	// HintWindowRecurrent and performs reverse sparse scanning during HintEndpoint.
	RecurrentCheckpoints func(depthBlocks int) bool
}

// Ledger records acquire and release events for WavePP resources (leases,
// escrow units, tree pins, cache pins, and materialized sequences).
// *budget.Ledger from github.com/tmc/fuzztape/budget satisfies this interface.
type Ledger interface {
	Acquire(name string)
	Release(name string)
}

// Config configures a WavePP admission [Coordinator].
type Config struct {
	// BlockSize is the number of tokens per KV block (B >= 1).
	BlockSize int
	// Stages defines the P >= 1 pipeline stages in execution order [0, P).
	Stages []StageConfig
	// Tree is an optional shared *kv.RadixTree. If nil, NewCoordinator creates
	// one with MaxNodes and BlockSize.
	Tree *kv.RadixTree
	// MaxNodes bounds stored segments in the shared RadixTree when Tree is nil.
	// Defaults to max(256, 4*maxTotalBlocks).
	MaxNodes int
	// MaxConcurrentLeases caps concurrent requests holding admission leases.
	// Zero disables the lease-count cap.
	MaxConcurrentLeases int
	// WaveTokenBudget is M, the per-wave token budget. When > 0, normal
	// admission requires total in-flight suffix tokens <= 2*P*M, with a
	// single-oversized-request bypass when no other requests are active.
	WaveTokenBudget int
	// Ledger optionally tracks every resource acquire and release so tests
	// (e.g. fuzztape/budget.Ledger) can assert zero leaked leases, escrows,
	// or pins at drain.
	Ledger Ledger
	// MultiBlockNodes inserts each finished sequence's unshared whole blocks
	// into the shared RadixTree in a single multi-block call (matching
	// examples/llama-infer/prefix_cache_paged.go granularity) rather than one
	// node per block.
	MultiBlockNodes bool
	// HintShards enables a per-stage ShardedHintIndex (WavePP §4.3) with the
	// given shard count (rounded up to a power of two). Zero disables the
	// advisory hint index.
	HintShards int
	// HintSalt is an optional salt mixed into chained prefix hashes (Eq. 5).
	HintSalt uint64
}

// Admission describes a committed request admission across all P stages.
type Admission struct {
	ReqID        int64
	Tokens       int
	Endpoint     int // committed reuse endpoint e in whole blocks, equal on all stages
	SuffixBlocks int // N_suf(e) required per stage
	Rounds       int // monotone reconciliation rounds taken
}

// Stats reports cumulative admission and eviction counts.
type Stats struct {
	Admissions         int
	AdmissionRejects   int
	Materializations   int
	Finishes           int
	Cancellations      int
	Substitutions      int
	ReconcileRounds    int
	ReconcileTrims     int
	StageEvictions     int
	TreeEvictions      int
	OversizedBypasses  int
	HintBoundedAdmits  int
	HintStaleOver      int
}

// StageSnapshot summarizes one stage's observable pool state.
type StageSnapshot struct {
	Stage         int
	Layers        int
	TotalBlocks   int
	FreeBlocks    int
	Floor         int
	FreeEscrowed  int
	VictimEscrows int
	CachedBlocks  int
	ActiveLeases  int
	ActiveSeqs    int
}

type reqPhase int

const (
	phasePending   reqPhase = iota // in step-by-step admission before CommitAdmit
	phaseAdmitted                  // committed across all stages; waiting/executing materialization
)

type requestState struct {
	id              int64
	tokens          []int32
	phase           reqPhase
	candEndpoint    int // current reconciliation upper bound
	endpoint        int // committed endpoint (valid in phaseAdmitted)
	suffixNeeded    int // N_suf(endpoint)
	oversizedBypass bool
	rounds          int
	radixNode       *kv.RadixNode
	radixLIDs       []int // logical IDs pinned in shared RadixTree by radixNode
	stageEndpoints  []int // per-stage pinned endpoint e_s
	stageLeased     []bool
	leasedLIDs      [][]int // per-stage leased logical block IDs
	leasedPhys      [][]int // per-stage leased physical block IDs
	escrows         []stageEscrow
	stageEscrowed   []bool
	materialized    []bool
	waves           []int // wave index completed per stage
	matTables       [][]int
}

func (r *requestState) requiredSuffix(blockSize int) int {
	if r.phase == phaseAdmitted {
		return r.suffixNeeded
	}
	return SuffixBlocks(len(r.tokens), r.candEndpoint, blockSize)
}

type stagePool struct {
	layers               int
	alloc                *kv.BlockAllocator
	floor                int
	evictOrder           kv.EvictionOrder
	maxEndpoint          func(reqID int64, candidate int) int
	recurrentCheckpoints func(depthBlocks int) bool
	cached               map[int]*cachedBlock
	physToLogical        map[int]int
	leaseCounts          map[int]int
	seqCounts            map[int]int
	victimOwner          map[int]int64
	freeEscrowed         int
	clock                uint64
}

type cachedBlock struct {
	logicalID      int
	phys           int
	parentID       int
	depth          int
	lastUsed       uint64
	hintKey        HintKey
	hasHint        bool
	hasRecurrentPt bool
}

// Coordinator coordinates multi-stage WavePP prefix-cache admission over one
// shared [kv.RadixTree] and P per-stage [kv.BlockAllocator] pools.
// Safe for concurrent use; every exported method acquires the coordinator lock.
type Coordinator struct {
	mu                  sync.Mutex
	initialized         bool
	blockSize           int
	tree                *kv.RadixTree
	stages              []*stagePool
	maxConcurrentLeases int
	waveTokenBudget     int

	nextLogicalID int
	treePins      map[int]int // logicalID -> number of active RadixTree lease pins
	reqs          map[int64]*requestState
	stats         Stats

	subLog           []SubstitutionEvent
	subOrderViolated bool
	observer          func(SubstitutionEvent)
	ledger            Ledger
	multiBlockNodes   bool
	hintIndices       []*ShardedHintIndex // immutable slice set in NewCoordinator
	stageHasRecurrent []bool              // immutable slice set in NewCoordinator
	hintSalt          uint64
}

func (c *Coordinator) ledgerAcquire(name string) {
	if c.ledger != nil {
		c.ledger.Acquire(name)
	}
}

func (c *Coordinator) ledgerRelease(name string) {
	if c.ledger != nil {
		c.ledger.Release(name)
	}
}

func (c *Coordinator) ledgerAcquireN(name string, n int) {
	if c.ledger == nil {
		return
	}
	for range n {
		c.ledger.Acquire(name)
	}
}

func (c *Coordinator) ledgerReleaseN(name string, n int) {
	if c.ledger == nil {
		return
	}
	for range n {
		c.ledger.Release(name)
	}
}

// NewCoordinator constructs a WavePP admission coordinator over cfg.Stages.
func NewCoordinator(cfg Config) (*Coordinator, error) {
	if cfg.BlockSize <= 0 {
		return nil, fmt.Errorf("wavepp: invalid block size %d", cfg.BlockSize)
	}
	if len(cfg.Stages) == 0 {
		return nil, fmt.Errorf("wavepp: at least one stage required")
	}
	if cfg.MaxConcurrentLeases < 0 || cfg.WaveTokenBudget < 0 {
		return nil, fmt.Errorf("wavepp: negative admission cap (leases=%d, budget=%d)", cfg.MaxConcurrentLeases, cfg.WaveTokenBudget)
	}
	if cfg.HintShards < 0 {
		return nil, fmt.Errorf("wavepp: negative hint shards %d", cfg.HintShards)
	}

	stages := make([]*stagePool, len(cfg.Stages))
	var hintIndices []*ShardedHintIndex
	var stageHasRecurrent []bool
	if cfg.HintShards > 0 {
		hintIndices = make([]*ShardedHintIndex, len(cfg.Stages))
		stageHasRecurrent = make([]bool, len(cfg.Stages))
	}
	maxCap := 0
	for i, sc := range cfg.Stages {
		alloc := sc.Allocator
		if alloc == nil {
			if sc.TotalBlocks <= 0 {
				return nil, fmt.Errorf("wavepp: stage %d invalid total blocks %d", i, sc.TotalBlocks)
			}
			alloc = kv.NewBlockAllocator(cfg.BlockSize, sc.TotalBlocks)
		} else if alloc.BlockSize() != cfg.BlockSize {
			return nil, fmt.Errorf("wavepp: stage %d allocator block size %d != %d", i, alloc.BlockSize(), cfg.BlockSize)
		}
		if err := alloc.Check(); err != nil {
			return nil, fmt.Errorf("wavepp: stage %d allocator invalid: %w", i, err)
		}
		if sc.CapacityFloor < 0 || sc.CapacityFloor > alloc.TotalBlocks() {
			return nil, fmt.Errorf("wavepp: stage %d capacity floor %d out of [0,%d]", i, sc.CapacityFloor, alloc.TotalBlocks())
		}
		layers := sc.Layers
		if layers <= 0 {
			layers = 1
		}
		if alloc.TotalBlocks() > maxCap {
			maxCap = alloc.TotalBlocks()
		}
		stages[i] = &stagePool{
			layers:               layers,
			alloc:                alloc,
			floor:                sc.CapacityFloor,
			evictOrder:           sc.EvictionOrder,
			maxEndpoint:          sc.MaxEndpoint,
			recurrentCheckpoints: sc.RecurrentCheckpoints,
			cached:               make(map[int]*cachedBlock),
			physToLogical:        make(map[int]int),
			leaseCounts:          make(map[int]int),
			seqCounts:            make(map[int]int),
			victimOwner:          make(map[int]int64),
		}
		if cfg.HintShards > 0 {
			hintIndices[i] = NewShardedHintIndex(cfg.HintShards)
			stageHasRecurrent[i] = sc.RecurrentCheckpoints != nil
		}
	}

	tree := cfg.Tree
	if tree == nil {
		maxNodes := cfg.MaxNodes
		if maxNodes <= 0 {
			maxNodes = max(256, 4*maxCap)
		}
		tree = kv.NewRadixTree(maxNodes, cfg.BlockSize)
	} else if tree.TokensPerBlock != cfg.BlockSize {
		return nil, fmt.Errorf("wavepp: tree tokens per block %d != %d", tree.TokensPerBlock, cfg.BlockSize)
	}

	return &Coordinator{
		initialized:         true,
		blockSize:           cfg.BlockSize,
		tree:                tree,
		stages:              stages,
		maxConcurrentLeases: cfg.MaxConcurrentLeases,
		waveTokenBudget:     cfg.WaveTokenBudget,
		nextLogicalID:       1,
		treePins:            make(map[int]int),
		reqs:                make(map[int64]*requestState),
		ledger:              cfg.Ledger,
		multiBlockNodes:     cfg.MultiBlockNodes,
		hintIndices:         hintIndices,
		stageHasRecurrent:   stageHasRecurrent,
		hintSalt:            cfg.HintSalt,
	}, nil
}

// SetSubstitutionObserver registers an optional callback invoked for every
// acquire, release, and rollback micro-step during victim substitution.
func (c *Coordinator) SetSubstitutionObserver(fn func(SubstitutionEvent)) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.observer = fn
}

// NumStages returns the number of pipeline stages P.
func (c *Coordinator) NumStages() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return len(c.stages)
}

// BlockSize returns the number of tokens per KV block.
func (c *Coordinator) BlockSize() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.blockSize
}

// Allocator returns stage s's underlying BlockAllocator, or nil if out of range.
func (c *Coordinator) Allocator(stage int) *kv.BlockAllocator {
	c.mu.Lock()
	defer c.mu.Unlock()
	if stage < 0 || stage >= len(c.stages) {
		return nil
	}
	return c.stages[stage].alloc
}

// Tree returns the shared RadixTree.
func (c *Coordinator) Tree() *kv.RadixTree {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.tree
}

// Stats returns a copy of the coordinator's cumulative counters.
func (c *Coordinator) Stats() Stats {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.stats
}

// SubstitutionLog returns a copy of recorded substitution micro-steps.
func (c *Coordinator) SubstitutionLog() []SubstitutionEvent {
	c.mu.Lock()
	defer c.mu.Unlock()
	return slices.Clone(c.subLog)
}

// Snapshot returns per-stage pool accounting snapshots.
func (c *Coordinator) Snapshot() []StageSnapshot {
	c.mu.Lock()
	defer c.mu.Unlock()
	out := make([]StageSnapshot, len(c.stages))
	for s, st := range c.stages {
		activeLeases, activeSeqs := 0, 0
		for _, r := range c.reqs {
			if r.stageLeased[s] && !r.materialized[s] {
				activeLeases++
			}
			if r.materialized[s] {
				activeSeqs++
			}
		}
		out[s] = StageSnapshot{
			Stage:         s,
			Layers:        st.layers,
			TotalBlocks:   st.alloc.TotalBlocks(),
			FreeBlocks:    st.alloc.NumFreeBlocks(),
			Floor:         st.floor,
			FreeEscrowed:  st.freeEscrowed,
			VictimEscrows: len(st.victimOwner),
			CachedBlocks:  len(st.cached),
			ActiveLeases:  activeLeases,
			ActiveSeqs:    activeSeqs,
		}
	}
	return out
}

func (c *Coordinator) checkInitLocked() error {
	if c == nil || !c.initialized {
		return ErrUninitialized
	}
	return nil
}

func (c *Coordinator) checkStageLocked(stage int) error {
	if stage < 0 || stage >= len(c.stages) {
		return fmt.Errorf("wavepp: stage %d out of range [0,%d)", stage, len(c.stages))
	}
	return nil
}

// activeLeaseRequestsLocked counts requests currently holding an unmaterialized
// lease on at least one stage.
func (c *Coordinator) activeLeaseRequestsLocked() int {
	n := 0
	for _, r := range c.reqs {
		if r.phase == phasePending {
			n++
			continue
		}
		for s := range c.stages {
			if !r.materialized[s] {
				n++
				break
			}
		}
	}
	return n
}

func (c *Coordinator) inFlightSuffixTokensLocked() int {
	total := 0
	for _, r := range c.reqs {
		if r.phase == phaseAdmitted {
			rem := len(r.tokens) - r.endpoint*c.blockSize
			if rem > 0 {
				total += rem
			}
		}
	}
	return total
}

// Admit runs the complete WavePP admission protocol for reqID across all P
// stages: shared-index acquire, per-stage lease with victim substitution,
// monotone endpoint reconciliation, per-stage capacity escrow, and commit.
// On any failure, escrow and then lease are released on every stage, followed
// by the shared index pin.
func (c *Coordinator) Admit(reqID int64, tokens []int32) (*Admission, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.checkInitLocked(); err != nil {
		return nil, err
	}
	return c.admitLocked(reqID, tokens, -1)
}

func (c *Coordinator) admitLocked(reqID int64, tokens []int32, hintEndpoint int) (*Admission, error) {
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

// BeginAdmit starts a step-by-step admission transaction for reqID by acquiring
// a candidate prefix pin on the shared RadixTree and substituting any
// conflicted escrowed victims across stages.
func (c *Coordinator) BeginAdmit(reqID int64, tokens []int32) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.checkInitLocked(); err != nil {
		return 0, err
	}
	if err := c.beginAdmitLocked(reqID, tokens); err != nil {
		c.stats.AdmissionRejects++
		return 0, err
	}
	return c.reqs[reqID].candEndpoint, nil
}

func (c *Coordinator) beginAdmitLocked(reqID int64, tokens []int32) error {
	return c.beginAdmitBoundedLocked(reqID, tokens, MaxReuseBlocks(len(tokens), c.blockSize))
}

// LeaseStage executes stage s's lease step for pending request reqID: it
// determines the longest resident prefix e_s <= candEndpoint on stage s,
// retains those blocks in BlockAllocator_s, and returns e_s.
func (c *Coordinator) LeaseStage(reqID int64, stage int) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.checkInitLocked(); err != nil {
		return 0, err
	}
	if err := c.checkStageLocked(stage); err != nil {
		return 0, err
	}
	req, ok := c.reqs[reqID]
	if !ok || req.phase != phasePending {
		return 0, ErrRequestNotFound
	}
	return c.leaseStageLocked(req, stage)
}

func (c *Coordinator) leaseStageLocked(req *requestState, stage int) (int, error) {
	st := c.stages[stage]
	target := req.candEndpoint

	// Find longest contiguous prefix of req.radixLIDs[:target] resident on stage s.
	avail := 0
	for avail < target {
		if _, ok := st.cached[req.radixLIDs[avail]]; !ok {
			break
		}
		avail++
	}
	if st.maxEndpoint != nil {
		capped := st.maxEndpoint(req.id, target)
		if capped < 0 || capped > target {
			return 0, fmt.Errorf("wavepp: stage %d MaxEndpoint returned %d outside [0,%d]", stage, capped, target)
		}
		if capped < avail {
			avail = capped
		}
	}

	if req.stageLeased[stage] {
		// Re-leasing on a subsequent reconciliation round: trim if avail < existing.
		cur := len(req.leasedLIDs[stage])
		if avail > cur {
			avail = cur
		}
		if avail < cur {
			if err := c.trimStageLeaseLocked(req, stage, avail); err != nil {
				return 0, err
			}
		}
		req.stageEndpoints[stage] = avail
		return avail, nil
	}

	// First round on stage s: substitute any victim conflicts, then Retain phys[:avail].
	lids := slices.Clone(req.radixLIDs[:avail])
	if len(lids) > 0 {
		if _, err := c.substituteVictimsLocked(stage, lids, nil); err != nil {
			return 0, err
		}
	}
	phys := make([]int, len(lids))
	for i, lid := range lids {
		entry := st.cached[lid]
		st.clock++
		entry.lastUsed = st.clock
		phys[i] = entry.phys
	}
	if len(phys) > 0 {
		if err := st.alloc.Retain(phys); err != nil {
			return 0, fmt.Errorf("wavepp: stage %d retain lease: %w", stage, err)
		}
		for _, p := range phys {
			st.leaseCounts[p]++
			c.ledgerAcquire("stage-lease")
		}
	}
	req.leasedLIDs[stage] = lids
	req.leasedPhys[stage] = phys
	req.stageEndpoints[stage] = avail
	req.stageLeased[stage] = true
	return avail, nil
}

// trimStageLeaseLocked trims req's lease on stage s down to newEndpoint < len(leased).
func (c *Coordinator) trimStageLeaseLocked(req *requestState, stage, newEndpoint int) error {
	st := c.stages[stage]
	cur := len(req.leasedPhys[stage])
	if newEndpoint >= cur {
		return nil
	}
	dropPhys := req.leasedPhys[stage][newEndpoint:]
	if err := st.alloc.Release(dropPhys); err != nil {
		return fmt.Errorf("wavepp: stage %d trim lease: %w", stage, err)
	}
	for _, p := range dropPhys {
		st.leaseCounts[p]--
		if st.leaseCounts[p] == 0 {
			delete(st.leaseCounts, p)
		}
		c.ledgerRelease("stage-lease")
	}
	req.leasedLIDs[stage] = req.leasedLIDs[stage][:newEndpoint]
	req.leasedPhys[stage] = req.leasedPhys[stage][:newEndpoint]
	req.stageEndpoints[stage] = newEndpoint
	c.stats.ReconcileTrims++
	return nil
}

// trimTreePinLocked narrows req's RadixTree pin from len(radixLIDs) down to
// newEndpoint, acquiring the shorter pin BEFORE releasing the longer one.
func (c *Coordinator) trimTreePinLocked(req *requestState, newEndpoint int) {
	if newEndpoint >= len(req.radixLIDs) {
		return
	}
	oldNode := req.radixNode
	oldLIDs := req.radixLIDs

	if newEndpoint == 0 {
		c.tree.Release(oldNode)
		for _, lid := range oldLIDs {
			c.decTreePinLocked(lid)
		}
		req.radixNode = nil
		req.radixLIDs = nil
		return
	}

	// Acquire shorter prefix BEFORE releasing oldNode (zero unpinned gap).
	_, newLIDs, newNode := c.tree.Acquire(req.tokens[:newEndpoint*c.blockSize])
	for _, lid := range newLIDs {
		c.incTreePinLocked(lid)
	}
	c.tree.Release(oldNode)
	for _, lid := range oldLIDs {
		c.decTreePinLocked(lid)
	}
	req.radixNode = newNode
	req.radixLIDs = slices.Clone(newLIDs)
}

func (c *Coordinator) incTreePinLocked(lid int) {
	c.treePins[lid]++
	c.ledgerAcquire("tree-pin")
}

func (c *Coordinator) decTreePinLocked(lid int) {
	c.treePins[lid]--
	if c.treePins[lid] == 0 {
		delete(c.treePins, lid)
	}
	c.ledgerRelease("tree-pin")
}

// ReconcileRound runs one round of monotone reconciliation for pending request
// reqID after every stage has executed LeaseStage for the current round.
// It returns (nextEndpoint, converged, err).
func (c *Coordinator) ReconcileRound(reqID int64) (int, bool, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.checkInitLocked(); err != nil {
		return 0, false, err
	}
	req, ok := c.reqs[reqID]
	if !ok || req.phase != phasePending {
		return 0, false, ErrRequestNotFound
	}
	return c.reconcileRoundLocked(req)
}

func (c *Coordinator) reconcileRoundLocked(req *requestState) (int, bool, error) {
	for s := range c.stages {
		if !req.stageLeased[s] {
			return 0, false, fmt.Errorf("wavepp: stage %d has not leased for request %d", s, req.id)
		}
	}
	req.rounds++
	c.stats.ReconcileRounds++

	next, converged := ReconcileStep(req.candEndpoint, req.stageEndpoints)
	if !converged {
		for s := range c.stages {
			if req.stageEndpoints[s] > next {
				if err := c.trimStageLeaseLocked(req, s, next); err != nil {
					return 0, false, err
				}
			}
		}
		c.trimTreePinLocked(req, next)
		req.candEndpoint = next
	}
	return next, converged, nil
}

// EscrowStage reserves N_suf(candEndpoint) suffix blocks on stage s for
// pending request reqID.
func (c *Coordinator) EscrowStage(reqID int64, stage int) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.checkInitLocked(); err != nil {
		return err
	}
	if err := c.checkStageLocked(stage); err != nil {
		return err
	}
	req, ok := c.reqs[reqID]
	if !ok || req.phase != phasePending {
		return ErrRequestNotFound
	}
	return c.escrowStageLocked(req, stage)
}

func (c *Coordinator) escrowStageLocked(req *requestState, stage int) error {
	if !req.stageLeased[stage] {
		return fmt.Errorf("wavepp: stage %d not leased before escrow for request %d", stage, req.id)
	}
	need := SuffixBlocks(len(req.tokens), req.candEndpoint, c.blockSize)
	cur := req.escrows[stage].total()
	delta := need - cur
	if delta > 0 {
		if err := c.reserveEscrowLocked(stage, req, delta); err != nil {
			return err
		}
	}
	req.stageEscrowed[stage] = true
	return nil
}

// CommitAdmit publishes pending request reqID as admitted after verifying that
// all stages agree on the reconciled endpoint and hold full suffix escrow.
func (c *Coordinator) CommitAdmit(reqID int64) (*Admission, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.checkInitLocked(); err != nil {
		return nil, err
	}
	req, ok := c.reqs[reqID]
	if !ok || req.phase != phasePending {
		return nil, ErrRequestNotFound
	}
	adm, err := c.commitAdmitLocked(req)
	if err != nil {
		c.abortAdmitLocked(reqID)
		c.stats.AdmissionRejects++
		return nil, err
	}
	return adm, nil
}

func (c *Coordinator) commitAdmitLocked(req *requestState) (*Admission, error) {
	e := req.candEndpoint
	need := SuffixBlocks(len(req.tokens), e, c.blockSize)
	for s := range c.stages {
		if !req.stageLeased[s] || !req.stageEscrowed[s] {
			return nil, fmt.Errorf("wavepp: stage %d incomplete at commit for request %d", s, req.id)
		}
		if req.stageEndpoints[s] != e || len(req.leasedPhys[s]) != e {
			return nil, fmt.Errorf("%w: stage %d has endpoint %d, committed %d", ErrEndpointMismatch, s, req.stageEndpoints[s], e)
		}
		if req.escrows[s].total() != need {
			return nil, fmt.Errorf("wavepp: stage %d escrow %d != required %d", s, req.escrows[s].total(), need)
		}
	}
	req.endpoint = e
	req.suffixNeeded = need
	req.phase = phaseAdmitted
	c.stats.Admissions++
	if req.oversizedBypass {
		c.stats.OversizedBypasses++
	}
	return &Admission{
		ReqID:        req.id,
		Tokens:       len(req.tokens),
		Endpoint:     req.endpoint,
		SuffixBlocks: req.suffixNeeded,
		Rounds:       req.rounds,
	}, nil
}

// AbortAdmit aborts a pending admission transaction, releasing escrow first and
// then lease on every stage, followed by the shared RadixTree pin.
func (c *Coordinator) AbortAdmit(reqID int64) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.checkInitLocked(); err != nil {
		return err
	}
	req, ok := c.reqs[reqID]
	if !ok || req.phase != phasePending {
		return ErrRequestNotFound
	}
	c.abortAdmitLocked(reqID)
	return nil
}

func (c *Coordinator) abortAdmitLocked(reqID int64) {
	req := c.reqs[reqID]
	if req == nil {
		return
	}
	// Release escrow first, then lease on every stage.
	for s := range c.stages {
		c.releaseEscrowLocked(s, req)
		c.releaseStageLeaseLocked(s, req)
	}
	c.releaseTreePinLocked(req)
	delete(c.reqs, reqID)
}

func (c *Coordinator) releaseStageLeaseLocked(stage int, req *requestState) {
	st := c.stages[stage]
	if len(req.leasedPhys[stage]) > 0 {
		_ = st.alloc.Release(req.leasedPhys[stage])
		for _, p := range req.leasedPhys[stage] {
			st.leaseCounts[p]--
			if st.leaseCounts[p] == 0 {
				delete(st.leaseCounts, p)
			}
			c.ledgerRelease("stage-lease")
		}
	}
	req.leasedLIDs[stage] = nil
	req.leasedPhys[stage] = nil
	req.stageLeased[stage] = false
}

func (c *Coordinator) releaseTreePinLocked(req *requestState) {
	if req.radixNode != nil {
		c.tree.Release(req.radixNode)
		for _, lid := range req.radixLIDs {
			c.decTreePinLocked(lid)
		}
		req.radixNode = nil
		req.radixLIDs = nil
	}
}

// MaterializeStage transitions admitted request reqID on stage s from leased +
// escrowed ownership to live BlockAllocator sequence ownership:
//  1. Verifies stage s's endpoint equals reqID's committed endpoint.
//  2. Evicts reqID's escrowed victims on stage s into BlockAllocator_s.free.
//  3. Calls BlockAllocator_s.AllocSequence(reqID, shared_s, len(tokens)).
//  4. Releases stage s's lease (only stage s) and clears stage s's escrow.
//  5. Releases the shared RadixTree pin only once all stages have materialized.
func (c *Coordinator) MaterializeStage(reqID int64, stage int) ([]int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.checkInitLocked(); err != nil {
		return nil, err
	}
	if err := c.checkStageLocked(stage); err != nil {
		return nil, err
	}
	req, ok := c.reqs[reqID]
	if !ok || req.phase != phaseAdmitted {
		return nil, ErrRequestNotFound
	}
	if req.materialized[stage] {
		return nil, fmt.Errorf("wavepp: request %d already materialized on stage %d", reqID, stage)
	}
	if req.stageEndpoints[stage] != req.endpoint || len(req.leasedPhys[stage]) != req.endpoint {
		return nil, fmt.Errorf("%w: stage %d endpoint %d != committed %d", ErrEndpointMismatch, stage, req.stageEndpoints[stage], req.endpoint)
	}

	st := c.stages[stage]
	// 1. Evict escrowed victims on stage s so AllocSequence has the physical blocks.
	if err := c.evictVictimsForMaterializeLocked(stage, req); err != nil {
		return nil, err
	}

	// 2. Hand off ownership to BlockAllocator_s BEFORE releasing stage s's lease (zero gap).
	shared := slices.Clone(req.leasedPhys[stage])
	if err := st.alloc.AllocSequence(reqID, shared, len(req.tokens)); err != nil {
		return nil, fmt.Errorf("wavepp: stage %d AllocSequence(%d): %w", stage, reqID, err)
	}
	table := st.alloc.Table(reqID)
	for _, b := range table {
		st.seqCounts[b]++
	}
	c.ledgerAcquire("seq-alloc")
	req.matTables[stage] = table
	req.materialized[stage] = true

	// 3. Clear stage s's free escrow (now consumed by AllocSequence) and release ONLY stage s's lease.
	c.releaseEscrowLocked(stage, req)
	c.releaseStageLeaseLocked(stage, req)

	// 4. Release shared RadixTree pin only once ALL stages have materialized.
	allMat := true
	for s := range c.stages {
		if !req.materialized[s] {
			allMat = false
			break
		}
	}
	if allMat {
		c.releaseTreePinLocked(req)
	}
	c.stats.Materializations++
	return slices.Clone(table), nil
}

// AdvanceWave records one pipeline wave completing for reqID on stage s.
// Stage 0 may advance as soon as it has materialized reqID; stage s > 0
// requires stage s-1 to be strictly ahead (stage s-1 wave > stage s wave)
// and stage s to be materialized.
func (c *Coordinator) AdvanceWave(reqID int64, stage int) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.checkInitLocked(); err != nil {
		return 0, err
	}
	if err := c.checkStageLocked(stage); err != nil {
		return 0, err
	}
	req, ok := c.reqs[reqID]
	if !ok || req.phase != phaseAdmitted {
		return 0, ErrRequestNotFound
	}
	if !req.materialized[stage] {
		return 0, fmt.Errorf("wavepp: request %d not yet materialized on stage %d", reqID, stage)
	}
	if stage > 0 && req.waves[stage-1] <= req.waves[stage] {
		return 0, fmt.Errorf("wavepp: stage %d cannot pass upstream stage %d (wave %d <= %d)", stage, stage-1, req.waves[stage-1], req.waves[stage])
	}
	req.waves[stage]++
	return req.waves[stage], nil
}

// Cancel cancels reqID in any phase (pending admission, admitted, partially
// materialized mid-wave, or fully materialized). For every unmaterialized
// stage it releases escrow first, then the lease; for every materialized stage
// it frees the sequence; finally it releases any remaining shared index pin.
func (c *Coordinator) Cancel(reqID int64) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.checkInitLocked(); err != nil {
		return err
	}
	req, ok := c.reqs[reqID]
	if !ok {
		return ErrRequestNotFound
	}
	for s, st := range c.stages {
		if req.materialized[s] {
			for _, b := range req.matTables[s] {
				st.seqCounts[b]--
				if st.seqCounts[b] == 0 {
					delete(st.seqCounts, b)
				}
			}
			st.alloc.FreeSequence(reqID)
			c.ledgerRelease("seq-alloc")
		} else {
			// Release escrow FIRST, then lease.
			c.releaseEscrowLocked(s, req)
			c.releaseStageLeaseLocked(s, req)
		}
	}
	c.releaseTreePinLocked(req)
	delete(c.reqs, reqID)
	c.stats.Cancellations++
	return nil
}

// Finish completes a request that has materialized on all stages: it inserts
// the sequence's whole blocks into the shared RadixTree (one block per node so
// Acquire/Evict operate at block granularity), retains newly cached blocks on
// every stage, and frees the sequence on every stage.
func (c *Coordinator) Finish(reqID int64) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.checkInitLocked(); err != nil {
		return err
	}
	req, ok := c.reqs[reqID]
	if !ok || req.phase != phaseAdmitted {
		return ErrRequestNotFound
	}
	for s := range c.stages {
		if !req.materialized[s] {
			return fmt.Errorf("wavepp: cannot finish request %d before stage %d materializes", reqID, s)
		}
	}

	nBlocks := len(req.tokens) / c.blockSize
	if nBlocks > 0 {
		if err := c.cacheFinishedBlocksLocked(req, nBlocks); err != nil {
			return err
		}
	}

	for s, st := range c.stages {
		for _, b := range req.matTables[s] {
			st.seqCounts[b]--
			if st.seqCounts[b] == 0 {
				delete(st.seqCounts, b)
			}
		}
		st.alloc.FreeSequence(reqID)
		c.ledgerRelease("seq-alloc")
	}
	c.releaseTreePinLocked(req)
	delete(c.reqs, reqID)
	c.stats.Finishes++
	return nil
}

// cacheFinishedBlocksLocked inserts req's nBlocks whole blocks into the shared
// RadixTree and retains each stage's physical blocks in its local cache map.
func (c *Coordinator) cacheFinishedBlocksLocked(req *requestState, nBlocks int) error {
	var blockHashes []HintKey
	if len(c.hintIndices) > 0 {
		blockHashes = ChainAllBlockHashes(req.tokens[:nBlocks*c.blockSize], c.blockSize, 0, c.hintSalt)
	}
	if c.multiBlockNodes {
		return c.cacheFinishedMultiBlockLocked(req, nBlocks, blockHashes)
	}
	B := c.blockSize
	lids := make([]int, 0, nBlocks)
	parentID := 0
	for i := range nBlocks {
		prefixToks := req.tokens[:(i+1)*B]
		matched, existing, _ := c.tree.MatchPrefix(prefixToks)
		var lid int
		if matched == (i+1)*B && len(existing) == i+1 {
			lid = existing[i]
		} else {
			lid = c.nextLogicalID
			c.nextLogicalID++
			trial := append(slices.Clone(lids), lid)
			taken, evicted, err := c.tree.Insert(prefixToks, trial)
			if err != nil {
				return fmt.Errorf("wavepp: insert block %d: %w", i, err)
			}
			if len(evicted) > 0 {
				if err := c.onTreeEvictedLocked(evicted); err != nil {
					return err
				}
			}
			if len(taken) == 0 {
				// Already present via concurrent split; re-query.
				_, existing2, _ := c.tree.MatchPrefix(prefixToks)
				if len(existing2) == i+1 {
					lid = existing2[i]
				}
			}
		}
		lids = append(lids, lid)
		var hk HintKey
		hasHint := i < len(blockHashes)
		if hasHint {
			hk = blockHashes[i]
		}
		if err := c.retainCachedBlockOnStagesLocked(req, i, lid, parentID, hk, hasHint); err != nil {
			return err
		}
		parentID = lid
	}
	return nil
}

// cacheFinishedMultiBlockLocked inserts all nBlocks whole blocks of req in a
// single RadixTree.Insert call (matching prefix_cache_paged.go granularity).
func (c *Coordinator) cacheFinishedMultiBlockLocked(req *requestState, nBlocks int, blockHashes []HintKey) error {
	B := c.blockSize
	fullToks := req.tokens[:nBlocks*B]
	_, existing, _ := c.tree.MatchPrefix(fullToks)

	lids := make([]int, nBlocks)
	copy(lids, existing)
	for i := len(existing); i < nBlocks; i++ {
		lids[i] = c.nextLogicalID
		c.nextLogicalID++
	}
	if len(existing) < nBlocks {
		_, evicted, err := c.tree.Insert(fullToks, lids)
		if err != nil {
			return fmt.Errorf("wavepp: multi-block insert (%d blocks): %w", nBlocks, err)
		}
		if len(evicted) > 0 {
			if err := c.onTreeEvictedLocked(evicted); err != nil {
				return err
			}
		}
		if _, actual, _ := c.tree.MatchPrefix(fullToks); len(actual) == nBlocks {
			copy(lids, actual)
		}
	}

	parentID := 0
	for i, lid := range lids {
		var hk HintKey
		hasHint := i < len(blockHashes)
		if hasHint {
			hk = blockHashes[i]
		}
		if err := c.retainCachedBlockOnStagesLocked(req, i, lid, parentID, hk, hasHint); err != nil {
			return err
		}
		parentID = lid
	}
	return nil
}

func (c *Coordinator) retainCachedBlockOnStagesLocked(req *requestState, depth, lid, parentID int, hintKey HintKey, hasHint bool) error {
	for s, st := range c.stages {
		if _, exists := st.cached[lid]; exists {
			st.clock++
			st.cached[lid].lastUsed = st.clock
			continue
		}
		phys := req.matTables[s][depth]
		if _, physUsed := st.physToLogical[phys]; physUsed {
			// Physical block already cached under an earlier ID; skip duplicate.
			continue
		}
		if err := st.alloc.Retain([]int{phys}); err != nil {
			return fmt.Errorf("wavepp: stage %d retain cached block %d: %w", s, phys, err)
		}
		c.ledgerAcquire("cache-pin")
		st.clock++
		entry := &cachedBlock{
			logicalID:      lid,
			phys:           phys,
			parentID:       parentID,
			depth:          depth,
			lastUsed:       st.clock,
			hintKey:        hintKey,
			hasHint:        hasHint,
			hasRecurrentPt: hasHint && st.recurrentCheckpoints != nil && st.recurrentCheckpoints(depth+1),
		}
		st.cached[lid] = entry
		st.physToLogical[phys] = lid
		c.hintAddLocked(s, entry)
	}
	return nil
}

// onTreeEvictedLocked synchronizes every stage after the shared RadixTree
// evicted logical block IDs. If an evicted block was held as an escrowed
// victim on stage s, releasing the cache retain frees 1 block in alloc_s and
// that escrow entry converts atomically to +1 freeEscrow.
func (c *Coordinator) onTreeEvictedLocked(evicted []int) error {
	for _, lid := range evicted {
		if c.treePins[lid] > 0 {
			return fmt.Errorf("wavepp: RadixTree evicted pinned logical block %d", lid)
		}
		c.stats.TreeEvictions++
		for s, st := range c.stages {
			entry, ok := st.cached[lid]
			if !ok {
				continue
			}
			if st.leaseCounts[entry.phys] > 0 {
				return fmt.Errorf("wavepp: stage %d evicted leased block %d (phys %d)", s, lid, entry.phys)
			}
			ownerID, wasVictim := st.victimOwner[lid]
			if err := st.alloc.Release([]int{entry.phys}); err != nil {
				return fmt.Errorf("wavepp: stage %d release tree-evicted block %d: %w", s, entry.phys, err)
			}
			c.ledgerRelease("cache-pin")
			c.hintRemoveLocked(s, entry)
			delete(st.cached, lid)
			delete(st.physToLogical, entry.phys)
			if wasVictim {
				delete(st.victimOwner, lid)
				if owner := c.reqs[ownerID]; owner != nil {
					esc := &owner.escrows[s]
					if idx := slices.Index(esc.victims, lid); idx >= 0 {
						esc.victims = slices.Delete(esc.victims, idx, idx+1)
						c.ledgerRelease("escrow-victim")
						esc.freeCount++
						st.freeEscrowed++
						c.ledgerAcquire("escrow-free")
					}
				}
			}
		}
	}
	return nil
}

// EvictStage evicts up to n unpinned, un-escrowed cached blocks from stage s
// using stage s's EvictionOrder. Returns the number of blocks actually evicted.
func (c *Coordinator) EvictStage(stage, n int) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.checkInitLocked(); err != nil {
		return 0, err
	}
	if err := c.checkStageLocked(stage); err != nil {
		return 0, err
	}
	if n <= 0 {
		return 0, nil
	}
	st := c.stages[stage]
	evicted := 0
	for range n {
		lid, ok := c.pickVictimLocked(stage, nil)
		if !ok {
			break
		}
		entry := st.cached[lid]
		if err := st.alloc.Release([]int{entry.phys}); err != nil {
			return evicted, fmt.Errorf("wavepp: stage %d evict block %d: %w", stage, entry.phys, err)
		}
		c.ledgerRelease("cache-pin")
		c.hintRemoveLocked(stage, entry)
		delete(st.cached, lid)
		delete(st.physToLogical, entry.phys)
		evicted++
		c.stats.StageEvictions++
	}
	return evicted, nil
}

// EvictTree evicts up to n least-recently-matched unpinned leaf segments from
// the shared RadixTree and releases their cached retains on every stage.
func (c *Coordinator) EvictTree(n int) (int, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.checkInitLocked(); err != nil {
		return 0, err
	}
	if n <= 0 {
		return 0, nil
	}
	freed := c.tree.Evict(n)
	if len(freed) == 0 {
		return 0, nil
	}
	if err := c.onTreeEvictedLocked(freed); err != nil {
		return 0, err
	}
	return len(freed), nil
}

// CheckInvariants verifies all §3 WavePP admission invariants across all
// stages and requests, returning the first violation encountered.
func (c *Coordinator) CheckInvariants() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := c.checkInitLocked(); err != nil {
		return err
	}
	if c.subOrderViolated {
		return fmt.Errorf("wavepp invariant: victim substitution released before acquiring replacement")
	}

	// 1. Committed endpoint equality & tree pin accounting across all requests.
	wantTreePins := make(map[int]int)
	for id, req := range c.reqs {
		if req.id != id {
			return fmt.Errorf("wavepp invariant: request map key %d != req.id %d", id, req.id)
		}
		for _, lid := range req.radixLIDs {
			wantTreePins[lid]++
		}
		if req.phase == phaseAdmitted {
			bMax := MaxReuseBlocks(len(req.tokens), c.blockSize)
			if req.endpoint < 0 || req.endpoint > bMax {
				return fmt.Errorf("wavepp invariant: req %d endpoint %d outside [0,%d]", id, req.endpoint, bMax)
			}
			wantNeed := SuffixBlocks(len(req.tokens), req.endpoint, c.blockSize)
			if req.suffixNeeded != wantNeed {
				return fmt.Errorf("wavepp invariant: req %d suffixNeeded %d != %d", id, req.suffixNeeded, wantNeed)
			}
			allMat := true
			for s := range c.stages {
				if req.stageEndpoints[s] != req.endpoint {
					return fmt.Errorf("wavepp invariant: req %d stage %d endpoint %d != committed %d", id, s, req.stageEndpoints[s], req.endpoint)
				}
				if !req.materialized[s] {
					allMat = false
					if !req.stageLeased[s] || len(req.leasedPhys[s]) != req.endpoint {
						return fmt.Errorf("wavepp invariant: req %d unmaterialized stage %d lost lease (leased=%v len=%d want=%d)", id, s, req.stageLeased[s], len(req.leasedPhys[s]), req.endpoint)
					}
					if req.escrows[s].total() != wantNeed {
						return fmt.Errorf("wavepp invariant: req %d stage %d escrow %d != N_suf %d", id, s, req.escrows[s].total(), wantNeed)
					}
				} else {
					if req.stageLeased[s] || len(req.leasedPhys[s]) != 0 {
						return fmt.Errorf("wavepp invariant: req %d materialized stage %d retained lease", id, s)
					}
					if req.escrows[s].total() != 0 {
						return fmt.Errorf("wavepp invariant: req %d materialized stage %d retained escrow %d", id, s, req.escrows[s].total())
					}
				}
			}
			if allMat && (req.radixNode != nil || len(req.radixLIDs) != 0) {
				return fmt.Errorf("wavepp invariant: req %d materialized on all stages but retained RadixTree pin", id)
			}
			if !allMat && req.endpoint > 0 && req.radixNode == nil {
				return fmt.Errorf("wavepp invariant: req %d unmaterialized with endpoint %d lost RadixTree pin", id, req.endpoint)
			}
		}
	}
	if len(wantTreePins) != len(c.treePins) {
		return fmt.Errorf("wavepp invariant: treePins count %d != expected %d", len(c.treePins), len(wantTreePins))
	}
	for lid, want := range wantTreePins {
		if c.treePins[lid] != want {
			return fmt.Errorf("wavepp invariant: treePins[%d]=%d, want %d", lid, c.treePins[lid], want)
		}
	}

	// 2. Per-stage allocator, pin, escrow, victim disjointness, and exact holder checks.
	for s, st := range c.stages {
		if err := st.alloc.Check(); err != nil {
			return fmt.Errorf("wavepp invariant: stage %d allocator check: %w", s, err)
		}

		// Bijection cached <-> physToLogical (and advisory hint index sync).
		if len(st.cached) != len(st.physToLogical) {
			return fmt.Errorf("wavepp invariant: stage %d cached(%d) != physToLogical(%d)", s, len(st.cached), len(st.physToLogical))
		}
		hintCount := 0
		recCount := 0
		for lid, entry := range st.cached {
			if st.physToLogical[entry.phys] != lid {
				return fmt.Errorf("wavepp invariant: stage %d cached/physToLogical mismatch for lid=%d phys=%d", s, lid, entry.phys)
			}
			if len(c.hintIndices) > 0 && entry.hasHint {
				hintCount++
				if !c.hintIndices[s].Has(HintWindowAttention, entry.hintKey) {
					return fmt.Errorf("wavepp invariant: stage %d cached block lid=%d missing from attention hint index", s, lid)
				}
				if entry.hasRecurrentPt {
					recCount++
					if !c.hintIndices[s].Has(HintWindowRecurrent, entry.hintKey) {
						return fmt.Errorf("wavepp invariant: stage %d cached block lid=%d missing from recurrent hint index", s, lid)
					}
				}
			}
		}
		if len(c.hintIndices) > 0 {
			if got := c.hintIndices[s].TotalCount(HintWindowAttention); got != hintCount {
				return fmt.Errorf("wavepp invariant: stage %d attention hint total=%d, want %d (leaked hint)", s, got, hintCount)
			}
			if got := c.hintIndices[s].TotalCount(HintWindowRecurrent); got != recCount {
				return fmt.Errorf("wavepp invariant: stage %d recurrent hint total=%d, want %d (leaked hint)", s, got, recCount)
			}
		}

		// Recompute leaseCounts, seqCounts, freeEscrowed, victimOwner, and total admitted suffix.
		wantLease := make(map[int]int)
		wantSeq := make(map[int]int)
		wantFreeEsc := 0
		wantVictims := make(map[int]int64)
		admittedSuffix := 0

		for _, req := range c.reqs {
			if !req.materialized[s] {
				for i, lid := range req.leasedLIDs[s] {
					phys := req.leasedPhys[s][i]
					entry, ok := st.cached[lid]
					if !ok || entry.phys != phys {
						return fmt.Errorf("wavepp invariant: stage %d leased block lid=%d phys=%d evicted while pinned by req %d", s, lid, phys, req.id)
					}
					wantLease[phys]++
				}
				wantFreeEsc += req.escrows[s].freeCount
				for _, vlid := range req.escrows[s].victims {
					if prev, dup := wantVictims[vlid]; dup {
						return fmt.Errorf("wavepp invariant: stage %d victim %d escrowed by both req %d and req %d", s, vlid, prev, req.id)
					}
					entry, ok := st.cached[vlid]
					if !ok {
						return fmt.Errorf("wavepp invariant: stage %d victim %d missing from cache", s, vlid)
					}
					if c.treePins[vlid] > 0 {
						return fmt.Errorf("wavepp invariant: stage %d victim %d is pinned in RadixTree", s, vlid)
					}
					h, err := st.alloc.Holders(entry.phys)
					if err != nil || h != 1 {
						return fmt.Errorf("wavepp invariant: stage %d victim %d (phys %d) has holders=%d (err=%v), want 1", s, vlid, entry.phys, h, err)
					}
					wantVictims[vlid] = req.id
				}
				if req.phase == phaseAdmitted {
					admittedSuffix += req.suffixNeeded
				}
			} else {
				for _, b := range req.matTables[s] {
					wantSeq[b]++
				}
			}
		}

		if wantFreeEsc != st.freeEscrowed {
			return fmt.Errorf("wavepp invariant: stage %d freeEscrowed=%d, want %d", s, st.freeEscrowed, wantFreeEsc)
		}
		if len(wantVictims) != len(st.victimOwner) {
			return fmt.Errorf("wavepp invariant: stage %d victimOwner len=%d, want %d", s, len(st.victimOwner), len(wantVictims))
		}
		for vlid, owner := range wantVictims {
			if st.victimOwner[vlid] != owner {
				return fmt.Errorf("wavepp invariant: stage %d victimOwner[%d]=%d, want %d", s, vlid, st.victimOwner[vlid], owner)
			}
		}

		// Capacity floor and escrow-covers-admitted check:
		// free_s >= floor_s + freeEscrowed_s  AND  free_s + |victims_s| >= floor_s + admittedSuffix.
		free := st.alloc.NumFreeBlocks()
		if free < st.floor+st.freeEscrowed {
			return fmt.Errorf("wavepp invariant: stage %d free=%d < floor(%d)+freeEscrow(%d)", s, free, st.floor, st.freeEscrowed)
		}
		if free+len(st.victimOwner) < st.floor+admittedSuffix {
			return fmt.Errorf("wavepp invariant: stage %d free(%d)+victims(%d) < floor(%d)+admittedSuffix(%d)", s, free, len(st.victimOwner), st.floor, admittedSuffix)
		}

		// Exact holder count check on every physical block (catches ANY leaked pin!).
		if len(wantLease) != len(st.leaseCounts) {
			return fmt.Errorf("wavepp invariant: stage %d leaseCounts len=%d, want %d", s, len(st.leaseCounts), len(wantLease))
		}
		for p, w := range wantLease {
			if st.leaseCounts[p] != w {
				return fmt.Errorf("wavepp invariant: stage %d leaseCounts[%d]=%d, want %d", s, p, st.leaseCounts[p], w)
			}
		}
		if len(wantSeq) != len(st.seqCounts) {
			return fmt.Errorf("wavepp invariant: stage %d seqCounts len=%d, want %d", s, len(st.seqCounts), len(wantSeq))
		}
		for p, w := range wantSeq {
			if st.seqCounts[p] != w {
				return fmt.Errorf("wavepp invariant: stage %d seqCounts[%d]=%d, want %d", s, p, st.seqCounts[p], w)
			}
		}
		for b := range st.alloc.TotalBlocks() {
			got, err := st.alloc.Holders(b)
			if err != nil {
				return fmt.Errorf("wavepp invariant: stage %d Holders(%d): %w", s, b, err)
			}
			cacheH := 0
			if _, ok := st.physToLogical[b]; ok {
				cacheH = 1
			}
			want := wantSeq[b] + cacheH + wantLease[b]
			if got != want {
				return fmt.Errorf("wavepp invariant: stage %d block %d holders=%d != seq(%d)+cache(%d)+lease(%d)=%d (leaked pin)",
					s, b, got, wantSeq[b], cacheH, wantLease[b], want)
			}
		}
	}
	return nil
}
