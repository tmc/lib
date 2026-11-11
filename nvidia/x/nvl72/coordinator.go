package nvl72

import (
	"errors"
	"fmt"
	"slices"
	"sync"

	"github.com/tmc/lib/nvidia/x/racktopology"
)

// Errors returned by [Coordinator].
var (
	ErrNoEligibleRank = errors.New("no active rank below the load cap")
	ErrRankNotActive  = errors.New("rank is not active")
	ErrNoSpareRank    = errors.New("no spare rank")
	ErrXIDNotFatal    = errors.New("xid does not take a rank out of service")
	ErrSpareActive    = errors.New("spare rank is already active")
	ErrEmptyPrompt    = errors.New("empty prompt")
)

// fatalXIDs are the XID codes on which [Coordinator.FailoverRank] replaces
// a rank: 48 (double-bit ECC error), 79 (GPU fell off the bus), 119 (GSP
// RPC timeout) and 149 (NVLink fault).
var fatalXIDs = map[int]bool{48: true, 79: true, 119: true, 149: true}

// Coordinator routes prompts to prefill ranks by cached prefix and swaps
// faulted ranks for warm spares. Its methods are safe for concurrent use;
// callers must not modify the fields while methods run.
//
// Starting from a state in which no rank appears twice in ActiveRanks and
// SpareRanks together, every method keeps these invariants, which
// [CoordinatorEvent] records let an external checker verify:
//
//   - No rank appears twice in ActiveRanks and SpareRanks together, and
//     no rank appears that was in neither before.
//   - A call that returns an error changes nothing.
//   - RoutePrompt changes nothing and selects an active rank whose load
//     is below the cap.
//   - FailoverRank, for a fatal XID only, puts the first spare at the
//     faulted rank's position, removes that spare from SpareRanks, and
//     drops the faulted rank's KV cache and no other.
//   - FailoverTray replaces the tray's active ranks, in ring order, with
//     the first spares outside the tray, drops the rest, discards the
//     tray's spares, keeps the order of every other rank, and drops the
//     KV caches of the tray's ranks and no others. No rank of the tray
//     remains active or spare.
type Coordinator struct {
	Topology    racktopology.Topology       // the rack; FailoverTray reads its trays
	ActiveRanks []int                       // ring / expert-parallel order
	SpareRanks  []int                       // warm spares, used in order; Topology.Spares() for a fresh rack
	RadixTrees  map[int]*RadixPageAllocator // per-rank KV prefix cache; nil means empty

	// Trace, if non-nil, is called with a record of every method call,
	// in call order, while the Coordinator is locked. It must not call
	// the Coordinator's methods.
	Trace func(CoordinatorEvent)

	mu  sync.Mutex
	seq int
}

// CoordinatorTraceVersion is the schema version of [CoordinatorEvent].
const CoordinatorTraceVersion = 1

// A CoordinatorState is the membership state a [CoordinatorEvent] records.
type CoordinatorState struct {
	Active []int `json:"active"` // ActiveRanks, in ring order
	Spares []int `json:"spares"` // SpareRanks, in use order
	Cached []int `json:"cached"` // ranks with a non-nil RadixTrees entry, ascending
}

// A CoordinatorEvent records one [Coordinator] method call. Encoded with
// encoding/json, one event per line, it is the trace format: fields
// appear in declaration order, slices are never null, and the encoding of
// a call depends only on the Coordinator's state and the arguments.
//
// Op, Args and Result are:
//
//	op             args                                        result
//	route_prompt   prompt tokens, load cap, load of each       selected rank, matched tokens
//	               Before.Active rank in order
//	failover_rank  faulted rank, xid                           replacement rank
//	failover_tray  the tray's ranks, none if tray is out of     lost, replacement pairs in ring order
//	               range
//
// Result is empty when Err is set. Err is "" or one of no_eligible_rank,
// rank_not_active, no_spare_rank, xid_not_fatal, spare_active,
// empty_prompt or other.
type CoordinatorEvent struct {
	Version int              `json:"version"` // CoordinatorTraceVersion
	Seq     int              `json:"seq"`     // 0 for the first call, then +1
	Op      string           `json:"op"`
	Args    []int            `json:"args"`
	Result  []int            `json:"result"`
	Err     string           `json:"err"`
	Before  CoordinatorState `json:"before"`
	After   CoordinatorState `json:"after"`
}

var errCodes = []struct {
	err  error
	code string
}{
	{ErrNoEligibleRank, "no_eligible_rank"},
	{ErrRankNotActive, "rank_not_active"},
	{ErrNoSpareRank, "no_spare_rank"},
	{ErrXIDNotFatal, "xid_not_fatal"},
	{ErrSpareActive, "spare_active"},
	{ErrEmptyPrompt, "empty_prompt"},
}

func errCode(err error) string {
	if err == nil {
		return ""
	}
	for _, e := range errCodes {
		if errors.Is(err, e.err) {
			return e.code
		}
	}
	return "other"
}

// state returns c's membership state. c.mu must be held.
func (c *Coordinator) state() CoordinatorState {
	s := CoordinatorState{
		Active: append([]int{}, c.ActiveRanks...),
		Spares: append([]int{}, c.SpareRanks...),
		Cached: []int{},
	}
	for r, a := range c.RadixTrees {
		if a != nil {
			s.Cached = append(s.Cached, r)
		}
	}
	slices.Sort(s.Cached)
	return s
}

// emit sends one event to c.Trace. c.mu must be held.
func (c *Coordinator) emit(op string, before CoordinatorState, args, result []int, err error) {
	if err != nil || result == nil {
		result = []int{}
	}
	c.Trace(CoordinatorEvent{
		Version: CoordinatorTraceVersion,
		Seq:     c.seq,
		Op:      op,
		Args:    args,
		Result:  result,
		Err:     errCode(err),
		Before:  before,
		After:   c.state(),
	})
	c.seq++
}

// MatchPrefix returns how many leading pages of tokenPages are cached in
// HBM or C2C memory, without pinning, promoting or touching LRU state.
// Matching stops at the first page whose KV is no longer resident, since
// later pages depend on it.
func (a *RadixPageAllocator) MatchPrefix(tokenPages [][]int32) (hbmPages, c2cPages int) {
	a.mu.Lock()
	defer a.mu.Unlock()
	if !a.initialized {
		return 0, 0
	}
	cur := a.root
	for _, page := range tokenPages {
		var next *radixNode
		for _, cand := range cur.children[hashTokenPage(cur.hash, page)] {
			if slices.Equal(cand.tokens, page) {
				next = cand
				break
			}
		}
		if next == nil {
			break
		}
		switch next.tier {
		case tierHBM:
			hbmPages++
		case tierC2C:
			c2cPages++
		default:
			return hbmPages, c2cPages
		}
		cur = next
	}
	return hbmPages, c2cPages
}

// paginate splits tokens into pages of size tokens; the last page may be
// short.
func paginate(tokens []int32, size int) [][]int32 {
	var pages [][]int32
	for len(tokens) > 0 {
		n := min(size, len(tokens))
		pages = append(pages, tokens[:n])
		tokens = tokens[n:]
	}
	return pages
}

// RoutePrompt picks the active rank whose cache holds the longest prefix
// of tokens among ranks with load[rank] < loadCap (loadCap <= 0 means no
// cap). Ties go to more HBM-resident tokens, then lower load, then lower
// rank id. It returns the rank and the number of prompt tokens whose KV it
// already holds.
func (c *Coordinator) RoutePrompt(tokens []int32, load map[int]int, loadCap int) (selectedRank, matchedTokens int, err error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.Trace != nil {
		before := c.state()
		args := []int{len(tokens), loadCap}
		for _, r := range c.ActiveRanks {
			args = append(args, load[r])
		}
		defer func() { c.emit("route_prompt", before, args, []int{selectedRank, matchedTokens}, err) }()
	}
	if len(tokens) == 0 {
		return -1, 0, fmt.Errorf("route prompt: %w", ErrEmptyPrompt)
	}
	best, bestMatch, bestHBM := -1, -1, -1
	for _, r := range c.ActiveRanks {
		if loadCap > 0 && load[r] >= loadCap {
			continue
		}
		match, hbm := 0, 0
		if a := c.RadixTrees[r]; a != nil {
			pages := paginate(tokens, a.PageSize)
			h, c2c := a.MatchPrefix(pages)
			for i := range h + c2c {
				match += len(pages[i])
			}
			for i := range h {
				hbm += len(pages[i])
			}
		}
		better := best < 0 || match > bestMatch ||
			match == bestMatch && (hbm > bestHBM ||
				hbm == bestHBM && (load[r] < load[best] || load[r] == load[best] && r < best))
		if better {
			best, bestMatch, bestHBM = r, match, hbm
		}
	}
	if best < 0 {
		return -1, 0, fmt.Errorf("route prompt: %w", ErrNoEligibleRank)
	}
	return best, bestMatch, nil
}

// FailoverRank replaces faultedRank, which reported xidCode, with the first
// spare rank. The spare takes the faulted rank's position in ActiveRanks,
// so ring and expert-parallel order are kept; the faulted rank's KV cache
// is dropped and no other rank's cache is touched. It returns a copy of the
// new active ranks and the replacement.
//
// Only XIDs 48, 79, 119 and 149 trigger a swap; other codes return
// [ErrXIDNotFatal] and change nothing. Replicating experts onto the
// replacement is left to the caller.
func (c *Coordinator) FailoverRank(faultedRank, xidCode int) (newActiveRanks []int, replacementRank int, err error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.Trace != nil {
		before := c.state()
		defer func() { c.emit("failover_rank", before, []int{faultedRank, xidCode}, []int{replacementRank}, err) }()
	}
	if !fatalXIDs[xidCode] {
		return nil, -1, fmt.Errorf("failover rank %d: xid %d: %w", faultedRank, xidCode, ErrXIDNotFatal)
	}
	i := slices.Index(c.ActiveRanks, faultedRank)
	if i < 0 {
		return nil, -1, fmt.Errorf("failover rank %d: %w", faultedRank, ErrRankNotActive)
	}
	if len(c.SpareRanks) == 0 {
		return nil, -1, fmt.Errorf("failover rank %d: %w", faultedRank, ErrNoSpareRank)
	}
	repl := c.SpareRanks[0]
	if slices.Contains(c.ActiveRanks, repl) {
		return nil, -1, fmt.Errorf("failover rank %d: spare %d: %w", faultedRank, repl, ErrSpareActive)
	}
	c.SpareRanks = c.SpareRanks[1:]
	c.ActiveRanks[i] = repl
	delete(c.RadixTrees, faultedRank)
	return slices.Clone(c.ActiveRanks), repl, nil
}

// A TrayFailover is the outcome of [Coordinator.FailoverTray].
type TrayFailover struct {
	// Active is a copy of the new active ranks.
	Active []int
	// Replaced lists, in ring order, each lost rank a spare replaced.
	Replaced []Replacement
	// Dropped lists, in ring order, the lost ranks no spare was left for.
	// They are gone from Active, so the group is that much smaller.
	Dropped []int
}

// A Replacement is a lost rank and the spare that took its place.
type Replacement struct {
	Rank, Spare int
}

// FailoverTray takes every rank of tray of c.Topology out of service.
// Each active rank in the tray is replaced, in ring order, by the first
// spare outside the tray; spares inside the tray are discarded with it.
// When the spares
// run out, the remaining lost ranks are dropped from ActiveRanks and the
// group shrinks, keeping the order of the ranks that remain. The KV caches
// of every lost rank are dropped and no other rank's cache is touched.
//
// FailoverTray returns [ErrRankNotActive] and changes nothing when no rank
// of the tray is active, and an error when tray is not a tray of
// c.Topology. Its trace event records the tray's ranks as args.
func (c *Coordinator) FailoverTray(tray int) (f TrayFailover, err error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	var trayRanks []int
	if tray >= 0 && tray < c.Topology.Trays {
		trayRanks = c.Topology.Ranks(tray)
	}
	if c.Trace != nil {
		before := c.state()
		args := append([]int{}, trayRanks...)
		defer func() {
			var result []int
			for _, p := range f.Replaced {
				result = append(result, p.Rank, p.Spare)
			}
			c.emit("failover_tray", before, args, result, err)
		}()
	}
	if trayRanks == nil {
		return TrayFailover{}, fmt.Errorf("failover tray %d: rack has %d trays", tray, c.Topology.Trays)
	}
	lost := func(r int) bool { return slices.Contains(trayRanks, r) }
	if !slices.ContainsFunc(c.ActiveRanks, lost) {
		return TrayFailover{}, fmt.Errorf("failover tray %d: %w", tray, ErrRankNotActive)
	}
	spares := slices.DeleteFunc(slices.Clone(c.SpareRanks), lost)
	f = TrayFailover{Replaced: []Replacement{}}
	active := c.ActiveRanks[:0]
	for _, r := range c.ActiveRanks {
		switch {
		case !lost(r):
			active = append(active, r)
		case len(spares) > 0:
			f.Replaced = append(f.Replaced, Replacement{r, spares[0]})
			active = append(active, spares[0])
			spares = spares[1:]
		default:
			f.Dropped = append(f.Dropped, r)
		}
	}
	c.ActiveRanks, c.SpareRanks = active, spares
	for _, r := range trayRanks {
		delete(c.RadixTrees, r)
	}
	f.Active = slices.Clone(active)
	return f, nil
}
