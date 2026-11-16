// SPDX-License-Identifier: Apache-2.0

package cudakv

import (
	"errors"
	"math"
	"sync"
	"time"
)

// A Branch names one agent trajectory and the version of its context.
// A fork or sub-agent is a new ID. A compaction, which rewrites the
// context, is a new Version of the same ID. A request without a Branch
// leaves the cache's counts alone.
type Branch struct {
	ID      string
	Version uint64
}

// ErrStaleBranch reports a request whose branch version is older than the
// version the cache already holds. The cache is unchanged.
var ErrStaleBranch = errors.New("cudakv: stale branch version")

// prefixBranch is the set of block hashes one live branch counts.
type prefixBranch struct {
	version uint64
	hashes  []uint64 // the branch's complete-block hash chain, in order
}

// AttachBranch records that branch b's context is tokens and adjusts the
// per-block count of live branches referencing each block:
//
//   - A new ID counts every complete block of tokens. A fork that reuses
//     its parent's prefix adds one to each shared block.
//   - The same ID and version extending its earlier context counts only the
//     newly appended blocks. A context that does not extend the earlier one
//     changes nothing: only a new version may shrink or rewrite a branch.
//   - A newer version (a compaction) releases the blocks it dropped and
//     counts the blocks it added; blocks in both keep their count.
//   - An older version returns ErrStaleBranch and changes nothing.
//
// Counts are kept by block hash, so a block counts whether or not it is
// resident, and a block stored later starts with its count. Call
// AttachBranch before MatchPrompt and StoreBlocks for the request.
//
// This follows the anchor-path counts of EvolvingInfra's
// session_ref_tracker.py (KvSessionRetention.admit, _replace_anchor and
// _advance_anchor at 503650d, lines 602-668, 472-502 and 738-753).
func (c *PrefixBlockCache) AttachBranch(b Branch, tokens []int32) error {
	if c == nil {
		return nil
	}
	if b.ID == "" {
		return errors.New("cudakv: branch has no id")
	}
	hashes := HashPrefixBlocks(tokens, c.blockSize)
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.branches == nil {
		c.branches = make(map[string]*prefixBranch)
		c.refs = make(map[uint64]int)
	}
	old := c.branches[b.ID]
	switch {
	case old == nil:
		c.countLocked(nil, hashes)
		c.branches[b.ID] = &prefixBranch{version: b.Version, hashes: hashes}
	case b.Version < old.version:
		return ErrStaleBranch
	case b.Version == old.version:
		if !extends(hashes, old.hashes) {
			return nil
		}
		c.countLocked(old.hashes, hashes)
		old.hashes = hashes
	default:
		c.countLocked(old.hashes, hashes)
		old.version = b.Version
		old.hashes = hashes
	}
	return nil
}

// extends reports whether the hash chain h strictly extends prefix.
// The hashes are cumulative, so equal last hashes mean equal chains.
func extends(h, prefix []uint64) bool {
	if len(h) <= len(prefix) {
		return false
	}
	return len(prefix) == 0 || h[len(prefix)-1] == prefix[len(prefix)-1]
}

// EndBranch releases every count held by the branch with the given id.
// A later AttachBranch with the same id starts a new branch.
func (c *PrefixBlockCache) EndBranch(id string) {
	if c == nil {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	old := c.branches[id]
	if old == nil {
		return
	}
	c.countLocked(old.hashes, nil)
	delete(c.branches, id)
}

// BranchRefs returns the number of live branches whose context contains the
// block with the given cumulative hash.
func (c *PrefixBlockCache) BranchRefs(hash uint64) int {
	if c == nil {
		return 0
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.refs[hash]
}

// countLocked moves one branch's counts from the hash set old to the hash
// set new: blocks only in old lose one, blocks only in new gain one.
func (c *PrefixBlockCache) countLocked(old, new []uint64) {
	in := make(map[uint64]bool, len(new))
	for _, h := range new {
		in[h] = true
	}
	was := make(map[uint64]bool, len(old))
	for _, h := range old {
		if was[h] {
			continue
		}
		was[h] = true
		if !in[h] {
			c.releaseLocked(h)
		}
	}
	for h := range in {
		if !was[h] {
			c.refs[h]++
		}
	}
}

// releaseLocked drops one count of h. A count that would go negative is
// kept, not clamped, so that a double release stays visible.
func (c *PrefixBlockCache) releaseLocked(h uint64) {
	c.refs[h]--
	if c.refs[h] == 0 {
		delete(c.refs, h)
	}
}

// A BlockState describes one resident block to an EvictionOrder.
type BlockState struct {
	// LastUsed is the cache's access tick at the block's last match or
	// store. Ticks are distinct and increase with time.
	LastUsed uint64
	// Idle is the time since that access on the cache's clock (see
	// SetClock), or zero without a clock.
	Idle time.Duration
	// Refs is the number of live branches whose context contains the block.
	Refs int
}

// An EvictionOrder chooses which resident block a PrefixBlockCache evicts
// when it needs a slot: the block that comes first.
type EvictionOrder interface {
	// Before reports whether a should be evicted before b.
	Before(a, b BlockState) bool
}

// LRUOrder evicts the least recently used block first. It is the default
// order and ignores branch counts.
type LRUOrder struct{}

func (LRUOrder) Before(a, b BlockState) bool { return a.LastUsed < b.LastUsed }

// BranchLRUOrder evicts by (Refs > 0, LastUsed): every block no live
// branch references goes first, in LRU order, then referenced blocks in
// LRU order. The magnitude of a positive count does not matter.
type BranchLRUOrder struct{}

func (BranchLRUOrder) Before(a, b BlockState) bool {
	if ra, rb := a.Refs > 0, b.Refs > 0; ra != rb {
		return rb
	}
	return a.LastUsed < b.LastUsed
}

// PredictedReturnOrder is BranchLRUOrder with the referenced blocks ordered
// by the predicted time until their branch returns: among blocks with
// Refs > 0, the block with the larger expected remaining idle time
// Table.Remaining(Idle) goes first, and LastUsed breaks ties. A zero Table
// means DefaultReturnTable.
//
// It is the predicted_return_fixed order of EvolvingInfra's
// unified_tree_core.py (_retention_eviction_key at 503650d, lines
// 1175-1211), without its soft pin for branches with a request in flight
// and its host-duplicate level, which have no counterpart in this cache.
type PredictedReturnOrder struct {
	Table ReturnTable
}

func (o PredictedReturnOrder) Before(a, b BlockState) bool {
	ra, rb := a.Refs > 0, b.Refs > 0
	if ra != rb {
		return rb
	}
	if ra {
		t := o.Table
		if t.Remaining == nil {
			t = defaultReturnTable()
		}
		if ma, mb := t.Remaining(a.Idle), t.Remaining(b.Idle); ma != mb {
			return ma > mb
		}
	}
	return a.LastUsed < b.LastUsed
}

// A ReturnTable predicts how long an idle branch stays away.
type ReturnTable struct {
	// Remaining returns m(tau) = E[G - tau | G > tau] in seconds: the
	// expected remaining idle time of a block idle for tau, where G is the
	// gap before its branch returns. +Inf means the branch is taken as
	// finished.
	Remaining func(idle time.Duration) float64
}

// Default return table constants, from EvolvingInfra's retention_order.py
// at 503650d, lines 61-81: m(tau) in seconds at the anchor idle ages, from
// one replay of an agentic trace whose waits are capped at 120 s. The
// table is linear between anchors in 1 s bins, holds the last anchor to
// the last bin, and takes a block idle 150 s or more as finished.
var (
	defaultReturnAnchors = [...][2]float64{
		{0, 21}, {10, 38}, {20, 60}, {30, 70}, {60, 67}, {90, 49}, {110, 33}, {115, 29},
	}
	defaultReturnBins      = 120
	defaultReturnDeadAfter = 150 * time.Second
)

// DefaultReturnTable returns the predicted_return_fixed table of
// EvolvingInfra (see defaultReturnAnchors). Its constants were fitted on a
// single trace; a workload with other pause lengths needs its own table.
func DefaultReturnTable() ReturnTable { return defaultReturnTable() }

var defaultReturnTable = sync.OnceValue(func() ReturnTable {
	return FixedReturnTable(InterpolateReturnAnchors(defaultReturnAnchors[:], defaultReturnBins), defaultReturnDeadAfter)
})

// FixedReturnTable returns the table whose m for idle age tau is
// m[floor(tau / 1s)], with ages past the last bin using the last bin.
// A positive deadAfter makes every age at or past it +Inf.
// This is FixedReturnTable.m_of_age of retention_order.py, lines 120-124.
func FixedReturnTable(m []float64, deadAfter time.Duration) ReturnTable {
	m = append([]float64(nil), m...)
	return ReturnTable{Remaining: func(idle time.Duration) float64 {
		if deadAfter > 0 && idle >= deadAfter {
			return math.Inf(1)
		}
		if len(m) == 0 {
			return 0
		}
		last := len(m) - 1
		age := idle.Seconds()
		if age >= float64(last) {
			return m[last]
		}
		return m[int(age)]
	}}
}

// InterpolateReturnAnchors returns m for 1 s bins 0..bins-1 from (tau, m)
// anchors sorted by tau: linear between anchors, the last anchor's value
// after it, rounded to 0.1 s. This is interpolate_anchors of
// retention_order.py, lines 85-99.
func InterpolateReturnAnchors(anchors [][2]float64, bins int) []float64 {
	out := make([]float64, bins)
	if len(anchors) == 0 {
		return out
	}
	round := func(v float64) float64 { return math.Round(v*10) / 10 }
	lastTau := anchors[len(anchors)-1][0]
	for b := range out {
		x := float64(b)
		if x >= lastTau {
			out[b] = round(anchors[len(anchors)-1][1])
			continue
		}
		i := 0
		for i+1 < len(anchors) && anchors[i+1][0] <= x {
			i++
		}
		t0, m0 := anchors[i][0], anchors[i][1]
		t1, m1 := anchors[i+1][0], anchors[i+1][1]
		out[b] = round(m0 + (m1-m0)*(x-t0)/(t1-t0))
	}
	return out
}
