// SPDX-License-Identifier: Apache-2.0

package wavepp

import (
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/nn/kv"
)

// SubstitutionEvent records one micro-step of victim substitution for
// invariant auditing and testing.
type SubstitutionEvent struct {
	Stage       int
	OwnerReqID  int64
	OldVictim   int    // logical block ID being replaced
	Replacement int    // replacement logical block ID, or -1 if backed by a free block
	Kind        string // "acquire" or "release" or "rollback"
	Coverage    int    // owner's total escrowed blocks immediately after this micro-step
	Required    int    // owner's required N_suf(e)
}

// stageEscrow holds a request's reserved suffix capacity on one stage prior
// to materialization.
type stageEscrow struct {
	freeCount int   // reserved blocks from alloc.NumFreeBlocks()
	victims   []int // logical block IDs of unpinned cached blocks reserved for eviction
}

func (e *stageEscrow) total() int {
	return e.freeCount + len(e.victims)
}

// pendingReplacement tracks one newly acquired replacement during a
// victim-substitution transaction so a shortfall can release only the new
// replacements and leave prior reservations intact.
type pendingReplacement struct {
	stage     int
	ownerID   int64
	oldVictim int
	useFree   bool
	newVictim int // valid when !useFree
}

// unreservedFreeLocked returns free blocks in stage s above the capacity floor
// that are not already escrowed by any request.
func (st *stagePool) unreservedFreeLocked() int {
	avail := st.alloc.NumFreeBlocks() - st.freeEscrowed - st.floor
	if avail < 0 {
		return 0
	}
	return avail
}

// hasUnescrowedChildLocked reports whether lid has any resident child in stage
// s that is not already escrowed as a victim (or excluded by skip).
func (c *Coordinator) hasUnescrowedChildLocked(st *stagePool, lid int, skip map[int]bool) bool {
	for childLID, entry := range st.cached {
		if entry.parentID != lid {
			continue
		}
		if _, escrowed := st.victimOwner[childLID]; escrowed {
			continue
		}
		if skip[childLID] {
			continue
		}
		return true
	}
	return false
}

// pickVictimLocked chooses the next eligible eviction victim on stage s using
// stage s's EvictionOrder. Eligible blocks are resident in stage s, have
// Holders(phys) == 1 (cache-only, no sequence or lease), are not pinned in the
// shared RadixTree, are not already escrowed as a victim, and are not in
// exclude. Leaf blocks (no un-escrowed resident children in stage s) are
// preferred over interior blocks to keep per-stage caches prefix-closed.
func (c *Coordinator) pickVictimLocked(stage int, exclude map[int]bool) (int, bool) {
	st := c.stages[stage]
	order := st.evictOrder
	if order == nil {
		order = kv.LRUOrder{}
	}

	pick := func(leavesOnly bool) (int, bool) {
		var bestLID int
		var bestEntry *cachedBlock
		var bestState kv.BlockState
		found := false

		// Sort logical IDs for complete determinism across map iterations.
		lids := make([]int, 0, len(st.cached))
		for lid := range st.cached {
			lids = append(lids, lid)
		}
		slices.Sort(lids)

		for _, lid := range lids {
			if exclude[lid] {
				continue
			}
			if _, owned := st.victimOwner[lid]; owned {
				continue
			}
			if c.treePins[lid] > 0 {
				continue
			}
			entry := st.cached[lid]
			holders, err := st.alloc.Holders(entry.phys)
			if err != nil || holders != 1 {
				continue
			}
			if st.leaseCounts[entry.phys] > 0 || st.seqCounts[entry.phys] > 0 {
				continue
			}
			if leavesOnly && c.hasUnescrowedChildLocked(st, lid, exclude) {
				continue
			}
			bs := kv.BlockState{LastUsed: entry.lastUsed}
			if !found || order.Before(bs, bestState) || (!order.Before(bestState, bs) && (entry.depth > bestEntry.depth || (entry.depth == bestEntry.depth && lid < bestLID))) {
				found = true
				bestLID = lid
				bestEntry = entry
				bestState = bs
			}
		}
		return bestLID, found
	}

	if lid, ok := pick(true); ok {
		return lid, true
	}
	return pick(false)
}

type victimConflict struct {
	lid     int
	ownerID int64
}

// substituteVictimsLocked replaces any cached block in matchedLIDs on stage s
// that is currently escrowed as a victim by an existing request.
//
// Invariant (acquire before release): every replacement v' is acquired into
// the owner's escrow and the capacity floor is rechecked BEFORE any original
// victim v is released. If any victim cannot be replaced above the floor, only
// the newly acquired replacements are rolled back, leaving all prior
// reservations intact.
func (c *Coordinator) substituteVictimsLocked(stage int, matchedLIDs []int, extraExclude map[int]bool) ([]pendingReplacement, error) {
	st := c.stages[stage]

	var conflicts []victimConflict
	exclude := make(map[int]bool, len(matchedLIDs)+len(extraExclude))
	for lid := range extraExclude {
		exclude[lid] = true
	}
	for _, lid := range matchedLIDs {
		exclude[lid] = true
		if ownerID, ok := st.victimOwner[lid]; ok {
			conflicts = append(conflicts, victimConflict{lid: lid, ownerID: ownerID})
		}
	}
	if len(conflicts) == 0 {
		return nil, nil
	}

	// Phase 1: Acquire replacement v' for every conflicted victim BEFORE releasing v.
	acquired, err := c.acquireReplacementsLocked(stage, conflicts, exclude)
	if err != nil {
		return nil, err
	}

	// Phase 2: Recheck capacity floor before releasing any original victim.
	if st.alloc.NumFreeBlocks()-st.freeEscrowed < st.floor {
		c.rollbackReplacementsLocked(stage, acquired)
		return nil, ErrCapacityFloor
	}

	// Phase 3: Release original victims v from their owners.
	c.releaseOriginalVictimsLocked(stage, conflicts, acquired)
	c.stats.Substitutions += len(acquired)
	return acquired, nil
}

func (c *Coordinator) acquireReplacementsLocked(stage int, conflicts []victimConflict, exclude map[int]bool) ([]pendingReplacement, error) {
	st := c.stages[stage]
	var acquired []pendingReplacement
	for _, cf := range conflicts {
		owner := c.reqs[cf.ownerID]
		if owner == nil {
			c.rollbackReplacementsLocked(stage, acquired)
			return nil, fmt.Errorf("wavepp: stage %d victim %d owned by unknown request %d", stage, cf.lid, cf.ownerID)
		}
		esc := &owner.escrows[stage]
		reqNeed := owner.requiredSuffix(c.blockSize)
		if st.unreservedFreeLocked() > 0 {
			esc.freeCount++
			st.freeEscrowed++
			c.ledgerAcquire("escrow-free")
			acquired = append(acquired, pendingReplacement{
				stage:     stage,
				ownerID:   cf.ownerID,
				oldVictim: cf.lid,
				useFree:   true,
			})
			c.recordSubLocked(SubstitutionEvent{
				Stage:       stage,
				OwnerReqID:  cf.ownerID,
				OldVictim:   cf.lid,
				Replacement: -1,
				Kind:        "acquire",
				Coverage:    esc.total(),
				Required:    reqNeed,
			})
			continue
		}
		newLID, ok := c.pickVictimLocked(stage, exclude)
		if !ok {
			c.rollbackReplacementsLocked(stage, acquired)
			return nil, ErrNoVictimReplacement
		}
		exclude[newLID] = true
		esc.victims = append(esc.victims, newLID)
		st.victimOwner[newLID] = cf.ownerID
		c.ledgerAcquire("escrow-victim")
		acquired = append(acquired, pendingReplacement{
			stage:     stage,
			ownerID:   cf.ownerID,
			oldVictim: cf.lid,
			newVictim: newLID,
		})
		c.recordSubLocked(SubstitutionEvent{
			Stage:       stage,
			OwnerReqID:  cf.ownerID,
			OldVictim:   cf.lid,
			Replacement: newLID,
			Kind:        "acquire",
			Coverage:    esc.total(),
			Required:    reqNeed,
		})
	}
	return acquired, nil
}

func (c *Coordinator) rollbackReplacementsLocked(stage int, acquired []pendingReplacement) {
	st := c.stages[stage]
	for i := len(acquired) - 1; i >= 0; i-- {
		rep := acquired[i]
		owner := c.reqs[rep.ownerID]
		esc := &owner.escrows[rep.stage]
		reqNeed := owner.requiredSuffix(c.blockSize)
		if rep.useFree {
			esc.freeCount--
			st.freeEscrowed--
			c.ledgerRelease("escrow-free")
			c.recordSubLocked(SubstitutionEvent{
				Stage:       rep.stage,
				OwnerReqID:  rep.ownerID,
				OldVictim:   rep.oldVictim,
				Replacement: -1,
				Kind:        "rollback",
				Coverage:    esc.total(),
				Required:    reqNeed,
			})
		} else {
			idx := slices.Index(esc.victims, rep.newVictim)
			if idx >= 0 {
				esc.victims = slices.Delete(esc.victims, idx, idx+1)
				c.ledgerRelease("escrow-victim")
			}
			delete(st.victimOwner, rep.newVictim)
			c.recordSubLocked(SubstitutionEvent{
				Stage:       rep.stage,
				OwnerReqID:  rep.ownerID,
				OldVictim:   rep.oldVictim,
				Replacement: rep.newVictim,
				Kind:        "rollback",
				Coverage:    esc.total(),
				Required:    reqNeed,
			})
		}
	}
}

func (c *Coordinator) releaseOriginalVictimsLocked(stage int, conflicts []victimConflict, acquired []pendingReplacement) {
	st := c.stages[stage]
	for i, cf := range conflicts {
		owner := c.reqs[cf.ownerID]
		if owner == nil {
			continue
		}
		esc := &owner.escrows[stage]
		reqNeed := owner.requiredSuffix(c.blockSize)
		idx := slices.Index(esc.victims, cf.lid)
		if idx >= 0 {
			esc.victims = slices.Delete(esc.victims, idx, idx+1)
			c.ledgerRelease("escrow-victim")
		}
		delete(st.victimOwner, cf.lid)
		repID := -1
		if i < len(acquired) {
			repID = acquired[i].newVictimOrFree()
		}
		c.recordSubLocked(SubstitutionEvent{
			Stage:       stage,
			OwnerReqID:  cf.ownerID,
			OldVictim:   cf.lid,
			Replacement: repID,
			Kind:        "release",
			Coverage:    esc.total(),
			Required:    reqNeed,
		})
	}
}

func (r pendingReplacement) newVictimOrFree() int {
	if r.useFree {
		return -1
	}
	return r.newVictim
}

func (c *Coordinator) recordSubLocked(ev SubstitutionEvent) {
	c.subLog = append(c.subLog, ev)
	if ev.Kind == "release" && ev.Coverage < ev.Required {
		c.subOrderViolated = true
	}
	if ev.Kind == "acquire" && ev.Coverage <= ev.Required {
		// Acquiring v' while v is still held must raise coverage strictly above Required.
		c.subOrderViolated = true
	}
	if c.observer != nil {
		c.observer(ev)
	}
}

// reserveEscrowLocked reserves need additional suffix blocks on stage s for
// req from unreserved free blocks above floor plus unpinned eviction victims.
// On shortfall it leaves stage s unchanged and returns ErrInsufficientCapacity.
func (c *Coordinator) reserveEscrowLocked(stage int, req *requestState, need int) error {
	if need <= 0 {
		return nil
	}
	st := c.stages[stage]
	esc := &req.escrows[stage]

	availFree := st.unreservedFreeLocked()
	takeFree := min(need, availFree)
	rem := need - takeFree

	var picked []int
	if rem > 0 {
		exclude := make(map[int]bool, len(req.leasedLIDs[stage])+rem)
		for _, lid := range req.leasedLIDs[stage] {
			exclude[lid] = true
		}
		for range rem {
			lid, ok := c.pickVictimLocked(stage, exclude)
			if !ok {
				return ErrInsufficientCapacity
			}
			exclude[lid] = true
			picked = append(picked, lid)
		}
	}

	// Commit free escrow + victim reservations atomically.
	esc.freeCount += takeFree
	st.freeEscrowed += takeFree
	c.ledgerAcquireN("escrow-free", takeFree)
	for _, lid := range picked {
		esc.victims = append(esc.victims, lid)
		st.victimOwner[lid] = req.id
		c.ledgerAcquire("escrow-victim")
	}

	if st.alloc.NumFreeBlocks()-st.freeEscrowed < st.floor {
		// Defensive rollback if floor was violated.
		esc.freeCount -= takeFree
		st.freeEscrowed -= takeFree
		c.ledgerReleaseN("escrow-free", takeFree)
		for _, lid := range picked {
			idx := slices.Index(esc.victims, lid)
			if idx >= 0 {
				esc.victims = slices.Delete(esc.victims, idx, idx+1)
				c.ledgerRelease("escrow-victim")
			}
			delete(st.victimOwner, lid)
		}
		return ErrCapacityFloor
	}
	return nil
}

// releaseEscrowLocked releases all escrowed free headroom and victims held by
// req on stage s.
func (c *Coordinator) releaseEscrowLocked(stage int, req *requestState) {
	st := c.stages[stage]
	esc := &req.escrows[stage]
	if esc.freeCount > 0 {
		st.freeEscrowed -= esc.freeCount
		c.ledgerReleaseN("escrow-free", esc.freeCount)
		esc.freeCount = 0
	}
	for _, lid := range esc.victims {
		if st.victimOwner[lid] == req.id {
			delete(st.victimOwner, lid)
		}
		c.ledgerRelease("escrow-victim")
	}
	esc.victims = nil
}

// evictVictimsForMaterializeLocked actually evicts req's escrowed victims on
// stage s (deepest first) so their physical blocks return to alloc.free before
// AllocSequence runs.
func (c *Coordinator) evictVictimsForMaterializeLocked(stage int, req *requestState) error {
	st := c.stages[stage]
	esc := &req.escrows[stage]
	if len(esc.victims) == 0 {
		return nil
	}

	// Sort victims deepest first so prefix-closedness is preserved at each step.
	victims := slices.Clone(esc.victims)
	slices.SortFunc(victims, func(a, b int) int {
		ea, eb := st.cached[a], st.cached[b]
		da, db := 0, 0
		if ea != nil {
			da = ea.depth
		}
		if eb != nil {
			db = eb.depth
		}
		if da != db {
			return db - da // deeper first
		}
		return a - b
	})

	for _, lid := range victims {
		entry, ok := st.cached[lid]
		if !ok {
			return fmt.Errorf("wavepp: stage %d escrowed victim %d missing from cache", stage, lid)
		}
		if c.treePins[lid] > 0 {
			return fmt.Errorf("wavepp: stage %d escrowed victim %d is pinned in shared index", stage, lid)
		}
		holders, err := st.alloc.Holders(entry.phys)
		if err != nil {
			return fmt.Errorf("wavepp: stage %d victim %d holders: %w", stage, lid, err)
		}
		if holders != 1 {
			return fmt.Errorf("wavepp: stage %d escrowed victim %d (phys %d) has %d holders, want 1", stage, lid, entry.phys, holders)
		}
		if err := st.alloc.Release([]int{entry.phys}); err != nil {
			return fmt.Errorf("wavepp: stage %d evict victim %d: %w", stage, lid, err)
		}
		c.ledgerRelease("cache-pin")
		c.ledgerRelease("escrow-victim")
		c.hintRemoveLocked(stage, entry)
		delete(st.cached, lid)
		delete(st.physToLogical, entry.phys)
		delete(st.victimOwner, lid)
		c.stats.StageEvictions++
	}
	esc.victims = nil
	return nil
}
