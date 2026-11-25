//go:build !tpu

package main

import (
	"context"
	"sync"
)

// draftStepper executes consecutive token rows on a draft model's single-slot
// KV cache starting at startPos, and returns the greedy argmax token for the
// final row (position startPos + len(tokens) - 1).
type draftStepper interface {
	Step(ctx context.Context, tokens []int32, startPos int) (int32, error)
}

// batchDraftStepper executes a batch of token rows across one or more draft
// KV slots and returns the greedy argmax token for each row listed in outputs.
type batchDraftStepper interface {
	StepBatch(ctx context.Context, rows []serveRow, outputs []int) ([]int32, error)
}

// serveSpecDraftStats summarizes draft-model speculation across steps.
type serveSpecDraftStats struct {
	Steps    int
	Drafted  int
	Accepted int
	Emitted  int
}

// AcceptanceRate returns accepted / drafted, or 0 when no tokens were drafted.
func (s serveSpecDraftStats) AcceptanceRate() float64 {
	if s.Drafted == 0 {
		return 0
	}
	return float64(s.Accepted) / float64(s.Drafted)
}

// TokensPerStep returns emitted / steps, or 0 when no speculative steps ran.
func (s serveSpecDraftStats) TokensPerStep() float64 {
	if s.Steps == 0 {
		return 0
	}
	return float64(s.Emitted) / float64(s.Steps)
}

// draftSlotState tracks committed target tokens and the draft model's KV
// cache validity for one active target sequence.
type draftSlotState struct {
	targetSlot   int
	draftSlot    int
	gen          uint64
	committed    []int32
	draftKVPos   int
	pendingPos   int
	pendingDraft []int32
}

// draftModelDrafter implements serveDrafter and serveBatchDrafter using an
// autoregressive draft model with 1..maxSlots KV slots.
//
// Invariant: for each tracked sequence (slot, gen), committed[0:len(committed)]
// holds the exact target-committed tokens and the draft model's KV cache at
// draftSlot holds valid entries for committed[0:draftKVPos] with
// 0 <= draftKVPos <= len(committed).
//
// After drafting K tokens from position P (writing draft KV positions up to
// P+K-1) and verifying with the target accepting a tokens (0 <= a <= K):
//   - committed grows by pendingDraft[:a] (positions P+1 .. P+a).
//   - draftKVPos rolls back to min(draftKVPos, P+1+a):
//     * If a < K: draftKVPos = P+1+a, so stale draft KV entries at > P+a are
//       discarded and overwritten on the next step starting at P+1+a.
//     * If a == K: draftKVPos = P+K (since draft only ran up to P+K-1), so
//       the next Draft at P+K+1 catches up by running [d_{K-1}, bonus] at
//       positions [P+K, P+K+1] in a single 2-row step.
type draftModelDrafter struct {
	stepper      draftStepper
	batchStepper batchDraftStepper
	maxSlots     int
	k            int

	slots    map[int]*draftSlotState // keyed by target slot
	freePool []int                   // free draft KV slots in 0..maxSlots-1
	lastSlot int
	lastErr  error

	mu              sync.Mutex
	stats           serveSpecDraftStats
	pendingReleases []struct {
		slot int
		gen  uint64
	}
}

func newDraftModelDrafter(stepper draftStepper, k int) *draftModelDrafter {
	var bs batchDraftStepper
	if b, ok := stepper.(batchDraftStepper); ok {
		bs = b
	}
	return newBatchDraftModelDrafter(stepper, bs, k, 1)
}

func newBatchDraftModelDrafter(stepper draftStepper, batchStepper batchDraftStepper, k, maxSlots int) *draftModelDrafter {
	if maxSlots < 1 {
		maxSlots = 1
	}
	free := make([]int, maxSlots)
	for i := range maxSlots {
		free[i] = maxSlots - 1 - i
	}
	return &draftModelDrafter{
		stepper:      stepper,
		batchStepper: batchStepper,
		maxSlots:     maxSlots,
		k:            k,
		slots:        make(map[int]*draftSlotState, maxSlots),
		freePool:     free,
		lastSlot:     -1,
	}
}

// MaxSlots returns the number of concurrent KV slots in the draft model.
func (d *draftModelDrafter) MaxSlots() int {
	return d.maxSlots
}

// Stats returns cumulative speculative decoding counters.
func (d *draftModelDrafter) Stats() serveSpecDraftStats {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.stats
}

// ResetStats clears cumulative speculative decoding counters.
func (d *draftModelDrafter) ResetStats() {
	d.mu.Lock()
	d.stats = serveSpecDraftStats{}
	d.mu.Unlock()
}

// DraftKVPos returns the current valid KV length of the most recently active
// draft slot (for single-slot callers and tests).
func (d *draftModelDrafter) DraftKVPos() int {
	if st := d.slots[d.lastSlot]; st != nil {
		return st.draftKVPos
	}
	return 0
}

// DraftKVPosFor returns the current valid draft KV length for target slot.
func (d *draftModelDrafter) DraftKVPosFor(slot int) int {
	if st := d.slots[slot]; st != nil {
		return st.draftKVPos
	}
	return 0
}

// LastErr returns the most recent draft stepper error, if any.
func (d *draftModelDrafter) LastErr() error {
	return d.lastErr
}

func (d *draftModelDrafter) allocSlotLocked(targetSlot int, gen uint64) *draftSlotState {
	if st := d.slots[targetSlot]; st != nil {
		st.gen = gen
		st.committed = st.committed[:0]
		st.draftKVPos = 0
		st.pendingPos = 0
		st.pendingDraft = nil
		return st
	}
	var ds int
	if len(d.freePool) > 0 {
		ds = d.freePool[len(d.freePool)-1]
		d.freePool = d.freePool[:len(d.freePool)-1]
	} else {
		// Evict the oldest tracked slot (lowest gen) to make room.
		var evict *draftSlotState
		for _, cand := range d.slots {
			if evict == nil || cand.gen < evict.gen {
				evict = cand
			}
		}
		if evict == nil {
			return nil
		}
		ds = evict.draftSlot
		delete(d.slots, evict.targetSlot)
	}
	st := &draftSlotState{
		targetSlot: targetSlot,
		draftSlot:  ds,
		gen:        gen,
	}
	d.slots[targetSlot] = st
	return st
}

// Release queues (slot, gen) to free its draft KV slot before the next step.
// Safe to call concurrently with decoding.
func (d *draftModelDrafter) Release(slot int, gen uint64) {
	d.mu.Lock()
	d.pendingReleases = append(d.pendingReleases, struct {
		slot int
		gen  uint64
	}{slot: slot, gen: gen})
	d.mu.Unlock()
}

func (d *draftModelDrafter) drainReleases() {
	d.mu.Lock()
	rels := d.pendingReleases
	d.pendingReleases = nil
	d.mu.Unlock()
	for _, r := range rels {
		st := d.slots[r.slot]
		if st == nil || (r.gen != 0 && st.gen != r.gen) {
			continue
		}
		d.freePool = append(d.freePool, st.draftSlot)
		delete(d.slots, r.slot)
	}
}

// Ran tracks committed target tokens from non-speculative steps (prompt prefill
// chunks and single-token decode steps).
func (d *draftModelDrafter) Ran(rows []serveRow, verify bool) {
	d.drainReleases()
	if verify {
		return
	}
	for _, r := range rows {
		if r.pos == 0 {
			st := d.allocSlotLocked(r.slot, r.seq)
			if st == nil {
				continue
			}
			st.committed = append(st.committed[:0], r.token)
			d.lastSlot = r.slot
			d.lastErr = nil
			continue
		}
		st := d.slots[r.slot]
		if st == nil || st.gen != r.seq {
			continue
		}
		d.lastSlot = r.slot
		switch {
		case r.pos == len(st.committed):
			st.committed = append(st.committed, r.token)
		case r.pos < len(st.committed):
			st.committed[r.pos] = r.token
			st.committed = st.committed[:r.pos+1]
			if st.draftKVPos > r.pos {
				st.draftKVPos = r.pos
			}
		default:
			// Discontinuous position: stop tracking this sequence.
			st.gen = 0
		}
	}
}

func (d *draftModelDrafter) stepSingle(ctx context.Context, draftSlot int, gen uint64, tokens []int32, startPos int) (int32, error) {
	if draftSlot == 0 && d.stepper != nil {
		return d.stepper.Step(ctx, tokens, startPos)
	}
	if d.batchStepper == nil {
		return d.stepper.Step(ctx, tokens, startPos)
	}
	rows := make([]serveRow, len(tokens))
	for i, tok := range tokens {
		rows[i] = serveRow{token: tok, slot: draftSlot, pos: startPos + i, seq: gen}
	}
	out, err := d.batchStepper.StepBatch(ctx, rows, []int{len(rows) - 1})
	if err != nil {
		return 0, err
	}
	return out[0], nil
}

// Draft proposes up to min(d.k, maxK) greedy tokens following current at pos.
func (d *draftModelDrafter) Draft(slot int, gen uint64, current int32, pos, maxK int) []int32 {
	d.drainReleases()
	if (d.stepper == nil && d.batchStepper == nil) || d.k <= 0 || maxK <= 0 {
		return nil
	}
	st := d.slots[slot]
	if st == nil || st.gen != gen || gen == 0 {
		return nil
	}
	if pos != len(st.committed) {
		return nil
	}
	k := min(d.k, maxK)
	if k <= 0 {
		return nil
	}
	d.lastSlot = slot

	// Record current (the target's last emitted token) at position pos.
	st.committed = append(st.committed, current)
	st.pendingPos = pos
	st.pendingDraft = nil

	// Catch up the draft model's KV cache on committed[draftKVPos : pos+1]
	// and obtain the first draft token d_0 (for position pos+1).
	catchup := st.committed[st.draftKVPos : pos+1]
	tok, err := d.stepSingle(context.Background(), st.draftSlot, gen, catchup, st.draftKVPos)
	if err != nil {
		d.lastErr = err
		// Roll back committed[pos] since the target will run non-speculatively
		// and report current via Ran().
		st.committed = st.committed[:pos]
		return nil
	}
	st.draftKVPos = pos + 1

	draft := make([]int32, k)
	draft[0] = tok
	for j := 1; j < k; j++ {
		nextTok, err := d.stepSingle(context.Background(), st.draftSlot, gen, []int32{draft[j-1]}, pos+j)
		if err != nil {
			d.lastErr = err
			draft = draft[:j]
			break
		}
		st.draftKVPos = pos + j + 1
		draft[j] = nextTok
	}
	st.pendingDraft = draft
	return draft
}

// DraftBatch proposes draft tokens for up to MaxSlots concurrent sequences
// using batched draft-model forward passes.
func (d *draftModelDrafter) DraftBatch(reqs []draftBatchReq) [][]int32 {
	d.drainReleases()
	if len(reqs) == 0 || d.k <= 0 {
		return nil
	}
	if len(reqs) == 1 {
		r := reqs[0]
		p := d.Draft(r.slot, r.gen, r.current, r.pos, r.maxK)
		if len(p) == 0 {
			return nil
		}
		return [][]int32{p}
	}
	if d.batchStepper == nil || len(reqs) > d.maxSlots {
		return nil
	}

	type activeSlot struct {
		reqIdx int
		req    draftBatchReq
		st     *draftSlotState
		k      int
	}
	active := make([]activeSlot, 0, len(reqs))
	maxKBatch := 0
	for i, r := range reqs {
		st := d.slots[r.slot]
		if st == nil || st.gen != r.gen || r.gen == 0 || r.pos != len(st.committed) {
			continue
		}
		ki := min(d.k, r.maxK)
		if ki <= 0 {
			continue
		}
		active = append(active, activeSlot{reqIdx: i, req: r, st: st, k: ki})
		if ki > maxKBatch {
			maxKBatch = ki
		}
	}
	if len(active) == 0 {
		return nil
	}

	ctx := context.Background()
	// Append current token for each active slot and prefill any long prompt
	// catch-up (> 2 tokens) so the batched catch-up step stays <= 2*B rows.
	for _, a := range active {
		a.st.committed = append(a.st.committed, a.req.current)
		a.st.pendingPos = a.req.pos
		a.st.pendingDraft = nil
	}
	rollbackAll := func() {
		for _, a := range active {
			if len(a.st.committed) > a.req.pos {
				a.st.committed = a.st.committed[:a.req.pos]
			}
			a.st.pendingDraft = nil
		}
	}

	for _, a := range active {
		if a.req.pos-a.st.draftKVPos > 1 {
			prefill := a.st.committed[a.st.draftKVPos:a.req.pos]
			rows := make([]serveRow, len(prefill))
			for j, tok := range prefill {
				rows[j] = serveRow{token: tok, slot: a.st.draftSlot, pos: a.st.draftKVPos + j, seq: a.req.gen}
			}
			if _, err := d.batchStepper.StepBatch(ctx, rows, nil); err != nil {
				d.lastErr = err
				rollbackAll()
				return nil
			}
			a.st.draftKVPos = a.req.pos
		}
	}

	// Step 0: batched catch-up (1 or 2 rows per slot) producing d_{i,0}.
	catchupRows := make([]serveRow, 0, 2*len(active))
	catchupOuts := make([]int, 0, len(active))
	for _, a := range active {
		seg := a.st.committed[a.st.draftKVPos : a.req.pos+1]
		for j, tok := range seg {
			catchupRows = append(catchupRows, serveRow{
				token: tok,
				slot:  a.st.draftSlot,
				pos:   a.st.draftKVPos + j,
				seq:   a.req.gen,
			})
		}
		catchupOuts = append(catchupOuts, len(catchupRows)-1)
	}
	firstToks, err := d.batchStepper.StepBatch(ctx, catchupRows, catchupOuts)
	if err != nil {
		d.lastErr = err
		rollbackAll()
		return nil
	}

	drafts := make([][]int32, len(reqs))
	for idx, a := range active {
		a.st.draftKVPos = a.req.pos + 1
		dSlice := make([]int32, a.k)
		dSlice[0] = firstToks[idx]
		drafts[a.reqIdx] = dSlice
	}

	// Steps 1 .. maxKBatch-1: 1 row per active slot in a single batched launch.
	stepRows := make([]serveRow, 0, len(active))
	stepOuts := make([]int, 0, len(active))
	stepIdx := make([]int, 0, len(active))
	for j := 1; j < maxKBatch; j++ {
		stepRows = stepRows[:0]
		stepOuts = stepOuts[:0]
		stepIdx = stepIdx[:0]
		for idx, a := range active {
			if j >= a.k {
				continue
			}
			stepRows = append(stepRows, serveRow{
				token: drafts[a.reqIdx][j-1],
				slot:  a.st.draftSlot,
				pos:   a.req.pos + j,
				seq:   a.req.gen,
			})
			stepOuts = append(stepOuts, len(stepRows)-1)
			stepIdx = append(stepIdx, idx)
		}
		nextToks, err := d.batchStepper.StepBatch(ctx, stepRows, stepOuts)
		if err != nil {
			d.lastErr = err
			for _, idx := range stepIdx {
				a := active[idx]
				drafts[a.reqIdx] = drafts[a.reqIdx][:j]
			}
			break
		}
		for outPos, idx := range stepIdx {
			a := active[idx]
			a.st.draftKVPos = a.req.pos + j + 1
			drafts[a.reqIdx][j] = nextToks[outPos]
		}
	}

	for _, a := range active {
		a.st.pendingDraft = drafts[a.reqIdx]
		d.lastSlot = a.req.slot
	}
	return drafts
}

// Verified commits the accepted draft prefix and rolls back the draft KV cache
// to the exact accepted position.
func (d *draftModelDrafter) Verified(slot int, gen uint64, accepted int) {
	st := d.slots[slot]
	if st == nil || st.gen != gen {
		return
	}
	nDraft := len(st.pendingDraft)
	if accepted < 0 {
		accepted = 0
	}
	if accepted > nDraft {
		accepted = nDraft
	}
	if accepted > 0 {
		st.committed = append(st.committed, st.pendingDraft[:accepted]...)
	}
	// Roll back draft KV cache to the exact valid prefix:
	// positions 0 .. pendingPos+accepted (count = pendingPos + 1 + accepted),
	// capped by draftKVPos (when accepted == nDraft, draft ran up to
	// pendingPos+nDraft-1, so count is pendingPos+nDraft).
	validKV := min(st.draftKVPos, st.pendingPos+1+accepted)
	st.draftKVPos = validKV
	st.pendingDraft = nil

	d.mu.Lock()
	d.stats.Steps++
	d.stats.Drafted += nDraft
	d.stats.Accepted += accepted
	d.stats.Emitted += accepted + 1
	d.mu.Unlock()
}
