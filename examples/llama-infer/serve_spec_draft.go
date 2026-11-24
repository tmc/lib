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

// draftModelDrafter implements serveDrafter using an autoregressive draft model.
//
// Invariant: for the tracked sequence (slot, gen), committed[0:len(committed)]
// holds the exact target-committed tokens and the draft model's KV cache holds
// valid entries for committed[0:draftKVPos] with 0 <= draftKVPos <= len(committed).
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
	stepper draftStepper
	k       int

	slot         int
	gen          uint64
	committed    []int32
	draftKVPos   int
	pendingPos   int
	pendingDraft []int32
	lastErr      error

	mu    sync.Mutex
	stats serveSpecDraftStats
}

func newDraftModelDrafter(stepper draftStepper, k int) *draftModelDrafter {
	return &draftModelDrafter{
		stepper: stepper,
		k:       k,
	}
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

// DraftKVPos returns the current valid KV length of the draft model.
func (d *draftModelDrafter) DraftKVPos() int {
	return d.draftKVPos
}

// LastErr returns the most recent draft stepper error, if any.
func (d *draftModelDrafter) LastErr() error {
	return d.lastErr
}

// Ran tracks committed target tokens from non-speculative steps (prompt prefill
// chunks and single-token decode steps).
func (d *draftModelDrafter) Ran(rows []serveRow, verify bool) {
	if verify {
		return
	}
	for _, r := range rows {
		if r.pos == 0 {
			d.slot = r.slot
			d.gen = r.seq
			d.committed = append(d.committed[:0], r.token)
			d.draftKVPos = 0
			d.pendingDraft = nil
			d.lastErr = nil
			continue
		}
		if r.slot != d.slot || r.seq != d.gen {
			continue
		}
		switch {
		case r.pos == len(d.committed):
			d.committed = append(d.committed, r.token)
		case r.pos < len(d.committed):
			d.committed[r.pos] = r.token
			d.committed = d.committed[:r.pos+1]
			if d.draftKVPos > r.pos {
				d.draftKVPos = r.pos
			}
		default:
			// Discontinuous position: stop tracking this sequence.
			d.gen = 0
		}
	}
}

// Draft proposes up to min(d.k, maxK) greedy tokens following current at pos.
func (d *draftModelDrafter) Draft(slot int, gen uint64, current int32, pos, maxK int) []int32 {
	if d.stepper == nil || d.k <= 0 || maxK <= 0 {
		return nil
	}
	if slot != d.slot || gen != d.gen || d.gen == 0 {
		return nil
	}
	if pos != len(d.committed) {
		return nil
	}
	k := min(d.k, maxK)
	if k <= 0 {
		return nil
	}

	// Record current (the target's last emitted token) at position pos.
	d.committed = append(d.committed, current)
	d.pendingPos = pos
	d.pendingDraft = nil

	// Catch up the draft model's KV cache on committed[draftKVPos : pos+1]
	// and obtain the first draft token d_0 (for position pos+1).
	catchup := d.committed[d.draftKVPos : pos+1]
	tok, err := d.stepper.Step(context.Background(), catchup, d.draftKVPos)
	if err != nil {
		d.lastErr = err
		// Roll back committed[pos] since the target will run non-speculatively
		// and report current via Ran().
		d.committed = d.committed[:pos]
		return nil
	}
	d.draftKVPos = pos + 1

	draft := make([]int32, k)
	draft[0] = tok
	for j := 1; j < k; j++ {
		nextTok, err := d.stepper.Step(context.Background(), []int32{draft[j-1]}, pos+j)
		if err != nil {
			d.lastErr = err
			draft = draft[:j]
			break
		}
		d.draftKVPos = pos + j + 1
		draft[j] = nextTok
	}
	d.pendingDraft = draft
	return draft
}

// Verified commits the accepted draft prefix and rolls back the draft KV cache
// to the exact accepted position.
func (d *draftModelDrafter) Verified(slot int, gen uint64, accepted int) {
	if slot != d.slot || gen != d.gen {
		return
	}
	nDraft := len(d.pendingDraft)
	if accepted < 0 {
		accepted = 0
	}
	if accepted > nDraft {
		accepted = nDraft
	}
	if accepted > 0 {
		d.committed = append(d.committed, d.pendingDraft[:accepted]...)
	}
	// Roll back draft KV cache to the exact valid prefix:
	// positions 0 .. pendingPos+accepted (count = pendingPos + 1 + accepted),
	// capped by draftKVPos (when accepted == nDraft, draft ran up to
	// pendingPos+nDraft-1, so count is pendingPos+nDraft).
	validKV := min(d.draftKVPos, d.pendingPos+1+accepted)
	d.draftKVPos = validKV
	d.pendingDraft = nil

	d.mu.Lock()
	d.stats.Steps++
	d.stats.Drafted += nDraft
	d.stats.Accepted += accepted
	d.stats.Emitted += accepted + 1
	d.mu.Unlock()
}
