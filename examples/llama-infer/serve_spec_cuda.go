//go:build linux && !tpu

package main

import (
	"context"
	"fmt"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
)

// trySpeculate runs under stepMu. It handles one request only, so prefills
// and wider batches retain their normal scheduling and tracing paths.
func (b *serveBackend) trySpeculate(ctx context.Context, state *continuousbatch.State, result *continuousbatch.Result, enter time.Time, gap time.Duration) bool {
	// Verification accepts a greedy draft prefix. Sampled requests must
	// use ordinary decoding so each token gets its own sampling step.
	if state.Sampler != nil {
		sampler, ok := state.Sampler.(SamplerConfig)
		if !ok || !sampler.Greedy() {
			return false
		}
	}
	// A phase-only trace does not trace steps, so it does not stop
	// speculation; a request trace does.
	_, traced := state.Trace.(*requestTrace)
	seq, ok := state.KV.(serveSequence)
	if !ok || seq.spec == nil || b.step.runtimeSnapshot.Model.SpecNgram == 0 || traced {
		return false
	}
	snapshot := b.stepSnapshot(ctx)
	if snapshot == nil {
		snapshot = b.step.runtimeSnapshot
	}
	b.mu.Lock()
	pending, live := len(b.pending), b.live
	b.mu.Unlock()
	if pending != 0 || live != 1 {
		return false
	}
	draft := seq.spec.draft(snapshot.Model.SpecNgram, state.Position, b.step.cfg.MaxSeqLen, state.Limit-state.Generated)
	if len(draft) == 0 {
		return false
	}
	rows := make([]serveRow, len(draft)+1)
	states := make([]*continuousbatch.State, len(rows))
	for i := range rows {
		token := state.Current
		if i > 0 {
			token = draft[i-1]
		}
		rows[i] = serveRow{token: token, slot: seq.slot, pos: state.Position + i, seq: seq.gen}
		states[i] = state
	}
	// RoPEStore writes distinct (slot, position) cells. The next kernel in
	// the same stream sees all writes; attention row j reads only <= pos+j.
	// Use singleton attention, matching the normal decode kernel rather
	// than changing to the tiled-prefill reduction for this short sequence.
	b.step.verifying = true
	target, rec, err := b.runRowsLocked(ctx, rows, states, enter, gap, false)
	b.step.verifying = false
	if err != nil {
		result.Err = fmt.Errorf("cuda ngram verify: %w", err)
		return true
	}
	ids, stats, done, err := finishServeDraft(seq.spec, target, draft, state.Generated, state.MinTokens, b.cfg.IsEOS)
	if err != nil {
		result.Err = err
		return true
	}
	result.Done = done
	for i, id := range ids {
		tok := continuousbatch.Token{ID: id, StepID: b.stepIDs.Load(), AdmissionStepID: seq.admissionStepID, SettingsGeneration: snapshot.Generation}
		if b.syncDetok {
			text, err := b.Detokenize(id)
			if err != nil {
				result.Err = err
				return true
			}
			tok.Text = text
		}
		result.Tokens = append(result.Tokens, tok)
		if rec != nil {
			rec.EmittedTokens = append(rec.EmittedTokens, serveStepEmittedToken{ReqID: state.ID, TokenIdx: state.Generated + i, TokenID: id, AdmissionStepID: seq.admissionStepID})
		}
	}
	if rec != nil {
		rec.DecodeReqIDs = []string{state.ID}
		rec.Speculation = &stats
		b.step.stepLog.finishStep(rec)
	}
	if b.step.hostTiming || b.step.stepLog != nil {
		b.lastStepEnd = time.Now()
	}
	return true
}
