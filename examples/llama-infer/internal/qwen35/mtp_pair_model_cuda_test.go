//go:build linux && !tpu

package qwen35

import (
	"slices"
	"testing"
)

func testNativeMTPPairedModelRollback(t *testing.T, e *Engine, prompt []int32) {
	t.Helper()
	const slot = 0
	pos := int32(len(prompt))
	known, _, err := e.Prefill(slot, prompt, false)
	invariantCheck(t, err)
	h := e.cfg.HiddenSize
	b1 := func(token, position int32) (int32, []float32, []float32) {
		e.mu.Lock()
		defer e.mu.Unlock()
		next, logits, err := e.forwardBatchLocked([]int32{token}, []int32{slot}, []int32{position}, true)
		invariantCheck(t, err)
		hidden := make([]float32, h)
		invariantCheck(t, e.dNormed.Slice(0, h).CopyToHost(hidden))
		return next[0], logits[0], hidden
	}
	wantFirst, wantLogits, wantHidden := b1(known, pos)
	wantState := snapshotInvariantState(t, e, slot, int(pos)+1)
	wantNext, _, _ := b1(wantFirst, pos+1)
	wantNextState := snapshotInvariantState(t, e, slot, int(pos)+2)

	startAgain, _, err := e.Prefill(slot, prompt, false)
	invariantCheck(t, err)
	if startAgain != known {
		t.Fatalf("reset prefill token %d, want %d", startAgain, known)
	}
	kvWidth := e.cfg.NumKeyValueHeads * e.cfg.HeadDim
	fullLayers := e.cfg.NumFullAttnLayers()
	targetRow := func() (k, v []uint16) {
		k = make([]uint16, fullLayers*kvWidth)
		v = make([]uint16, fullLayers*kvWidth)
		for layer := range fullLayers {
			start := (layer*e.opts.MaxSeqLen + int(pos) + 1) * kvWidth
			out := layer * kvWidth
			invariantCheck(t, e.dKCache.Slice(start, start+kvWidth).CopyToHost(k[out:out+kvWidth]))
			invariantCheck(t, e.dVCache.Slice(start, start+kvWidth).CopyToHost(v[out:out+kvWidth]))
		}
		return k, v
	}
	draft := func() (k, v []uint16) {
		n := (int(pos) + 1) * kvWidth
		k, v = make([]uint16, n), make([]uint16, n)
		invariantCheck(t, e.mtp.k.Slice(0, n).CopyToHost(k))
		invariantCheck(t, e.mtp.v.Slice(0, n).CopyToHost(v))
		return k, v
	}
	forced := (wantFirst + 1) % int32(e.cfg.VocabSize)
	func() {
		e.mu.Lock()
		defer e.mu.Unlock()
		e.mtp.next = -1
		guess, err := e.runMTPLocked(known, pos-1, true)
		invariantCheck(t, err)
		kBefore, vBefore := targetRow()
		dkBefore, dvBefore := draft()
		got, err := e.finishMTPPairedLocked(known, slot, pos, forced)
		invariantCheck(t, err)
		if !slices.Equal(got, []int32{wantFirst}) {
			t.Fatalf("forced-reject result %v, want [%d]", got, wantFirst)
		}
		t.Logf("forced_reject ordinary_guess=%d forced=%d verified=%d", guess, forced, got[0])
		k, v := targetRow()
		if !slices.Equal(k, kBefore) || !slices.Equal(v, vBefore) {
			t.Fatal("forced rejection did not restore the tentative target KV row")
		}
		dk, dv := draft()
		if !slices.Equal(dk, dkBefore) || !slices.Equal(dv, dvBefore) {
			t.Fatal("forced rejection advanced draft KV past the known token")
		}
		logits := make([]float32, e.cfg.VocabSize)
		hidden := make([]float32, h)
		invariantCheck(t, e.dLogits.Slice(0, e.cfg.VocabSize).CopyToHost(logits))
		invariantCheck(t, e.mtp.previous.CopyToHost(hidden))
		compareInvariantFloats(t, "forced rejection logits", logits, wantLogits)
		compareInvariantFloats(t, "forced rejection hidden", hidden, wantHidden)
	}()
	compareInvariantState(t, "forced rejection", snapshotInvariantState(t, e, slot, int(pos)+1), wantState)
	next, err := e.ForwardMTP(wantFirst, slot, pos+1, false)
	invariantCheck(t, err)
	if !slices.Equal(next, []int32{wantNext}) {
		t.Fatalf("sequential replacement %v, want [%d]", next, wantNext)
	}
	compareInvariantState(t, "rejected replacement", snapshotInvariantState(t, e, slot, int(pos)+2), wantNextState)
}
