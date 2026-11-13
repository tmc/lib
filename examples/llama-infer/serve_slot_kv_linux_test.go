//go:build linux && !tpu

package main

import (
	"context"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

func newHostSlotKVTestBackend(t *testing.T, slots int, extra map[string]any) (*serveBackend, *servesettings.Manager) {
	t.Helper()
	boot := map[string]any{
		"serve.slots":        slots,
		"serve.max_active":   slots,
		"serve.prefix_cache": true,
	}
	for k, v := range extra {
		boot[k] = v
	}
	mgr, err := servesettings.New(servesettings.Options{Bootstrap: boot})
	if err != nil {
		t.Fatalf("servesettings.New: %v", err)
	}
	s := &serveStep{
		serveShared: serveShared{
			maxRows: 512,
			slots:   slots,
		},
		tiled:           true,
		hostIO:          make([]int32, 7*512),
		runtimeSnapshot: mgr.Snapshot(),
	}
	s.cfg.VocabSize = 32000
	s.cfg.MaxSeqLen = 8192
	s.cfg.NumHiddenLayers = 16
	s.cfg.NumAttentionHeads = 32
	s.cfg.NumKeyValueHeads = 8
	s.cfg.HiddenSize = 2048
	s.initPrefixCache(nil)
	s.runHook = func(_ []serveRow, outputs []int) ([]int32, error) {
		return make([]int32, len(outputs)), nil
	}

	b := &serveBackend{
		engine: &ModelEngine{},
		step:   s,
		gen:    make([]uint64, slots),
		slotKV: newServeSlotKV(slots),
	}
	for i := slots - 1; i >= 0; i-- {
		b.free = append(b.free, i)
	}
	if err := b.setSettings(mgr); err != nil {
		t.Fatalf("b.setSettings: %v", err)
	}
	return b, mgr
}

// TestSlotKVCommitOnlyAfterStepSucceeds is the named test for production
// Mutant 1 ("commit the ledger before the step succeeds").
func TestSlotKVCommitOnlyAfterStepSucceeds(t *testing.T) {
	b, _ := newHostSlotKVTestBackend(t, 2, nil)

	prompt := makeServePrefixTokens(64, 500)
	st := &continuousbatch.State{ID: "req-fail-step", PromptTokenIDs: prompt}
	p, err := b.newPrompt(continuousbatch.PrefillRequest{Context: context.Background(), State: st})
	if err != nil {
		t.Fatalf("newPrompt: %v", err)
	}
	var reported continuousbatch.Result
	p.report = func(r continuousbatch.Result) { reported = r }
	b.pending = append(b.pending, p)

	if b.slotKV.commits != 0 || b.slotKV.validLen(p.seq.slot) != 0 {
		t.Fatalf("before runRowsLocked: commits=%d validLen=%d, want 0 and 0",
			b.slotKV.commits, b.slotKV.validLen(p.seq.slot))
	}

	// Cancel ctx so runStep fails before GPU execution.
	cancelledCtx, cancel := context.WithCancel(context.Background())
	cancel()
	_, _, stepErr := b.runRowsLocked(cancelledCtx, nil, nil, time.Now(), 0, true)
	if stepErr == nil {
		t.Fatal("expected runRowsLocked with cancelled ctx to fail")
	}
	if reported.Err == nil {
		t.Fatal("expected finishPrompt to report error")
	}
	if b.slotKV.commits != 0 {
		t.Fatalf("commitPrompt ran %d times on a failed step, want 0 (ledger committed before step succeeded)", b.slotKV.commits)
	}
	if got := b.slotKV.validLen(p.seq.slot); got != 0 {
		t.Fatalf("slot %d validLen after failed step = %d, want 0", p.seq.slot, got)
	}
}

// TestSlotKVInvalidateOnErrorAndSettingsChange is the named test for
// production Mutant 3 ("skip invalidation on error or settings change").
func TestSlotKVInvalidateOnErrorAndSettingsChange(t *testing.T) {
	t.Run("InvalidateOnPrefillAndDecodeStepError", func(t *testing.T) {
		b, _ := newHostSlotKVTestBackend(t, 2, nil)

		// Seed slot 0 with 64 valid prompt tokens as if Turn 1 succeeded and released.
		turn1 := makeServePrefixTokens(64, 900)
		b.slotKV.commitPrompt(0, turn1)
		if got := b.slotKV.validLen(0); got != 64 {
			t.Fatalf("initial validLen(0) = %d, want 64", got)
		}

		// Turn 2 shares 48 tokens with Turn 1 in slot 0, then has an invalid
		// suffix token (-1) so runStep fails in layout after slot 0 is acquired
		// with matched=48.
		turn2Bad := append(append([]int32(nil), turn1[:48]...), makeServePrefixTokens(16, 4000)...)
		turn2Bad[len(turn2Bad)-1] = -1
		st2 := &continuousbatch.State{ID: "turn2-bad", PromptTokenIDs: turn2Bad}
		if _, err := b.Prefill(context.Background(), st2); err == nil {
			t.Fatal("expected Prefill with invalid suffix token -1 to fail")
		}

		// After the step error, slot 0 must have been invalidated before release.
		if got := b.slotKV.validLen(0); got != 0 {
			t.Fatalf("slot 0 validLen after failed prefill step = %d, want 0 (invalidation skipped on error)", got)
		}

		// A subsequent Turn 3 with Turn 1's prefix must get matched == 0.
		turn3 := append(append([]int32(nil), turn1[:48]...), makeServePrefixTokens(16, 5000)...)
		p3, err := b.newPrompt(continuousbatch.PrefillRequest{
			Context: context.Background(),
			State:   &continuousbatch.State{ID: "turn3", PromptTokenIDs: turn3},
		})
		if err != nil {
			t.Fatalf("Turn 3 newPrompt: %v", err)
		}
		defer b.release(p3.seq)
		if p3.slotMatched != 0 {
			t.Fatalf("Turn 3 slotMatched after Turn 2 error = %d, want 0", p3.slotMatched)
		}

		// Also verify decode-step error invalidation: seed slot 1 with 64 tokens,
		// acquire slot 1 as an active sequence, and run a failing DecodeBatch step.
		seq1, err := b.acquire()
		if err != nil {
			t.Fatalf("acquire slot: %v", err)
		}
		b.slotKV.commitPrompt(seq1.slot, turn1)
		decState := &continuousbatch.State{
			ID:       "decode-bad",
			KV:       seq1,
			Current:  -1, // invalid token triggers layout error in runStep
			Position: 64,
		}
		res := b.DecodeBatch(context.Background(), []*continuousbatch.State{decState})
		if len(res) != 1 || res[0].Err == nil {
			t.Fatalf("expected DecodeBatch with invalid token -1 to fail, got %+v", res)
		}
		if got := b.slotKV.validLen(seq1.slot); got != 0 {
			t.Fatalf("slot %d validLen after failed decode step = %d, want 0", seq1.slot, got)
		}
		b.release(seq1)
	})

	t.Run("InvalidateOnEverySettingsTransition", func(t *testing.T) {
		b, mgr := newHostSlotKVTestBackend(t, 2, nil)
		turn1 := makeServePrefixTokens(64, 1200)

		// 1. Graph-affecting transition (serve.untiled_prefill_attn) via warmSettings,
		// plus a direct warmSettings call so both warmSettings and transitionSettings
		// reset sites are independently exercised.
		b.slotKV.commitPrompt(0, turn1)
		if err := b.warmSettings(context.Background(), mgr.Snapshot()); err != nil {
			t.Fatalf("warmSettings: %v", err)
		}
		if got := b.slotKV.validLen(0); got != 0 {
			t.Fatalf("validLen(0) after warmSettings = %d, want 0", got)
		}
		b.slotKV.commitPrompt(0, turn1)
		res := mgr.Apply(context.Background(), servesettings.Update{
			Layer:   "admin",
			Version: "toggle-untiled",
			Values:  map[string]any{"serve.untiled_prefill_attn": true},
		})
		if !res.ACK {
			t.Fatalf("Apply(serve.untiled_prefill_attn=true) failed: %+v", res)
		}
		if got := b.slotKV.validLen(0); got != 0 {
			t.Fatalf("validLen(0) after serve.untiled_prefill_attn transition = %d, want 0", got)
		}

		// 2. Non-graph-affecting transition (serve.admission_log) via transitionSettings.
		b.slotKV.commitPrompt(0, turn1)
		res2 := mgr.Apply(context.Background(), servesettings.Update{
			Layer:   "admin",
			Version: "toggle-admission-log",
			Values:  map[string]any{"serve.admission_log": true},
		})
		if !res2.ACK {
			t.Fatalf("Apply(serve.admission_log=true) failed: %+v", res2)
		}
		if got := b.slotKV.validLen(0); got != 0 {
			t.Fatalf("validLen(0) after serve.admission_log transition = %d, want 0", got)
		}
	})

	t.Run("SettingsChangeBetweenNewPromptAndFirstStep", func(t *testing.T) {
		b, mgr := newHostSlotKVTestBackend(t, 2, nil)
		turn1 := makeServePrefixTokens(64, 1500)
		b.slotKV.commitPrompt(0, turn1)

		// newPrompt acquires slot 0 with slotMatched=48 before any step runs.
		turn2 := append(append([]int32(nil), turn1[:48]...), makeServePrefixTokens(16, 6000)...)
		st := &continuousbatch.State{ID: "queued-before-transition", PromptTokenIDs: turn2}
		p, err := b.newPrompt(continuousbatch.PrefillRequest{Context: context.Background(), State: st})
		if err != nil {
			t.Fatalf("newPrompt: %v", err)
		}
		if p.slotMatched != 48 {
			t.Fatalf("p.slotMatched at newPrompt = %d, want 48", p.slotMatched)
		}
		p.report = func(continuousbatch.Result) {}
		b.pending = append(b.pending, p)

		// Apply a settings transition while p is still queued before its first step.
		res := mgr.Apply(context.Background(), servesettings.Update{
			Layer:   "admin",
			Version: "mid-queue-transition",
			Values:  map[string]any{"serve.untiled_prefill_attn": true},
		})
		if !res.ACK {
			t.Fatalf("Apply(serve.untiled_prefill_attn=true) failed: %+v", res)
		}

		// Run the step: preparePromptPrefixLocked must re-check slotKV, clear
		// p.slotMatched to 0, and count 0 cached hit tokens.
		if _, _, err := b.runRowsLocked(context.Background(), nil, nil, time.Now(), 0, true); err != nil {
			t.Fatalf("runRowsLocked: %v", err)
		}
		if p.slotMatched != 0 {
			t.Fatalf("p.slotMatched after mid-queue settings transition = %d, want 0", p.slotMatched)
		}
		hits, total, _ := b.servePrefixTokenCounters()
		if hits != 0 || total != uint64(len(turn2)) {
			t.Fatalf("counters after mid-queue transition = (hits=%d, total=%d), want (0, %d)", hits, total, len(turn2))
		}
		b.Release(st)
	})

	t.Run("ChunkedPrefillSpanningSettingsTransition", func(t *testing.T) {
		b, mgr := newHostSlotKVTestBackend(t, 2, map[string]any{
			"serve.prefill_rows":         512,
			"serve.burst_prefill_tokens": 512,
			"serve.prompt_rows_per_step": 64,
		})

		// 1. Control: 2-chunk prefill (575 tokens = 36*16 - 1) without a settings
		// transition commits exact prompt length 575 after chunk 2 succeeds (also
		// catching any +1 first-token ledger bug on the host).
		prompt575 := makeServePrefixTokens(575, 2100)
		stCtrl := &continuousbatch.State{ID: "chunked-ctrl", PromptTokenIDs: prompt575}
		pCtrl, err := b.newPrompt(continuousbatch.PrefillRequest{Context: context.Background(), State: stCtrl})
		if err != nil {
			t.Fatalf("newPrompt(ctrl): %v", err)
		}
		pCtrl.report = func(continuousbatch.Result) {}
		b.pending = append(b.pending, pCtrl)

		// Chunk 1 (512 rows, !pt.last).
		if _, _, err := b.runRowsLocked(context.Background(), nil, nil, time.Now(), 0, true); err != nil {
			t.Fatalf("ctrl chunk 1 runRowsLocked: %v", err)
		}
		if got := b.slotKV.validLen(pCtrl.seq.slot); got != 0 {
			t.Fatalf("ctrl validLen after chunk 1 (!pt.last) = %d, want 0", got)
		}
		// Chunk 2 (63 rows, pt.last).
		if _, _, err := b.runRowsLocked(context.Background(), nil, nil, time.Now(), 0, true); err != nil {
			t.Fatalf("ctrl chunk 2 runRowsLocked: %v", err)
		}
		if got := b.slotKV.validLen(pCtrl.seq.slot); got != len(prompt575) {
			t.Fatalf("ctrl validLen after chunk 2 = %d, want %d", got, len(prompt575))
		}
		b.Release(stCtrl)

		// 2. Chunked prefill spanning a settings transition between chunk 1 and
		// chunk 2 must NOT commit KV partly written under old settings.
		promptSpan := makeServePrefixTokens(576, 2900)
		stSpan := &continuousbatch.State{ID: "chunked-span", PromptTokenIDs: promptSpan}
		pSpan, err := b.newPrompt(continuousbatch.PrefillRequest{Context: context.Background(), State: stSpan})
		if err != nil {
			t.Fatalf("newPrompt(span): %v", err)
		}
		pSpan.report = func(continuousbatch.Result) {}
		b.pending = append(b.pending, pSpan)

		// Chunk 1 runs at generation G.
		if _, _, err := b.runRowsLocked(context.Background(), nil, nil, time.Now(), 0, true); err != nil {
			t.Fatalf("span chunk 1 runRowsLocked: %v", err)
		}
		// Transition settings to generation G+1 before chunk 2 runs.
		res := mgr.Apply(context.Background(), servesettings.Update{
			Layer:   "admin",
			Version: "mid-chunk-transition",
			Values:  map[string]any{"serve.untiled_prefill_attn": true},
		})
		if !res.ACK {
			t.Fatalf("Apply(mid-chunk-transition) failed: %+v", res)
		}
		// Chunk 2 finishes at generation G+1 != pSpan.prepareGen; must invalidate, not commit.
		if _, _, err := b.runRowsLocked(context.Background(), nil, nil, time.Now(), 0, true); err != nil {
			t.Fatalf("span chunk 2 runRowsLocked: %v", err)
		}
		if got := b.slotKV.validLen(pSpan.seq.slot); got != 0 {
			t.Fatalf("span validLen after chunked prefill across settings transition = %d, want 0", got)
		}
		b.Release(stSpan)
	})
}
