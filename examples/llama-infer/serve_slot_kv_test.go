//go:build !tpu

package main

import (
	"reflect"
	"testing"
)

func TestSlotKVPromptOnlyLedgerAnd16kMinus1Boundary(t *testing.T) {
	// Item 2: Choose a prompt length where true residency is 16k-1 (4623 = 289*16 - 1 > 4096),
	// so true aligned match is 288*16 = 4608, while a +1 off-by-one error (4624 = 289*16)
	// would flip the aligned match to 4624.
	const (
		turn1Len = 289*servePrefixBlockTokens - 1 // 4623
		turn2Len = 4800
	)
	kv := newServeSlotKV(2)
	turn1 := makeServePrefixTokens(turn1Len, 100)
	callerCopy := append([]int32(nil), turn1...)

	kv.commitPrompt(0, turn1)
	if got := kv.validLen(0); got != turn1Len {
		t.Fatalf("validLen(0) = %d, want %d", got, turn1Len)
	}

	// Item 3: Mutate the caller's slice after commitPrompt; the ledger must own a
	// separate copy and never alias the prompt's backing array.
	for i := range turn1 {
		turn1[i] = -999
	}
	if !reflect.DeepEqual(kv.slots[0].tokens[:kv.validLen(0)], callerCopy) {
		t.Fatal("commitPrompt aliased caller slice backing array")
	}

	// Construct turn 2 sharing all 4623 tokens of turn 1 plus 177 new tokens.
	turn2 := append(append([]int32(nil), callerCopy...), makeServePrefixTokens(turn2Len-turn1Len, 50000)...)
	matched := kv.matchedPrefix(0, turn2)
	const wantAligned = 288 * servePrefixBlockTokens // 4608
	if matched != wantAligned {
		t.Fatalf("matchedPrefix(4623 -> 4800) = %d, want %d (288*16; +1 off-by-one would give 4624)", matched, wantAligned)
	}

	// Verify that if residency had been off by +1 (4624), the aligned match would
	// indeed flip to 4624.
	kvPlusOne := newServeSlotKV(1)
	kvPlusOne.commitPrompt(0, turn2[:turn1Len+1])
	if got := kvPlusOne.matchedPrefix(0, turn2); got != 4624 {
		t.Fatalf("control matchedPrefix(4624 -> 4800) = %d, want 4624", got)
	}

	// Item 1: On acquire, pick the free slot with the largest aligned prefix
	// match, breaking ties by least recently used.
	free := []int{1, 0}
	// An unrelated prompt has matched == 0 on both slots; slot 1 (lastUsed=0)
	// must be chosen over slot 0 (lastUsed=1) so slot 0's 4623-token prefix stays intact.
	unrelated := makeServePrefixTokens(64, 90000)
	idx, m := kv.selectFreeSlot(free, unrelated, true)
	if free[idx] != 1 || m != 0 {
		t.Fatalf("selectFreeSlot(unrelated) picked slot=%d matched=%d, want slot=1 matched=0 (LRU)", free[idx], m)
	}
	kv.onAcquire(1, 0)
	kv.commitPrompt(1, unrelated)

	// Now turn2 arrives with both slots free: slot 0 matches 4608 tokens, slot 1 matches 0.
	idx, m = kv.selectFreeSlot(free, turn2, true)
	if free[idx] != 0 || m != wantAligned {
		t.Fatalf("selectFreeSlot(turn2) picked slot=%d matched=%d, want slot=0 matched=%d", free[idx], m, wantAligned)
	}

	// Verify onAcquire truncates stale tail tokens beyond matched (and zeroes when matched == 0).
	kv.onAcquire(0, 32)
	if got := kv.validLen(0); got != 32 {
		t.Fatalf("validLen(0) after onAcquire(0, 32) = %d, want 32", got)
	}
	kv.onAcquire(0, 0)
	if got := kv.validLen(0); got != 0 {
		t.Fatalf("validLen(0) after onAcquire(0, 0) = %d, want 0", got)
	}
}

func TestSlotKVL1L2PrecedenceAndUnifiedCounters(t *testing.T) {
	state := newServePrefixCacheState(servePrefixPoolBlocks, 4096)
	base := makeServePrefixTokens(4800, 200)
	// Store 256 blocks (4096 tokens) in L2.
	state.storeBlocks(base, 4623)

	// Case 1: L1 matches 4608 tokens (> L2's 4096-token cap). L1 must win
	// (usePool=false) and counters must advance once by (4608, 4800).
	cached, usePool, _ := state.observePromptWithSlot(base, 4608, true)
	if cached != 4608 || usePool {
		t.Fatalf("L1>L2 observePromptWithSlot = (cached=%d, usePool=%v), want (4608, false)", cached, usePool)
	}
	hits, total, _ := state.counters()
	if hits != 4608 || total != 4800 {
		t.Fatalf("counters after L1>L2 = (%d, %d), want (4608, 4800)", hits, total)
	}

	// Case 2: L1 matches 0 tokens (e.g. slot evicted/invalidated), L2 matches 4096.
	// L2 must win (usePool=true) and counters must advance once by (4096, 4800).
	cached2, usePool2, l2Match := state.observePromptWithSlot(base, 0, true)
	if cached2 != 4096 || !usePool2 || len(l2Match.Blocks) != 256 {
		t.Fatalf("L2>L1 observePromptWithSlot = (cached=%d, usePool=%v, blocks=%d), want (4096, true, 256)",
			cached2, usePool2, len(l2Match.Blocks))
	}
	hits, total, _ = state.counters()
	if hits != 4608+4096 || total != 9600 {
		t.Fatalf("counters after L2>L1 = (%d, %d), want (%d, 9600)", hits, total, 4608+4096)
	}

	// Case 3: Tie between L1 and L2 (both 4096). L1 must win (usePool=false) for zero-copy reuse.
	cached3, usePool3, _ := state.observePromptWithSlot(base, 4096, true)
	if cached3 != 4096 || usePool3 {
		t.Fatalf("L1==L2 observePromptWithSlot = (cached=%d, usePool=%v), want (4096, false)", cached3, usePool3)
	}
	pm := state.prefixCacheMetrics()
	if pm.Entries != 256 || pm.Bytes != 256*4096 || pm.Hits != 3 || pm.Misses != 0 || pm.SavedTokens != 4608+4096+4096 {
		t.Fatalf("prefixCacheMetrics = %+v, want Entries=256 Bytes=%d Hits=3 Misses=0 SavedTokens=%d",
			pm, 256*4096, 4608+4096+4096)
	}
}

// TestSlotKVLenMinusOneCap is the named test for production Mutant 2
// ("remove the len-1 cap").
func TestSlotKVLenMinusOneCap(t *testing.T) {
	kv := newServeSlotKV(1)
	prompt64 := makeServePrefixTokens(64, 700)
	kv.commitPrompt(0, prompt64)

	// Identical 64-token prompt must cap lcp at 63 and align to 48, leaving 16
	// suffix tokens to prefill so the step emits a next token.
	got64 := kv.matchedPrefix(0, prompt64)
	if got64 >= len(prompt64) || got64 != 48 {
		t.Fatalf("matchedPrefix on identical 64-token prompt = %d, want 48 (< len=64)", got64)
	}

	// Shorter 32-token prefix of the resident 64-token slot must cap lcp at 31
	// and align to 16, leaving 16 suffix tokens.
	got32 := kv.matchedPrefix(0, prompt64[:32])
	if got32 >= 32 || got32 != 16 {
		t.Fatalf("matchedPrefix on 32-token prefix of 64-token slot = %d, want 16 (< len=32)", got32)
	}
}

// TestSlotKVBlockAlignmentWithL2Store is the named host test for production
// Mutant 4 ("skip 16-token alignment while the L2 store is on").
func TestSlotKVBlockAlignmentWithL2Store(t *testing.T) {
	kv := newServeSlotKV(1)
	state := newServePrefixCacheState(servePrefixPoolBlocks, 4096)

	// Turn 1 has 4623 tokens (289*16 - 1, unaligned tail of 15 tokens) with L2 store on.
	turn1 := makeServePrefixTokens(4623, 300)
	kv.commitPrompt(0, turn1)
	state.storeBlocks(turn1, len(turn1))

	// Turn 2 shares all 4623 tokens of Turn 1 plus 177 new tokens (total 4800).
	turn2 := append(append([]int32(nil), turn1...), makeServePrefixTokens(177, 80000)...)
	slotMatched := kv.matchedPrefix(0, turn2)
	if slotMatched%servePrefixBlockTokens != 0 {
		t.Fatalf("slotMatched = %d is not aligned to %d-token block boundary", slotMatched, servePrefixBlockTokens)
	}
	if slotMatched != 4608 {
		t.Fatalf("slotMatched = %d, want 4608", slotMatched)
	}
	cached, usePool, _ := state.observePromptWithSlot(turn2, slotMatched, true)
	if cached != 4608 || cached%servePrefixBlockTokens != 0 || usePool {
		t.Fatalf("observePromptWithSlot = (cached=%d, usePool=%v), want (4608, false)", cached, usePool)
	}
}
