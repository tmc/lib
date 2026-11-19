//go:build !darwin && !tpu

package main

import "testing"

// TestPrefixStoreFlushErrorResetsPool checks that a store flush that fails
// leaves no pool entry whose copy may not have run. The pair buffer has no
// room (maxPairsPerHalf is 0), so the flush fails before it launches any
// copy, without a device.
func TestPrefixStoreFlushErrorResetsPool(t *testing.T) {
	pg := &servePrefixGPU{state: newServePrefixCacheState(8, 0), allocated: true}
	b := &serveBackend{step: &serveStep{prefixGPU: pg}}
	tokens := make([]int32, 3*servePrefixBlockTokens+1)
	for i := range tokens {
		tokens[i] = int32(i + 1)
	}
	p := &servePrompt{tokens: tokens, next: len(tokens)}
	b.queuePromptPrefixStores(p, true)
	if len(pg.pendingStores) == 0 {
		t.Fatal("no stores queued")
	}
	if err := b.step.flushPrefixStoresAsync(); err == nil {
		t.Fatal("flushPrefixStoresAsync succeeded with a full pair buffer")
	}
	b.step.abortPrefixStep()
	if m := pg.state.cache.MatchPrompt(tokens); len(m.Blocks) != 0 {
		t.Fatalf("after a failed store flush, a matching prompt restores %d blocks whose copies never ran", len(m.Blocks))
	}
}
