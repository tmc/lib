//go:build linux && !tpu

package main

import (
	"context"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

// TestServeBackendKVSessionCounts drives requests carrying a kv_session
// through the serving backend's prefill path and checks the prefix cache's
// branch counts: a request counts its prompt's blocks for its branch, and
// the branch's last request releases them whether it succeeds or is
// cancelled before its first step.
func TestServeBackendKVSessionCounts(t *testing.T) {
	b, _ := newHostSlotKVTestBackend(t, 2, nil)
	cache := b.step.prefixGPU.state.cache
	prompt := makeServePrefixTokens(4*servePrefixBlockTokens+1, 700)
	hashes := cudakv.HashPrefixBlocks(prompt, servePrefixBlockTokens)
	refs := func() []int {
		out := make([]int, len(hashes))
		for i, h := range hashes {
			out[i] = cache.BranchRefs(h)
		}
		return out
	}
	want := func(what string, n int) {
		t.Helper()
		for i, got := range refs() {
			if got != n {
				t.Fatalf("%s: refs of block %d = %d, want %d", what, i, got, n)
			}
		}
	}
	prefill := func(ctx context.Context, id string) error {
		t.Helper()
		st := &continuousbatch.State{ID: id, PromptTokenIDs: prompt}
		_, err := b.Prefill(ctx, st)
		if err == nil {
			b.Release(st)
		}
		return err
	}
	session := func(k KVSession) context.Context { return withKVSession(context.Background(), &k) }

	if err := prefill(context.Background(), "plain"); err != nil {
		t.Fatal(err)
	}
	want("request without kv_session", 0)

	if err := prefill(session(KVSession{SessionID: "a"}), "a1"); err != nil {
		t.Fatal(err)
	}
	want("branch a", 1)
	if err := prefill(session(KVSession{SessionID: "b"}), "b1"); err != nil {
		t.Fatal(err)
	}
	want("branches a and b", 2)
	if err := prefill(session(KVSession{SessionID: "a", End: true}), "a2"); err != nil {
		t.Fatal(err)
	}
	want("after a's last request", 1)

	canceled, cancel := context.WithCancel(session(KVSession{SessionID: "b", End: true}))
	cancel()
	p, err := b.newPrompt(continuousbatch.PrefillRequest{Context: context.Background(), State: &continuousbatch.State{ID: "b2", PromptTokenIDs: prompt}})
	if err != nil {
		t.Fatal(err)
	}
	p.ctx = canceled
	p.report = func(continuousbatch.Result) {}
	b.pending = append(b.pending, p)
	if _, _, err := b.runRowsLocked(context.Background(), nil, nil, time.Now(), 0, true); err != nil {
		t.Fatalf("step after cancel: %v", err)
	}
	want("after b's cancelled last request", 0)
}
