//go:build linux && !tpu

package main

import (
	"context"
	"os"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
)

// TestServeOrphanedPromptsFinish releases the last decoding sequence while a
// batch of two prompts waits for decode steps to carry it. The first prompt
// fits one step and the second needs three, so the steps that take over,
// which run without a decoding sequence, finish the first prompt while the
// second still has rows. Those steps must run until both are done: the batch
// returns, and its sequences start decoding, only once every prompt in it is
// prefilled, so no decode step can carry the second prompt's rest.
func TestServeOrphanedPromptsFinish(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	b, err := newServeBackend(eng, cfg, 3)
	if err != nil {
		t.Fatal(err)
	}
	defer b.Close()

	prompt := func(n int) *continuousbatch.State {
		ids := make([]int32, n)
		for i := range ids {
			ids[i] = int32(1000 + i)
		}
		return &continuousbatch.State{PromptTokenIDs: ids}
	}
	ctx := context.Background()
	live := prompt(8)
	if r := b.PrefillBatch([]continuousbatch.PrefillRequest{{Context: ctx, State: live}}); r[0].Err != nil {
		t.Fatal(r[0].Err)
	}

	short, long := prompt(8), prompt(2*servePrefillRows+100)
	done := make(chan []continuousbatch.Result, 1)
	go func() {
		done <- b.PrefillBatch([]continuousbatch.PrefillRequest{{Context: ctx, State: short}, {Context: ctx, State: long}})
	}()
	for {
		b.mu.Lock()
		n := len(b.pending)
		b.mu.Unlock()
		if n == 2 {
			break
		}
		time.Sleep(time.Millisecond)
	}
	b.Release(live)

	select {
	case results := <-done:
		for _, r := range results {
			if r.Err != nil {
				t.Fatal(r.Err)
			}
		}
	case <-time.After(30 * time.Second):
		t.Fatal("orphaned prompts did not finish prefill")
	}
}
