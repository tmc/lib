//go:build linux && !tpu

package main

import (
	"context"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
)

// TestServeOrphanedPromptsFinish releases the last decoding sequence while
// two prompts wait for its decode steps to carry them. The prefill-only steps
// that take over must run until both are done. The first prompt fits one
// step and the second needs two, so the first must be reported while the
// second still has rows. Once reported it is a decoding sequence and the
// prefill-only steps stop; releasing it at its first token, as a sequence
// that ends there is released, must start them again.
func TestServeOrphanedPromptsFinish(t *testing.T) {
	b, live := newDecodingServeBackend(t)
	ctx := context.Background()

	states := []*continuousbatch.State{testPrompt(20), testPrompt(servePrefillRows + 300)}
	type report struct {
		i       int
		err     error
		pending int
	}
	reports := make(chan report, len(states))
	b.StartPrefill([]continuousbatch.PrefillRequest{{Context: ctx, State: states[0]}, {Context: ctx, State: states[1]}}, func(i int, r continuousbatch.Result) {
		b.mu.Lock()
		n := len(b.pending)
		b.mu.Unlock()
		b.Release(states[i])
		reports <- report{i, r.Err, n}
	})
	b.Release(live)

	for want := range states {
		select {
		case r := <-reports:
			if r.err != nil {
				t.Fatal(r.err)
			}
			if r.i != want {
				t.Fatalf("prompt %d reported, want %d", r.i, want)
			}
			if want == 0 && r.pending != 1 {
				t.Fatalf("short prompt reported with %d prompts pending, want 1", r.pending)
			}
		case <-time.After(30 * time.Second):
			t.Fatal("orphaned prompts did not finish prefill")
		}
	}
}

// newDecodingServeBackend returns a backend with three slots and one
// sequence prefilled on it, ready to decode.
func newDecodingServeBackend(t *testing.T) (*serveBackend, *continuousbatch.State) {
	t.Helper()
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
	t.Cleanup(b.Close)
	live := testPrompt(8)
	r := b.PrefillBatch([]continuousbatch.PrefillRequest{{Context: context.Background(), State: live}})
	if r[0].Err != nil {
		t.Fatal(r[0].Err)
	}
	live.Current = r[0].Token.ID
	return b, live
}

func testPrompt(n int) *continuousbatch.State {
	ids := make([]int32, n)
	for i := range ids {
		ids[i] = int32(1000 + i)
	}
	return &continuousbatch.State{PromptTokenIDs: ids}
}

// startPrefill starts prefilling states on b and returns a channel that
// receives the index of each state as it is reported.
func startPrefill(t *testing.T, b *serveBackend, states ...*continuousbatch.State) <-chan int {
	t.Helper()
	requests := make([]continuousbatch.PrefillRequest, len(states))
	for i, state := range states {
		requests[i] = continuousbatch.PrefillRequest{Context: context.Background(), State: state}
	}
	reported := make(chan int, len(states))
	b.StartPrefill(requests, func(i int, r continuousbatch.Result) {
		if r.Err != nil {
			t.Error(r.Err)
		}
		reported <- i
	})
	return reported
}

// decodeStep runs one decode step of live on b.
func decodeStep(t *testing.T, b *serveBackend, live *continuousbatch.State) {
	t.Helper()
	r := b.DecodeBatch(context.Background(), []*continuousbatch.State{live})
	if r[0].Err != nil {
		t.Fatal(r[0].Err)
	}
	live.Current = r[0].Token.ID
	live.Position++
}

// reportedNow returns the indexes reported so far.
func reportedNow(reported <-chan int) []int {
	var got []int
	for {
		select {
		case i := <-reported:
			got = append(got, i)
		default:
			return got
		}
	}
}

// TestServePromptJoinsNextStep starts a prompt while a sequence decodes and
// then runs one decode step. The prompt fits beside the decode row, so that
// step must carry all of it and report it.
func TestServePromptJoinsNextStep(t *testing.T) {
	b, live := newDecodingServeBackend(t)
	short := testPrompt(20)
	reported := startPrefill(t, b, short)
	decodeStep(t, b, live)
	if got := reportedNow(reported); !slices.Equal(got, []int{0}) {
		t.Fatalf("after one decode step, reported %v, want [0]", got)
	}
	b.Release(short)
	b.Release(live)
}

// TestServeReportsEachPrompt starts a 20-token prompt and a longer one in
// one call while a sequence decodes. The first decode step finishes the
// short prompt but not the long one, and must report the short one then.
func TestServeReportsEachPrompt(t *testing.T) {
	b, live := newDecodingServeBackend(t)
	short, long := testPrompt(20), testPrompt(servePrefillRows+300)
	reported := startPrefill(t, b, short, long)
	decodeStep(t, b, live)
	if got := reportedNow(reported); !slices.Equal(got, []int{0}) {
		t.Fatalf("after first decode step, reported %v, want [0]", got)
	}
	decodeStep(t, b, live)
	if got := reportedNow(reported); !slices.Equal(got, []int{1}) {
		t.Fatalf("after second decode step, reported %v, want [1]", got)
	}
	b.Release(short)
	b.Release(long)
	b.Release(live)
}

func TestServePinnedStagingAndMutants(t *testing.T) {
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

	t.Setenv("LLAMA_SERVE_PAGEABLE_IO", "")
	t.Setenv("LLAMA_SERVE_SYNC_DETOKENIZE", "")
	t.Setenv("LLAMA_SERVE_HOST_TIMING", "1")
	b, err := newServeBackend(eng, cfg, 4)
	if err != nil {
		t.Fatal(err)
	}
	if b.step.pageable {
		t.Fatal("default serveStep has pageable=true, want false")
	}
	if b.step.hostIOAlloc.Ptr() == 0 || b.step.outAlloc.Ptr() == 0 {
		t.Fatalf("pinned allocations missing: hostIOAlloc=%#x outAlloc=%#x", b.step.hostIOAlloc.Ptr(), b.step.outAlloc.Ptr())
	}
	if len(b.step.hostIO) != ioOut*servePrefillRows || len(b.step.out) != servePrefillRows {
		t.Fatalf("unexpected slice lengths: hostIO=%d out=%d", len(b.step.hostIO), len(b.step.out))
	}
	if b.syncDetok {
		t.Fatal("default serveBackend has syncDetok=true, want false")
	}
	b.Close()
	if b.step.hostIOAlloc.Ptr() != 0 || b.step.outAlloc.Ptr() != 0 {
		t.Fatalf("pinned allocations not cleared on Close: hostIOAlloc=%#x outAlloc=%#x", b.step.hostIOAlloc.Ptr(), b.step.outAlloc.Ptr())
	}

	t.Setenv("LLAMA_SERVE_PAGEABLE_IO", "1")
	t.Setenv("LLAMA_SERVE_SYNC_DETOKENIZE", "1")
	mb, err := newServeBackend(eng, cfg, 4)
	if err != nil {
		t.Fatal(err)
	}
	defer mb.Close()
	if !mb.step.pageable {
		t.Fatal("mutant LLAMA_SERVE_PAGEABLE_IO=1 has pageable=false, want true")
	}
	if mb.step.hostIOAlloc.Ptr() != 0 || mb.step.outAlloc.Ptr() != 0 {
		t.Fatalf("mutant LLAMA_SERVE_PAGEABLE_IO=1 allocated pinned buffers: hostIOAlloc=%#x outAlloc=%#x", mb.step.hostIOAlloc.Ptr(), mb.step.outAlloc.Ptr())
	}
	if !mb.syncDetok {
		t.Fatal("mutant LLAMA_SERVE_SYNC_DETOKENIZE=1 has syncDetok=false, want true")
	}
}
