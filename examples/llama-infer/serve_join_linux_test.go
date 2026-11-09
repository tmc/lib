//go:build linux && !tpu

package main

import (
	"context"
	"fmt"
	"math/rand/v2"
	"os"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
)

// joinBackend counts the decode steps between a prompt's prefill and the
// first decode step that carries its sequence.
type joinBackend struct {
	*serveBackend
	mu       sync.Mutex
	decodes  int
	widths   []int
	readyAt  map[*continuousbatch.State]int // decode count when prefill returned
	joinWait []int
}

func (b *joinBackend) StartPrefill(reqs []continuousbatch.PrefillRequest, report func(int, continuousbatch.Result)) {
	b.serveBackend.StartPrefill(reqs, func(i int, r continuousbatch.Result) {
		b.mu.Lock()
		b.readyAt[reqs[i].State] = b.decodes
		b.mu.Unlock()
		report(i, r)
	})
}

func (b *joinBackend) DecodeBatch(ctx context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	b.mu.Lock()
	for _, s := range states {
		if at, ok := b.readyAt[s]; ok {
			b.joinWait = append(b.joinWait, b.decodes-at)
			delete(b.readyAt, s)
		}
	}
	b.widths = append(b.widths, len(states))
	b.decodes++
	b.mu.Unlock()
	return b.serveBackend.DecodeBatch(ctx, states)
}

// TestServeC64 serves 128 requests at concurrency 64 and logs throughput,
// decode width and how many decode steps each prefilled sequence waits to
// join. It runs only with LLAMA_SERVE_TIMING set.
func TestServeC64(t *testing.T) {
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" || os.Getenv("LLAMA_SERVE_TIMING") == "" {
		t.Skip("LLAMA_MODEL_PATH or LLAMA_SERVE_TIMING is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	sb, err := newTestServeBackend(t, eng, cfg, servingSequences)
	if err != nil {
		t.Fatal(err)
	}
	defer sb.Close()
	const c, n, out = 64, 128, 128
	for rep := range 3 {
		jb := &joinBackend{serveBackend: sb, readyAt: map[*continuousbatch.State]int{}}
		sched, err := continuousbatch.New(jb, continuousbatch.Config{MaxActive: servingSequences, MaxQueue: 4 * servingSequences, MaxBatch: servingSequences, BatchWait: servingBatchWait, TokenBuffer: 1024, PrefillWorkers: 4})
		if err != nil {
			t.Fatal(err)
		}
		rng := rand.New(rand.NewPCG(1, uint64(rep)))
		prompts := make([][]int32, n)
		for i := range prompts {
			ids := make([]int32, 200+rng.IntN(201))
			for j := range ids {
				ids[j] = int32(1000 + rng.IntN(20000))
			}
			prompts[i] = ids
		}
		var next int
		var mu sync.Mutex
		var ttft []time.Duration
		var wg sync.WaitGroup
		start := time.Now()
		for range c {
			wg.Add(1)
			go func() {
				defer wg.Done()
				for {
					mu.Lock()
					i := next
					next++
					mu.Unlock()
					if i >= n {
						return
					}
					t0 := time.Now()
					resp, err := sched.Submit(context.Background(), continuousbatch.Request{ID: fmt.Sprint("r", i), PromptTokenIDs: prompts[i], MaxTokens: out, MinTokens: out})
					if err != nil {
						t.Error(err)
						return
					}
					first := true
					for range resp.Tokens {
						if first {
							mu.Lock()
							ttft = append(ttft, time.Since(t0))
							mu.Unlock()
							first = false
						}
					}
					if err := <-resp.Done; err != nil {
						t.Error(err)
					}
				}
			}()
		}
		wg.Wait()
		d := time.Since(start)
		sched.Close()
		slices.Sort(jb.joinWait)
		slices.Sort(ttft)
		sum := 0
		for _, w := range jb.widths {
			sum += w
		}
		mean := 0
		for _, w := range jb.joinWait {
			mean += w
		}
		t.Logf("c=%d: %v, %.0f tok/s, %d decode steps, mean width %.1f, join wait steps median %d mean %.2f max %d, ttft p50 %v",
			c, d.Round(time.Millisecond), float64(n*out)/d.Seconds(), len(jb.widths), float64(sum)/float64(len(jb.widths)),
			jb.joinWait[len(jb.joinWait)/2], float64(mean)/float64(len(jb.joinWait)), jb.joinWait[len(jb.joinWait)-1], ttft[len(ttft)/2].Round(time.Millisecond))
	}
}
