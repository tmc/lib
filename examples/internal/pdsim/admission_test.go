package pdsim

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
)

// slotBackend is a continuousbatch backend that counts the requests
// holding a slot, from the start of prefill to release.
type slotBackend struct {
	running, peak atomic.Int64
}

func (b *slotBackend) Prefill(ctx context.Context, st *continuousbatch.State) (continuousbatch.Token, error) {
	n := b.running.Add(1)
	for {
		p := b.peak.Load()
		if n <= p || b.peak.CompareAndSwap(p, n) {
			break
		}
	}
	time.Sleep(time.Millisecond)
	return continuousbatch.Token{ID: 1}, nil
}

func (b *slotBackend) DecodeBatch(ctx context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	time.Sleep(200 * time.Microsecond)
	out := make([]continuousbatch.Result, len(states))
	for i := range out {
		out[i].Token = continuousbatch.Token{ID: 1}
	}
	return out
}

func (b *slotBackend) Release(*continuousbatch.State) { b.running.Add(-1) }

// schedulerPeak runs n requests through the serving scheduler with
// maxActive slots and returns the most that held a slot at once.
func schedulerPeak(t *testing.T, maxActive, n int) int {
	t.Helper()
	b := &slotBackend{}
	s, err := continuousbatch.New(b, continuousbatch.Config{MaxActive: maxActive, MaxQueue: n, MaxBatch: maxActive, TokenBuffer: 64, PrefillWorkers: maxActive})
	if err != nil {
		t.Fatal(err)
	}
	defer s.Close()
	var wg sync.WaitGroup
	for i := range n {
		resp, err := s.Submit(t.Context(), continuousbatch.Request{ID: fmt.Sprint(i), PromptTokenIDs: []int32{1, 2, 3}, MaxTokens: 16, MinTokens: 16})
		if err != nil {
			t.Fatal(err)
		}
		wg.Add(1)
		go func() {
			defer wg.Done()
			for range resp.Tokens {
			}
			if err := <-resp.Done; err != nil {
				t.Error(err)
			}
		}()
	}
	wg.Wait()
	return int(b.peak.Load())
}

// simPeak runs n requests through pdsim with maxBatch slots and returns
// the most that held a slot at once. The prompts are longer than a step,
// so requests hold slots while their prefill is part done.
func simPeak(maxBatch, n int) int {
	cfg := DefaultSimConfig(nil, LevelGPU, 1)
	cfg.MaxBatch = maxBatch
	peak := 0
	cfg.ObserveStep = func(r StepRecord) { peak = max(peak, r.Running) }
	RunClosedLoop(cfg, NewStaticMixedPolicy(), GenerateServebenchSet("slots", 1, 1, n, FixedDist(700), FixedDist(16)), n)
	return peak
}

// TestSlotBoundMatchesScheduler checks that pdsim and the serving
// scheduler bound running requests by the same rule: with three times as
// many requests as slots, both fill every slot and never exceed it.
func TestSlotBoundMatchesScheduler(t *testing.T) {
	for _, slots := range []int{1, 3, 8} {
		t.Run(fmt.Sprint(slots), func(t *testing.T) {
			sched, sim := schedulerPeak(t, slots, 3*slots), simPeak(slots, 3*slots)
			if sched != slots || sim != slots {
				t.Fatalf("peak running: scheduler %d, pdsim %d, want both %d", sched, sim, slots)
			}
		})
	}
}
