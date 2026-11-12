package pdsim

import (
	"context"
	"fmt"
	"math"
	"slices"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
)

// timedBackend is a continuousbatch backend with negligible cost that
// records when each prefill and decode step starts.
type timedBackend struct {
	decode   time.Duration // each decode step's cost
	mu       sync.Mutex
	prefills []time.Time
	decodes  []time.Time
}

func (b *timedBackend) Prefill(ctx context.Context, st *continuousbatch.State) (continuousbatch.Token, error) {
	b.mu.Lock()
	b.prefills = append(b.prefills, time.Now())
	b.mu.Unlock()
	return continuousbatch.Token{ID: 1}, nil
}

func (b *timedBackend) DecodeBatch(ctx context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	b.mu.Lock()
	b.decodes = append(b.decodes, time.Now())
	b.mu.Unlock()
	time.Sleep(b.decode)
	out := make([]continuousbatch.Result, len(states))
	for i := range out {
		out[i].Token = continuousbatch.Token{ID: 1}
	}
	return out
}

func (b *timedBackend) Release(*continuousbatch.State) {}

// runScheduler submits one request per offset (from the first submit)
// to the serving scheduler and waits for all to finish. It runs in a
// synctest bubble, so the scheduler's timers, the submit offsets and the
// backend's decode cost are on a fake clock: which prompts an admission
// groups does not depend on how the host schedules the goroutines.
func runScheduler(t *testing.T, b *timedBackend, cfg continuousbatch.Config, offsets []time.Duration, tokens int) time.Time {
	t.Helper()
	var start time.Time
	synctest.Test(t, func(t *testing.T) {
		s, err := continuousbatch.New(b, cfg)
		if err != nil {
			t.Fatal(err)
		}
		defer s.Close()
		var wg sync.WaitGroup
		start = time.Now()
		for i, off := range offsets {
			time.Sleep(time.Until(start.Add(off)))
			resp, err := s.Submit(t.Context(), continuousbatch.Request{ID: fmt.Sprint(i), PromptTokenIDs: []int32{1, 2, 3}, MaxTokens: tokens, MinTokens: tokens})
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
	})
	return start
}

// simSteps runs one request per arrival offset through pdsim and returns
// its steps.
func simSteps(cfg SimConfig, offsets []time.Duration, tokens int) ([]StepRecord, SimMetrics) {
	var steps []StepRecord
	cfg.ObserveStep = func(r StepRecord) { steps = append(steps, r) }
	reqs := make([]RequestSpec, len(offsets))
	for i, off := range offsets {
		reqs[i] = RequestSpec{ID: i, ArrivalTime: off, PromptTokens: 16, OutputTokens: tokens}
	}
	return steps, RunOpenLoop(cfg, NewStaticMixedPolicy(), reqs)
}

// decodeGapsMS returns the gaps between successive decode-only steps.
func decodeGapsMS(steps []StepRecord) []float64 {
	var starts, gaps []float64
	for _, s := range steps {
		if s.DecodeRows > 0 && s.PromptRows == 0 {
			starts = append(starts, s.StartMS)
		}
	}
	for i := 1; i < len(starts); i++ {
		gaps = append(gaps, starts[i]-starts[i-1])
	}
	return gaps
}

// TestBatchWaitMatchesScheduler checks that pdsim and the serving
// scheduler apply BatchWait by the same rule: every decode step starts a
// full wait after the previous one, and prompts do not wait. The scheduler's backend costs nothing,
// so its gaps are the wait; pdsim's gaps are its unwaited gaps plus the
// wait, exactly.
func TestBatchWaitMatchesScheduler(t *testing.T) {
	const wait = 20 * time.Millisecond
	const tokens = 6
	cfg := continuousbatch.Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 64, PrefillWorkers: 1, BatchWait: wait}
	b := &timedBackend{}
	runScheduler(t, b, cfg, []time.Duration{0}, tokens)
	if len(b.decodes) < 2 {
		t.Fatalf("scheduler ran %d decode steps, want at least 2", len(b.decodes))
	}
	for i := 1; i < len(b.decodes); i++ {
		if gap := b.decodes[i].Sub(b.decodes[i-1]); gap < wait {
			t.Fatalf("scheduler decode gap %d = %v, want >= %v", i, gap, wait)
		}
	}

	sim := DefaultSimConfig(nil, LevelGPU, 1)
	base, _ := simSteps(sim, []time.Duration{0}, tokens)
	sim.BatchWait = wait
	waited, out := simSteps(sim, []time.Duration{0}, tokens)
	if out.Error != "" {
		t.Fatal(out.Error)
	}
	// The scheduler waits before decode steps only; a prompt dispatches
	// at once.
	if waited[0].PromptRows == 0 || waited[0].StartMS != 0 {
		t.Fatalf("pdsim first step %+v, want a prompt step at 0 ms", waited[0])
	}
	g0, g1 := decodeGapsMS(base), decodeGapsMS(waited)
	if len(g1) == 0 || len(g0) != len(g1) {
		t.Fatalf("pdsim decode gaps: %d unwaited, %d waited", len(g0), len(g1))
	}
	for i := range g1 {
		if d := g1[i] - g0[i]; math.Abs(d-ms(wait)) > 1e-6 {
			t.Fatalf("pdsim decode gap %d grew by %.6f ms, want %.6f", i, d, ms(wait))
		}
	}
}

// TestBurstCoalesceMatchesScheduler checks that pdsim and the serving
// scheduler apply BurstCoalesce by the same rule: prompts arriving within
// the window of the oldest are held and admitted together once it closes.
func TestBurstCoalesceMatchesScheduler(t *testing.T) {
	const hold = 30 * time.Millisecond
	offsets := []time.Duration{0, 5 * time.Millisecond, 10 * time.Millisecond}
	for _, tt := range []struct {
		name      string
		hold      time.Duration
		wantFirst int // requests in the first admission
	}{
		{"off", 0, 1},
		{"on", hold, len(offsets)},
	} {
		t.Run(tt.name, func(t *testing.T) {
			var mu sync.Mutex
			var admits [][]string
			cfg := continuousbatch.Config{
				MaxActive: len(offsets), MaxQueue: len(offsets), MaxBatch: len(offsets),
				TokenBuffer: 64, PrefillWorkers: len(offsets), BurstCoalesce: tt.hold,
				ObserveAdmission: func(d continuousbatch.AdmissionDecision) {
					if d.Reason == "admit" {
						mu.Lock()
						admits = append(admits, slices.Clone(d.RequestIDs))
						mu.Unlock()
					}
				},
			}
			b := &timedBackend{}
			start := runScheduler(t, b, cfg, offsets, 4)
			if len(admits) == 0 || len(admits[0]) != tt.wantFirst {
				t.Fatalf("scheduler admissions %v, want first to hold %d", admits, tt.wantFirst)
			}
			if first := slices.MinFunc(b.prefills, time.Time.Compare); first.Sub(start) < tt.hold {
				t.Fatalf("scheduler first prefill at %v, want >= %v", first.Sub(start), tt.hold)
			}

			sim := DefaultSimConfig(nil, LevelGPU, 1)
			sim.BurstCoalesce = tt.hold
			steps, out := simSteps(sim, offsets, 4)
			if out.Error != "" {
				t.Fatal(out.Error)
			}
			i := slices.IndexFunc(steps, func(s StepRecord) bool { return s.PromptRows > 0 })
			if i < 0 {
				t.Fatal("pdsim ran no prompt step")
			}
			if s := steps[i]; s.Running != tt.wantFirst || math.Abs(s.StartMS-ms(tt.hold)) > 1e-6 {
				t.Fatalf("pdsim first prompt step at %.3f ms running %d, want %.3f ms running %d", s.StartMS, s.Running, ms(tt.hold), tt.wantFirst)
			}
		})
	}
}

// TestBurstCoalesceHoldsBehindDecode checks the hold while another
// request decodes: a burst arriving then is admitted together at the
// first step after its window closes, by both pdsim and the scheduler.
func TestBurstCoalesceHoldsBehindDecode(t *testing.T) {
	const hold = 30 * time.Millisecond
	offsets := []time.Duration{0, 40 * time.Millisecond, 45 * time.Millisecond}
	due := offsets[1] + hold
	const tokens = 64

	var mu sync.Mutex
	var admits [][]string
	cfg := continuousbatch.Config{
		MaxActive: len(offsets), MaxQueue: len(offsets), MaxBatch: len(offsets),
		TokenBuffer: 64, PrefillWorkers: len(offsets), BurstCoalesce: hold,
		ObserveAdmission: func(d continuousbatch.AdmissionDecision) {
			if d.Reason == "admit" {
				mu.Lock()
				admits = append(admits, slices.Clone(d.RequestIDs))
				mu.Unlock()
			}
		},
	}
	b := &timedBackend{decode: 2 * time.Millisecond}
	start := runScheduler(t, b, cfg, offsets, tokens)
	if want := [][]string{{"0"}, {"1", "2"}}; !slices.EqualFunc(admits, want, slices.Equal) {
		t.Fatalf("scheduler admissions %v, want %v", admits, want)
	}
	slices.SortFunc(b.prefills, time.Time.Compare)
	if got := b.prefills[1].Sub(start); got < due {
		t.Fatalf("scheduler burst prefill at %v, want >= %v", got, due)
	}

	sim := DefaultSimConfig(nil, LevelGPU, 1)
	sim.BurstCoalesce = hold
	steps, out := simSteps(sim, offsets, tokens)
	if out.Error != "" {
		t.Fatal(out.Error)
	}
	var prompts []int
	for i, s := range steps {
		if s.PromptRows > 0 {
			prompts = append(prompts, i)
		}
	}
	if len(prompts) != 2 {
		t.Fatalf("pdsim ran %d prompt steps, want 2", len(prompts))
	}
	i := prompts[1]
	if s := steps[i]; s.DecodeRows == 0 || s.Running != 3 || s.StartMS < ms(due)-1e-6 || steps[i-1].StartMS >= ms(due) {
		t.Fatalf("pdsim burst step %+v after %.3f ms, want decode rows, running 3, first step at or after %.3f ms", s, steps[i-1].StartMS, ms(due))
	}
}

// TestQueueRulesRefusedOutsideUnifiedSteps checks that runs pdsim cannot
// model with BatchWait or BurstCoalesce report an error instead of
// silently ignoring them.
func TestQueueRulesRefusedOutsideUnifiedSteps(t *testing.T) {
	reqs := []RequestSpec{{PromptTokens: 16, OutputTokens: 4}}
	for _, tt := range []struct {
		name string
		run  func(SimConfig) SimMetrics
	}{
		{"multi-gpu", func(cfg SimConfig) SimMetrics {
			cfg.Level, cfg.NumGPUs = LevelNode, 2
			return RunOpenLoop(cfg, NewStaticMixedPolicy(), reqs)
		}},
		{"per-gpu", func(cfg SimConfig) SimMetrics {
			cfg.Level, cfg.NumGPUs, cfg.PerGPUClocks = LevelNode, 2, true
			cfg.Router = parityRouter{}
			return RunOpenLoop(cfg, NewStaticMixedPolicy(), reqs)
		}},
		{"green", func(cfg SimConfig) SimMetrics {
			return RunOpenLoop(cfg, NewStaticGreenSplitPolicy(cfg.Model.TotalSMs/2), reqs)
		}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			cfg := DefaultSimConfig(nil, LevelGPU, 1)
			cfg.BatchWait = time.Millisecond
			if out := tt.run(cfg); out.Error == "" {
				t.Fatal("run with BatchWait reported no error")
			}
		})
	}
}

func ms(d time.Duration) float64 { return float64(d) / float64(time.Millisecond) }
