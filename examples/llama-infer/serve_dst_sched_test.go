//go:build !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"testing"
	"testing/synctest"
	"time"

	"github.com/tmc/fuzztape"
	"github.com/tmc/lib/examples/internal/continuousbatch"
)

// The scheduler machine runs the real continuousbatch.Scheduler on a
// serveLoop over dstDevice. Its goroutines and serveLoop's drains run
// concurrently, so the machine does not fix their order; it checks only
// what holds in every order: each request's tokens are its own, each
// request ends, and with no fault each completes. Its steps are never
// slow: a step sleeping in virtual time while the scheduler waits on
// stepMu, a sync.Mutex, would stop the bubble's clock.

// A dstSchedReq is a request submitted to the scheduler.
type dstSchedReq struct {
	id       string
	prompt   []int32
	limit    int
	resp     *continuousbatch.Response
	canceled bool

	mu     sync.Mutex
	tokens []int32
	done   bool
	err    error
}

type dstSchedSystem struct {
	dev    *dstDevice
	loop   *serveLoop
	sched  *continuousbatch.Scheduler
	maxSeq int
	slots  int
	reqs   []*dstSchedReq
	// faulted is set once a fault is armed.
	faulted  bool
	families [dstFamilies][]int32
}

func newDSTSchedSystem(t *fuzztape.T) *dstSchedSystem {
	s := &dstSchedSystem{maxSeq: dstMaxSeq, slots: 2 + pick(t, 3)}
	snap := *defaultServeSettingsSnapshot()
	snap.Prefill.PrefixCache = pick(t, 4) != 0
	if pick(t, 2) == 0 {
		snap.Tracing.StepLogPath = "dst-steps.jsonl"
	}
	for f := range s.families {
		s.families[f] = make([]int32, s.maxSeq+16)
		for i := range s.families[f] {
			s.families[f][i] = int32(100*(f+1) + i)
		}
	}
	s.dev = newDSTDevice(s.slots, s.maxSeq, []int{4, 8, 64}[pick(t, 3)], &snap)
	l := &serveLoop{
		maxSeqLen:    s.maxSeq,
		eos:          func(tok int32) bool { return tok == dstEOS },
		promptTokens: func(st *continuousbatch.State) ([]int32, error) { return slices.Clone(st.PromptTokenIDs), nil },
	}
	l.initLoop(s.dev, s.slots)
	s.loop, s.dev.loop = l, l
	var err error
	s.sched, err = continuousbatch.New(l, continuousbatch.Config{
		MaxActive: s.slots, MaxBatch: s.slots, MaxQueue: 2 * s.slots, TokenBuffer: 2 * s.maxSeq,
		BatchWait: time.Duration(pick(t, 3)) * time.Millisecond, PrefillWorkers: 1 + pick(t, 2),
	})
	if err != nil {
		t.Fatalf("scheduler: %v", err)
	}
	t.Cleanup(func() { s.finish(t) })
	return s
}

func (s *dstSchedSystem) submit(t *fuzztape.T) {
	d := drawSubmit(t, s.maxSeq)
	p := slices.Clone(s.families[d.family][:min(d.length, len(s.families[d.family]))])
	if d.diverge > 0 && d.diverge <= len(p) {
		p[d.diverge-1] += 7
	}
	r := &dstSchedReq{id: fmt.Sprintf("r%d", len(s.reqs)+1), prompt: p, limit: d.limit}
	s.reqs = append(s.reqs, r)
	resp, err := s.sched.Submit(context.Background(), continuousbatch.Request{ID: r.id, PromptTokenIDs: p, MaxTokens: d.limit})
	if err != nil {
		r.done, r.err = true, err
		return
	}
	r.resp = resp
	go func() {
		for tok := range resp.Tokens {
			r.mu.Lock()
			r.tokens = append(r.tokens, tok.ID)
			r.mu.Unlock()
		}
		err := <-resp.Done
		r.mu.Lock()
		r.done, r.err = true, err
		r.mu.Unlock()
	}()
	synctest.Wait()
}

func (s *dstSchedSystem) check(t *fuzztape.T) {
	t.Helper()
	s.dev.mu.Lock()
	violations, spun := slices.Clone(s.dev.violations), s.dev.spun
	s.dev.mu.Unlock()
	if spun != "" {
		t.Fatalf("serveLoop drain spun: %s", spun)
	}
	for _, v := range violations {
		t.Fatalf("device: %s", v)
	}
	for _, r := range s.reqs {
		r.mu.Lock()
		tokens := slices.Clone(r.tokens)
		r.mu.Unlock()
		want := dstRef{}.stream(r.prompt, len(tokens))
		for i, tok := range tokens {
			if tok != want[i] {
				t.Fatalf("%s: token %d is %d, want %d: the step computed it from KV other than the request's own %d tokens", r.id, i, tok, want[i], len(r.prompt)+i)
			}
		}
		if len(tokens) > r.limit {
			t.Fatalf("%s: %d tokens past its limit %d", r.id, len(tokens), r.limit)
		}
	}
}

// finish waits for every request to end, closes the scheduler, and checks
// each request's outcome and the loop's slots.
func (s *dstSchedSystem) finish(t *fuzztape.T) {
	for i := 0; ; i++ {
		open := 0
		for _, r := range s.reqs {
			r.mu.Lock()
			if !r.done {
				open++
			}
			r.mu.Unlock()
		}
		if open == 0 {
			break
		}
		if i > 10000 {
			t.Fatalf("%d requests did not end", open)
		}
		time.Sleep(time.Millisecond)
	}
	s.sched.Close()
	s.loop.stop()
	synctest.Wait()
	s.check(t)
	for _, r := range s.reqs {
		err := r.err
		switch {
		case err == nil:
			if n := len(r.tokens); n != r.limit && (n == 0 || r.tokens[n-1] != dstEOS) {
				t.Fatalf("%s: completed with %d of %d tokens", r.id, n, r.limit)
			}
		case r.canceled && errors.Is(err, context.Canceled):
		case errors.Is(err, continuousbatch.ErrQueueFull):
		case strings.Contains(err.Error(), "does not fit"):
			if len(r.prompt) < s.maxSeq {
				t.Fatalf("%s: prompt of %d refused: %v", r.id, len(r.prompt), err)
			}
		case strings.Contains(err.Error(), "exceeds cache capacity"):
			if got := len(r.prompt) + len(r.tokens) - 1; got != s.maxSeq {
				t.Fatalf("%s: capacity error at position %d, want %d", r.id, got, s.maxSeq)
			}
		case s.faulted && (errors.Is(err, errDSTRestore) || errors.Is(err, errDSTCompute) || errors.Is(err, errDSTStore) || errors.Is(err, errDSTAfter)):
		default:
			t.Fatalf("%s failed: %v", r.id, err)
		}
	}
	l := s.loop
	l.mu.Lock()
	defer l.mu.Unlock()
	if len(l.free) != s.slots || l.live != 0 || len(l.pending) != 0 {
		t.Fatalf("after shutdown: %d of %d slots free, %d live, %d pending", len(l.free), s.slots, l.live, len(l.pending))
	}
	s.dev.mu.Lock()
	defer s.dev.mu.Unlock()
	for st, n := range s.dev.ended {
		if n != 1 {
			t.Fatalf("%s: endPrompt called %d times", st.ID, n)
		}
	}
}

func dstSchedMachine(name string) fuzztape.Machine[*dstSchedSystem] {
	return fuzztape.Machine[*dstSchedSystem]{
		Init: newDSTSchedSystem,
		Ops: []fuzztape.Op[*dstSchedSystem]{
			{Name: "submit", Weight: 3, Apply: func(t *fuzztape.T, s *dstSchedSystem) { s.submit(t) }},
			{Name: "cancel", Apply: func(t *fuzztape.T, s *dstSchedSystem) {
				var open []*dstSchedReq
				for _, r := range s.reqs {
					if r.resp != nil && !r.canceled {
						open = append(open, r)
					}
				}
				if len(open) == 0 {
					t.Reject("nothing to cancel")
				}
				r := open[pick(t, len(open))]
				r.canceled = true
				r.resp.Cancel()
				synctest.Wait()
			}},
			{Name: "sleep", Weight: 3, Apply: func(t *fuzztape.T, s *dstSchedSystem) {
				time.Sleep(time.Duration(1+pick(t, 20)) * time.Millisecond)
				synctest.Wait()
			}},
			{Name: "fault", Apply: func(t *fuzztape.T, s *dstSchedSystem) {
				f := dstFault{kind: dstFaultKind(1 + pick(t, 4))}
				if f.kind == dstFailStore {
					f.stores = pick(t, 3)
				}
				s.faulted = true
				s.dev.arm(f)
			}},
			{Name: "policy", Apply: func(t *fuzztape.T, s *dstSchedSystem) {
				switch pick(t, 3) {
				case 0:
					s.loop.policy.Set("", nil)
				case 1:
					s.loop.policy.Set("rows5", promptRowsPolicy{rows: 5})
				case 2:
					s.loop.policy.Set("separate16", promptRowsPolicy{rows: 16, separate: true})
				}
			}},
		},
		Check:  func(t *fuzztape.T, s *dstSchedSystem) { s.check(t) },
		MaxOps: 64,
		Name:   name,
		Bubble: true,
	}
}

// TestServeDSTScheduler runs the scheduler machine. Under -race it is
// also the unscheduled race check of serveLoop and the scheduler.
func TestServeDSTScheduler(t *testing.T) {
	dstCovered()
	dstSchedMachine("FuzzServeDSTScheduler").Run(t, 200)
	cov := dstCovered()
	t.Logf("coverage: %v", cov)
	for _, event := range []string{"step-mixed", "step-decode", "step-prefill", "pool-restore", "slot-reuse"} {
		if cov[event] == 0 {
			t.Errorf("no input reached %s", event)
		}
	}
}

func FuzzServeDSTScheduler(f *testing.F) { dstSchedMachine("FuzzServeDSTScheduler").Fuzz(f) }

// TestServeDSTSchedulerCalibration checks that the scheduler machine
// catches the prefix reuse mutant, which serves one request from
// another's KV.
func TestServeDSTSchedulerCalibration(t *testing.T) {
	if testing.Short() {
		t.Skip("calibration runs many inputs")
	}
	servePrefixReuseMutant = true
	defer func() { servePrefixReuseMutant = false }()
	m := dstSchedMachine("")
	m.Bubble = false
	for i, in := range dstInputs(500) {
		var res fuzztape.Result
		synctest.Test(t, func(*testing.T) { res = m.Exec(in) })
		if res.Failure != nil && strings.Contains(res.Failure.Message, "from KV other than") {
			t.Logf("killed by input %d: %.200s", i, res.Failure.Message)
			return
		}
	}
	t.Error("prefixmutant_reuse survived 500 inputs")
}
