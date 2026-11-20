//go:build !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"io"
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
	// strictCount fails an observed count ahead of the tokens delivered
	// for a request that ended with an error, too.
	strictCount bool
	// faulted is set once a fault is armed.
	faulted  bool
	families [dstFamilies][]int32

	// detokMu guards the detokenizer's faults. With hold set, the next
	// Detokenize blocks until hold is closed, holding a computed token
	// in the scheduler's delivery pipeline; with fail set, it fails.
	detokMu sync.Mutex
	hold    chan struct{}
	holding bool
	fail    bool

	// observed holds the scheduler's RequestObservation of each request.
	obsMu    sync.Mutex
	observed map[string][]continuousbatch.RequestObservation
}

func newDSTSchedSystem(t *fuzztape.T) *dstSchedSystem {
	s := &dstSchedSystem{maxSeq: dstMaxSeq, slots: 2 + pick(t, 3), observed: make(map[string][]continuousbatch.RequestObservation)}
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
		detok:        s.detok,
	}
	l.initLoop(s.dev, s.slots)
	s.loop, s.dev.loop = l, l
	var err error
	s.sched, err = continuousbatch.New(l, continuousbatch.Config{
		MaxActive: s.slots, MaxBatch: s.slots, MaxQueue: 2 * s.slots, TokenBuffer: 2 * s.maxSeq,
		BatchWait: time.Duration(pick(t, 3)) * time.Millisecond, PrefillWorkers: 1 + pick(t, 2),
		ObserveRequest: func(o continuousbatch.RequestObservation) {
			s.obsMu.Lock()
			s.observed[o.ID] = append(s.observed[o.ID], o)
			s.obsMu.Unlock()
		},
	})
	if err != nil {
		t.Fatalf("scheduler: %v", err)
	}
	t.Cleanup(func() { s.finish(t) })
	return s
}

func (s *dstSchedSystem) detok(id int32) (string, error) {
	s.detokMu.Lock()
	hold, fail := s.hold, s.fail
	s.hold, s.fail = nil, false
	s.holding = hold != nil
	s.detokMu.Unlock()
	if hold != nil {
		<-hold
	}
	if fail {
		dstCover("sched-detok-fail")
		return "", io.EOF
	}
	return fmt.Sprint(id), nil
}

// cancelInflight holds the next token in the scheduler's delivery
// pipeline, computed and counted but not delivered, cancels every open
// request while it is held, and lets it go.
func (s *dstSchedSystem) cancelInflight(t *fuzztape.T) {
	release := make(chan struct{})
	s.detokMu.Lock()
	s.hold = release
	s.detokMu.Unlock()
	time.Sleep(time.Duration(1+pick(t, 5)) * time.Millisecond)
	synctest.Wait()
	s.detokMu.Lock()
	held := s.holding
	s.hold = nil
	s.detokMu.Unlock()
	if held {
		dstCover("sched-token-inflight")
		for _, r := range s.reqs {
			if r.resp != nil && !r.canceled {
				r.canceled = true
				r.resp.Cancel()
			}
		}
		synctest.Wait()
	}
	close(release)
	synctest.Wait()
	s.detokMu.Lock()
	s.holding = false
	s.detokMu.Unlock()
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
		want := dstRef{}.stream(0, r.prompt, len(tokens))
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
		case errors.Is(err, io.EOF):
		case s.faulted && (errors.Is(err, errDSTRestore) || errors.Is(err, errDSTCompute) || errors.Is(err, errDSTStore) || errors.Is(err, errDSTAfter)):
		default:
			t.Fatalf("%s failed: %v", r.id, err)
		}
	}
	s.checkObserved(t)
	for _, r := range s.reqs {
		dstCountOutcome(len(r.prompt), dstClassify(r.err, len(r.tokens), r.limit, false))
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

// checkObserved checks the scheduler's observation of each request, which
// serve_regime.go measures the workload's lengths from, against what the
// request was delivered: one observation, of its prompt length and of the
// tokens it received. A count that includes a token computed and never
// delivered is the miscount a resume taking the last count tokens of the
// list turns into a misaligned output.
func (s *dstSchedSystem) checkObserved(t *fuzztape.T) {
	s.obsMu.Lock()
	defer s.obsMu.Unlock()
	for _, r := range s.reqs {
		if r.resp == nil {
			continue
		}
		obs := s.observed[r.id]
		if len(obs) != 1 {
			t.Fatalf("%s: observed %d times", r.id, len(obs))
		}
		o := obs[0]
		if o.PromptTokens != len(r.prompt) {
			t.Fatalf("%s: observed a prompt of %d tokens; it has %d", r.id, o.PromptTokens, len(r.prompt))
		}
		if o.Generated == len(r.tokens) {
			continue
		}
		dstCover("observed-count-ahead")
		if s.strictCount || r.err == nil {
			t.Fatalf("%s: observed %d generated tokens; it was delivered %d (%v)", r.id, o.Generated, len(r.tokens), r.err)
		}
	}
}

// dstSchedMachine returns the scheduler machine. With knownBugs, its ops
// include a failing detokenizer, which reaches a known, unfixed bug: on a
// detokenizer error the scheduler's detokenization goroutine finishes the
// request and Releases its state (scheduler.go finish) while the decode
// loop is packing a DecodeBatch that holds it, so serveLoop runs the
// sequence's row on a slot it no longer holds, and Release's write of
// State.KV races with DecodeBatch's read.
func dstSchedMachine(name string, knownBugs bool) fuzztape.Machine[*dstSchedSystem] {
	ops := []fuzztape.Op[*dstSchedSystem]{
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
		{Name: "cancel-inflight", Weight: 2, Apply: func(t *fuzztape.T, s *dstSchedSystem) { s.cancelInflight(t) }},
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
	}
	if knownBugs {
		ops = append(ops, fuzztape.Op[*dstSchedSystem]{Name: "detok-fail", Apply: func(t *fuzztape.T, s *dstSchedSystem) {
			s.detokMu.Lock()
			s.fail = true
			s.detokMu.Unlock()
		}})
	}
	return fuzztape.Machine[*dstSchedSystem]{
		Init:   newDSTSchedSystem,
		Ops:    ops,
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
	dstSchedMachine("FuzzServeDSTScheduler", false).Run(t, 200)
	cov := dstCovered()
	t.Logf("coverage: %v", cov)
	for _, line := range dstOutcomeTable() {
		t.Logf("outcomes: %s", line)
	}
	for _, event := range []string{"step-mixed", "step-decode", "step-prefill", "pool-restore", "slot-reuse"} {
		if cov[event] == 0 {
			t.Errorf("no input reached %s", event)
		}
	}
}

func FuzzServeDSTScheduler(f *testing.F) { dstSchedMachine("FuzzServeDSTScheduler", false).Fuzz(f) }

// TestServeDSTSchedulerCalibration checks that the scheduler machine
// catches the prefix reuse mutant, which serves one request from
// another's KV.
func TestServeDSTSchedulerCalibration(t *testing.T) {
	if testing.Short() {
		t.Skip("calibration runs many inputs")
	}
	for _, c := range []struct {
		name, label string
		knownBugs   bool
		plant       func() func()
		want        string
	}{
		{"prefixmutant_reuse", "TESTED", false, setFlag(&servePrefixReuseMutant), "KV other than"},
		// A known bug; see dstSchedMachine. The machine does not fix the
		// order of the scheduler's goroutines, so the killing input
		// reproduces the failure in most runs, not all.
		{"detok-error-release-race", "TESTED", true, func() func() { return func() {} }, "held by sequence"},
	} {
		t.Run(c.name, func(t *testing.T) {
			defer c.plant()()
			m := dstSchedMachine("", c.knownBugs)
			m.Bubble = false
			exec := func(in []byte) fuzztape.Result {
				var res fuzztape.Result
				synctest.Test(t, func(*testing.T) { res = m.Exec(in) })
				return res
			}
			for i, in := range dstInputs(500) {
				res := exec(in)
				if res.Failure == nil || !strings.Contains(res.Failure.Message, c.want) {
					continue
				}
				again := 0
				for range 20 {
					if f := exec(in).Failure; f != nil && strings.Contains(f.Message, c.want) {
						again++
					}
				}
				t.Logf("%s (%s): killed by input %d, reproduced in %d of 20 replays: %.200s", c.name, c.label, i, again, res.Failure.Message)
				return
			}
			if c.knownBugs {
				t.Errorf("%s survived 500 inputs: if the bug is fixed, move its op into the default machine (dstSchedMachine) and delete this row", c.name)
				return
			}
			t.Errorf("%s survived 500 inputs", c.name)
		})
	}
}
