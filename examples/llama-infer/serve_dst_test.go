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
	"testing/synctest"
	"time"

	"testing"

	"github.com/tmc/fuzztape"
	"github.com/tmc/fuzztape/budget"
	"github.com/tmc/fuzztape/model"
	"github.com/tmc/fuzztape/stats"
	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/pdcost"
	"github.com/tmc/lib/examples/internal/servesettings"
)

// The deterministic simulation tests here run serveLoop, the serving loop
// of the CUDA backend, on dstDevice, a host model of a serving step, inside
// a testing/synctest bubble. The machine's op goroutine is the batch owner
// continuousbatch.Scheduler is in production: it submits prompts, runs
// decode steps over the live sequences, and releases them, while serveLoop
// runs its prefill-only steps on drain goroutines of its own. Time is
// virtual, and after every op the machine waits for the bubble to settle,
// so an input names one execution and replays it exactly.
//
// After every op the machine checks:
//
//   - every token a request received is the token dstNext gives for the
//     request's own tokens, which no request can produce from KV it did not
//     compute (see dstDevice);
//   - no row runs outside its slot, or on a slot another sequence holds;
//   - each row carries its sequence's recorded token at its position and
//     attends to KV computed from the recorded tokens before it, under
//     the current weights: no position, mask or restore is misaligned,
//     and no KV outlives a weights reload;
//   - a request resumed after a preemption carries exactly the tokens
//     the preempted request was delivered, even when the preemption came
//     with a step result in flight;
//   - every request that failed had a reason to: its context ended, it was
//     refused at admission for a reason that held, a step it was in
//     failed, or a detokenization failed;
//   - a request the API admits is served to its limit, and no request
//     receives a token past the context;
//   - at quiescence, the free list, slot generations, live count and
//     pending queue agree with the requests holding slots;
//   - each accepted prompt ends once (endPrompt), so its branch counts are
//     released (budget.Ledger "prompt");
//   - the prefix cache's hit counter counts the tokens actually reused;
//   - the step log has one consistent record per logged step;
//   - a requested step log or prefix cache is served or refused.
//
// When the sequence ends, the machine drains every request, checks that
// each terminated, stops the loop, and the bubble's exit check reports any
// goroutine left behind.
//
// serveLoop has no preemption and no weights reload; the batch owner
// plays both, as a scheduler would, so that the properties above hold of
// serveLoop under them. The outcomes of the requests are counted by prompt
// length (dstOutcomeTable), since long requests are refused, cut off and
// preempted most, and leaving them out of a measurement skews its lengths.

// The machine dstMachine builds with knownBugs set adds draws that reach known,
// unfixed bugs, so that the default machine passes until they are fixed:
//
//   - a StepPlanner with fallback 0 whose cost model predicts no
//     prefill-only step: it plans no prompt rows for one, and drain
//     spins (serve_loop.go drain with promptLimit 0);
//   - a live serve.prefix_cache change on the generic backend, which
//     hostSettingsTransition accepts and the generic backend does not
//     serve;
//   - a decoding sequence failed by a step it had no rows in: when a step
//     policy runs prompt rows as a separate prefill step and that step
//     fails, runRowsLocked returns its error for the decode rows, whose
//     step never ran.
//
// TestServeDSTCalibration shows the machine catches them.

// Harness-side mutants. Each plants, in the code the harness drives
// around serveLoop, a bug class the machine must catch.
var (
	// dstAdmitPastLimit admits API requests past the context limit, as
	// checkContextLength would if it passed everything: a completion
	// that cannot fit is started (a 200) and cut short.
	dstAdmitPastLimit bool
	// dstF32Bypass builds a generic, non-bfloat16 backend without
	// checkGenericServing, which de0304c692 added: a requested step log
	// or prefix cache is silently not served.
	dstF32Bypass bool
	// dstResumeEarly resumes a preempted request without waiting for its
	// step result in flight: it counts the in-flight token, which the
	// token list does not hold yet, and takes that many tokens off the
	// end of the list, carrying [p, a, b] for [a, b, c].
	dstResumeEarly bool
	// dstPosSkew decodes at the position one before the sequence's
	// next, once it has two tokens: a position off by one.
	dstPosSkew bool
	// dstReloadLive reloads weights with sequences still decoding,
	// which go on attending to KV of the old weights.
	dstReloadLive bool
	// dstReloadKeepPrefix keeps the prefix block pool across a reload.
	dstReloadKeepPrefix bool
	// dstReloadKeepSlots keeps the slots' resident prompt prefixes
	// across a reload.
	dstReloadKeepSlots bool
)

// errDSTPreempted ends a request the batch owner preempted; a resumed
// request continues it.
var errDSTPreempted = errors.New("dst: preempted")

const (
	dstMaxSeq   = 64
	dstFamilies = 3
)

// A dstReq is one request and what the batch owner has seen of it.
type dstReq struct {
	id     string
	prompt []int32
	limit  int
	api    bool // admitted through checkContextLength
	state  *continuousbatch.State
	ctx    context.Context
	cancel context.CancelFunc

	accepted  bool // StartPrefill queued it
	prefilled bool // holds a slot as a decoding sequence
	tokens    []int32
	done      bool
	err       error
	// lastSeq is the sequence of the request's last decode step.
	lastSeq serveSequence
	// collateral is set when a decode call failed the request after a
	// step without its rows failed.
	collateral bool
	// epoch is the weights epoch the request was submitted under.
	epoch int
	// preempted is set when the batch owner preempted the request.
	preempted bool
	// origin is the preempted request this one resumes, with carried
	// the tokens of origin the resume carried as delivered.
	origin  *dstReq
	carried []int32
}

// A dstSystem is the system under test of the serving machine.
type dstSystem struct {
	dev     *dstDevice
	loop    *serveLoop
	slots   int
	maxSeq  int
	refused error // backend construction refused the settings
	generic bool

	ref    *dstRef
	ledger budget.Ledger

	mu       sync.Mutex // guards reqs' outcomes, reported from drains
	reqs     []*dstReq
	families [dstFamilies][]int32
	// noSlotAt records, for requests refused for lack of a slot, whether
	// the free list was empty when they were.
	noSlotOK map[*dstReq]bool
	// eofs is the number of detokenizer failures injected.
	eofs int
	// strict fails a decoding sequence failed by a step it had no rows
	// in; see dstMachine.
	strict bool
	// violations are failures found where Fatalf cannot be called.
	violations []string
}

// dstRef is the sequential reference model: each request run alone on a
// device that holds only its own KV.
type dstRef struct{}

// stream returns the first n tokens a request with prompt receives under
// weights epoch e.
func (dstRef) stream(e int, prompt []int32, n int) []int32 {
	seq := slices.Clone(prompt)
	var out []int32
	for range n {
		tok := dstNext(e, seq)
		out = append(out, tok)
		seq = append(seq, tok)
	}
	return out
}

// dstOutputs checks every request's tokens against the reference.
var dstOutputs = model.EqualFunc(
	func(s *dstSystem) []string {
		s.mu.Lock()
		defer s.mu.Unlock()
		var out []string
		for _, r := range s.reqs {
			out = append(out, fmt.Sprint(r.id, r.tokens))
		}
		return out
	},
	func(m *dstRefView) []string {
		var out []string
		for _, r := range m.reqs {
			out = append(out, fmt.Sprint(r.id, m.ref.stream(r.epoch, r.prompt, len(r.tokens))))
		}
		return out
	},
	slices.Equal[[]string],
)

// A dstRefView is the reference model's view of the submitted requests.
type dstRefView struct {
	ref  *dstRef
	reqs []dstRefReq
}

type dstRefReq struct {
	id     string
	epoch  int
	prompt []int32
	tokens []int32
}

func newDSTSystem(t *fuzztape.T) *dstSystem {
	s := &dstSystem{
		slots:    2 + t.IntN(3),
		maxSeq:   dstMaxSeq,
		ref:      &dstRef{},
		noSlotOK: make(map[*dstReq]bool),
	}
	pool := []int{4, 8, 64}[t.IntN(3)]
	snap := *defaultServeSettingsSnapshot()
	snap.Prefill.PrefixCache = t.IntN(4) != 0
	if t.Bool() {
		snap.Tracing.StepLogPath = "dst-steps.jsonl"
	}
	snap.Prefill.SyncDetokenize = t.Bool()
	snap.Prefill.PromptRowsPerStep = []int{512, 3, 17, 1}[t.IntN(4)]
	s.generic = t.IntN(8) == 0
	if s.generic && !dstF32Bypass {
		// newPlatformServingBackend refuses these for weights other than
		// bfloat16.
		if err := checkGenericServing(WeightF32, &snap); err != nil {
			s.refused = err
		}
	}
	for f := range s.families {
		s.families[f] = make([]int32, s.maxSeq+16)
		for i := range s.families[f] {
			s.families[f][i] = int32(100*(f+1) + i)
		}
	}
	s.dev = newDSTDevice(s.slots, s.maxSeq, pool, &snap)
	s.dev.generic = s.generic
	l := &serveLoop{
		maxSeqLen:    s.maxSeq,
		eos:          func(tok int32) bool { return tok == dstEOS },
		promptTokens: func(st *continuousbatch.State) ([]int32, error) { return slices.Clone(st.PromptTokenIDs), nil },
		detok:        s.detok,
		syncDetok:    snap.Prefill.SyncDetokenize,
	}
	l.initLoop(s.dev, s.slots)
	s.loop = l
	s.dev.loop = l
	s.dev.ledger = &s.ledger
	s.ledger.Balanced(t)
	t.Cleanup(func() { s.finish(t) })
	return s
}

func (s *dstSystem) detok(id int32) (string, error) {
	s.dev.mu.Lock()
	fail := s.dev.detokFail
	s.dev.detokFail = false
	s.dev.mu.Unlock()
	if fail {
		return "", io.EOF
	}
	return fmt.Sprint(id), nil
}

func (s *dstSystem) violate(format string, args ...any) {
	s.violations = append(s.violations, fmt.Sprintf(format, args...))
}

// settle waits until every goroutine of the system is blocked: drains
// have finished or sleep in a slow step.
func (s *dstSystem) settle() { synctest.Wait() }

// quiet reports whether no step is running, so that ops which take
// stepMu, or may start a drain that does, can run without waiting on a
// mutex a sleeping step holds. A goroutine waiting on a sync.Mutex is not
// durably blocked, so it would stop the bubble's clock.
func (s *dstSystem) quiet() bool { return s.refused == nil && !s.dev.inStep() }

// waitQuiet sleeps until no step is running. A release can start a drain
// whose step is slow; the batch owner waits it out before it takes
// stepMu, as a scheduler's decode call would block behind it.
func (s *dstSystem) waitQuiet() {
	for s.dev.inStep() {
		time.Sleep(time.Millisecond + time.Nanosecond)
		s.settle()
	}
}

// decoding reports whether any sequence is decoding.
func (s *dstSystem) decoding() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, r := range s.reqs {
		if r.prefilled && !r.done {
			return true
		}
	}
	return false
}

// coverErr counts the error a request ended with.
func coverErr(r *dstReq, err error) {
	switch {
	case errors.Is(err, io.EOF):
		dstCover("detok-eof")
	case strings.Contains(err.Error(), "exceeds cache capacity"):
		dstCover("capacity-error")
	case errors.Is(err, context.Canceled) && len(r.tokens) == 0:
		dstCover("cancel-queued")
	}
}

// reapable reports whether a sequence awaits release.
func (s *dstSystem) reapable() bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, r := range s.reqs {
		if r.prefilled && (r.done || r.ctx.Err() != nil) {
			return true
		}
	}
	return false
}

// A dstSubmit is one drawn request.
type dstSubmit struct {
	family, length, diverge int
	limit                   int
	api                     bool
	ctx                     int // 0 background, 1 cancellable, 2 deadline, 3 disconnect
	after                   time.Duration
	session                 int // 0 none, else session id
	end                     bool
	// A resume submits prompt, continuing origin after carried.
	prompt  []int32
	origin  *dstReq
	carried []int32
}

// pick returns a choice of n drawn from one tape byte. The machine's
// choices are small, and a byte each keeps an input's op sequences long.
func pick(t *fuzztape.T, n int) int { return int(t.Byte()) % n }

func drawSubmit(t *fuzztape.T, maxSeq int) dstSubmit {
	lengths := []int{1, 15, 16, 17, 31, 32, 33, 40, 48, 49, maxSeq - 2, maxSeq - 1, maxSeq, maxSeq + 8}
	var d dstSubmit
	d.family = pick(t, dstFamilies)
	d.length = lengths[pick(t, len(lengths))]
	if pick(t, 3) == 0 {
		d.diverge = 1 + pick(t, max(1, d.length))
	}
	room := maxSeq - d.length
	d.limit = max(1, []int{1, 2, 5, room, room + 1, room + 2}[pick(t, 6)])
	d.api = pick(t, 4) != 0
	d.ctx = pick(t, 4)
	d.after = time.Duration(1+pick(t, 40))*time.Millisecond + 500*time.Microsecond
	d.session = pick(t, 3)
	d.end = pick(t, 3) == 0
	return d
}

func (s *dstSystem) prompt(d dstSubmit) []int32 {
	if d.prompt != nil {
		return d.prompt
	}
	p := slices.Clone(s.families[d.family][:min(d.length, len(s.families[d.family]))])
	if d.diverge > 0 && d.diverge <= len(p) {
		p[d.diverge-1] += 7
	}
	return p
}

// submit queues the drawn requests with one StartPrefill, as a
// scheduler's batch admission does.
func (s *dstSystem) submit(t *fuzztape.T, subs []dstSubmit) {
	s.reap()
	s.waitQuiet()
	var batch []continuousbatch.PrefillRequest
	var reqs []*dstReq
	s.dev.mu.Lock()
	epoch := s.dev.epoch
	s.dev.mu.Unlock()
	s.mu.Lock()
	for _, d := range subs {
		r := &dstReq{id: fmt.Sprintf("r%d", len(s.reqs)+1), prompt: s.prompt(d), limit: d.limit, api: d.api,
			epoch: epoch, origin: d.origin, carried: d.carried}
		s.reqs = append(s.reqs, r)
		if d.api && !dstAdmitPastLimit {
			if err := checkContextLength(len(r.prompt), r.limit, s.maxSeq); err != nil {
				r.done, r.err = true, err
				continue
			}
		}
		ctx := context.Background()
		switch d.ctx {
		case 1:
			ctx, r.cancel = context.WithCancel(ctx)
		case 2:
			ctx, r.cancel = context.WithTimeout(ctx, d.after)
		case 3:
			ctx, r.cancel = context.WithCancel(ctx)
			time.AfterFunc(d.after, r.cancel)
		}
		if d.session > 0 {
			ctx = withKVSession(ctx, &KVSession{SessionID: fmt.Sprintf("s%d", d.session), Version: 1, End: d.end})
		}
		r.ctx = ctx
		r.state = &continuousbatch.State{ID: r.id, PromptTokenIDs: r.prompt, Limit: r.limit}
		batch = append(batch, continuousbatch.PrefillRequest{Context: ctx, State: r.state})
		reqs = append(reqs, r)
	}
	for _, r := range reqs {
		// Released by endPrompt, or below if StartPrefill refuses it.
		r.accepted = true
		s.ledger.Acquire("prompt")
	}
	s.mu.Unlock()
	s.loop.StartPrefill(batch, func(i int, res continuousbatch.Result) { s.prefilled(reqs[i], res) })
	s.settle()
}

// prefilled records a prefill result. It runs on a drain or on the op
// goroutine.
func (s *dstSystem) prefilled(r *dstReq, res continuousbatch.Result) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.dev.mu.Lock()
	queued := s.dev.ended[r.state] > 0
	s.dev.mu.Unlock()
	if !queued {
		// finishPrompt ends every prompt it reports, so this is a
		// refusal: newPrompt refused it before queueing it.
		if res.Err == nil {
			s.violate("%s: prefill result %+v for a prompt never ended", r.id, res)
			return
		}
		r.accepted = false
		r.done, r.err = true, res.Err
		s.ledger.Release("prompt")
		if strings.Contains(res.Err.Error(), "no free KV slot") {
			dstCover("no-free-slot")
			s.loop.mu.Lock()
			s.noSlotOK[r] = len(s.loop.free) == 0
			s.loop.mu.Unlock()
		}
		return
	}
	if r.done {
		s.violate("%s: prefill result %+v after it ended", r.id, res)
		return
	}
	if res.Err != nil {
		r.done, r.err = true, res.Err
		coverErr(r, res.Err)
		return
	}
	r.tokens = append(r.tokens, res.Token.ID)
	r.prefilled = true
	r.state.Current, r.state.Generated = res.Token.ID, 1
	s.ledger.Acquire("sequence")
	if res.Done || len(r.tokens) >= r.limit {
		r.done = true
	}
	if r.api && len(r.prompt)+r.limit == s.maxSeq && len(r.tokens) == r.limit {
		dstCover("at-limit")
	}
}

// reap releases the sequences the batch owner is done with: finished,
// failed, or whose request context ended, as the scheduler does before a
// step. A release can start a drain that finishes more prompts, so it
// repeats until there is nothing to release.
func (s *dstSystem) reap() {
	for {
		s.mu.Lock()
		var release []*dstReq
		for _, r := range s.reqs {
			if !r.prefilled {
				continue
			}
			if !r.done && r.ctx.Err() != nil {
				r.done, r.err = true, r.ctx.Err()
			}
			if r.done {
				r.prefilled = false
				release = append(release, r)
			}
		}
		s.mu.Unlock()
		if len(release) == 0 {
			return
		}
		// A release can start a drain, which must not wait on the
		// stepMu of a step sleeping in another.
		s.waitQuiet()
		for _, r := range release {
			s.loop.Release(r.state)
			s.ledger.Release("sequence")
		}
		s.settle()
	}
}

// decode runs one decode step over the live sequences. It reports
// whether there were any.
func (s *dstSystem) decode() bool {
	s.reap()
	s.waitQuiet()
	ok := s.decodeStep()
	if ok {
		s.reap()
		s.settle()
	}
	return ok
}

// decodeStep runs the decode step of decode, without the batch owner's
// releases and waits around it, so that it can run on a goroutine of its
// own while the owner waits.
func (s *dstSystem) decodeStep() bool {
	s.mu.Lock()
	var live []*dstReq
	var states []*continuousbatch.State
	for _, r := range s.reqs {
		if r.prefilled && !r.done && len(states) < serveDecodeRows {
			r.state.Position = len(r.prompt) + len(r.tokens) - 1
			if dstPosSkew && len(r.tokens) >= 2 {
				r.state.Position--
			}
			if seq, ok := r.state.KV.(serveSequence); ok {
				r.lastSeq = seq
			}
			live = append(live, r)
			states = append(states, r.state)
		}
	}
	s.mu.Unlock()
	if len(states) == 0 {
		return false
	}
	s.dev.mu.Lock()
	before := len(s.dev.steps)
	s.dev.mu.Unlock()
	results := s.loop.DecodeBatch(context.Background(), states)
	s.dev.mu.Lock()
	failed := false
	for _, st := range s.dev.steps[before:] {
		failed = failed || st.err != nil
	}
	s.dev.mu.Unlock()
	s.mu.Lock()
	for i, res := range results {
		r := live[i]
		if res.Err != nil {
			r.done, r.err = true, res.Err
			r.collateral = failed
			coverErr(r, res.Err)
			continue
		}
		r.tokens = append(r.tokens, res.Token.ID)
		r.state.Current = res.Token.ID
		r.state.Generated++
		if res.Done || len(r.tokens) >= r.limit {
			r.done = true
		}
		if r.api && len(r.prompt)+r.limit == s.maxSeq && len(r.tokens) == r.limit {
			dstCover("at-limit")
		}
	}
	s.mu.Unlock()
	return true
}

// A dstSettings is a drawn settings change.
type dstSettings struct {
	prefix, stepLog bool
	promptRows      int
}

func (s *dstSystem) setSettings(c dstSettings) {
	s.dev.mu.Lock()
	defer s.dev.mu.Unlock()
	prev := s.dev.snap
	next := *prev
	next.Prefill.PrefixCache = c.prefix
	next.Prefill.PromptRowsPerStep = c.promptRows
	next.Tracing.StepLogPath = ""
	if c.stepLog {
		next.Tracing.StepLogPath = "dst-steps.jsonl"
	}
	next.Generation = prev.Generation + 1
	transition := servesettings.ImmediateTransition
	if s.generic {
		// The generic backend runs under the host transition server.go
		// installs for it.
		transition = hostSettingsTransition
	}
	_ = transition(context.Background(), prev, &next, func() { s.dev.snap = &next })
}

// dstPolicy names a step policy the machine can set.
type dstPolicy int

const (
	dstPolicyNone dstPolicy = iota
	dstPolicyRows1
	dstPolicyRows5
	dstPolicySeparate16
	dstPolicyPlanner
	// dstPolicyPlannerHold plans no prompt rows for a prefill-only step,
	// a known bug; see dstMachine.
	dstPolicyPlannerHold
)

func (s *dstSystem) setPolicy(p dstPolicy) {
	switch p {
	case dstPolicyNone:
		s.loop.policy.Set("", nil)
	case dstPolicyRows1:
		s.loop.policy.Set("rows1", promptRowsPolicy{rows: 1})
	case dstPolicyRows5:
		s.loop.policy.Set("rows5", promptRowsPolicy{rows: 5})
	case dstPolicySeparate16:
		s.loop.policy.Set("separate16", promptRowsPolicy{rows: 16, separate: true})
	case dstPolicyPlanner:
		// A planner whose cost model is calibrated for steps of up to 2
		// decode rows and 8 prompt rows, falling back to 8 prompt rows
		// outside that.
		pl, err := continuousbatch.NewStepPlanner(dstCost{}, 50, []int{4, 8, 32}, 8)
		if err != nil {
			panic(err)
		}
		s.loop.policy.Set("planner", pl)
	case dstPolicyPlannerHold:
		// A planner whose cost model was fit on steps that carried decode
		// rows, so that it predicts no prefill-only step, with fallback 0,
		// which NewStepPlanner documents as holding prompts. With no
		// sequence decoding it plans no prompt rows.
		pl, err := continuousbatch.NewStepPlanner(dstCost{decodeOnly: true}, 50, []int{4, 8, 32}, 0)
		if err != nil {
			panic(err)
		}
		s.loop.policy.Set("planner-hold", pl)
	}
}

// dstCost is a step cost model calibrated for steps of at most 2 decode
// rows and 8 prompt rows. With decodeOnly, its calibration had no
// prefill-only step either.
type dstCost struct{ decodeOnly bool }

func (c dstCost) Predict(comp pdcost.Composition) (pdcost.Prediction, error) {
	ms := 5 + 2*float64(comp.DecodeRows) + 0.5*float64(comp.PromptRows)
	out := comp.DecodeRows > 2 || comp.PromptRows > 8 || c.decodeOnly && comp.DecodeRows == 0
	return pdcost.Prediction{StepMS: ms, Extrapolated: out}, nil
}

// check is the machine's invariant.
func (s *dstSystem) check(t *fuzztape.T) {
	t.Helper()
	s.dev.mu.Lock()
	violations := slices.Clone(s.dev.violations)
	spun := s.dev.spun
	s.dev.mu.Unlock()
	if spun != "" {
		t.Fatalf("serveLoop drain spun: %s", spun)
	}
	for _, v := range violations {
		t.Fatalf("device: %s", v)
	}
	s.mu.Lock()
	vs := slices.Clone(s.violations)
	s.mu.Unlock()
	for _, v := range vs {
		t.Fatalf("%s", v)
	}
	if s.refused != nil {
		return
	}
	s.checkRequests(t)
	dstOutputs(t, model.Pair[*dstSystem, *dstRefView]{SUT: s, Model: s.refView()})
	s.checkCapabilities(t)
	if !s.dev.inStep() {
		s.checkSlots(t)
		s.checkStepLog(t)
	}
}

func (s *dstSystem) refView() *dstRefView {
	s.mu.Lock()
	defer s.mu.Unlock()
	v := &dstRefView{ref: s.ref}
	for _, r := range s.reqs {
		v.reqs = append(v.reqs, dstRefReq{r.id, r.epoch, r.prompt, slices.Clone(r.tokens)})
	}
	return v
}

// checkRequests checks each request's outcome against what justifies it.
func (s *dstSystem) checkRequests(t *fuzztape.T) {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	eofs := 0
	for _, r := range s.reqs {
		want := s.ref.stream(r.epoch, r.prompt, len(r.tokens))
		if o := r.origin; o != nil {
			// The resume's output is what its origin delivered and then
			// its own tokens, and must be the origin's stream.
			got := append(slices.Clone(r.carried), r.tokens...)
			want := s.ref.stream(o.epoch, o.prompt, len(got))
			for i, tok := range got {
				if tok != want[i] {
					t.Fatalf("%s resumes %s: output token %d is %d, want %d: the resume carried tokens %v, and %s delivered %v",
						r.id, o.id, i, tok, want[i], r.carried, o.id, o.tokens)
				}
			}
		}
		for i, tok := range r.tokens {
			if tok != want[i] {
				t.Fatalf("%s: token %d is %d, want %d: the step computed it from KV other than the request's own %d tokens", r.id, i, tok, want[i], len(r.prompt)+i)
			}
		}
		if n := len(r.prompt) + len(r.tokens) - 1; len(r.tokens) > 0 && n > s.maxSeq {
			t.Fatalf("%s: token %d at position %d, past the context of %d positions", r.id, len(r.tokens), n, s.maxSeq)
		}
		if len(r.tokens) > r.limit {
			t.Fatalf("%s: %d tokens past its limit %d", r.id, len(r.tokens), r.limit)
		}
		if !r.done || r.err == nil {
			continue
		}
		err := r.err
		switch {
		case r.ctx != nil && r.ctx.Err() != nil && (errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded)):
		case strings.Contains(err.Error(), "maximum context length") && !r.accepted:
			if !r.api || len(r.prompt)+r.limit <= s.maxSeq {
				t.Fatalf("%s: refused as too long: %v", r.id, err)
			}
		case strings.Contains(err.Error(), "does not fit") && !r.accepted:
			if len(r.prompt) > 0 && len(r.prompt) < s.maxSeq {
				t.Fatalf("%s: prompt of %d tokens refused: %v", r.id, len(r.prompt), err)
			}
		case strings.Contains(err.Error(), "no free KV slot") && !r.accepted:
			if !s.noSlotOK[r] {
				t.Fatalf("%s: refused for want of a slot with slots free: %v", r.id, err)
			}
		case strings.Contains(err.Error(), "exceeds cache capacity"):
			if r.api {
				t.Fatalf("%s: admitted with a prompt of %d and a limit of %d, then cut off after %d tokens at the context limit %d: %v",
					r.id, len(r.prompt), r.limit, len(r.tokens), s.maxSeq, err)
			}
			if got, want := len(r.prompt)+len(r.tokens)-1, s.maxSeq; got != want {
				t.Fatalf("%s: capacity error at position %d, want %d", r.id, got, want)
			}
		case errors.Is(err, io.EOF):
			eofs++
		case errors.Is(err, errDSTPreempted) && r.preempted:
		case errors.Is(err, errDSTRestore), errors.Is(err, errDSTCompute), errors.Is(err, errDSTStore), errors.Is(err, errDSTAfter):
			if !s.inFailedStep(r) && (s.strict || !r.collateral) {
				t.Fatalf("%s failed with %v but ran in no failed step", r.id, err)
			}
		default:
			t.Fatalf("%s failed: %v", r.id, err)
		}
	}
	if eofs > s.eofs {
		t.Fatalf("%d requests failed on a detokenizer EOF; %d were injected", eofs, s.eofs)
	}
}

// inFailedStep reports whether r had a row in a step that failed. The
// caller holds s.mu.
func (s *dstSystem) inFailedStep(r *dstReq) bool {
	s.dev.mu.Lock()
	defer s.dev.mu.Unlock()
	seqs := []serveSequence{r.lastSeq}
	if seq, ok := s.dev.seqs[r.state]; ok {
		seqs = append(seqs, seq)
	}
	for _, st := range s.dev.steps {
		if st.err == nil {
			continue
		}
		for _, row := range st.rows {
			for _, q := range seqs {
				if q.gen != 0 && row.slot == q.slot && row.seq == q.gen {
					return true
				}
			}
		}
	}
	return false
}

// checkCapabilities fails if the settings ask for a step log or prefix
// cache the backend does not serve.
func (s *dstSystem) checkCapabilities(t *fuzztape.T) {
	t.Helper()
	s.dev.mu.Lock()
	snap := s.dev.snap
	s.dev.mu.Unlock()
	if !s.generic {
		return
	}
	switch {
	case snap.Tracing.StepLogPath != "":
		t.Fatalf("settings ask for a step log the generic backend does not write")
	case snap.Prefill.PrefixCache:
		t.Fatalf("settings ask for a prefix cache the generic backend does not have (generation %d)", snap.Generation)
	}
}

// checkSlots checks the loop's slot bookkeeping against the requests. It
// runs when no step is running.
func (s *dstSystem) checkSlots(t *fuzztape.T) {
	t.Helper()
	s.mu.Lock()
	defer s.mu.Unlock()
	l := s.loop
	l.mu.Lock()
	defer l.mu.Unlock()
	held := make(map[int]uint64)
	live := 0
	for _, r := range s.reqs {
		if !r.prefilled {
			continue
		}
		seq, ok := r.state.KV.(serveSequence)
		if !ok {
			t.Fatalf("%s: live sequence with no slot", r.id)
		}
		live++
		held[seq.slot] = seq.gen
	}
	for _, p := range l.pending {
		held[p.seq.slot] = p.seq.gen
	}
	if l.live != live {
		t.Fatalf("loop counts %d live sequences; %d requests hold one", l.live, live)
	}
	seen := make(map[int]bool)
	for _, slot := range l.free {
		if seen[slot] {
			t.Fatalf("slot %d is on the free list twice: %v", slot, l.free)
		}
		seen[slot] = true
		if l.gen[slot] != 0 {
			t.Fatalf("free slot %d has generation %d", slot, l.gen[slot])
		}
		if _, ok := held[slot]; ok {
			t.Fatalf("slot %d is free and held", slot)
		}
	}
	for slot, gen := range l.gen {
		if gen == 0 {
			continue
		}
		if held[slot] != gen {
			t.Fatalf("slot %d is held by sequence %d, which no request or pending prompt holds (holders %v)", slot, gen, held)
		}
	}
	if len(l.free)+len(held) != s.slots {
		t.Fatalf("%d free and %d held slots; the loop has %d", len(l.free), len(held), s.slots)
	}
	s.dev.mu.Lock()
	defer s.dev.mu.Unlock()
	for st, n := range s.dev.ended {
		if n > 1 {
			t.Fatalf("%s: endPrompt called %d times", st.ID, n)
		}
	}
	for st, n := range s.dev.prepared {
		if n > 1 {
			t.Fatalf("%s: prefix match prepared %d times", st.ID, n)
		}
	}
}

// checkStepLog checks the step log against the steps the device ran.
func (s *dstSystem) checkStepLog(t *fuzztape.T) {
	t.Helper()
	s.dev.mu.Lock()
	defer s.dev.mu.Unlock()
	byID := make(map[uint64]*dstStep)
	for i := range s.dev.steps {
		st := &s.dev.steps[i]
		byID[st.label.id] = st
	}
	logged := make(map[uint64]bool)
	var last uint64
	for _, rec := range s.dev.logged {
		logged[rec.StepID] = true
		if rec.StepID <= last {
			t.Fatalf("step log: step %d logged after step %d", rec.StepID, last)
		}
		last = rec.StepID
		st, ok := byID[rec.StepID]
		if !ok {
			t.Fatalf("step log: step %d was never run", rec.StepID)
		}
		if st.err != nil {
			t.Fatalf("step log: failed step %d logged", rec.StepID)
		}
		decode, prompt := 0, 0
		for _, r := range st.rows {
			if r.prompt {
				prompt++
			} else {
				decode++
			}
		}
		if rec.DecodeRows != decode || rec.PromptRows != prompt {
			t.Fatalf("step log: step %d logs %d decode and %d prompt rows; it ran %d and %d", rec.StepID, rec.DecodeRows, rec.PromptRows, decode, prompt)
		}
		n := 0
		for _, pt := range rec.PromptParts {
			n += pt.Rows
			if pt.Slot == nil {
				t.Fatalf("step log: step %d part of %s has no slot", rec.StepID, pt.ReqID)
			}
			k := 0
			for _, r := range st.rows {
				if r.prompt && r.slot == *pt.Slot && r.pos >= pt.StartPos && r.pos < pt.StartPos+pt.Rows {
					k++
				}
			}
			if k != pt.Rows {
				t.Fatalf("step log: step %d logs %d rows of %s at %d on slot %d; %d ran", rec.StepID, pt.Rows, pt.ReqID, pt.StartPos, *pt.Slot, k)
			}
		}
		if n != prompt {
			t.Fatalf("step log: step %d prompt parts hold %d rows; it ran %d", rec.StepID, n, prompt)
		}
		for _, e := range rec.EmittedTokens {
			r := s.reqByIDLocked(e.ReqID)
			if r == nil || e.TokenIdx > len(r.tokens) {
				t.Fatalf("step log: step %d emitted token %d for %s, which has %d", rec.StepID, e.TokenIdx, e.ReqID, len(r.tokens))
			}
			// The token may be one the request did not receive, when its
			// detokenization failed; it must still be the right one.
			want := s.ref.stream(r.epoch, r.prompt, e.TokenIdx+1)[e.TokenIdx]
			if e.TokenID != want {
				t.Fatalf("step log: step %d emitted token %d=%d for %s; want %d", rec.StepID, e.TokenIdx, e.TokenID, e.ReqID, want)
			}
		}
	}
	for _, st := range s.dev.steps {
		if st.err == nil && st.logged && !logged[st.label.id] {
			t.Fatalf("step log: step %d ran with the step log on and has no record", st.label.id)
		}
	}
}

func (s *dstSystem) reqByIDLocked(id string) *dstReq {
	for _, r := range s.reqs {
		if r.id == id {
			return r
		}
	}
	return nil
}

// finish drains every request at the end of a sequence, checks that each
// terminated, and stops the loop.
func (s *dstSystem) finish(t *fuzztape.T) {
	if s.refused != nil {
		s.loop.stop()
		return
	}
	s.drainIdle(t)
	s.check(t)
	s.countOutcomes()
	s.mu.Lock()
	var stuck []string
	for _, r := range s.reqs {
		if !r.done {
			stuck = append(stuck, r.id)
		}
	}
	s.mu.Unlock()
	s.loop.mu.Lock()
	pending, live := len(s.loop.pending), s.loop.live
	s.loop.mu.Unlock()
	if len(stuck) > 0 || pending > 0 || live > 0 {
		t.Fatalf("requests %v did not terminate (pending %d, live %d)", stuck, pending, live)
	}
	s.loop.mu.Lock()
	free := len(s.loop.free)
	s.loop.mu.Unlock()
	if free != s.slots {
		t.Fatalf("%d of %d slots free after every request ended", free, s.slots)
	}
	s.loop.stop()
	s.settle()
}

// drainIdle decodes until no sequence decodes and none awaits release.
// With no sequence decoding, drains run what is pending, so a prompt
// still pending after it is stuck.
func (s *dstSystem) drainIdle(t *fuzztape.T) {
	for i := 0; ; i++ {
		s.waitQuiet()
		s.reap()
		s.waitQuiet()
		if !s.decoding() && !s.reapable() {
			return
		}
		if i > 4*s.maxSeq {
			t.Fatalf("sequences still decoding after %d steps", i)
		}
		s.decode()
	}
}

// preempt runs a decode step whose result the device holds in flight,
// preempts a decoding request while it is held, and resumes it as a new
// request whose prompt is the old one's prompt and delivered tokens, as
// a scheduler that frees a preempted sequence's KV and recomputes it
// does. The resume waits for the result in flight, so that what it
// carries is what the request was delivered.
func (s *dstSystem) preempt(t *fuzztape.T) {
	s.reap()
	s.waitQuiet()
	s.mu.Lock()
	var open []*dstReq
	for _, r := range s.reqs {
		if r.prefilled && !r.done {
			open = append(open, r)
		}
	}
	s.mu.Unlock()
	if len(open) == 0 {
		t.Reject("nothing decoding")
	}
	r := open[pick(t, len(open))]
	release := make(chan struct{})
	s.dev.arm(dstFault{kind: dstHold, release: release})
	done := make(chan struct{})
	go func() {
		defer close(done)
		s.decodeStep()
	}()
	s.settle()
	inflight, held := s.dev.inflightFor(r.state)
	var carried []int32
	early := dstResumeEarly && inflight > 0
	if early {
		s.mu.Lock()
		seq := append(slices.Clone(r.prompt), r.tokens...)
		carried = slices.Clone(seq[len(seq)-(len(r.tokens)+inflight):])
		s.mu.Unlock()
	}
	close(release)
	<-done
	if !held {
		s.dev.disarm()
	}
	s.settle()
	if inflight > 0 {
		dstCover("preempt-inflight")
	}
	s.mu.Lock()
	if r.done {
		s.mu.Unlock()
		return
	}
	if !early {
		carried = slices.Clone(r.tokens)
	}
	r.done, r.err, r.preempted = true, errDSTPreempted, true
	limit := r.limit - len(carried)
	sub := dstSubmit{api: r.api, limit: limit, origin: r, carried: carried,
		prompt: append(slices.Clone(r.prompt), carried...)}
	s.mu.Unlock()
	s.reap()
	if limit <= 0 || carried[len(carried)-1] == dstEOS {
		return
	}
	dstCover("resume")
	s.submit(t, []dstSubmit{sub})
}

// reload swaps the model's weights, as a weights or adapter reload does:
// it lets the sequences decoding finish under the old weights, then
// changes the weights epoch and forgets the KV every cache holds, which
// the new weights would not have computed.
func (s *dstSystem) reload(t *fuzztape.T) {
	if !dstReloadLive {
		s.drainIdle(t)
	}
	s.waitQuiet()
	s.dev.mu.Lock()
	s.dev.epoch++
	if !dstReloadKeepPrefix {
		s.dev.prefix.reset()
	}
	s.dev.mu.Unlock()
	if !dstReloadKeepSlots {
		for slot := range s.slots {
			s.loop.invalidateSlotKV(slot)
		}
	}
	dstCover("reload")
}

// dstOutcomes counts requests by prompt length and outcome, across the
// inputs of a test. Long requests are refused, cut off and preempted
// more often; dropping them from a measurement skews its lengths.
var dstOutcomes struct {
	mu sync.Mutex
	n  map[[2]string]int
}

func dstCountOutcome(length int, outcome string) {
	b := "65+"
	for _, hi := range []int{16, 32, 48, 64} {
		if length <= hi {
			b = fmt.Sprintf("<=%d", hi)
			break
		}
	}
	dstOutcomes.mu.Lock()
	if dstOutcomes.n == nil {
		dstOutcomes.n = make(map[[2]string]int)
	}
	dstOutcomes.n[[2]string{b, outcome}]++
	dstOutcomes.mu.Unlock()
}

// dstOutcomeTable returns the counts as lines, one per length bucket,
// and resets them.
func dstOutcomeTable() []string {
	dstOutcomes.mu.Lock()
	n := dstOutcomes.n
	dstOutcomes.n = nil
	dstOutcomes.mu.Unlock()
	byBucket := make(map[string][]string)
	for k, c := range n {
		byBucket[k[0]] = append(byBucket[k[0]], fmt.Sprintf("%s=%d", k[1], c))
	}
	var lines []string
	for _, b := range []string{"<=16", "<=32", "<=48", "<=64", "65+"} {
		slices.Sort(byBucket[b])
		lines = append(lines, fmt.Sprintf("prompt %s: %s", b, strings.Join(byBucket[b], " ")))
	}
	return lines
}

// countOutcomes counts each request's outcome by its prompt length. A
// resume is counted with the request it resumes, as preempted.
func (s *dstSystem) countOutcomes() {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, r := range s.reqs {
		if r.origin != nil {
			continue
		}
		dstCountOutcome(len(r.prompt), dstClassify(r.err, len(r.tokens), r.limit, r.preempted))
	}
}

// dstClassify names a request's outcome.
func dstClassify(err error, tokens, limit int, preempted bool) string {
	switch {
	case preempted:
		return "preempted"
	case err == nil && tokens >= limit:
		return "complete"
	case err == nil:
		return "eos"
	case errors.Is(err, context.Canceled), errors.Is(err, context.DeadlineExceeded):
		return "canceled"
	case strings.Contains(err.Error(), "exceeds cache capacity"):
		return "truncated"
	case strings.Contains(err.Error(), "maximum context length"), strings.Contains(err.Error(), "does not fit"),
		strings.Contains(err.Error(), "no free KV slot"), errors.Is(err, continuousbatch.ErrQueueFull):
		return "dropped"
	default:
		return "failed"
	}
}

// dstMachine returns the serving machine. With knownBugs, its policies
// include those that reach known, unfixed bugs.
func dstMachine(name string, knownBugs bool) fuzztape.Machine[*dstSystem] {
	policies := []dstPolicy{dstPolicyNone, dstPolicyRows1, dstPolicyRows5, dstPolicySeparate16, dstPolicyPlanner}
	if knownBugs {
		policies = append(policies, dstPolicyPlannerHold)
	}
	ops := []fuzztape.Op[*dstSystem]{
		{Name: "submit", Weight: 4, When: (*dstSystem).quiet, Apply: func(t *fuzztape.T, s *dstSystem) {
			subs := []dstSubmit{drawSubmit(t, s.maxSeq)}
			for pick(t, 4) == 0 && len(subs) < 3 {
				subs = append(subs, drawSubmit(t, s.maxSeq))
			}
			s.submit(t, subs)
		}},
		{Name: "decode", Weight: 6, When: func(s *dstSystem) bool { return s.quiet() && s.decoding() }, Apply: func(t *fuzztape.T, s *dstSystem) {
			if !s.decode() {
				t.Reject("no live sequence")
			}
		}},
		{Name: "cancel", When: func(s *dstSystem) bool { return s.refused == nil }, Apply: func(t *fuzztape.T, s *dstSystem) {
			s.mu.Lock()
			var open []*dstReq
			for _, r := range s.reqs {
				if !r.done && r.cancel != nil {
					open = append(open, r)
				}
			}
			s.mu.Unlock()
			if len(open) == 0 {
				t.Reject("nothing to cancel")
			}
			open[pick(t, len(open))].cancel()
			s.settle()
		}},
		{Name: "sleep", When: func(s *dstSystem) bool { return s.refused == nil }, Apply: func(t *fuzztape.T, s *dstSystem) {
			time.Sleep(time.Duration(1+pick(t, 30))*time.Millisecond + time.Nanosecond)
			s.settle()
		}},
		{Name: "settings", When: func(s *dstSystem) bool { return s.refused == nil }, Apply: func(t *fuzztape.T, s *dstSystem) {
			c := dstSettings{prefix: pick(t, 3) != 0, stepLog: pick(t, 2) == 0, promptRows: []int{512, 3, 17, 1}[pick(t, 4)]}
			if s.generic && !knownBugs {
				// The host transition accepts a live serve.prefix_cache
				// the generic backend does not serve; see dstMachine.
				c.prefix = false
			}
			s.setSettings(c)
		}},
		{Name: "policy", When: func(s *dstSystem) bool { return s.refused == nil }, Apply: func(t *fuzztape.T, s *dstSystem) {
			s.setPolicy(policies[pick(t, len(policies))])
		}},
		{Name: "fault", When: func(s *dstSystem) bool { return s.refused == nil }, Apply: func(t *fuzztape.T, s *dstSystem) {
			f := dstFault{kind: dstFaultKind(1 + pick(t, 5))}
			switch f.kind {
			case dstFailStore:
				f.stores = pick(t, 3)
			case dstSlow:
				f.delay = time.Duration(1+pick(t, 40)) * time.Millisecond
			}
			s.dev.arm(f)
		}},
		{Name: "preempt", Weight: 2, When: func(s *dstSystem) bool { return s.quiet() && s.decoding() }, Apply: func(t *fuzztape.T, s *dstSystem) {
			s.preempt(t)
		}},
		{Name: "reload", When: (*dstSystem).quiet, Apply: func(t *fuzztape.T, s *dstSystem) {
			s.reload(t)
		}},
		{Name: "detok-eof", When: func(s *dstSystem) bool { return s.refused == nil && s.loop.syncDetok }, Apply: func(t *fuzztape.T, s *dstSystem) {
			s.dev.mu.Lock()
			if !s.dev.detokFail {
				s.dev.detokFail = true
				s.eofs++
			}
			s.dev.mu.Unlock()
		}},
	}
	return fuzztape.Machine[*dstSystem]{
		Init: func(t *fuzztape.T) *dstSystem {
			s := newDSTSystem(t)
			s.strict = knownBugs
			return s
		},
		Ops:    ops,
		Check:  func(t *fuzztape.T, s *dstSystem) { s.check(t) },
		MaxOps: 96,
		Name:   name,
		Bubble: true,
	}
}

// TestServeDST runs the serving machine on pseudo-random inputs and its
// saved corpus.
func TestServeDST(t *testing.T) {
	m := dstMachine("FuzzServeDST", false)
	ops, rep := stats.Wrap(m.Ops)
	m.Ops = ops
	dstCovered()
	m.Run(t, 400)
	rep.Log(t)
	if missing := rep.Missing(); len(missing) > 0 {
		t.Errorf("ops never applied: %v", missing)
	}
	cov := dstCovered()
	t.Logf("coverage: %v", cov)
	for _, line := range dstOutcomeTable() {
		t.Logf("outcomes: %s", line)
	}
	for _, event := range dstEvents {
		if cov[event] == 0 {
			t.Errorf("no input reached %s", event)
		}
	}
}

// dstEvents are the events TestServeDST requires some input to reach.
var dstEvents = []string{
	"slot-reuse", "pool-restore", "pool-overwrite",
	"fault-fail-restore", "fault-fail-compute", "fault-fail-store", "fault-fail-after", "fault-slow",
	"step-mixed", "step-decode", "step-prefill",
	"capacity-error", "cancel-queued", "at-limit", "no-free-slot", "detok-eof",
	"preempt-inflight", "resume", "reload", "record-checked",
}

func FuzzServeDST(f *testing.F) { dstMachine("FuzzServeDST", false).Fuzz(f) }
