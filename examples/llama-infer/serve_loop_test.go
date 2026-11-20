//go:build !tpu

package main

import (
	"context"
	"errors"
	"maps"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/nn/sample"
)

// errFakeAbort is the error a fake megakernel step returns when its
// context is done before the step ends.
var errFakeAbort = errors.New("fake megakernel: aborted at grid barrier")

// A fakeStepDevice runs steps on the host. Each output row's token is
// the row's token plus one. With mega set it stands for the megakernel
// path, whose running step stops when its context is done; otherwise for
// a plain step, which runs to its end once launched.
//
// With hold set, every step waits in run until the test sends on
// release; entered receives each step's context as it starts.
type fakeStepDevice struct {
	mega    bool
	hold    bool
	entered chan context.Context
	release chan struct{}

	mu sync.Mutex
	// onStep, if set, is called with each step's index as it starts.
	onStep   func(int)
	snapshot *servesettings.Snapshot
	steps    [][]serveRow
	logged   []*serveStepRecord
	ended    []*servePrompt // prompts passed to endPrompt
}

func newFakeStepDevice() *fakeStepDevice {
	return &fakeStepDevice{
		snapshot: defaultServeSettingsSnapshot(),
		entered:  make(chan context.Context, 64),
		release:  make(chan struct{}),
	}
}

func (d *fakeStepDevice) begin(context.Context, int) *servesettings.Snapshot { return d.snapshot }
func (d *fakeStepDevice) label(stepLabel)                                    {}
func (d *fakeStepDevice) promptRows(limit int) int                           { return limit }
func (d *fakeStepDevice) prefixCache() bool                                  { return false }
func (d *fakeStepDevice) preparePromptLocked(p *servePrompt, _ bool)         { p.prefixChecked = true }
func (d *fakeStepDevice) queuePrefixStores(*servePrompt, bool)               {}
func (d *fakeStepDevice) endPrompt(p *servePrompt) {
	d.mu.Lock()
	d.ended = append(d.ended, p)
	d.mu.Unlock()
}
func (d *fakeStepDevice) timed() bool { return false }
func (d *fakeStepDevice) noteHost(int, time.Duration, time.Duration, time.Duration) {
}
func (d *fakeStepDevice) exec() (*serveStepExecStats, serveGraphWarmStats) {
	return nil, serveGraphWarmStats{}
}
func (d *fakeStepDevice) logStep(rec *serveStepRecord) {
	d.mu.Lock()
	d.logged = append(d.logged, rec)
	d.mu.Unlock()
}
func (d *fakeStepDevice) speculate(context.Context, []*continuousbatch.State, []continuousbatch.Result, []int, time.Time, time.Duration) bool {
	return false
}

func (d *fakeStepDevice) run(ctx context.Context, rows []serveRow, outputs []int, _ []sample.SampleRowParams, _ *serveStepTrace) ([]int32, error) {
	d.mu.Lock()
	d.steps = append(d.steps, slices.Clone(rows))
	hold, onStep, n := d.hold, d.onStep, len(d.steps)-1
	d.mu.Unlock()
	if onStep != nil {
		onStep(n)
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if hold {
		d.entered <- ctx
		if d.mega {
			select {
			case <-d.release:
			case <-ctx.Done():
				return nil, errFakeAbort
			}
		} else {
			<-d.release
		}
	}
	next := make([]int32, len(outputs))
	for i, o := range outputs {
		next[i] = rows[o].token + 1
	}
	return next, nil
}

// stepRows returns the rows of each step run so far.
func (d *fakeStepDevice) stepRows() [][]serveRow {
	d.mu.Lock()
	defer d.mu.Unlock()
	return slices.Clone(d.steps)
}

func newFakeServeLoop(t *testing.T, slots int, dev *fakeStepDevice) *serveLoop {
	t.Helper()
	l := &serveLoop{
		maxSeqLen:    256,
		eos:          func(int32) bool { return false },
		promptTokens: func(st *continuousbatch.State) ([]int32, error) { return slices.Clone(st.PromptTokenIDs), nil },
	}
	l.initLoop(dev, slots)
	t.Cleanup(l.stop)
	return l
}

// promptRowsPolicy lets each step take rows prompt rows, mixed into the
// decode step unless separate is set.
type promptRowsPolicy struct {
	rows     int
	separate bool
}

func (p promptRowsPolicy) Plan(decodeRows, _, pending int) (continuousbatch.StepPlan, error) {
	return continuousbatch.StepPlan{
		StepShape: continuousbatch.StepShape{DecodeRows: decodeRows, PromptRows: min(p.rows, pending), Separate: p.separate},
		Reason:    "fixed",
	}, nil
}

func promptOf(base int32, n int) []int32 {
	ids := make([]int32, n)
	for i := range ids {
		ids[i] = base + int32(i)
	}
	return ids
}

// waitResult waits for a prefill result on ch.
func waitResult(t *testing.T, ch <-chan continuousbatch.Result, what string) continuousbatch.Result {
	t.Helper()
	select {
	case r := <-ch:
		return r
	case <-time.After(10 * time.Second):
		t.Fatalf("no result for %s", what)
		return continuousbatch.Result{}
	}
}

// notDone fails if ctx, a running step's context, is done or becomes
// done within a short wait after what, which must not reach the step.
// Cancellation can propagate on another goroutine, so a check of ctx.Err
// alone would pass before it lands.
func notDone(t *testing.T, ctx context.Context, what string) {
	t.Helper()
	select {
	case <-ctx.Done():
		t.Fatalf("%s reached the running step: %v", what, ctx.Err())
	case <-time.After(100 * time.Millisecond):
	}
}

func waitEntered(t *testing.T, dev *fakeStepDevice) context.Context {
	t.Helper()
	select {
	case ctx := <-dev.entered:
		return ctx
	case <-time.After(10 * time.Second):
		t.Fatal("no step started")
		return nil
	}
}

// TestServeLoopRequestCancel checks the first and third rules of
// serveLoop: cancelling one request in a running step leaves the step and
// the other requests in it alone, and the cancelled prompt is dropped at
// the next step boundary, given no more rows, and its slot freed.
func TestServeLoopRequestCancel(t *testing.T) {
	for _, mega := range []bool{false, true} {
		name := "plain"
		if mega {
			name = "megakernel"
		}
		t.Run(name, func(t *testing.T) {
			dev := newFakeStepDevice()
			dev.mega, dev.hold = mega, true
			l := newFakeServeLoop(t, 2, dev)
			// Each step takes 4 prompt rows: all 2 of short's and the
			// first 2 of long's, whose other 6 would need two more steps.
			l.policy.Set("fixed", promptRowsPolicy{rows: 4})

			shortCtx := context.Background()
			longCtx, cancelLong := context.WithCancel(context.Background())
			defer cancelLong()
			short := &continuousbatch.State{ID: "short", PromptTokenIDs: promptOf(100, 2)}
			long := &continuousbatch.State{ID: "long", PromptTokenIDs: promptOf(200, 8)}
			results := map[int]chan continuousbatch.Result{0: make(chan continuousbatch.Result, 1), 1: make(chan continuousbatch.Result, 1)}
			l.StartPrefill([]continuousbatch.PrefillRequest{
				{Context: shortCtx, State: short},
				{Context: longCtx, State: long},
			}, func(i int, r continuousbatch.Result) { results[i] <- r })

			stepCtx := waitEntered(t, dev)
			cancelLong()
			notDone(t, stepCtx, "cancelling one request")
			dev.mu.Lock()
			dev.hold = false
			dev.mu.Unlock()
			dev.release <- struct{}{}

			if r := waitResult(t, results[0], "short"); r.Err != nil || r.Token.ID != 102 {
				t.Fatalf("short prompt result = %+v, want token 102", r)
			}
			// The next step's boundary drops long; the step decodes short.
			short.Current, short.Position = 102, 2
			res := l.DecodeBatch(context.Background(), []*continuousbatch.State{short})
			if res[0].Err != nil || res[0].Token.ID != 103 {
				t.Errorf("short decode = %+v, want token 103", res[0])
			}
			r := waitResult(t, results[1], "long")
			if !errors.Is(r.Err, context.Canceled) {
				t.Errorf("long prompt result = %+v, want context.Canceled", r)
			}
			steps := dev.stepRows()
			if len(steps) != 2 || len(steps[0]) != 4 {
				t.Fatalf("steps = %v, want 4 rows (2 of each prompt) and then short's decode row", steps)
			}
			seq, _ := short.KV.(serveSequence)
			if want := []serveRow{{token: 102, slot: seq.slot, pos: 2, seq: seq.gen}}; !slices.Equal(steps[1], want) {
				t.Errorf("step after the cancel = %v, want only short's decode row %v", steps[1], want)
			}
			l.mu.Lock()
			free := slices.Clone(l.free)
			l.mu.Unlock()
			if len(free) != 1 || free[0] == seq.slot {
				t.Errorf("free slots = %v after the cancel; want the long prompt's slot freed and short's (%d) held", free, seq.slot)
			}
			// Both prompts, finished and cancelled, end once each, so a
			// branch's last request releases its counts either way.
			dev.mu.Lock()
			var ended []string
			for _, p := range dev.ended {
				ended = append(ended, p.state.ID)
			}
			dev.mu.Unlock()
			slices.Sort(ended)
			if want := []string{"long", "short"}; !slices.Equal(ended, want) {
				t.Errorf("ended prompts = %v, want %v", ended, want)
			}
		})
	}
}

// TestServeLoopShutdownStopsMegakernelStep checks the second rule: a
// running megakernel step stops when the loop shuts down, and for nothing
// else, here a cancelled request.
func TestServeLoopShutdownStopsMegakernelStep(t *testing.T) {
	dev := newFakeStepDevice()
	dev.mega, dev.hold = true, true
	l := newFakeServeLoop(t, 1, dev)
	reqCtx, cancelReq := context.WithCancel(context.Background())
	defer cancelReq()
	result := make(chan continuousbatch.Result, 1)
	l.StartPrefill([]continuousbatch.PrefillRequest{{Context: reqCtx, State: &continuousbatch.State{ID: "a", PromptTokenIDs: promptOf(1, 3)}}},
		func(_ int, r continuousbatch.Result) { result <- r })
	stepCtx := waitEntered(t, dev)
	cancelReq()
	notDone(t, stepCtx, "cancelling the request")
	l.stop()
	select {
	case <-stepCtx.Done():
	case <-time.After(10 * time.Second):
		t.Fatal("shutdown did not reach the running step")
	}
	if r := waitResult(t, result, "a"); !errors.Is(r.Err, errFakeAbort) {
		t.Errorf("prompt result = %+v, want the step's abort", r)
	}
}

// TestServeLoopScheduler runs the continuous scheduler on a serveLoop
// over the fake device. One request is cancelled while it decodes; the
// other decodes every token it asked for, and no decode step's context is
// ever cancelled until the scheduler shuts down. Shutdown then stops a
// held megakernel decode step.
func TestServeLoopScheduler(t *testing.T) {
	dev := newFakeStepDevice()
	dev.mega = true
	l := newFakeServeLoop(t, 2, dev)
	sched, err := continuousbatch.New(l, continuousbatch.Config{MaxActive: 2, MaxBatch: 2, MaxQueue: 2, TokenBuffer: 256})
	if err != nil {
		t.Fatal(err)
	}
	keep, err := sched.Submit(t.Context(), continuousbatch.Request{ID: "keep", PromptTokenIDs: promptOf(10, 3), MaxTokens: 6})
	if err != nil {
		t.Fatal(err)
	}
	dropCtx, cancelDrop := context.WithCancel(t.Context())
	defer cancelDrop()
	// Cancel drop during the third step that decodes it, so the steps
	// after decode keep alone.
	dev.mu.Lock()
	dev.onStep = func(int) {
		if dropCtx.Err() != nil {
			return
		}
		decoded := 0
		for _, rows := range dev.stepRows() {
			for _, r := range rows {
				if !r.prompt && r.token >= 53 && r.token < 100 {
					decoded++
					break
				}
			}
		}
		if decoded == 3 {
			cancelDrop()
		}
	}
	dev.mu.Unlock()
	drop, err := sched.Submit(dropCtx, continuousbatch.Request{ID: "drop", PromptTokenIDs: promptOf(50, 3), MaxTokens: 200})
	if err != nil {
		t.Fatal(err)
	}
	go func() {
		for range drop.Tokens {
		}
	}()
	var got []int32
	for tok := range keep.Tokens {
		got = append(got, tok.ID)
	}
	if err := <-keep.Done; err != nil {
		t.Fatalf("keep: %v", err)
	}
	// The prompt ends with token 12, so each step returns the last plus one.
	if want := promptOf(13, 6); !slices.Equal(got, want) {
		t.Errorf("keep tokens = %v, want %v", got, want)
	}
	if err := <-drop.Done; !errors.Is(err, context.Canceled) {
		t.Errorf("drop done = %v, want context.Canceled", err)
	}
	dropSteps := 0
	for _, rows := range dev.stepRows() {
		for _, r := range rows {
			if !r.prompt && r.token >= 53 && r.token < 100 {
				dropSteps++
				break
			}
		}
	}
	if dropSteps != 3 {
		t.Errorf("drop decoded in %d steps, want 3: the step it was cancelled in and none after", dropSteps)
	}

	// Hold the next steps and shut the scheduler down under it.
	dev.mu.Lock()
	dev.hold = true
	dev.mu.Unlock()
	held, err := sched.Submit(t.Context(), continuousbatch.Request{ID: "held", PromptTokenIDs: promptOf(90, 2), MaxTokens: 100})
	if err != nil {
		t.Fatal(err)
	}
	waitEntered(t, dev) // the prefill step
	dev.release <- struct{}{}
	stepCtx := waitEntered(t, dev) // the first decode step
	if stepCtx.Err() != nil {
		t.Fatal("decode step started with a done context")
	}
	closed := make(chan struct{})
	go func() { sched.Close(); close(closed) }()
	select {
	case <-stepCtx.Done():
	case <-time.After(10 * time.Second):
		t.Fatal("scheduler shutdown did not reach the running decode step")
	}
	<-closed
	for range held.Tokens {
	}
	if err := <-held.Done; err == nil {
		t.Error("held request finished cleanly through a shutdown")
	}
}

// TestServeLoopIdlePolicy checks that a policy giving no prompt rows
// while nothing decodes does not stall a pending prompt: drain used to
// repeat the empty step forever, holding stepMu.
func TestServeLoopIdlePolicy(t *testing.T) {
	dev := newFakeStepDevice()
	l := newFakeServeLoop(t, 3, dev)
	l.policy.Set("hold", promptRowsPolicy{rows: 0})
	done := make(chan continuousbatch.Result, 1)
	l.StartPrefill([]continuousbatch.PrefillRequest{{Context: context.Background(), State: &continuousbatch.State{ID: "p", PromptTokenIDs: promptOf(40, 3)}}},
		func(_ int, r continuousbatch.Result) { done <- r })
	if r := waitResult(t, done, "p"); r.Err != nil {
		t.Errorf("prompt result: %v", r.Err)
	}
}

// TestServeLoopPolicy checks that a step policy chooses each step's prompt
// rows, that a separate plan runs the prompt rows as their own prefill step
// before the decode step, and that the switch counts the steps of each
// policy across a swap.
func TestServeLoopPolicy(t *testing.T) {
	dev := newFakeStepDevice()
	l := newFakeServeLoop(t, 3, dev)
	l.policy.Set("mixed", promptRowsPolicy{rows: 2})

	// One decoding sequence, admitted by a 1-row prompt.
	first := make(chan continuousbatch.Result, 1)
	dec := &continuousbatch.State{ID: "dec", PromptTokenIDs: promptOf(1, 1)}
	l.StartPrefill([]continuousbatch.PrefillRequest{{Context: context.Background(), State: dec}}, func(_ int, r continuousbatch.Result) { first <- r })
	r := waitResult(t, first, "dec")
	dec.Current, dec.Position = r.Token.ID, 1

	// Queue a 6-row prompt behind it. With a sequence decoding, no prefill
	// step runs on its own: decode steps take its rows.
	pending := make(chan continuousbatch.Result, 1)
	l.StartPrefill([]continuousbatch.PrefillRequest{{Context: context.Background(), State: &continuousbatch.State{ID: "p", PromptTokenIDs: promptOf(40, 6)}}},
		func(_ int, r continuousbatch.Result) { pending <- r })

	decode := func() {
		t.Helper()
		res := l.DecodeBatch(context.Background(), []*continuousbatch.State{dec})
		if res[0].Err != nil {
			t.Fatal(res[0].Err)
		}
		dec.Current, dec.Position = res[0].Token.ID, dec.Position+1
	}
	before := len(dev.stepRows())
	decode() // mixed: 1 decode row + 2 prompt rows
	l.policy.Set("separate", promptRowsPolicy{rows: 4, separate: true})
	decode() // prefill step of 4 prompt rows, then a 1-row decode step

	steps := dev.stepRows()[before:]
	kinds := func(rows []serveRow) (decode, prompt int) {
		for _, r := range rows {
			if r.prompt {
				prompt++
			} else {
				decode++
			}
		}
		return
	}
	type shape struct{ decode, prompt int }
	var got []shape
	for _, s := range steps {
		d, p := kinds(s)
		got = append(got, shape{d, p})
	}
	want := []shape{{1, 2}, {0, 4}, {1, 0}}
	if !slices.Equal(got, want) {
		t.Errorf("steps (decode, prompt rows) = %v, want %v", got, want)
	}
	if r := waitResult(t, pending, "p"); r.Err != nil || r.Token.ID != 46 {
		t.Errorf("prompt result = %+v, want token 46", r)
	}
	if got, want := l.policy.Steps(), map[string]uint64{"mixed": 2, "separate": 1}; !maps.Equal(got, want) {
		t.Errorf("policy steps = %v, want %v", got, want)
	}
}

// TestServeLoopPrefillSplit checks that a prompt with a split has a
// prefill chunk that ends there, and that a prompt without one does not.
func TestServeLoopPrefillSplit(t *testing.T) {
	for _, tt := range []struct {
		name  string
		split int
		want  []int
	}{
		{"none", 0, []int{10}},
		{"at 3", 3, []int{3, 7}},
		{"past the prompt", 40, []int{10}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dev := newFakeStepDevice()
			l := newFakeServeLoop(t, 3, dev)
			st := &continuousbatch.State{ID: "p", PromptTokenIDs: promptOf(40, 10)}
			if tt.split > 0 {
				l.splits = map[string]int{promptKey(st): tt.split}
			}
			done := make(chan continuousbatch.Result, 1)
			l.StartPrefill([]continuousbatch.PrefillRequest{{Context: context.Background(), State: st}}, func(_ int, r continuousbatch.Result) { done <- r })
			if r := waitResult(t, done, "p"); r.Err != nil {
				t.Fatal(r.Err)
			}
			var got []int
			for _, s := range dev.stepRows() {
				got = append(got, len(s))
			}
			if !slices.Equal(got, tt.want) {
				t.Errorf("prefill steps of %v rows, want %v", got, tt.want)
			}
		})
	}
}
