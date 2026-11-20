package agenttrace

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"sync"
	"time"
)

// A Request is one model request of a replay.
type Request struct {
	Task  *Task
	Agent *Agent
	Event int // index in Agent.Events
	Index int // position among the agent's generates
	Cycle uint64

	// Tokens is the prompt, when the trace records it as token ids or
	// block runs. Otherwise Messages (with Tools) is the agent's chat
	// context for the server to render.
	Tokens   []int
	Messages []json.RawMessage
	Tools    json.RawMessage

	MaxTokens int
	Warmup    bool // a one-token warm-start request
}

// A Response is what a [Sender] observed of one request.
type Response struct {
	PromptTokens     int
	CachedTokens     *int // nil if the server does not say
	CompletionTokens int
	OutputTokens     []int // generated token ids, if the server returns them

	Start      time.Time // just before the request was written
	FirstToken time.Time // first token received; zero if none
	End        time.Time // response complete; zero if unknown

	// MaxTokenGap is the longest wait between two consecutive streamed
	// tokens, a decode stall the client saw; zero if fewer than two
	// arrived.
	MaxTokenGap time.Duration

	OutputSHA256 string // hex SHA-256 of the generated text, if the sender computes it
}

// A Sender sends one request and waits for its response.
type Sender interface {
	Send(ctx context.Context, r *Request) (*Response, error)
}

// Options configure [Replay]. The zero value of a field selects the
// reference client's default, except as noted.
type Options struct {
	// Concurrency is the number of task slots. Each slot runs one task at
	// a time; when it ends, the slot takes the next task in trace order,
	// cycling through the tasks again once all have been admitted.
	Concurrency int

	// Duration stops admission once that much time has passed and then
	// cancels requests still in flight. Zero replays each task once and
	// waits for all of them.
	Duration time.Duration

	// WarmStart begins each slot's first task at a uniformly random cut
	// through its recorded span (the stationary warm start).
	WarmStart bool
	// Seed seeds the warm-start draws and trajectory prefixes.
	Seed uint64

	// DelayScale multiplies every wait; 0 means 1. A negative value
	// replays with no waits at all.
	DelayScale float64
	// MaxToolDelay and MaxUserDelay clip tool and user waits, in seconds,
	// before scaling. Zero means no clip.
	MaxToolDelay, MaxUserDelay float64

	// TokensPerBlock expands each block to that many tokens instead of the
	// trace's block size: the first TokensPerBlock tokens of the block's
	// full expansion, so equal blocks stay equal and prefix structure is
	// kept. Zero keeps the trace's size.
	TokensPerBlock int
	// Pool is the token pool for traces without their own.
	Pool []int
	// MapTokens maps every recorded token id t (not block expansions) to
	// Pool[t%len(Pool)]. Equal ids stay equal; distinct ids may collide.
	MapTokens bool
	// TrajectoryPrefix prepends that many random pool tokens, drawn per
	// admitted task, to every prompt of the task.
	TrajectoryPrefix int

	// MaxPromptTokens skips generates whose prompt is longer, as if they
	// were before a warm-start cut. Zero means no limit.
	MaxPromptTokens int
	// MaxOutputTokens caps each request's output. Zero means no cap.
	MaxOutputTokens int

	// PrefixBlock is the block size of the ideal-cache registry; 0 means 16.
	PrefixBlock int

	// Lifecycle receives the lifecycle events, if not nil.
	Lifecycle *LifecycleWriter
}

// A Record is the outcome of one request of a replay.
type Record struct {
	// ID is the request's experiment_request_id in the lifecycle log, a
	// digest of its trace, replay cycle and generate position, so the
	// same request of two replays of one trace has the same ID.
	ID           string
	Task, Agent  string
	Cycle        uint64
	Index        int
	Warmup       bool
	PromptTokens int // tokens sent (len(Request.Tokens)); 0 for messages
	Ideal        int // what the ideal cache held at send time
	Response     *Response
	Err          error
}

// A Result is the outcome of a replay.
type Result struct {
	Records  []Record
	Admitted int // tasks admitted
	Skipped  int // generates skipped by MaxPromptTokens
	Failed   int // tasks that ended with an error other than cancellation
}

// Ideal returns the ideal-cache reuse over the token-prompt requests that
// completed, warm-start requests included if warm.
func (r *Result) Ideal(warm bool) Reuse {
	var u Reuse
	for _, rec := range r.Records {
		if rec.Err == nil && rec.Response != nil && rec.PromptTokens > 0 && (warm || !rec.Warmup) {
			u.add(rec.PromptTokens, rec.Ideal)
		}
	}
	return u
}

type replay struct {
	opt   Options
	send  Sender
	reg   *Registry
	scale float64
	mu    sync.Mutex
	res   Result
}

// Replay replays tasks through s.
func Replay(ctx context.Context, tasks []*Task, s Sender, opt Options) (*Result, error) {
	if len(tasks) == 0 {
		return nil, errors.New("no tasks")
	}
	if opt.Concurrency <= 0 {
		return nil, errors.New("concurrency must be greater than 0")
	}
	if opt.PrefixBlock == 0 {
		opt.PrefixBlock = 16
	}
	reg, err := NewRegistry(opt.PrefixBlock)
	if err != nil {
		return nil, err
	}
	rp := &replay{opt: opt, send: s, reg: reg, scale: opt.DelayScale}
	if rp.scale == 0 {
		rp.scale = 1
	}
	if rp.scale < 0 {
		rp.scale = 0
	}
	if opt.WarmStart {
		for _, t := range tasks {
			if _, _, err := span(t); err != nil {
				return nil, err
			}
		}
	}

	runCtx, cancel := context.WithCancel(ctx)
	defer cancel()
	var deadline <-chan time.Time
	if opt.Duration > 0 {
		timer := time.NewTimer(opt.Duration)
		defer timer.Stop()
		deadline = timer.C
	}
	rng := rand.New(rand.NewPCG(opt.Seed, 0x5eed))
	cycles := map[string]uint64{}
	done := make(chan struct{}, opt.Concurrency)
	active, next := 0, 0
	var wg sync.WaitGroup
admit:
	for {
		if active == opt.Concurrency {
			select {
			case <-done:
				active--
			case <-deadline:
				break admit
			case <-ctx.Done():
				break admit
			}
		}
		if opt.Duration == 0 && next == len(tasks) {
			break
		}
		select {
		case <-deadline:
			break admit
		case <-ctx.Done():
			break admit
		default:
		}
		t := tasks[next%len(tasks)]
		next++
		cycle := cycles[t.ID]
		cycles[t.ID]++
		cut := math.NaN()
		if opt.WarmStart && rp.res.Admitted < opt.Concurrency {
			lo, hi, _ := span(t)
			cut = lo + rng.Float64()*(hi-lo)
		}
		var prefix []int
		if opt.TrajectoryPrefix > 0 {
			if len(opt.Pool) == 0 {
				return nil, errors.New("trajectory prefix needs a pool")
			}
			for range opt.TrajectoryPrefix {
				prefix = append(prefix, opt.Pool[rng.IntN(len(opt.Pool))])
			}
		}
		rp.res.Admitted++
		active++
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := rp.task(runCtx, t, cycle, cut, prefix); err != nil && !errors.Is(err, context.Canceled) {
				rp.mu.Lock()
				rp.res.Failed++
				rp.mu.Unlock()
			}
			done <- struct{}{}
		}()
	}
	if opt.Duration > 0 {
		cancel()
	}
	// Drain completions so that finishing tasks never block on done.
	go func() {
		for range done {
		}
	}()
	wg.Wait()
	close(done)
	if opt.Lifecycle != nil {
		if err := opt.Lifecycle.Err(); err != nil {
			return &rp.res, fmt.Errorf("lifecycle: %w", err)
		}
	}
	return &rp.res, ctx.Err()
}

// span returns the recorded span of t's generates, from the earliest
// start to the latest end, for the stationary cut.
func span(t *Task) (lo, hi float64, err error) {
	lo, hi = math.Inf(1), math.Inf(-1)
	for _, a := range t.Agents {
		for _, e := range a.Events {
			if e.Kind != KindGenerate {
				continue
			}
			if !e.HasSourceT {
				return 0, 0, fmt.Errorf("warm start requires source_t_s on every generate: trace=%q", t.ID)
			}
			lo = min(lo, e.SourceT)
			hi = max(hi, e.SourceT+e.SourceAPITime)
		}
	}
	return lo, hi, nil
}

// signal is a one-shot event.
type signal struct {
	once sync.Once
	c    chan struct{}
}

func newSignal() *signal { return &signal{c: make(chan struct{})} }
func (s *signal) set()   { s.once.Do(func() { close(s.c) }) }

type eventKey struct {
	agent string
	index int
}

type deps struct {
	incoming  map[eventKey][]*signal
	started   map[eventKey]*signal
	completed map[eventKey]*signal
}

func newDeps(t *Task) *deps {
	d := &deps{incoming: map[eventKey][]*signal{}, started: map[eventKey]*signal{}, completed: map[eventKey]*signal{}}
	for _, dep := range t.Deps {
		k := eventKey{dep.Before.Agent, dep.Before.Index}
		m := d.completed
		if dep.When == "start" {
			m = d.started
		}
		if m[k] == nil {
			m[k] = newSignal()
		}
		ak := eventKey{dep.After.Agent, dep.After.Index}
		d.incoming[ak] = append(d.incoming[ak], m[k])
	}
	return d
}

// task runs every agent of t concurrently. The first agent error cancels
// the others, which then release no dependents.
func (rp *replay) task(ctx context.Context, t *Task, cycle uint64, cut float64, prefix []int) error {
	ctx, cancel := context.WithCancelCause(ctx)
	defer cancel(nil)
	d := newDeps(t)
	var wg sync.WaitGroup
	var first error
	var once sync.Once
	for _, a := range t.Agents {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := rp.agent(ctx, t, a, d, cycle, cut, prefix); err != nil {
				once.Do(func() { first = err })
				cancel(err)
			}
		}()
	}
	wg.Wait()
	return first
}

func (rp *replay) delay(e *Event) float64 {
	s := e.Seconds
	if e.Actor == "user" && rp.opt.MaxUserDelay > 0 {
		s = min(s, rp.opt.MaxUserDelay)
	} else if e.Actor == "tool" && rp.opt.MaxToolDelay > 0 {
		s = min(s, rp.opt.MaxToolDelay)
	}
	return s * rp.scale
}

func sleep(ctx context.Context, seconds float64) error {
	if seconds <= 0 {
		return ctx.Err()
	}
	t := time.NewTimer(time.Duration(seconds * float64(time.Second)))
	defer t.Stop()
	select {
	case <-t.C:
		return nil
	case <-ctx.Done():
		return context.Cause(ctx)
	}
}

// prompt returns the token ids of generate e of a in cycle, and its
// recorded output ids, or nil when the prompt is chat messages.
func (rp *replay) prompt(a *Agent, e *Event, cycle uint64, prefix []int) (prompt, output []int, err error) {
	switch {
	case e.PromptRuns != nil:
		spec := *a.Block
		if rp.opt.TokensPerBlock > 0 {
			spec.Size = rp.opt.TokensPerBlock
		}
		b, err := NewBlocks(&spec, cycle, rp.opt.Pool)
		if err != nil {
			return nil, nil, err
		}
		if prompt, err = b.Tokens(e.PromptRuns, e.promptLen(a.Block.Size, spec.Size)); err != nil {
			return nil, nil, err
		}
		if e.OutputRuns != nil {
			n := min(e.MaxTokens, int(RunBlocks(e.OutputRuns))*spec.Size)
			if output, err = b.Tokens(e.OutputRuns, n); err != nil {
				return nil, nil, err
			}
		}
	case e.PromptTokens != nil:
		prompt, output = rp.mapTokens(e.PromptTokens), rp.mapTokens(e.OutputTokens)
	default:
		return nil, nil, nil
	}
	if len(prefix) > 0 {
		prompt = append(append([]int(nil), prefix...), prompt...)
	}
	return prompt, output, nil
}

func (rp *replay) mapTokens(ids []int) []int {
	if !rp.opt.MapTokens || ids == nil {
		return ids
	}
	out := make([]int, len(ids))
	for i, t := range ids {
		out[i] = rp.opt.Pool[t%len(rp.opt.Pool)]
	}
	return out
}

func errorClass(err error) string {
	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return "CancelledError"
	}
	return fmt.Sprintf("%T", err)
}

// agent replays one agent: the reference client's strict replay of one
// trace, with recorded context.
func (rp *replay) agent(ctx context.Context, t *Task, a *Agent, d *deps, cycle uint64, cut float64, prefix []int) error {
	traceID := a.ID
	if !t.Single {
		traceID = pyJSONList("task", t.ID, a.ID)
	}
	lc := rp.opt.Lifecycle
	messages := append([]json.RawMessage(nil), a.InitialMessages...)
	cutting := !math.IsNaN(cut)
	pending := 0.0
	warm := -1 // event index of the last generate before the cut
	var warmMessages []json.RawMessage
	position := 0
	sent := 0
	var last *lifecycleRequest
	for i := range a.Events {
		e := &a.Events[i]
		k := eventKey{a.ID, i}
		for _, s := range d.incoming[k] {
			select {
			case <-s.c:
			case <-ctx.Done():
				return context.Cause(ctx)
			}
		}
		if s := d.started[k]; s != nil {
			s.set()
		}
		switch e.Kind {
		case KindAppendMessage:
			messages = append(messages, e.Messages[0])
		case KindReplaceContext:
			messages = append([]json.RawMessage(nil), e.Messages...)
		case KindWait:
			if cutting {
				pending = rp.delay(e)
			} else if err := sleep(ctx, rp.delay(e)); err != nil {
				return err
			}
		case KindGenerate:
			pos := position
			position++
			if cutting {
				if e.SourceT < cut {
					warm, pending = i, 0
					warmMessages = append([]json.RawMessage(nil), messages...)
					if e.Assistant != nil {
						messages = append(messages, e.Assistant)
					}
					break
				}
				cutting = false
				if warm >= 0 {
					req, err := rp.request(t, a, warm, rp.generateIndex(a, warm), cycle, warmMessages, prefix)
					if err != nil {
						return err
					}
					req.Warmup, req.MaxTokens = true, 1
					if req.Tokens == nil || rp.fits(req) {
						if last, err = rp.do(ctx, traceID, req); err != nil {
							return err
						}
					}
				}
				if err := sleep(ctx, min(pending, (e.SourceT-cut)*rp.scale)); err != nil {
					return err
				}
			}
			req, err := rp.request(t, a, i, pos, cycle, messages, prefix)
			if err != nil {
				return err
			}
			if req.Tokens != nil && !rp.fits(req) {
				rp.mu.Lock()
				rp.res.Skipped++
				rp.mu.Unlock()
			} else {
				if last, err = rp.do(ctx, traceID, req); err != nil {
					return err
				}
				sent++
			}
			if e.Assistant != nil {
				messages = append(messages, e.Assistant)
			}
		}
		if s := d.completed[k]; s != nil {
			s.set()
		}
	}
	if a.ControlOnly || last == nil {
		return nil
	}
	lc.emit("TRACE_COMPLETE", last, nil)
	return nil
}

// generateIndex returns the position of event i among a's generates.
func (rp *replay) generateIndex(a *Agent, i int) int {
	n := 0
	for j := range i {
		if a.Events[j].Kind == KindGenerate {
			n++
		}
	}
	return n
}

func (rp *replay) fits(r *Request) bool {
	return rp.opt.MaxPromptTokens <= 0 || len(r.Tokens) <= rp.opt.MaxPromptTokens
}

func (rp *replay) request(t *Task, a *Agent, i, pos int, cycle uint64, messages []json.RawMessage, prefix []int) (*Request, error) {
	e := &a.Events[i]
	tokens, _, err := rp.prompt(a, e, cycle, prefix)
	if err != nil {
		return nil, fmt.Errorf("trace %q event %d: %w", a.ID, i, err)
	}
	r := &Request{Task: t, Agent: a, Event: i, Index: pos, Cycle: cycle, Tokens: tokens, MaxTokens: e.MaxTokens}
	if tokens == nil {
		r.Messages, r.Tools = messages, a.Tools
	}
	if rp.opt.MaxOutputTokens > 0 {
		r.MaxTokens = min(r.MaxTokens, rp.opt.MaxOutputTokens)
	}
	return r, nil
}

// do sends r, records it, and writes its lifecycle events.
func (rp *replay) do(ctx context.Context, traceID string, r *Request) (*lifecycleRequest, error) {
	lc := rp.opt.Lifecycle
	id := requestIdentity(traceID, r.Cycle, r.Index, r.Agent.RoutingKey)
	attrs := map[string]any{"agent_id": r.Agent.ID, "warmup": r.Warmup}
	lc.emit("CLIENT_ADMIT", id, attrs)
	ideal := 0
	if r.Tokens != nil {
		ideal = rp.reg.Match(r.Tokens)
	}
	resp, err := rp.send.Send(ctx, r)
	rec := Record{ID: id.ExperimentRequestID, Task: r.Task.ID, Agent: r.Agent.ID, Cycle: r.Cycle, Index: r.Index, Warmup: r.Warmup,
		PromptTokens: len(r.Tokens), Ideal: ideal, Response: resp, Err: err}
	rp.mu.Lock()
	rp.res.Records = append(rp.res.Records, rec)
	rp.mu.Unlock()
	if err != nil {
		lc.emit("REQUEST_FAILED", id, map[string]any{"error_class": errorClass(err), "error": err.Error()})
		return nil, err
	}
	if r.Tokens != nil {
		rp.reg.Insert(append(append([]int(nil), r.Tokens...), resp.OutputTokens...))
	}
	timing := map[string]any{"request_start_ts_ns": nil, "first_parsed_token_ts_ns": nil}
	if !resp.Start.IsZero() {
		timing["request_start_ts_ns"] = resp.Start.UnixNano()
	}
	if !resp.FirstToken.IsZero() {
		timing["first_parsed_token_ts_ns"] = resp.FirstToken.UnixNano()
	}
	complete := map[string]any{
		"prompt_tokens":        resp.PromptTokens,
		"cached_prompt_tokens": resp.CachedTokens,
		"completion_tokens":    resp.CompletionTokens,
		"ideal_cached_tokens":  nil,
		"client_timing":        timing,
		"agent_id":             r.Agent.ID,
		"warmup":               r.Warmup,
	}
	if r.Tokens != nil {
		complete["ideal_cached_tokens"] = ideal
	}
	lc.emit("CLIENT_COMPLETE", id, complete)
	return id, nil
}
