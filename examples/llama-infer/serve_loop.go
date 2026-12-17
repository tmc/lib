//go:build !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/nn/logprob"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
	"sync"
	"sync/atomic"
	"time"
)

// serveOutputRows is the most rows of one step that produce a token:
// every decoding sequence and the prompts whose prefill ends there.
const serveOutputRows = 2 * serveDecodeRows

// A serveRow is one token of a step: token at position pos of the sequence
// in slot.
type serveRow struct {
	token int32
	slot  int
	pos   int
	// seq is the generation of the sequence on slot when the row was
	// packed; descriptor-driven steps log it to attribute the row.
	seq uint64
	// prompt marks a prefill row; reproducers record it as the row kind.
	prompt bool
}

// A stepDevice runs the serving steps a serveLoop packs, and keeps the
// device-side state that goes with them: the prefix cache, step traces,
// host timings and the step log.
//
// The CUDA serving step implements it. Its run takes one of several
// paths: the persistent cooperative megakernel for small decode steps,
// tensor-parallel steps across two ranks, descriptor steps, and plain
// launches of the step's kernels. The loop does not know which; it runs
// every step the same way.
type stepDevice interface {
	// begin returns the settings a step entered with ctx runs under, and
	// makes them the device's. decodeRows is the step's decode row count.
	begin(ctx context.Context, decodeRows int) *servesettings.Snapshot
	// label tells the device's traces what the next step carries.
	label(stepLabel)
	// promptRows returns the prompt row limit of the next step, which
	// is limit unless a fault is injected.
	promptRows(limit int) int
	// prefixCache reports whether prompts are matched against the
	// prefix cache.
	prefixCache() bool
	// preparePromptLocked matches p against the prefix cache before its
	// first rows are taken, advancing p.next past the rows it restores.
	// The caller holds the loop's mu.
	preparePromptLocked(p *servePrompt, enabled bool)
	// queuePrefixStores queues the stores of p's rows to the prefix cache.
	queuePrefixStores(p *servePrompt, enabled bool)
	// endPrompt is called once for each prompt the loop finishes, with or
	// without an error. It releases p's branch counts in the prefix cache
	// if p's request is its branch's last.
	endPrompt(p *servePrompt)
	// run runs one step over rows and returns the token after each row
	// listed in outputs, drawing output row i from sample[i] when it is
	// sampled. ctx belongs to the batch owner, never to one request, so
	// a path that can stop a running step stops only when the owner,
	// which is shutdown, is done.
	run(ctx context.Context, rows []serveRow, outputs []int, sample []cudasample.SampleRowParams, plan *serveStepTrace) ([]int32, error)
	// timed reports whether steps record host timings or a step log.
	timed() bool
	// exec returns the execution stats of the last step and the graph
	// warm stats of its settings, or nil when steps are not logged.
	exec() (*serveStepExecStats, serveGraphWarmStats)
	// noteHost adds the loop's host phases to the last step's timings.
	// A negative decode or scheduler leaves that phase alone.
	noteHost(decode int, pack, detokenize, scheduler time.Duration)
	// logStep writes rec to the step log.
	logStep(rec *serveStepRecord)
	// speculate runs a speculative decode step for states if it can, and
	// reports whether it did, filling results[owners[i]] for each state.
	speculate(ctx context.Context, states []*continuousbatch.State, results []continuousbatch.Result, owners []int, enter time.Time, schedGap time.Duration) bool
}

type serveStepExecStats struct {
	wallStart    time.Time
	wallEnd      time.Time
	gpuMs        float64
	shape        serveShape
	graphOrEager string
	launchCount  int
	ht           serveHostTiming
}

// A serveHostTiming records the host-side phases of one serving step when
// host timing or step logging is enabled.
type serveHostTiming struct {
	rows       int
	decode     int
	outputs    int
	pack       time.Duration
	capture    time.Duration
	h2d        time.Duration
	launch     time.Duration
	syncWait   time.Duration
	d2h        time.Duration
	detokenize time.Duration
	scheduler  time.Duration
}

// serveGraphWarmStats reports actual preparation work. DeviceBytesDelta is the
// staging-time change in context free memory before retiring old graphs, not
// an allocator attribution to graph nodes.
type serveGraphWarmStats struct {
	GraphCount       int     `json:"graph_count"`
	DurationMS       float64 `json:"duration_ms"`
	DeviceBytesDelta *int64  `json:"device_bytes_delta,omitempty"`
}

// A stepLabel is what one step carries, for the device's traces.
type stepLabel struct {
	id                     uint64
	decodeRows, promptRows int
	phase                  string
	// ttftStart is when the earliest prompt the step finishes was
	// submitted; itlStart is when the earliest decode row's last token
	// was. Either is zero when the step has no such row.
	ttftStart, itlStart time.Time
}

// A serveLoop runs the continuous scheduler's steps on a stepDevice. Each
// sequence holds one KV slot from prefill until release.
//
// Prompts are prefilled inside decode steps: a prompt that arrives while
// sequences are decoding waits for the next decode step, which carries as
// many of its rows as fit beside the decode rows, and the steps after carry
// the rest. With no sequence decoding, the prefill runs its own steps. Each
// prompt is reported as soon as its last row has run.
//
// Three rules keep one request from disturbing the others:
//
//   - A step runs with its batch owner's context: the scheduler's work
//     context for decode steps, and the loop's own, which close cancels,
//     for prefill-only steps. One request's cancellation or deadline never
//     reaches a running step, so it never aborts the other rows.
//   - So only shutdown stops a running step early, and only on a path that
//     can stop one (the megakernel).
//   - A prompt whose request is cancelled is dropped at the next step
//     boundary, before that step takes rows, and its slot is freed.
type serveLoop struct {
	dev stepDevice
	// decodeLogprobs holds the recorded log-probabilities of the last
	// step's output rows, decode rows first; nil when none are recorded.
	decodeLogprobs []*logprob.Position
	// splits maps a prompt's key to the position its prefill chunk ends
	// at, from -serve-prefill-split; nil without the flag.
	splits map[string]int
	// maxSeqLen is the KV positions of each slot.
	maxSeqLen int
	// eos reports whether a token ends a sequence.
	eos func(int32) bool
	// promptTokens returns the token IDs of a request's prompt.
	promptTokens func(*continuousbatch.State) ([]int32, error)
	// detok decodes a token; nil decodes every token to "".
	detok func(int32) (string, error)
	// syncDetok makes steps decode each token they produce, rather than
	// leave it to the scheduler.
	syncDetok bool
	// prefillWorker, if set, runs prefill-only steps on a worker of its
	// own: decode steps take no prompt rows, and kick wakes the worker.
	prefillWorker func()
	// policy, when set, chooses each step's prompt rows in place of the
	// settings' admission rule.
	policy continuousbatch.PolicySwitch
	// prefillChunk, when > 0, caps prompt rows per step (overriding
	// -serve-prefill-chunk) to bound prefill chunk size and ITL spikes.
	prefillChunk int

	// work is the loop's own context, cancelled by stop.
	work     context.Context
	stopWork context.CancelFunc

	// stepMu is held while a step runs.
	stepMu      sync.Mutex
	lastStepEnd time.Time
	// itlStart is the ITL start of the decode step being run; see
	// stepLabel. It is guarded by stepMu.
	itlStart time.Time
	// snapshot is the settings of the last step. It is guarded by stepMu.
	snapshot *servesettings.Snapshot

	mu      sync.Mutex
	free    []int
	gen     []uint64 // generation of the sequence holding each slot; 0 if free
	slotKV  *serveSlotKV
	next    uint64
	live    int // prefilled sequences not yet released
	pending []*servePrompt
	closed  bool
	waveSeq atomic.Uint64
	stepIDs atomic.Uint64 // the last step ID assigned
}

// initLoop readies l to run steps on dev over slots KV slots.
func (l *serveLoop) initLoop(dev stepDevice, slots int) {
	l.dev = dev
	l.gen = make([]uint64, slots)
	l.slotKV = newServeSlotKV(slots)
	for i := slots - 1; i >= 0; i-- {
		l.free = append(l.free, i)
	}
	l.work, l.stopWork = context.WithCancel(context.Background())
}

// stop marks l closed and cancels its work context, which stops a running
// prefill-only step at its next chance. It does not wait for the step.
func (l *serveLoop) stop() {
	l.mu.Lock()
	l.closed = true
	l.mu.Unlock()
	if l.stopWork != nil {
		l.stopWork()
	}
}

// serveSequence is the scheduler state of a sequence on a serveLoop.
type serveSequence struct {
	slot            int
	gen             uint64
	admissionStepID uint64
	spec            *serveSpecHistory
}

// A servePrompt is a prompt being prefilled.
type servePrompt struct {
	// ctx is the request's context. A step that finds it done drops the
	// prompt before taking its rows; see takeCanceledLocked.
	ctx context.Context
	// split, when positive, is a position a prefill chunk must end at;
	// see -serve-prefill-split.
	split              int
	seq                serveSequence
	state              *continuousbatch.State
	tokens             []int32
	next               int               // first position not yet computed
	first              int32             // the token after the prompt, once done
	firstLogprob       *logprob.Position // first's recorded log-probability, if any
	slotMatched        int
	cachedTokens       int  // prompt tokens a prefix-cache tier served
	cachedKnown        bool // a prefix-cache lookup set cachedTokens
	prepareGen         uint64
	prefixChecked      bool
	usedZeroCopyPrefix bool
	queuedAt           time.Time
	admissionStepID    uint64
	firstTokenStepID   uint64
	report             func(continuousbatch.Result)
}

// chunkRows returns how many of p's remaining prompt rows a step with
// room rows takes: as many as fit, but never past p's split, so that a
// chunk ends there.
func chunkRows(p *servePrompt, room int) int {
	k := min(room, len(p.tokens)-p.next)
	if p.split > p.next {
		k = min(k, p.split-p.next)
	}
	return k
}

// A serveSettingsStep marks a context whose loop's stepMu is held by
// WithSettingsStep, and carries the settings it pinned.
type serveSettingsStepKey struct{}
type serveSettingsStep struct {
	loop     *serveLoop
	snapshot *servesettings.Snapshot
}

// Detokenize decodes a single token ID for off-critical-path detokenization
// in continuousbatch.Scheduler.
func (l *serveLoop) Detokenize(id int32) (string, error) {
	if l.detok == nil {
		return "", nil
	}
	return l.detok(id)
}

// AsyncDetokenize reports whether the scheduler decodes tokens.
func (l *serveLoop) AsyncDetokenize() bool { return !l.syncDetok }

func (l *serveLoop) acquire() (serveSequence, error) {
	seq, _, err := l.acquireForPrompt(nil, false)
	return seq, err
}

func (l *serveLoop) acquireForPrompt(tokens []int32, prefixCacheEnabled bool) (serveSequence, int, error) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		return serveSequence{}, 0, errors.New("backend closed")
	}
	if len(l.free) == 0 {
		return serveSequence{}, 0, errors.New("no free KV slot")
	}
	idx, matched := l.slotKV.selectFreeSlot(l.free, tokens, prefixCacheEnabled)
	slot := l.free[idx]
	l.free = append(l.free[:idx], l.free[idx+1:]...)
	l.next++
	l.gen[slot] = l.next
	l.slotKV.onAcquire(slot, matched)
	return serveSequence{slot: slot, gen: l.next}, matched, nil
}

// serveSlotReleaser is optionally implemented by a stepDevice that holds
// per-slot device resources (such as zero-copy prefix block pins) to release
// when a slot is returned to the free list.
type serveSlotReleaser interface {
	releaseSlot(slot int)
}

// release frees seq's slot. It reports whether seq held it.
func (l *serveLoop) release(seq serveSequence) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.gen[seq.slot] != seq.gen {
		return false
	}
	if r, ok := l.dev.(serveSlotReleaser); ok {
		r.releaseSlot(seq.slot)
	}
	l.gen[seq.slot] = 0
	l.free = append(l.free, seq.slot)
	return true
}

func (l *serveLoop) holds(seq serveSequence) bool {
	l.mu.Lock()
	defer l.mu.Unlock()
	return seq.gen != 0 && l.gen[seq.slot] == seq.gen
}

// invalidateSlotKV forgets the prefix slot's KV rows hold.
func (l *serveLoop) invalidateSlotKV(slot int) {
	l.mu.Lock()
	l.slotKV.invalidateSlot(slot)
	l.mu.Unlock()
}

func (l *serveLoop) Prefill(ctx context.Context, state *continuousbatch.State) (continuousbatch.Token, error) {
	r := l.PrefillBatch([]continuousbatch.PrefillRequest{{Context: ctx, State: state}})
	return r[0].Token, r[0].Err
}

// PrefillBatch prefills requests and waits for all of them.
func (l *serveLoop) PrefillBatch(requests []continuousbatch.PrefillRequest) []continuousbatch.Result {
	results := make([]continuousbatch.Result, len(requests))
	var wg sync.WaitGroup
	wg.Add(len(requests))
	l.StartPrefill(requests, func(i int, r continuousbatch.Result) {
		if r.Err == nil && r.Token.Text == "" {
			r.Token.Text, r.Err = l.Detokenize(r.Token.ID)
		}
		results[i] = r
		wg.Done()
	})
	wg.Wait()
	return results
}

// StartPrefill queues requests behind the pending prompts. The next decode
// step takes their rows; with no sequence decoding, prefill-only steps do.
func (l *serveLoop) StartPrefill(requests []continuousbatch.PrefillRequest, report func(int, continuousbatch.Result)) {
	prompts := make([]*servePrompt, 0, len(requests))
	for i, req := range requests {
		p, err := l.newPrompt(req)
		if err != nil {
			report(i, continuousbatch.Result{Err: fmt.Errorf("cuda prefill: %w", err)})
			continue
		}
		p.report = func(r continuousbatch.Result) { report(i, r) }
		prompts = append(prompts, p)
	}
	l.mu.Lock()
	l.pending = append(l.pending, prompts...)
	idle := l.live == 0 && len(prompts) > 0
	l.mu.Unlock()
	switch {
	case l.prefillWorker != nil && len(prompts) > 0:
		l.prefillWorker()
	case idle:
		go l.drain()
	}
}

// finishPrompt reports a prompt whose last row has run, or whose step
// failed with err.
func (l *serveLoop) finishPrompt(p *servePrompt, snapshot *servesettings.Snapshot, err error) time.Duration {
	l.dev.endPrompt(p)
	if err != nil {
		l.invalidateSlotKV(p.seq.slot)
		l.release(p.seq)
		p.report(continuousbatch.Result{Err: fmt.Errorf("cuda prefill: %w", err)})
		return 0
	}
	var text string
	var detokDur time.Duration
	if l.syncDetok {
		t0 := time.Now()
		text, err = l.Detokenize(p.first)
		detokDur = time.Since(t0)
		if err != nil {
			l.invalidateSlotKV(p.seq.slot)
			l.release(p.seq)
			p.report(continuousbatch.Result{Err: fmt.Errorf("cuda prefill: decode token: %w", err)})
			return detokDur
		}
	}
	l.mu.Lock()
	l.live++
	l.mu.Unlock()
	p.seq.admissionStepID = p.admissionStepID
	if snapshot.Model.SpecNgram > 0 {
		p.seq.spec = newServeSpecHistory(p.tokens, p.first)
	}
	p.state.KV = p.seq
	p.state.Position = len(p.tokens)
	tok := continuousbatch.Token{ID: p.first, Text: text, LogProb: p.firstLogprob}
	tok.StepID = p.firstTokenStepID
	tok.AdmissionStepID = p.admissionStepID
	tok.SettingsGeneration = snapshot.Generation
	tok.CachedPromptTokens, tok.CachedPromptKnown = p.cachedTokens, p.cachedKnown
	p.report(continuousbatch.Result{Token: tok, Done: l.eos(p.first)})
	return detokDur
}

// takeCanceledLocked removes from the pending queue the prompts whose
// request context is done and returns them. A step calls it at its
// boundary, before taking prompt rows, so a cancelled prompt is given no
// rows after the step in which its request was cancelled, as a cancelled
// decode sequence is left out of the next decode step. The caller holds
// l.mu and passes the prompts to finishCanceled once it has released it.
func (l *serveLoop) takeCanceledLocked() []*servePrompt {
	var canceled []*servePrompt
	live := l.pending[:0]
	for _, p := range l.pending {
		if p.ctx != nil && p.ctx.Err() != nil {
			canceled = append(canceled, p)
			continue
		}
		live = append(live, p)
	}
	clear(l.pending[len(live):])
	l.pending = live
	return canceled
}

// finishCanceled reports each prompt takeCanceledLocked removed with its
// request's context error. It frees the slot as a failed prompt's is
// freed: the partly written KV rows are no prefix a later prompt may
// reuse, so the slot's KV is invalidated before release returns it.
func (l *serveLoop) finishCanceled(canceled []*servePrompt, snapshot *servesettings.Snapshot) {
	for _, p := range canceled {
		l.finishPrompt(p, snapshot, p.ctx.Err())
	}
}

func (l *serveLoop) newPrompt(req continuousbatch.PrefillRequest) (*servePrompt, error) {
	if req.Context == nil {
		return nil, errors.New("cuda prefill: nil context")
	}
	if err := req.Context.Err(); err != nil {
		return nil, err
	}
	if err := validateServeSampler(req.State.Sampler); err != nil {
		return nil, err
	}
	tokens, err := l.promptTokens(req.State)
	if err != nil {
		return nil, err
	}
	if len(tokens) == 0 || len(tokens) >= l.maxSeqLen {
		return nil, fmt.Errorf("prompt of %d tokens does not fit %d positions", len(tokens), l.maxSeqLen)
	}
	seq, matched, err := l.acquireForPrompt(tokens, l.dev.prefixCache())
	if err != nil {
		return nil, err
	}
	queuedAt := req.State.SubmittedAt
	if queuedAt.IsZero() {
		queuedAt = time.Now()
	}
	split := 0
	if l.splits != nil {
		split = l.splits[promptKey(req.State)]
	}
	return &servePrompt{ctx: req.Context, seq: seq, state: req.State, tokens: tokens, slotMatched: matched, queuedAt: queuedAt, split: split}, nil
}

// drain runs prefill-only steps while prompts are pending and no sequence
// is decoding. Once one is, its decode steps take the rest. Its steps run
// with the loop's work context, so only stop ends one early. Releasing stepMu
// between steps lets concurrent decode steps or settings updates interleave at
// chunk boundaries when bounded-chunk prefill is active.
func (l *serveLoop) drain() {
	for l.drainStep() {
	}
}

func (l *serveLoop) drainStep() bool {
	l.stepMu.Lock()
	defer l.stepMu.Unlock()
	l.mu.Lock()
	idle := len(l.pending) > 0 && l.live == 0
	l.mu.Unlock()
	if !idle {
		return false
	}
	var schedGap time.Duration
	enter := time.Now()
	timed := l.dev.timed()
	if timed && !l.lastStepEnd.IsZero() {
		schedGap = enter.Sub(l.lastStepEnd)
	}
	_, rec, _ := l.runLocked(l.work, nil, nil, enter, schedGap)
	if rec != nil {
		l.dev.logStep(rec)
	}
	if timed {
		l.lastStepEnd = time.Now()
	}
	return true
}

// runLocked runs one step: the decode rows, then as many pending prompt rows
// as fit. It reports the prompts the step finishes and returns the next
// token of each decode row. decodeStates holds the state of each decode
// row; a state whose Trace is a *requestTrace traces the step. The caller
// holds stepMu.
func (l *serveLoop) runLocked(ctx context.Context, decode []serveRow, decodeStates []*continuousbatch.State, enter time.Time, schedGap time.Duration) ([]int32, *serveStepRecord, error) {
	return l.runRowsLocked(ctx, decode, decodeStates, enter, schedGap, l.prefillWorker == nil)
}

// runRowsLocked is runLocked, taking prompt rows only if prefill is set.
// When the step policy asks for the prompt rows to run as a separate
// prefill step, that step runs first, and the decode step takes none.
func (l *serveLoop) runRowsLocked(ctx context.Context, decode []serveRow, decodeStates []*continuousbatch.State, enter time.Time, schedGap time.Duration, prefill bool) ([]int32, *serveStepRecord, error) {
	snapshot := l.dev.begin(ctx, len(decode))
	l.snapshot = snapshot
	if !prefill {
		limit, reason := servePromptRowLimit(snapshot, len(decode))
		return l.stepLocked(ctx, decode, decodeStates, enter, schedGap, snapshot, false, limit, reason)
	}
	limit, reason, separate := l.planPrompts(snapshot, decode)
	if separate && len(decode) > 0 {
		_, rec, err := l.stepLocked(ctx, nil, nil, enter, schedGap, snapshot, true, limit, reason)
		if rec != nil {
			l.dev.logStep(rec)
		}
		if err != nil {
			return nil, nil, err
		}
		return l.stepLocked(ctx, decode, decodeStates, time.Time{}, 0, snapshot, false, 0, reason)
	}
	return l.stepLocked(ctx, decode, decodeStates, enter, schedGap, snapshot, true, limit, reason)
}

// planPrompts returns how many prompt rows the next step may take beside
// decode, why, and whether they run as a separate prefill step. With no
// step policy set, the settings' admission rule decides.
func (l *serveLoop) planPrompts(snapshot *servesettings.Snapshot, decode []serveRow) (limit int, reason string, separate bool) {
	limit, reason = servePromptRowLimit(snapshot, len(decode))
	chunk := effectivePrefillChunk(l.prefillChunk)
	if _, p := l.policy.Policy(); p == nil {
		limit, reason = applyPrefillChunkLimit(limit, reason, chunk, len(decode))
		return limit, reason, false
	}
	contextTokens := 0
	for _, r := range decode {
		contextTokens += r.pos + 1
	}
	if len(decode) > 0 {
		contextTokens /= len(decode)
	}
	l.mu.Lock()
	pendingRows := 0
	for _, p := range l.pending {
		pendingRows += len(p.tokens) - p.next
	}
	l.mu.Unlock()
	if pendingRows == 0 {
		limit, reason = applyPrefillChunkLimit(limit, reason, chunk, len(decode))
		return limit, reason, false
	}
	plan, name, err := l.policy.Plan(len(decode), contextTokens, pendingRows)
	switch {
	case name == "":
		limit, reason = applyPrefillChunkLimit(limit, reason, chunk, len(decode))
		return limit, reason, false
	case err != nil:
		limit, reason = applyPrefillChunkLimit(limit, "policy_error", chunk, len(decode))
		return limit, reason, false
	}
	if len(decode) == 0 && plan.PromptRows < 1 {
		// With nothing decoding, a step without prompt rows runs no row
		// at all, and drain would repeat it forever holding stepMu. A
		// policy cannot stall an idle engine: the settings' rule decides.
		return limit, name + ":idle", false
	}
	limit = plan.PromptRows
	if len(decode) > 0 && !plan.Separate {
		limit = min(limit, serveMixedRows-len(decode))
	}
	limit, reason = applyPrefillChunkLimit(max(0, limit), name+":"+plan.Reason, chunk, len(decode))
	return limit, reason, plan.Separate
}

// stepLocked packs and runs one step: the decode rows, then, if prefill
// is set, up to promptLimit pending prompt rows.
func (l *serveLoop) stepLocked(ctx context.Context, decode []serveRow, decodeStates []*continuousbatch.State, enter time.Time, schedGap time.Duration, snapshot *servesettings.Snapshot, prefill bool, promptLimit int, reason string) ([]int32, *serveStepRecord, error) {
	rows := decode
	plan := newServeStepTrace(len(decode), stateTraces(decodeStates))
	outputs := make([]int, len(decode), serveOutputRows)
	for i := range outputs {
		outputs[i] = i
	}
	type part struct {
		p          *servePrompt
		startPos   int
		rows       int
		firstChunk bool
		last       bool
	}
	var (
		parts            []part
		pendingBefore    int
		pendingRowsAfter int
		ttftStart        time.Time
	)
	timed := l.dev.timed()
	promptLimit = l.dev.promptRows(promptLimit)
	limit := len(decode) + promptLimit
	if len(decode) == 0 {
		limit = promptLimit
	}
	stepID := l.stepIDs.Add(1)
	l.mu.Lock()
	var canceled []*servePrompt
	if prefill {
		canceled = l.takeCanceledLocked()
	}
	pendingBefore = len(l.pending)
	for _, p := range l.pending {
		if !prefill {
			break
		}
		room := limit - len(rows)
		if room <= 0 || len(outputs) == cap(outputs) {
			break
		}
		firstChunk := !p.prefixChecked
		if firstChunk {
			p.prepareGen = snapshot.Generation
			l.dev.preparePromptLocked(p, snapshot.Prefill.PrefixCache)
		}
		startPos := p.next
		k := chunkRows(p, room)
		tr, _ := p.state.Trace.(*requestTrace)
		plan.addPrompt(tr, len(rows), k)
		for j := range k {
			rows = append(rows, serveRow{token: p.tokens[p.next+j], slot: p.seq.slot, pos: p.next + j, seq: p.seq.gen, prompt: true})
		}
		p.next += k
		last := p.next == len(p.tokens)
		if last {
			if !p.state.SubmittedAt.IsZero() && (ttftStart.IsZero() || p.state.SubmittedAt.Before(ttftStart)) {
				ttftStart = p.state.SubmittedAt
			}
			outputs = append(outputs, len(rows)-1)
		}
		if firstChunk {
			p.admissionStepID = stepID
		}
		if last {
			p.firstTokenStepID = stepID
		}
		parts = append(parts, part{p: p, startPos: startPos, rows: k, firstChunk: firstChunk, last: last})
	}
	l.mu.Unlock()
	l.finishCanceled(canceled, snapshot)
	if len(rows) == 0 {
		return nil, nil, nil
	}
	stepStart := time.Now()
	for _, pt := range parts {
		if pt.firstChunk && pt.p.state != nil {
			phaseOf(pt.p.state.Trace).prefillStep(stepStart)
		}
		l.dev.queuePrefixStores(pt.p, snapshot.Prefill.PrefixCache)
	}
	wave, hasWave := continuousbatch.WaveFromContext(ctx)
	if !hasWave || wave.ID == 0 {
		wave.ID = l.waveSeq.Add(1)
		wave.StartedAt = time.Now()
	}
	for _, pt := range parts {
		if pt.p != nil && pt.p.state != nil && pt.p.state.ID != "" {
			wave.RequestIDs = append(wave.RequestIDs, pt.p.state.ID)
		}
	}
	if wave.Phase == "" {
		switch {
		case len(decode) > 0 && len(parts) > 0:
			wave.Phase = "mixed"
		case len(decode) > 0:
			wave.Phase = "decode"
		default:
			wave.Phase = "prefill"
		}
	}
	ctx = continuousbatch.WithWave(ctx, wave)
	var prePack time.Duration
	if timed && !enter.IsZero() {
		prePack = time.Since(enter)
	}
	plan.outputs = outputs
	label := stepLabel{id: stepID, decodeRows: len(decode), promptRows: len(rows) - len(decode), phase: "mixed", ttftStart: ttftStart}
	if len(decode) > 0 {
		label.itlStart = l.itlStart
	}
	if len(decode) == 0 {
		label.phase = "prefill"
	} else if len(rows) == len(decode) {
		label.phase = "decode"
	}
	l.dev.label(label)
	if snapshot.Scheduler.AdmissionLog {
		writeServeAdmissionLog(struct {
			StepID             uint64 `json:"step_id"`
			SettingsGeneration uint64 `json:"settings_generation"`
			Reason             string `json:"reason"`
			PromptLimit        int    `json:"prompt_limit"`
		}{stepID, snapshot.Generation, reason, promptLimit})
	}
	var finished []*continuousbatch.State
	for _, pt := range parts {
		if pt.last {
			finished = append(finished, pt.p.state)
		}
	}
	next, err := l.dev.run(ctx, rows, outputs, stepSamplers(decodeStates, finished), plan)
	lps := stepLogprobs(l.dev)
	l.decodeLogprobs = lps
	l.mu.Lock()
	if err != nil {
		for _, r := range decode {
			l.slotKV.invalidateSlot(r.slot)
		}
	}
	j := len(decode)
	var done []*servePrompt
	for _, pt := range parts {
		switch {
		case err != nil:
			l.slotKV.invalidateSlot(pt.p.seq.slot)
		case pt.last:
			pt.p.first = next[j]
			pt.p.firstLogprob = logprobAt(lps, j)
			j++
			if snapshot.Prefill.PrefixCache && snapshot.Generation == pt.p.prepareGen && !pt.p.usedZeroCopyPrefix {
				l.slotKV.commitPrompt(pt.p.seq.slot, pt.p.tokens)
			} else {
				l.slotKV.invalidateSlot(pt.p.seq.slot)
			}
		default:
			continue
		}
		done = append(done, pt.p)
	}
	// Finished prompts lead the queue, in the order they were taken.
	if len(done) > 0 {
		clear(l.pending[:len(done)])
		if len(done) == len(l.pending) {
			l.pending = l.pending[:0]
		} else {
			l.pending = l.pending[len(done):]
		}
	}
	if timed {
		for _, rem := range l.pending {
			pendingRowsAfter += len(rem.tokens) - rem.next
		}
	}
	l.mu.Unlock()
	var detokDur time.Duration
	for _, p := range done {
		detokDur += l.finishPrompt(p, snapshot, err)
	}
	if err != nil {
		return nil, nil, err
	}
	l.dev.noteHost(len(decode), prePack, detokDur, schedGap)
	ex, warm := l.dev.exec()
	if ex == nil {
		return next[:len(decode)], nil, nil
	}
	us := func(d time.Duration) float64 { return float64(max(0, d).Nanoseconds()) / 1e3 }
	rec := &serveStepRecord{
		StepID:                    stepID,
		SettingsGeneration:        snapshot.Generation,
		ActivationGeneration:      snapshot.ActivationGeneration,
		WarmDurationMS:            snapshot.WarmDurationMS,
		AdmissionReason:           reason,
		PromptLimit:               promptLimit,
		WarmGraphCount:            warm.GraphCount,
		WarmGraphDurationMS:       warm.DurationMS,
		WarmGraphDeviceBytesDelta: warm.DeviceBytesDelta,
		WallStartUnixNs:           ex.wallStart.UnixNano(),
		WallEndUnixNs:             ex.wallEnd.UnixNano(),
		WallMs:                    float64(ex.wallEnd.Sub(ex.wallStart).Nanoseconds()) / 1e6,
		GPUMs:                     ex.gpuMs,
		DecodeRows:                len(decode),
		PromptRows:                len(rows) - len(decode),
		PaddedRows:                ex.shape.rows,
		OutputRows:                ex.shape.outputs,
		SingleRows:                ex.shape.singles,
		HasTiles:                  ex.shape.tiles,
		PendingPrompts:            pendingBefore,
		PendingRowsAfter:          pendingRowsAfter,
		GraphOrEager:              ex.graphOrEager,
		LaunchCount:               ex.launchCount,
		HostPhases: serveStepHostPhases{
			SchedulerUs:    us(schedGap),
			PackUs:         us(ex.ht.pack + prePack),
			GraphCaptureUs: us(ex.ht.capture),
			H2DUs:          us(ex.ht.h2d),
			LaunchUs:       us(ex.ht.launch),
			SyncWaitUs:     us(ex.ht.syncWait),
			D2HUs:          us(ex.ht.d2h),
			DetokUs:        us(detokDur),
		},
	}
	if len(decodeStates) > 0 {
		rec.DecodeReqIDs = make([]string, 0, len(decodeStates))
		for _, st := range decodeStates {
			if st != nil {
				rec.DecodeReqIDs = append(rec.DecodeReqIDs, st.ID)
			}
		}
	}
	if len(parts) > 0 {
		rec.PromptIDs = make([]string, 0, len(parts))
		rec.PromptParts = make([]serveStepPromptPart, 0, len(parts))
		for _, pt := range parts {
			reqID := ""
			if pt.p.state != nil {
				reqID = pt.p.state.ID
			}
			rec.PromptIDs = append(rec.PromptIDs, reqID)
			// A first chunk starts where preparePromptLocked left p.next:
			// after the tokens the prefix cache matched.
			part := newServeStepPromptPart(reqID, len(pt.p.tokens), pt.startPos, pt.rows, pt.firstChunk, pt.last, pt.p.queuedAt, ex.wallStart)
			slot := pt.p.seq.slot
			part.Slot = &slot
			rec.PromptParts = append(rec.PromptParts, part)
		}
	}
	for _, p := range done {
		reqID := ""
		if p.state != nil {
			reqID = p.state.ID
		}
		rec.EmittedTokens = append(rec.EmittedTokens, serveStepEmittedToken{
			ReqID:           reqID,
			TokenIdx:        0,
			TokenID:         p.first,
			AdmissionStepID: p.admissionStepID,
		})
	}
	return next[:len(decode)], rec, nil
}

func (l *serveLoop) DecodeBatch(ctx context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	enter := time.Now()
	results := make([]continuousbatch.Result, len(states))
	if ctx == nil {
		return batchError(results, errors.New("cuda decode: nil context"))
	}
	if err := ctx.Err(); err != nil {
		return batchError(results, err)
	}
	var rows []serveRow
	var owners []int
	var decodeStates []*continuousbatch.State
	for i, state := range states {
		seq, ok := state.KV.(serveSequence)
		switch {
		case !ok || !l.holds(seq):
			results[i].Err = errors.New("cuda decode: invalid cache state")
		case state.Position >= l.maxSeqLen && serveMutant == "overflow":
			// The planted overflow mutant: the row lands in the next
			// slot's rows; see serve_mutant.go.
			owners = append(owners, i)
			rows = append(rows, serveRow{token: state.Current, slot: (seq.slot + 1) % len(l.gen), pos: state.Position - l.maxSeqLen, seq: seq.gen})
			decodeStates = append(decodeStates, state)
		case state.Position >= l.maxSeqLen:
			results[i].Err = errors.New("cuda decode: sequence exceeds cache capacity")
		case len(rows) == serveDecodeRows:
			results[i].Err = fmt.Errorf("cuda decode: more than %d sequences", serveDecodeRows)
		default:
			owners = append(owners, i)
			rows = append(rows, serveRow{token: state.Current, slot: seq.slot, pos: state.Position, seq: seq.gen})
			decodeStates = append(decodeStates, state)
		}
	}
	if len(rows) == 0 {
		return results
	}
	wave, hasWave := continuousbatch.WaveFromContext(ctx)
	if !hasWave || wave.ID == 0 {
		wave.ID = l.waveSeq.Add(1)
		wave.Phase = "decode"
		wave.StartedAt = time.Now()
	}
	if len(wave.RequestIDs) == 0 {
		for _, idx := range owners {
			if st := states[idx]; st != nil && st.ID != "" {
				wave.RequestIDs = append(wave.RequestIDs, st.ID)
			}
		}
	}
	ctx = continuousbatch.WithWave(ctx, wave)
	boundary, inside := ctx.Value(serveSettingsStepKey{}).(serveSettingsStep)
	owned := inside && boundary.loop == l
	if !owned {
		l.stepMu.Lock()
	}
	l.mu.Lock()
	closed := l.closed
	l.mu.Unlock()
	if closed {
		if !owned {
			l.stepMu.Unlock()
		}
		return batchError(results, errors.New("cuda decode: serving backend closed"))
	}
	timed := l.dev.timed()
	l.itlStart = time.Time{}
	for _, i := range owners {
		at := states[i].LastTokenAt
		if !at.IsZero() && (l.itlStart.IsZero() || at.Before(l.itlStart)) {
			l.itlStart = at
		}
	}
	l.dev.label(stepLabel{itlStart: l.itlStart})
	var schedGap time.Duration
	if timed && !l.lastStepEnd.IsZero() {
		schedGap = enter.Sub(l.lastStepEnd)
	}
	if len(owners) >= 1 && l.dev.speculate(ctx, decodeStates, results, owners, enter, schedGap) {
		if !owned {
			l.stepMu.Unlock()
		}
		return results
	}
	next, rec, err := l.runLocked(ctx, rows, decodeStates, enter, schedGap)
	if err != nil {
		if !owned {
			l.stepMu.Unlock()
		}
		for _, i := range owners {
			results[i].Err = fmt.Errorf("cuda decode: %w", err)
		}
		return results
	}
	if serveMutant == "loaddep" || serveMutant == "flip" {
		mutateTokens(next, rows)
	}
	var detokDur time.Duration
	for j, i := range owners {
		var text string
		var derr error
		if l.syncDetok {
			t0 := time.Now()
			text, derr = l.Detokenize(next[j])
			detokDur += time.Since(t0)
		}
		tok := continuousbatch.Token{ID: next[j], Text: text, LogProb: logprobAt(l.decodeLogprobs, j)}
		tok.SettingsGeneration = l.snapshot.Generation
		tok.StepID = l.stepIDs.Load()
		seq, _ := states[i].KV.(serveSequence)
		tok.AdmissionStepID = seq.admissionStepID
		if rec != nil {
			tok.StepID = rec.StepID
			rec.EmittedTokens = append(rec.EmittedTokens, serveStepEmittedToken{
				ReqID:           states[i].ID,
				TokenIdx:        states[i].Generated,
				TokenID:         next[j],
				AdmissionStepID: seq.admissionStepID,
			})
		}
		results[i] = continuousbatch.Result{Token: tok, Done: l.eos(next[j]), Err: derr}
		if seq.spec != nil && derr == nil {
			seq.spec.feed([]int32{next[j]})
		}
	}
	if detokDur > 0 {
		l.dev.noteHost(-1, 0, detokDur, -1)
	}
	if rec != nil {
		rec.HostPhases.DetokUs += float64(detokDur.Nanoseconds()) / 1e3
		l.dev.logStep(rec)
	}
	if timed {
		l.lastStepEnd = time.Now()
	}
	if !owned {
		l.stepMu.Unlock()
	}
	return results
}

// Release frees the sequence's slot. When the last decoding sequence goes,
// no decode step will take the pending prompts, so they run on their own.
func (l *serveLoop) Release(state *continuousbatch.State) {
	if state == nil {
		return
	}
	seq, ok := state.KV.(serveSequence)
	state.KV = nil
	if !ok || !l.release(seq) {
		return
	}
	l.mu.Lock()
	l.live--
	orphaned := l.live == 0 && len(l.pending) > 0
	l.mu.Unlock()
	if orphaned && l.prefillWorker == nil {
		go l.drain()
	}
}
