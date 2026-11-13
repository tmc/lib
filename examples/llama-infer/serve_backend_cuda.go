//go:build linux && !tpu

package main

import (
	"context"
	"errors"
	"fmt"
	"os"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
)

// serveBackend runs the continuous scheduler on the bfloat16 serving step.
// Each sequence holds one KV slot from prefill until release.
//
// Prompts are prefilled inside decode steps: a prompt that arrives while
// sequences are decoding waits for the next decode step, which carries as
// many of its rows as fit beside the decode rows, and the steps after carry
// the rest. Sharing the step shares its weight reads, which bound a decode
// step's time, so a prefill costs the decoding sequences little. With no
// sequence decoding, the prefill runs its own steps. Each prompt is
// reported as soon as its last row has run.
//
// With serve.green_decode_sms set, decode steps carry only decode rows and
// run on a decode green context, and prompts run in prefill-only steps on
// a prefill green context at the same time; see serveGreen.
type serveBackend struct {
	engine    *ModelEngine
	cfg       Config
	step      *serveStep
	syncDetok bool
	// green, when serve.green_decode_sms is set, runs prefill steps on
	// their own green context beside the decode steps on step's.
	green *serveGreen
	// desc, when set, plans every step as a descriptor; see runStep.
	desc *serveDescPlanner

	// stepMu is held while a step runs.
	stepMu      sync.Mutex
	lastStepEnd time.Time

	mu       sync.Mutex
	free     []int
	gen      []uint64 // generation of the sequence holding each slot; 0 if free
	slotKV   *serveSlotKV
	next     uint64
	live     int // prefilled sequences not yet released
	pending  []*servePrompt
	closed   bool
	waveSeq  atomic.Uint64
	settings *servesettings.Manager
	stepIDs  atomic.Uint64 // the last step ID assigned

	// autotuneStop, if set, cancels the background autotune round and
	// waits for it; see startAutotune.
	autotuneStop func()
	// regime, if set, watches the request load; see startRegimeWatch.
	regime *serveRegimeWatcher
}

// serveSequence is the scheduler state of a sequence on serveBackend.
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
	ctx              context.Context
	seq              serveSequence
	state            *continuousbatch.State
	tokens           []int32
	next             int   // first position not yet computed
	first            int32 // the token after the prompt, once done
	slotMatched      int
	prepareGen       uint64
	prefixChecked    bool
	queuedAt         time.Time
	admissionStepID  uint64
	firstTokenStepID uint64
	report           func(continuousbatch.Result)
}

func newServeBackend(engine *ModelEngine, cfg Config, slots int) (*serveBackend, error) {
	snapshot := defaultServeSettingsSnapshot()
	if cfg.Settings != nil {
		snapshot = cfg.Settings.Snapshot()
	} else if cfg.ServeStepLogPath != "" {
		bootstrap := *snapshot
		bootstrap.Tracing.StepLogPath = cfg.ServeStepLogPath
		snapshot = &bootstrap
	}
	t, err := effectiveServeTracingSettings(snapshot)
	if err != nil {
		return nil, err
	}
	opts := cfg.FlightRecorder.withDefaults()
	if cfg.Settings != nil {
		var err error
		opts, err = flightOptionsFromSettings(snapshot, opts)
		if err != nil {
			return nil, err
		}
	}
	flight := opts.Dir != ""
	if flight {
		if err := opts.validate(); err != nil {
			return nil, err
		}
	}
	if engine.weights.fp8 && snapshot.Model.WeightDType != "fp8" {
		return nil, fmt.Errorf("serve.weight_dtype bf16 contradicts prequantized fp8 weights")
	}
	if mapped := engine.weights.mapped != nil; mapped != snapshot.Model.MMapWeights {
		return nil, fmt.Errorf("model.mmap_weights=%t contradicts an engine whose weights are mapped=%t", snapshot.Model.MMapWeights, mapped)
	}
	traced := cfg.TraceRequests.Enabled || t.RequestsEnabled || flight
	var step *serveStep
	if snapshot.Model.TensorParallel == 2 {
		step, err = newServeTPStepWithSettingsIKET(engine.dev, engine.memory, engine.weights, engine.mCfg, slots, snapshot, traced)
	} else {
		step, err = newServeStepWithSettingsIKET(engine.dev, engine.memory, engine.weights, engine.mCfg, slots, snapshot, traced)
	}

	if err != nil {
		return nil, err
	}
	green, err := openServeGreen(engine.dev, engine.memory, step, snapshot)
	if err != nil {
		return nil, err
	}
	if traced && step.iket == nil {
		ring := cfg.TraceRequests.withDefaults().Ring
		if flight {
			ring = opts.Ring
		}
		if err := step.enableRequestTrace(ring); err != nil {
			return nil, errors.Join(err, closeServeStep(green, step))
		}
	}
	if flight {
		if err := step.enableFlightRecorder(slots, opts); err != nil {
			return nil, errors.Join(err, closeServeStep(green, step))
		}
	}
	if flight && opts.Reproducers {
		hash, err := serveModelHash(cfg.ModelPath, engine.mCfg)
		if err == nil {
			err = step.enableReproducers(opts.Dir, opts.ReproducerKV, hash, opts.StepThreshold, opts.PerMinute, func(err error) { fmt.Fprintln(os.Stderr, "serve reproducers:", err) })
		}
		if err != nil {
			return nil, errors.Join(err, closeServeStep(green, step))
		}
	}
	if t.StepLogPath != "" {
		if err := step.setStepLog(t.StepLogPath); err != nil {
			_ = closeServeStep(green, step)
			return nil, err
		}
	}
	if t.Telemetry {
		bus, busErr := engine.dev.Raw().PCIBusId()
		step.telemetry = openGPUMonitor(bus, busErr, os.Stderr)
		step.telemetry.reportUnavailable()
	}
	b := &serveBackend{engine: engine, cfg: cudaServingConfig(engine, cfg), step: step, green: green, gen: make([]uint64, slots), slotKV: newServeSlotKV(slots), syncDetok: snapshot.Prefill.SyncDetokenize}
	if green != nil {
		b.startGreen()
	}
	for i := slots - 1; i >= 0; i-- {
		b.free = append(b.free, i)
	}
	if err := b.initDescriptors(serveDescriptorOptionsFromFlags(), cfg.ModelPath); err != nil {
		_ = closeServeStep(green, step)
		return nil, err
	}
	if err := b.startRegimeWatch(snapshot.Compiler); err != nil {
		_ = b.desc.close()
		_ = step.close()
		return nil, err
	}
	b.startAutotune(snapshot.Compiler)
	return b, nil
}

// Detokenize decodes a single token ID for off-critical-path detokenization
// in continuousbatch.Scheduler.
func (b *serveBackend) Detokenize(id int32) (string, error) {
	if b.engine == nil || b.engine.tokenizer == nil {
		return "", nil
	}
	return b.engine.tokenizer.Decode([]int32{id})
}

func (b *serveBackend) AsyncDetokenize() bool { return !b.syncDetok }

// samples reports whether the serve step draws sampled requests' tokens
// on the device: it does unless steps run as descriptors, which carry no
// sampling parameters. Tensor-parallel steps sample full-vocabulary logits
// on rank 0 with the same request parameters as single-rank steps.
func (b *serveBackend) samples() bool { return b.desc == nil }

// tracesRequests reports whether the steps trace the requests that ask.
func (b *serveBackend) tracesRequests() bool { return b.step.reqTrace != nil }

func (b *serveBackend) acquire() (serveSequence, error) {
	seq, _, err := b.acquireForPrompt(nil, false)
	return seq, err
}

func (b *serveBackend) acquireForPrompt(tokens []int32, prefixCacheEnabled bool) (serveSequence, int, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.closed {
		return serveSequence{}, 0, errors.New("backend closed")
	}
	if len(b.free) == 0 {
		return serveSequence{}, 0, errors.New("no free KV slot")
	}
	idx, matched := b.slotKV.selectFreeSlot(b.free, tokens, prefixCacheEnabled)
	slot := b.free[idx]
	b.free = append(b.free[:idx], b.free[idx+1:]...)
	b.next++
	b.gen[slot] = b.next
	b.slotKV.onAcquire(slot, matched)
	return serveSequence{slot: slot, gen: b.next}, matched, nil
}

// release frees seq's slot. It reports whether seq held it.
func (b *serveBackend) release(seq serveSequence) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	if b.gen[seq.slot] != seq.gen {
		return false
	}
	b.gen[seq.slot] = 0
	b.free = append(b.free, seq.slot)
	return true
}

func (b *serveBackend) holds(seq serveSequence) bool {
	b.mu.Lock()
	defer b.mu.Unlock()
	return seq.gen != 0 && b.gen[seq.slot] == seq.gen
}

func (b *serveBackend) Prefill(ctx context.Context, state *continuousbatch.State) (continuousbatch.Token, error) {
	r := b.PrefillBatch([]continuousbatch.PrefillRequest{{Context: ctx, State: state}})
	return r[0].Token, r[0].Err
}

// PrefillBatch prefills requests and waits for all of them.
func (b *serveBackend) PrefillBatch(requests []continuousbatch.PrefillRequest) []continuousbatch.Result {
	results := make([]continuousbatch.Result, len(requests))
	var wg sync.WaitGroup
	wg.Add(len(requests))
	b.StartPrefill(requests, func(i int, r continuousbatch.Result) {
		if r.Err == nil && r.Token.Text == "" {
			r.Token.Text, r.Err = b.Detokenize(r.Token.ID)
		}
		results[i] = r
		wg.Done()
	})
	wg.Wait()
	return results
}

// StartPrefill queues requests behind the pending prompts. The next decode
// step takes their rows; with no sequence decoding, prefill-only steps do.
func (b *serveBackend) StartPrefill(requests []continuousbatch.PrefillRequest, report func(int, continuousbatch.Result)) {
	prompts := make([]*servePrompt, 0, len(requests))
	for i, req := range requests {
		p, err := b.newPrompt(req)
		if err != nil {
			report(i, continuousbatch.Result{Err: fmt.Errorf("cuda prefill: %w", err)})
			continue
		}
		p.report = func(r continuousbatch.Result) { report(i, r) }
		prompts = append(prompts, p)
	}
	b.mu.Lock()
	b.pending = append(b.pending, prompts...)
	idle := b.live == 0 && len(prompts) > 0
	b.mu.Unlock()
	switch {
	case b.green != nil && len(prompts) > 0:
		b.green.worker.kick()
	case idle:
		go b.drain()
	}
}

// finishPrompt reports a prompt whose last row has run, or whose step
// failed with err.
func (b *serveBackend) finishPrompt(p *servePrompt, snapshot *servesettings.Snapshot, err error) time.Duration {
	if err != nil {
		b.invalidateSlotKV(p.seq.slot)
		b.release(p.seq)
		p.report(continuousbatch.Result{Err: fmt.Errorf("cuda prefill: %w", err)})
		return 0
	}
	var text string
	var detokDur time.Duration
	if b.syncDetok {
		t0 := time.Now()
		text, err = b.engine.tokenizer.Decode([]int32{p.first})
		detokDur = time.Since(t0)
		if err != nil {
			b.invalidateSlotKV(p.seq.slot)
			b.release(p.seq)
			p.report(continuousbatch.Result{Err: fmt.Errorf("cuda prefill: decode token: %w", err)})
			return detokDur
		}
	}
	b.mu.Lock()
	b.live++
	b.mu.Unlock()
	p.seq.admissionStepID = p.admissionStepID
	if snapshot.Model.SpecNgram > 0 {
		p.seq.spec = newServeSpecHistory(p.tokens, p.first)
	}
	p.state.KV = p.seq
	p.state.Position = len(p.tokens)
	tok := continuousbatch.Token{ID: p.first, Text: text}
	tok.StepID = p.firstTokenStepID
	tok.AdmissionStepID = p.admissionStepID
	tok.SettingsGeneration = snapshot.Generation
	p.report(continuousbatch.Result{Token: tok, Done: b.cfg.IsEOS(p.first)})
	return detokDur
}

// takeCanceledLocked removes from the pending queue the prompts whose
// request context is done and returns them. A step calls it at its
// boundary, before taking prompt rows, so a cancelled prompt is given no
// rows after the step in which its request was cancelled, as a cancelled
// decode sequence is left out of the next decode step. The caller holds
// b.mu and passes the prompts to finishCanceled once it has released it.
func (b *serveBackend) takeCanceledLocked() []*servePrompt {
	var canceled []*servePrompt
	live := b.pending[:0]
	for _, p := range b.pending {
		if p.ctx != nil && p.ctx.Err() != nil {
			canceled = append(canceled, p)
			continue
		}
		live = append(live, p)
	}
	clear(b.pending[len(live):])
	b.pending = live
	return canceled
}

// finishCanceled reports each prompt takeCanceledLocked removed with its
// request's context error. It frees the slot as a failed prompt's is
// freed: the partly written KV rows are no prefix a later prompt may
// reuse, so the slot's KV is invalidated before release returns it.
func (b *serveBackend) finishCanceled(canceled []*servePrompt, snapshot *servesettings.Snapshot) {
	for _, p := range canceled {
		b.finishPrompt(p, snapshot, p.ctx.Err())
	}
}

func (b *serveBackend) newPrompt(req continuousbatch.PrefillRequest) (*servePrompt, error) {
	if err := cudaContextErr(req.Context, "cuda prefill"); err != nil {
		return nil, err
	}
	if err := validateServeSampler(req.State.Sampler); err != nil {
		return nil, err
	}
	tokens, err := prefillTokens(b.cfg, b.engine.tokenizer, req.State)
	if err != nil {
		return nil, err
	}
	if len(tokens) == 0 || len(tokens) >= b.step.cfg.MaxSeqLen {
		return nil, fmt.Errorf("prompt of %d tokens does not fit %d positions", len(tokens), b.step.cfg.MaxSeqLen)
	}
	seq, matched, err := b.acquireForPrompt(tokens, b.prefixCacheEnabled())
	if err != nil {
		return nil, err
	}
	queuedAt := req.State.SubmittedAt
	if queuedAt.IsZero() {
		queuedAt = time.Now()
	}
	return &servePrompt{ctx: req.Context, seq: seq, state: req.State, tokens: tokens, slotMatched: matched, queuedAt: queuedAt}, nil
}

// drain runs prefill-only steps while prompts are pending and no sequence
// is decoding. Once one is, its decode steps take the rest.
func (b *serveBackend) drain() {
	b.stepMu.Lock()
	defer b.stepMu.Unlock()
	for {
		b.mu.Lock()
		idle := len(b.pending) > 0 && b.live == 0
		b.mu.Unlock()
		if !idle {
			return
		}
		var schedGap time.Duration
		enter := time.Now()
		if (b.step.hostTiming || b.step.stepLog != nil) && !b.lastStepEnd.IsZero() {
			schedGap = enter.Sub(b.lastStepEnd)
		}
		_, rec, _ := b.runLocked(context.Background(), nil, nil, enter, schedGap)
		if rec != nil {
			b.step.stepLog.finishStep(rec)
		}
		if b.step.hostTiming || b.step.stepLog != nil {
			b.lastStepEnd = time.Now()
		}
	}
}

// runLocked runs one step: the decode rows, then as many pending prompt rows
// as fit. It reports the prompts the step finishes and returns the next
// token of each decode row. decodeStates holds the state of each decode
// row; a state whose Trace is a *requestTrace traces the step. The caller
// holds stepMu.
func (b *serveBackend) runLocked(ctx context.Context, decode []serveRow, decodeStates []*continuousbatch.State, enter time.Time, schedGap time.Duration) ([]int32, *serveStepRecord, error) {
	return b.runRowsLocked(ctx, decode, decodeStates, enter, schedGap, b.green == nil)
}

func (b *serveBackend) runRowsLocked(ctx context.Context, decode []serveRow, decodeStates []*continuousbatch.State, enter time.Time, schedGap time.Duration, prefill bool) ([]int32, *serveStepRecord, error) {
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
		stepID           uint64
		pendingBefore    int
		pendingRowsAfter int
	)
	snapshot := b.stepSnapshot(ctx)
	if snapshot == nil {
		snapshot = b.step.runtimeSnapshot
	}
	b.step.runtimeSnapshot = snapshot
	b.step.hostTiming = snapshot.Tracing.HostTiming
	b.step.traceTTFTStart = time.Time{}
	if len(decode) == 0 {
		b.step.traceITLStart = time.Time{}
	}
	logging := b.step.stepLog != nil
	promptLimit, reason := servePromptRowLimit(snapshot, len(decode))
	promptLimit = b.step.faults.promptRows(promptLimit)
	limit := len(decode) + promptLimit
	if len(decode) == 0 {
		limit = promptLimit
	}
	stepID = b.stepIDs.Add(1)
	b.step.traceStepID = stepID
	b.mu.Lock()
	var canceled []*servePrompt
	if prefill {
		canceled = b.takeCanceledLocked()
	}
	pendingBefore = len(b.pending)
	for _, p := range b.pending {
		if !prefill {
			break
		}
		room := limit - len(rows)
		if room == 0 || len(outputs) == cap(outputs) {
			break
		}
		firstChunk := !p.prefixChecked
		if firstChunk {
			p.prepareGen = snapshot.Generation
			b.preparePromptPrefixLocked(p, snapshot.Prefill.PrefixCache)
		}
		startPos := p.next
		k := min(room, len(p.tokens)-p.next)
		tr, _ := p.state.Trace.(*requestTrace)
		plan.addPrompt(tr, len(rows), k)
		for j := range k {
			rows = append(rows, serveRow{token: p.tokens[p.next+j], slot: p.seq.slot, pos: p.next + j, seq: p.seq.gen, prompt: true})
		}
		p.next += k
		last := p.next == len(p.tokens)
		if last {
			if !p.state.SubmittedAt.IsZero() && (b.step.traceTTFTStart.IsZero() || p.state.SubmittedAt.Before(b.step.traceTTFTStart)) {
				b.step.traceTTFTStart = p.state.SubmittedAt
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
	b.mu.Unlock()
	b.finishCanceled(canceled, snapshot)
	if len(rows) == 0 {
		return nil, nil, nil
	}
	stepStart := time.Now()
	for _, pt := range parts {
		if pt.firstChunk && pt.p.state != nil {
			phaseOf(pt.p.state.Trace).prefillStep(stepStart)
		}
		b.queuePromptPrefixStores(pt.p, snapshot.Prefill.PrefixCache)
	}
	wave, hasWave := continuousbatch.WaveFromContext(ctx)
	if !hasWave || wave.ID == 0 {
		wave.ID = b.waveSeq.Add(1)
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
	if (b.step.hostTiming || logging) && !enter.IsZero() {
		prePack = time.Since(enter)
	}
	plan.outputs = outputs
	b.step.traceDecodeRows, b.step.tracePromptRows = len(decode), len(rows)-len(decode)
	b.step.tracePhase = "mixed"
	if len(decode) == 0 {
		b.step.tracePhase = "prefill"
	} else if len(rows) == len(decode) {
		b.step.tracePhase = "decode"
	}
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
	var next []int32
	var err error
	sample := stepSamplers(decodeStates, finished)
	switch err = checkSampledStep(sample, b.desc != nil); {
	case err != nil:
	case sample != nil:
		next, err = b.step.runSampled(ctx, rows, outputs, sample, plan)
	default:
		next, err = b.runStep(ctx, rows, outputs, plan)
	}
	if err != nil {
		b.step.abortPrefixStep()
	}
	b.mu.Lock()
	if err != nil {
		for _, r := range decode {
			b.slotKV.invalidateSlot(r.slot)
		}
	}
	j := len(decode)
	var done []*servePrompt
	for _, pt := range parts {
		switch {
		case err != nil:
			b.slotKV.invalidateSlot(pt.p.seq.slot)
		case pt.last:
			pt.p.first = next[j]
			j++
			if snapshot.Prefill.PrefixCache && snapshot.Generation == pt.p.prepareGen {
				b.slotKV.commitPrompt(pt.p.seq.slot, pt.p.tokens)
			} else {
				b.slotKV.invalidateSlot(pt.p.seq.slot)
			}
		default:
			continue
		}
		done = append(done, pt.p)
	}
	// Finished prompts lead the queue, in the order they were taken.
	b.pending = b.pending[len(done):]
	if logging {
		for _, rem := range b.pending {
			pendingRowsAfter += len(rem.tokens) - rem.next
		}
	}
	b.mu.Unlock()
	var detokDur time.Duration
	for _, p := range done {
		detokDur += b.finishPrompt(p, snapshot, err)
	}
	if err != nil {
		return nil, nil, err
	}
	if b.step.hostTiming {
		b.step.mu.Lock()
		if n := len(b.step.hostTimings); n > 0 {
			ht := &b.step.hostTimings[n-1]
			ht.decode = len(decode)
			ht.pack += prePack
			ht.detokenize += detokDur
			ht.scheduler = schedGap
		}
		b.step.mu.Unlock()
	}
	var rec *serveStepRecord
	if logging && b.step.lastExec != nil {
		ex := b.step.lastExec
		wallEnd := ex.wallEnd
		us := func(d time.Duration) float64 { return float64(max(0, d).Nanoseconds()) / 1e3 }
		rec = &serveStepRecord{
			StepID:                    stepID,
			SettingsGeneration:        snapshot.Generation,
			ActivationGeneration:      snapshot.ActivationGeneration,
			WarmDurationMS:            snapshot.WarmDurationMS,
			AdmissionReason:           reason,
			PromptLimit:               promptLimit,
			WarmGraphCount:            b.step.warmStats.GraphCount,
			WarmGraphDurationMS:       b.step.warmStats.DurationMS,
			WarmGraphDeviceBytesDelta: b.step.warmStats.DeviceBytesDelta,
			WallStartUnixNs:           ex.wallStart.UnixNano(),
			WallEndUnixNs:             wallEnd.UnixNano(),
			WallMs:                    float64(wallEnd.Sub(ex.wallStart).Nanoseconds()) / 1e6,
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
				// A first chunk starts where preparePromptPrefixLocked
				// left p.next: after the tokens the prefix cache matched.
				rec.PromptParts = append(rec.PromptParts, newServeStepPromptPart(
					reqID, len(pt.p.tokens), pt.startPos, pt.rows, pt.firstChunk, pt.last, pt.p.queuedAt, ex.wallStart))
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
	}
	return next[:len(decode)], rec, nil
}

func (b *serveBackend) DecodeBatch(ctx context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	enter := time.Now()
	results := make([]continuousbatch.Result, len(states))
	if err := cudaContextErr(ctx, "cuda decode"); err != nil {
		return batchError(results, err)
	}
	var rows []serveRow
	var owners []int
	var decodeStates []*continuousbatch.State
	for i, state := range states {
		seq, ok := state.KV.(serveSequence)
		switch {
		case !ok || !b.holds(seq):
			results[i].Err = errors.New("cuda decode: invalid cache state")
		case state.Position >= b.step.cfg.MaxSeqLen:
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
		wave.ID = b.waveSeq.Add(1)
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
	owned := inside && boundary.backend == b
	if !owned {
		b.stepMu.Lock()
	}
	b.mu.Lock()
	closed := b.closed
	b.mu.Unlock()
	if closed {
		if !owned {
			b.stepMu.Unlock()
		}
		return batchError(results, errors.New("cuda decode: serving backend closed"))
	}
	logging := b.step.stepLog != nil
	b.step.traceITLStart = time.Time{}
	for _, i := range owners {
		at := states[i].LastTokenAt
		if !at.IsZero() && (b.step.traceITLStart.IsZero() || at.Before(b.step.traceITLStart)) {
			b.step.traceITLStart = at
		}
	}
	var schedGap time.Duration
	if (b.step.hostTiming || logging) && !b.lastStepEnd.IsZero() {
		schedGap = enter.Sub(b.lastStepEnd)
	}
	if len(owners) == 1 && b.trySpeculate(ctx, decodeStates[0], &results[owners[0]], enter, schedGap) {
		if !owned {
			b.stepMu.Unlock()
		}
		return results
	}
	next, rec, err := b.runLocked(ctx, rows, decodeStates, enter, schedGap)
	if err != nil {
		if !owned {
			b.stepMu.Unlock()
		}
		for _, i := range owners {
			results[i].Err = fmt.Errorf("cuda decode: %w", err)
		}
		return results
	}
	var detokDur time.Duration
	for j, i := range owners {
		var text string
		var derr error
		if b.syncDetok {
			t0 := time.Now()
			text, derr = b.engine.tokenizer.Decode([]int32{next[j]})
			detokDur += time.Since(t0)
		}
		tok := continuousbatch.Token{ID: next[j], Text: text}
		tok.SettingsGeneration = b.step.runtimeSnapshot.Generation
		tok.StepID = b.stepIDs.Load()
		seq, _ := states[i].KV.(serveSequence)
		tok.AdmissionStepID = seq.admissionStepID
		if rec != nil {
			tok.StepID = rec.StepID
			tok.AdmissionStepID = seq.admissionStepID
			rec.EmittedTokens = append(rec.EmittedTokens, serveStepEmittedToken{
				ReqID:           states[i].ID,
				TokenIdx:        states[i].Generated,
				TokenID:         next[j],
				AdmissionStepID: seq.admissionStepID,
			})
		}
		results[i] = continuousbatch.Result{Token: tok, Done: b.cfg.IsEOS(next[j]), Err: derr}
		if seq.spec != nil && derr == nil {
			seq.spec.feed([]int32{next[j]})
		}
	}
	if b.step.hostTiming {
		if detokDur > 0 {
			b.step.mu.Lock()
			if n := len(b.step.hostTimings); n > 0 {
				b.step.hostTimings[n-1].detokenize += detokDur
			}
			b.step.mu.Unlock()
		}
	}
	if rec != nil {
		rec.HostPhases.DetokUs += float64(detokDur.Nanoseconds()) / 1e3
		b.step.stepLog.finishStep(rec)
	}
	if b.step.hostTiming || logging {
		b.lastStepEnd = time.Now()
	}
	if !owned {
		b.stepMu.Unlock()
	}
	return results
}

// Release frees the sequence's slot. When the last decoding sequence goes,
// no decode step will take the pending prompts, so they run on their own.
func (b *serveBackend) Release(state *continuousbatch.State) {
	if state == nil {
		return
	}
	seq, ok := state.KV.(serveSequence)
	state.KV = nil
	if !ok || !b.release(seq) {
		return
	}
	b.mu.Lock()
	b.live--
	orphaned := b.live == 0 && len(b.pending) > 0
	b.mu.Unlock()
	if orphaned && b.green == nil {
		go b.drain()
	}
}

func (b *serveBackend) Close() {
	b.mu.Lock()
	if b.closed {
		b.mu.Unlock()
		return
	}
	b.closed = true
	b.mu.Unlock()
	if b.autotuneStop != nil {
		b.autotuneStop()
	}
	if b.regime != nil {
		b.regime.close()
	}
	b.stepMu.Lock()
	defer b.stepMu.Unlock()
	_ = b.desc.close()
	if err := closeServeStep(b.green, b.step); err != nil {
		fmt.Fprintln(os.Stderr, "serve backend close:", err)
	}
}

func (b *serveBackend) observeRequest(o continuousbatch.RequestObservation) {
	if b.regime != nil {
		b.regime.observe(o)
	}
	if b.step.reqTrace != nil && b.step.reqTrace.flight != nil {
		b.step.reqTrace.flight.observe(o)
	}
}
