package main

// Per-request IKET tracing.
//
// A client asks for a trace of its request with the header
//
//	X-Llama-Trace: iket       (coarse stages)
//	X-Llama-Trace: iket=sub   (coarse and sub-stages)
//
// followed by the IKETTraceOptions of ParseIKETTraceOptions, as in
// "iket=sub;level=kernel;layers=0-3". A request trace emits every recorded
// warp (level all_warps) unless the header says otherwise. A Perfetto
// sidecar is written only when explicitly requested. A traceparent's sampled flag or a tracestate iket
// member alone does not turn tracing on.
//
// The server honours it only when started with -trace-requests, and then
// only if X-Llama-Trace-Token matches -trace-requests-token when that is set.
// A traced request gets back X-Llama-Trace-Id and traceresponse; when the
// request carries a W3C traceparent its trace ID is adopted. A request that
// asked and was refused gets X-Llama-Trace: suppressed;reason=R, and the
// refusal is counted in /debug/traces.
//
// A step serves a whole batch, so a request's trace holds every step it took
// part in. The step span records the batch composition and the request's
// rows; a GEMM span is the cost of the whole batch, not of one request.
// Warp spans of the kernels that give each batch row its own CTA (embed,
// the RMSNorms, RoPE and KV store, argmax) carry batch.row, and request.id
// when the row is the request's. Attention and SwiGLU index rows by
// blockIdx.y, which the warp spans do not record, so they carry neither.
// IKET records only the CTAs inside its grid (4x2x1, iket.recorded_grid on
// the step span): rows past the fourth have no warp spans at all.
//
// When the request finishes, its spans are appended to
// <dir>/<trace-id>.jsonl as cudaotlp JSON lines.

import (
	"bytes"
	"context"
	"crypto/rand"
	"crypto/subtle"
	"encoding/hex"
	"errors"
	"fmt"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

const (
	traceHeader      = "X-Llama-Trace"
	traceIDHeader    = "X-Llama-Trace-Id"
	traceTokenHeader = "X-Llama-Trace-Token"
)

// Reasons a request or a step goes untraced.
const (
	traceSuppressDisabled    = "disabled"     // -trace-requests is unset
	traceSuppressInvalid     = "invalid"      // the header value is unknown
	traceSuppressToken       = "token"        // the token is missing or wrong
	traceSuppressUnsupported = "unsupported"  // the backend cannot trace
	traceSuppressBudget      = "budget"       // too many traced requests
	traceSuppressStepRate    = "step_rate"    // too many traced steps this second
	traceSuppressRingFull    = "ring_full"    // no free device buffer
	traceSuppressExportQueue = "export_queue" // the export queue is full
)

// requestTraceOptions configures per-request tracing.
type requestTraceOptions struct {
	Enabled bool
	// Token, if set, must match the request's X-Llama-Trace-Token.
	Token string
	// Dir receives one <trace-id>.jsonl per traced request.
	Dir string
	// MaxConcurrent bounds the requests traced at once; zero means 1.
	MaxConcurrent int
	// MaxStepsPerSecond bounds the traced steps in any one-second window;
	// zero means 20. Building a traced step's spans takes about 30 ms of
	// one core on a GB10 with Llama-3.2-1B, so the export falls behind
	// above about 30 steps a second.
	MaxStepsPerSecond int
	// Ring is the number of device trace buffers; zero means 2.
	Ring int
}

func (o requestTraceOptions) withDefaults() requestTraceOptions {
	if o.MaxConcurrent <= 0 {
		o.MaxConcurrent = 1
	}
	if o.MaxStepsPerSecond <= 0 {
		o.MaxStepsPerSecond = 20
	}
	if o.Ring <= 0 {
		o.Ring = 2
	}
	if o.Dir == "" {
		o.Dir = "llama-traces"
	}
	return o
}

// A requestTraceBackend is a serving backend that can trace the steps of
// the requests that carry a *requestTrace in continuousbatch.State.Trace.
type requestTraceBackend interface {
	tracesRequests() bool
}

// requestTraceMetrics counts tracing decisions.
type requestTraceMetrics struct {
	Enabled bool   `json:"enabled"`
	Active  int    `json:"active"`
	Traced  uint64 `json:"traced"`
	// Suppressed counts refused requests and untraced steps by reason.
	Suppressed  map[string]uint64 `json:"suppressed"`
	TracedSteps uint64            `json:"traced_steps"`
	Written     uint64            `json:"written"`
	WriteErrors uint64            `json:"write_errors"`
}

// A requestTracer admits traced requests within a budget and writes their
// traces. Its methods are safe for concurrent use.
type requestTracer struct {
	opts      requestTraceOptions
	supported bool

	writeMu     sync.Mutex
	writes      sync.WaitGroup // trace writes started by finish
	mu          sync.Mutex
	active      int
	m           requestTraceMetrics
	windowStart time.Time
	windowSteps int
}

func newRequestTracer(opts requestTraceOptions, supported bool) *requestTracer {
	return &requestTracer{
		opts:      opts.withDefaults(),
		supported: supported,
		m:         requestTraceMetrics{Enabled: opts.Enabled, Suppressed: map[string]uint64{}},
	}
}

// admit decides whether to trace the request with header h. It returns the
// trace, or nil and the reason the request goes untraced; the reason is
// empty when the request did not ask.
func (t *requestTracer) admit(h http.Header, requestID string, local bool) (*requestTrace, string) {
	incomingTrace, incomingParent, _, parentErr := cudaprof.ParseTraceparent(h.Get("traceparent"))
	if len(h.Values("traceparent")) > 1 {
		parentErr = fmt.Errorf("multiple traceparent headers")
	}
	v := strings.TrimSpace(h.Get(traceHeader))
	if v == "" {
		return nil, ""
	}
	traceOpts, ok := parseRequestTraceOptions(v)
	var parseErr error
	if !ok {
		parseErr = fmt.Errorf("invalid request trace options")
	}
	if t == nil {
		return nil, traceSuppressDisabled
	}
	reason := ""
	if parseErr != nil {
		reason = traceSuppressInvalid
	}
	sub := traceOpts.SubStages
	switch {
	case reason != "":
	case !t.opts.Enabled:
		reason = traceSuppressDisabled
	case !t.supported || !local:
		reason = traceSuppressUnsupported
	case t.opts.Token != "" && subtle.ConstantTimeCompare([]byte(h.Get(traceTokenHeader)), []byte(t.opts.Token)) != 1:
		reason = traceSuppressToken
	}
	t.mu.Lock()
	defer t.mu.Unlock()
	if reason == "" && t.active >= t.opts.MaxConcurrent {
		reason = traceSuppressBudget
	}
	if reason != "" {
		t.m.Suppressed[reason]++
		return nil, reason
	}
	t.active++
	t.m.Traced++
	tr := &requestTrace{
		tracer:    t,
		RequestID: requestID,
		SubStages: sub,
		opts:      traceOpts,
		SpanID:    randomHexID(8),
		start:     time.Now(),
		done:      make(chan struct{}),
	}
	tr.cond = sync.NewCond(&tr.mu)
	if parentErr == nil {
		tr.TraceID, tr.ParentSpanID = incomingTrace, incomingParent
		state := strings.Join(h.Values("Tracestate"), ",")
		if _, err := cudaprof.TraceStateValue(state, ""); err == nil {
			tr.TraceState = state
		}
	} else {
		tr.TraceID = randomHexID(16)
	}
	return tr, ""
}

func parseRequestTraceOptions(v string) (IKETTraceOptions, bool) {
	first, _, _ := strings.Cut(v, ";")
	first, _, _ = strings.Cut(first, ",")
	switch strings.ToLower(strings.TrimSpace(first)) {
	case "iket", "iket=sub":
	default:
		return IKETTraceOptions{}, false
	}
	base := DefaultIKETTraceOptions()
	base.Level = IKETLevelAllWarps
	base.Perfetto = false
	opts, err := parseIKETTraceOptionsInto(base, v)
	if err != nil {
		return IKETTraceOptions{}, false
	}
	opts.SourceHeader = traceHeader
	return opts, true
}

// setTraceHeaders reports the decision of admit on the response.
func setTraceHeaders(h http.Header, tr *requestTrace, reason string) {
	switch {
	case tr != nil:
		h.Set(traceHeader, tr.opts.headerValue())
		h.Set(traceIDHeader, tr.TraceID)
		h.Set("X-Trace-Id", tr.TraceID)
		h.Set("traceresponse", "00-"+tr.TraceID+"-"+tr.SpanID+"-01")
	case reason != "":
		h.Set(traceHeader, "suppressed;reason="+reason)
	}
}

// allowStep reports whether another traced step fits this second's budget.
func (t *requestTracer) allowStep(now time.Time) bool {
	t.mu.Lock()
	defer t.mu.Unlock()
	if now.Sub(t.windowStart) >= time.Second {
		t.windowStart, t.windowSteps = now, 0
	}
	if t.windowSteps >= t.opts.MaxStepsPerSecond {
		return false
	}
	t.windowSteps++
	t.m.TracedSteps++
	return true
}

func (t *requestTracer) count(reason string) {
	t.mu.Lock()
	t.m.Suppressed[reason]++
	t.mu.Unlock()
}

func (t *requestTracer) metrics() requestTraceMetrics {
	t.mu.Lock()
	defer t.mu.Unlock()
	m := t.m
	m.Active = t.active
	m.Suppressed = make(map[string]uint64, len(t.m.Suppressed))
	for k, v := range t.m.Suppressed {
		m.Suppressed[k] = v
	}
	return m
}

// A requestTrace collects the step spans of one traced request.
type requestTrace struct {
	tracer                                                 *requestTracer
	TraceID                                                string
	SpanID                                                 string // the request span
	ParentSpanID                                           string // from traceparent, or empty
	RequestID                                              string
	SubStages                                              bool
	opts                                                   IKETTraceOptions
	TraceState                                             string
	decodeSteps                                            int
	queuedAt, admittedAt, prefillAt, firstToken, lastToken time.Time
	method, route                                          string
	tokenStart, tokenEnd                                   time.Time
	tokenEvents                                            []cudaprof.Event
	fullSpans                                              []cudaprof.Span
	start                                                  time.Time
	// phase is the request's phase-only trace, or nil. The scheduler and
	// backend reach it through this trace, which State.Trace carries.
	phase *phaseTrace

	mu      sync.Mutex
	cond    *sync.Cond
	closed  bool
	pending int
	// steps lists every step the request took part in, as the backend
	// scheduled them, traced or not.
	steps      []int64
	suppressed map[string]int
	spans      []cudaprof.Span
	errs       []string

	done chan struct{} // closed once the trace is written
	path string
	err  error
}

// PrefillStarted passes the scheduler's prefill hand-off to the request's
// phase trace; it implements continuousbatch.PrefillObserver.
func (tr *requestTrace) PrefillStarted(t time.Time) { tr.phase.PrefillStarted(t) }

// joinStepForPhase extends the landed atomic join with a phase selector.
// A rejected selector releases its reservation before returning.
func (tr *requestTrace) joinStepForPhase(id int64, phase string) bool {
	if !tr.joinStep(id) {
		return false
	}
	tr.mu.Lock()
	selected := tr.selectStepLocked(phase)
	if !selected {
		tr.pending--
		tr.cond.Broadcast()
	}
	tr.mu.Unlock()
	return selected
}
func (tr *requestTrace) joinStep(id int64) bool {
	tr.mu.Lock()
	defer tr.mu.Unlock()
	if tr.closed {
		return false
	}
	tr.steps = append(tr.steps, id)
	tr.pending++
	return true
}

// endStep adds a traced step's spans, or the error that lost them.
func (tr *requestTrace) endStep(spans []cudaprof.Span, err error) { tr.endStepFull(spans, nil, err) }
func (tr *requestTrace) endStepFull(spans, full []cudaprof.Span, err error) {
	tr.mu.Lock()
	if cap := tr.opts.MaxSpans; cap > 0 && len(tr.spans)+len(spans)+8 > cap {
		if tr.suppressed == nil {
			tr.suppressed = map[string]int{}
		}
		tr.suppressed["span_budget"]++
		spans = nil
	} else {
		tr.spans = append(tr.spans, spans...)
	}
	if cap := tr.opts.MaxSpans; cap > 0 && len(tr.fullSpans)+len(full)+1 > cap {
		if tr.suppressed == nil {
			tr.suppressed = map[string]int{}
		}
		tr.suppressed["perfetto_budget"]++
	} else {
		tr.fullSpans = append(tr.fullSpans, full...)
	}
	if err != nil {
		tr.errs = append(tr.errs, err.Error())
	}
	tr.pending--
	tr.cond.Broadcast()
	tr.mu.Unlock()
}

// suppressStep records that a step of the request ran untraced.
func (tr *requestTrace) suppressStep(reason string) {
	tr.mu.Lock()
	if tr.suppressed == nil {
		tr.suppressed = map[string]int{}
	}
	tr.suppressed[reason]++
	tr.pending--
	tr.cond.Broadcast()
	tr.mu.Unlock()
	tr.tracer.count(reason)
}

// finish ends the request: it frees its place in the budget and, once its
// traced steps have arrived, writes the trace. It does not wait for the
// write; [requestTracer.wait] does. It is safe to call on a nil trace.
func (tr *requestTrace) finish() {
	if tr == nil {
		return
	}
	tr.mu.Lock()
	if tr.closed {
		tr.mu.Unlock()
		return
	}
	tr.closed = true
	tr.mu.Unlock()
	t := tr.tracer
	t.mu.Lock()
	t.active--
	t.mu.Unlock()
	end := time.Now()
	t.writes.Go(func() {
		tr.mu.Lock()
		for tr.pending > 0 {
			tr.cond.Wait()
		}
		tr.mu.Unlock()
		tr.path, tr.err = tr.write(end)
		tr.mu.Lock()
		tr.spans = nil
		tr.fullSpans = nil
		tr.tokenEvents = nil
		tr.mu.Unlock()
		t.mu.Lock()
		if tr.err != nil {
			t.m.WriteErrors++
		} else {
			t.m.Written++
		}
		t.mu.Unlock()
		close(tr.done)
	})
}

// wait waits until the traces of finished requests are written, or until
// ctx is done. A trace waits for its pending steps, so callers stop the
// steps first. It is safe to call on a nil tracer.
func (t *requestTracer) wait(ctx context.Context) error {
	if t == nil {
		return nil
	}
	written := make(chan struct{})
	go func() {
		t.writes.Wait()
		close(written)
	}()
	select {
	case <-written:
		return nil
	case <-ctx.Done():
		return fmt.Errorf("wait for request traces: %w", context.Cause(ctx))
	}
}

// write appends the trace to <dir>/<trace-id>.jsonl. Requests that share a
// traceparent share the file.
func (tr *requestTrace) write(end time.Time) (string, error) {
	tr.mu.Lock()
	attrs := map[string]any{
		"span_kind":               "request",
		"engine":                  "llama-infer",
		"request.id":              tr.RequestID,
		"http.request.method":     tr.method,
		"url.path":                tr.route,
		"iket.trace_level":        tr.opts.Level,
		"iket.sub_stages_enabled": tr.SubStages,
		"request.steps":           len(tr.steps),
		"request.traced_steps":    countStepSpans(tr.spans),
		"host.calibrated_clock":   false,
		"request.batch_caveat":    "steps serve the whole batch; gemm spans are batch cost, not this request's",
		"request.export_errors":   len(tr.errs),
	}
	for reason, n := range tr.suppressed {
		attrs["request.suppressed_steps."+reason] = n
	}
	if len(tr.errs) > 0 {
		attrs["request.first_error"] = tr.errs[0]
	}
	spans := make([]cudaprof.Span, 0, len(tr.spans)+1)
	spans = append(spans, cudaprof.Span{
		TraceID:  tr.TraceID,
		SpanID:   tr.SpanID,
		ParentID: tr.ParentSpanID,
		Name:     tr.rootName(),
		Start:    uint64(tr.start.UnixNano()),
		End:      uint64(max(end.UnixNano(), tr.start.UnixNano()+1)),
		Attrs:    attrs,
		Events:   append([]cudaprof.Event(nil), tr.tokenEvents...),
	})
	phases := tr.phaseSpans(end)
	if cap := tr.opts.MaxSpans; cap > 0 && len(phases)+1 > cap {
		attrs["request.suppressed_steps.phase_budget"] = len(phases) - (cap - 1)
		phases = phases[:cap-1]
	}
	spans = append(spans, phases...)
	spans = append(spans, tr.spans...)
	full := append([]cudaprof.Span(nil), tr.fullSpans...)
	tr.mu.Unlock()

	var buf bytes.Buffer
	if err := cudaprof.WriteSpansJSONL(&buf, spans); err != nil {
		return "", fmt.Errorf("encode trace: %w", err)
	}
	tr.tracer.writeMu.Lock()
	defer tr.tracer.writeMu.Unlock()
	dir := tr.tracer.opts.Dir
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return "", fmt.Errorf("write trace: %w", err)
	}
	path := filepath.Join(dir, tr.TraceID+".jsonl")
	if limit := tr.opts.MaxSpans; limit > 0 {
		existing, err := os.Open(path)
		if err == nil {
			old, readErr := cudaprof.ReadSpansJSONLLimit(existing, max(1, limit-len(spans)+1))
			closeErr := existing.Close()
			if readErr != nil && !errors.Is(readErr, cudaprof.ErrEmptyOTLPBatch) {
				return path, fmt.Errorf("read existing trace: %w", readErr)
			}
			if closeErr != nil {
				return path, closeErr
			}
			if len(old)+len(spans) > limit {
				tr.tracer.count("span_budget")
				return path, fmt.Errorf("write trace: shared trace span budget %d exceeded", limit)
			}
		} else if !os.IsNotExist(err) {
			return path, fmt.Errorf("read existing trace: %w", err)
		}
	}
	f, err := os.OpenFile(path, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return "", fmt.Errorf("write trace: %w", err)
	}
	_, err = f.Write(buf.Bytes())
	if cerr := f.Close(); err == nil {
		err = cerr
	}
	if err != nil {
		return "", fmt.Errorf("write trace: %w", err)
	}
	if tr.opts.Perfetto && len(full) > 0 {
		full = append([]cudaprof.Span{spans[0]}, full...)
		pf, err := os.Create(filepath.Join(dir, tr.TraceID+"-"+tr.SpanID+".pftrace"))
		if err != nil {
			return path, fmt.Errorf("write perfetto: %w", err)
		}
		writeErr := cudaprof.WritePerfetto(pf, full)
		closeErr := pf.Close()
		if writeErr != nil {
			return path, writeErr
		}
		if closeErr != nil {
			return path, closeErr
		}
	}
	return path, nil
}

func countStepSpans(spans []cudaprof.Span) int {
	n := 0
	for _, s := range spans {
		if strings.HasPrefix(s.Name, "llama_infer.step.") {
			n++
		}
	}
	return n
}

// parseTraceparent returns the trace and parent span IDs of a W3C
// traceparent header value.
func parseTraceparent(v string) (traceID, parentID string, ok bool) {
	traceID, parentID, _, err := cudaprof.ParseTraceparent(v)
	return traceID, parentID, err == nil
}

func randomHexID(n int) string {
	b := make([]byte, n)
	rand.Read(b) // never fails
	return hex.EncodeToString(b)
}

// A traceRing hands out the indexes of K trace buffers without blocking.
type traceRing struct {
	mu   sync.Mutex
	free []int
}

func newTraceRing(k int) *traceRing {
	r := &traceRing{}
	for i := k - 1; i >= 0; i-- {
		r.free = append(r.free, i)
	}
	return r
}

// acquire returns a free buffer index, or false at once if none is free.
func (r *traceRing) acquire() (int, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if len(r.free) == 0 {
		return -1, false
	}
	i := r.free[len(r.free)-1]
	r.free = r.free[:len(r.free)-1]
	return i, true
}

func (r *traceRing) release(i int) {
	r.mu.Lock()
	r.free = append(r.free, i)
	r.mu.Unlock()
}

// A stepTraceMember is one traced request's rows in a step.
type stepTraceMember struct {
	trace    *requestTrace
	firstRow int
	rows     int
	phase    string // "prefill" or "decode"
}

// A serveStepTrace names the traced requests among a step's rows and the
// step's composition.
type serveStepTrace struct {
	requestIDs  []string
	members     []stepTraceMember
	decodeRows  int
	prefillRows int
	prompts     int   // prompts with rows in the step
	outputs     []int // the row of each output, in order
	bindings    []traceRowBinding
	singles     []int
}

// newServeStepTrace starts the plan of a step whose first decodeRows rows
// are decode rows. Decode row i is traced when traces[i] is non-nil; traces
// may be shorter than decodeRows.
func newServeStepTrace(decodeRows int, traces []*requestTrace) *serveStepTrace {
	p := &serveStepTrace{decodeRows: decodeRows}
	for i, tr := range traces {
		if tr != nil {
			p.members = append(p.members, stepTraceMember{trace: tr, firstRow: i, rows: 1, phase: "decode"})
		}
	}
	return p
}

// stateTraces returns the request trace each state carries, or nil.
func stateTraces(states []*continuousbatch.State) []*requestTrace {
	traces := make([]*requestTrace, len(states))
	for i, st := range states {
		if st != nil {
			traces[i], _ = st.Trace.(*requestTrace)
		}
	}
	return traces
}

// addPrompt adds rows firstRow through firstRow+rows-1 of a prompt, traced
// when tr is non-nil.
func (p *serveStepTrace) addPrompt(tr *requestTrace, firstRow, rows int) {
	if tr != nil {
		p.members = append(p.members, stepTraceMember{trace: tr, firstRow: firstRow, rows: rows, phase: "prefill"})
	}
	p.prefillRows += rows
	p.prompts++
}

// Kernel ops, as kernel.op names them, whose grid gives each step row or
// each output row its own CTA, blockIdx.x.
var (
	rowParallelOps    = map[string]bool{"embed": true, "input_norm": true, "rope_kv_store": true, "post_attention_norm": true, "attn_quant_fp8": true}
	outputParallelOps = map[string]bool{"final_norm": true, "argmax": true}
)

// tagWarpRows sets batch.row on the warp spans of row-parallel kernels in
// one step's spans, and request.id on those whose row is one of m's. rows is
// the number of rows in the step, without padding; outputs maps each output
// to its row. It returns the number of spans tagged with request.id.
func tagWarpRows(spans []cudaprof.Span, rows int, outputs []int, m stepTraceMember) int {
	index := make(map[string]int, len(spans))
	for i, s := range spans {
		index[s.SpanID] = i
	}
	// op returns the kernel.op of the nearest kernel span above span i.
	op := func(i int) string {
		for range len(spans) {
			if op, ok := spans[i].Attrs["kernel.op"].(string); ok {
				return op
			}
			j, ok := index[spans[i].ParentID]
			if !ok {
				return ""
			}
			i = j
		}
		return ""
	}
	tagged := 0
	for i := range spans {
		s := &spans[i]
		if s.Attrs["span_kind"] != cudaprof.SpanKindIKETStage {
			continue
		}
		cta, ok := s.Attrs["block_id"].(int)
		if !ok || cta < 0 {
			continue
		}
		row := -1
		switch k := op(i); {
		case rowParallelOps[k]:
			row = cta
		case outputParallelOps[k] && cta < len(outputs):
			row = outputs[cta]
		}
		if row < 0 || row >= rows {
			continue
		}
		s.Attrs["batch.row"] = row
		if m.firstRow <= row && row < m.firstRow+m.rows {
			s.Attrs["request.id"] = m.trace.RequestID
			tagged++
		}
	}
	return tagged
}

// planTracedStep records step id in each member's trace and decides
// whether the step is traced. It returns the ring buffer for the step and
// the members whose traces take it, or -1 and nil when the step runs
// untraced. It never blocks: with no free buffer or no step budget the step
// runs untraced and each member counts the suppression.
func planTracedStep(id int64, members []stepTraceMember, ring *traceRing, now time.Time) (int, []stepTraceMember) {
	var live []stepTraceMember
	for _, m := range members {
		if m.trace.joinStepForPhase(id, m.phase) {
			live = append(live, m)
		}
	}
	if len(live) == 0 {
		return -1, nil
	}
	if ring == nil {
		for _, m := range live {
			m.trace.suppressStep(traceSuppressRingFull)
		}
		return -1, nil
	}
	slot, ok := ring.acquire()
	reason := traceSuppressRingFull
	if ok && !live[0].trace.tracer.allowStep(now) {
		ring.release(slot)
		ok, reason = false, traceSuppressStepRate
	}
	if !ok {
		for _, m := range live {
			m.trace.suppressStep(reason)
		}
		return -1, nil
	}
	return slot, live
}
