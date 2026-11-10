//go:build !tpu

package main

// Phase-only request tracing.
//
// With -trace-request-phases-out=FILE, every request served by the
// continuous scheduler gets a request span and its phase spans, appended to
// FILE as cudaotlp JSON lines for nvidia/x/cmd/requesttrace -engine
// llama-infer. Nothing is compiled into the kernels and no step is traced.
//
// The request span (span_kind request) runs from the HTTP request's arrival
// to the end of its handler. Its children are host wall-clock intervals:
//
//	llama_infer.request.tokenize     prompt tokenization
//	llama_infer.request.queue_wait   submission to the start of prefill
//	llama_infer.request.prefill      start of prefill to the first token
//	llama_infer.request.ttft         arrival to the first token
//	llama_infer.request.decode_loop  first token to last token
//	llama_infer.request.finish       last token to the end of the handler
//
// Prefill starts at the first serving step that runs rows of the prompt
// when the backend reports it (request.queue_end backend_step), and
// otherwise when the scheduler hands the request to the backend
// (request.queue_end scheduler). A phase whose two ends are known has a
// span, even when it took no time; a missing span means the phase was not
// observed. The request span carries a llama_infer.request.scheduled
// event at the scheduler's hand-off, the first token's event with ttft_ms,
// and gen_ai.usage.{input,output}_tokens; it does not record every token,
// so its size does not grow with the completion.
//
// A request's state is a fixed set of timestamps and counts, and a
// finished request goes to the exporter through a bounded queue. When the
// queue is full the request is dropped and counted (/debug/traces, phases);
// serving never waits for the exporter.

import (
	"bufio"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/nvidia/x/cudaotlp"
)

// phaseTraceDefaultQueue is the export queue length when none is set.
const phaseTraceDefaultQueue = 4096

// Values of request.queue_end: what ended a request's queue phase.
const (
	phaseQueueEndBackend   = "backend_step"
	phaseQueueEndScheduler = "scheduler"
)

// phaseTraceMetrics counts phase-only request traces.
type phaseTraceMetrics struct {
	Enabled bool   `json:"enabled"`
	Out     string `json:"out,omitempty"`
	Queue   int    `json:"queue"`
	// Started counts requests given a phase trace; Unsupported counts
	// requests not served by the local continuous scheduler, which get none.
	Started     uint64 `json:"started"`
	Unsupported uint64 `json:"unsupported"`
	// Queued requests reached the export queue; Dropped found it full or
	// closed. Written and WriteErrors count the exporter's results.
	Queued      uint64 `json:"queued"`
	Dropped     uint64 `json:"dropped"`
	Written     uint64 `json:"written"`
	WriteErrors uint64 `json:"write_errors"`
}

// A phaseTracer gives every request a phaseTrace and writes the finished
// ones from a single exporter goroutine. Its methods are safe for
// concurrent use, and a nil *phaseTracer traces nothing.
type phaseTracer struct {
	out   string
	queue chan phaseRecord
	done  chan struct{} // closed when the exporter has returned
	err   error         // the first write or close error, set before done closes

	mu     sync.RWMutex // excludes enqueue from close of queue
	closed bool

	started, unsupported, queued, dropped, written, writeErrors atomic.Uint64
}

// newPhaseTracer opens out for appending and starts the exporter. A queue
// of zero or less means phaseTraceDefaultQueue.
func newPhaseTracer(out string, queue int) (*phaseTracer, error) {
	f, err := os.OpenFile(out, os.O_CREATE|os.O_WRONLY|os.O_APPEND, 0o644)
	if err != nil {
		return nil, fmt.Errorf("open request phase trace: %w", err)
	}
	return startPhaseTracer(out, f, queue), nil
}

// startPhaseTracer starts an exporter that writes to w and closes it when
// the tracer closes. out names w in metrics.
func startPhaseTracer(out string, w io.WriteCloser, queue int) *phaseTracer {
	if queue <= 0 {
		queue = phaseTraceDefaultQueue
	}
	t := &phaseTracer{out: out, queue: make(chan phaseRecord, queue), done: make(chan struct{})}
	go t.export(w)
	return t
}

// export writes each queued record as JSON lines, flushing whenever the
// queue is empty, until the queue is closed.
func (t *phaseTracer) export(w io.WriteCloser) {
	defer close(t.done)
	bw := bufio.NewWriterSize(w, 64<<10)
	fail := func(err error) {
		if t.err == nil {
			t.err = err
		}
	}
	for r := range t.queue {
		if err := cudaotlp.WriteSpansJSONL(bw, r.spans()); err != nil {
			t.writeErrors.Add(1)
			fail(fmt.Errorf("write request phase trace: %w", err))
			continue
		}
		t.written.Add(1)
		if len(t.queue) == 0 {
			if err := bw.Flush(); err != nil {
				fail(fmt.Errorf("write request phase trace: %w", err))
			}
		}
	}
	if err := bw.Flush(); err != nil {
		fail(fmt.Errorf("write request phase trace: %w", err))
	}
	if err := w.Close(); err != nil {
		fail(fmt.Errorf("close request phase trace: %w", err))
	}
}

// enqueue hands r to the exporter, or drops and counts it if the queue is
// full or closed. It never blocks.
func (t *phaseTracer) enqueue(r phaseRecord) {
	t.mu.RLock()
	defer t.mu.RUnlock()
	if t.closed {
		t.dropped.Add(1)
		return
	}
	select {
	case t.queue <- r:
		t.queued.Add(1)
	default:
		t.dropped.Add(1)
	}
}

// close stops accepting requests and waits until the exporter has written
// the queued ones and closed its file, or until ctx is done. It is safe to
// call on a nil tracer and more than once.
func (t *phaseTracer) close(ctx context.Context) error {
	if t == nil {
		return nil
	}
	t.mu.Lock()
	if !t.closed {
		t.closed = true
		close(t.queue)
	}
	t.mu.Unlock()
	select {
	case <-t.done:
		return t.err
	case <-ctx.Done():
		return fmt.Errorf("wait for request phase traces: %w", context.Cause(ctx))
	}
}

func (t *phaseTracer) metrics() *phaseTraceMetrics {
	if t == nil {
		return &phaseTraceMetrics{}
	}
	return &phaseTraceMetrics{
		Enabled:     true,
		Out:         t.out,
		Queue:       cap(t.queue),
		Started:     t.started.Load(),
		Unsupported: t.unsupported.Load(),
		Queued:      t.queued.Load(),
		Dropped:     t.dropped.Load(),
		Written:     t.written.Load(),
		WriteErrors: t.writeErrors.Load(),
	}
}

// start returns the phase trace of a request that arrived at arrival, or
// nil when t is nil or the request is not served by the local continuous
// scheduler. traceID and parentID are adopted from a valid traceparent.
func (t *phaseTracer) start(requestID, method, route string, arrival time.Time, h http.Header, supported bool) *phaseTrace {
	if t == nil {
		return nil
	}
	if !supported {
		t.unsupported.Add(1)
		return nil
	}
	t.started.Add(1)
	p := &phaseTrace{tracer: t}
	r := &p.rec
	r.requestID, r.method, r.route, r.arrival = requestID, method, route, arrival
	if traceID, parentID, ok := parseTraceparent(h.Get("traceparent")); ok {
		r.traceID, r.parentID = traceID, parentID
	} else {
		r.traceID = randomHexID(16)
	}
	r.spanID = randomHexID(8)
	return p
}

// A phaseRecord is what a phase trace knows about one request.
type phaseRecord struct {
	traceID, spanID, parentID string
	requestID, method, route  string
	inputTokens               int // zero when unknown
	outputTokens              int
	stream                    bool
	err                       string

	arrival, tokenStart, tokenEnd time.Time
	queued                        time.Time // submitted to the scheduler
	scheduled                     time.Time // handed to the backend for prefill
	prefillStep                   time.Time // the first step with rows of the prompt
	firstToken, lastToken, end    time.Time
}

// A phaseTrace records the phase boundaries of one request. Its methods are
// safe for concurrent use and do nothing on a nil trace. It implements
// continuousbatch.PrefillObserver.
type phaseTrace struct {
	tracer *phaseTracer
	mu     sync.Mutex
	rec    phaseRecord
	done   bool
}

var _ continuousbatch.PrefillObserver = (*phaseTrace)(nil)

func (p *phaseTrace) tokenized(start, end time.Time, inputTokens int) {
	if p == nil {
		return
	}
	p.mu.Lock()
	p.rec.tokenStart, p.rec.tokenEnd, p.rec.inputTokens = start, end, inputTokens
	p.mu.Unlock()
}

// queued records the request's submission to the scheduler.
func (p *phaseTrace) queued() {
	p.setOnce(func(r *phaseRecord) *time.Time { return &r.queued }, time.Now())
}

// PrefillStarted records when the scheduler hands the request to the
// backend for prefill.
func (p *phaseTrace) PrefillStarted(t time.Time) {
	p.setOnce(func(r *phaseRecord) *time.Time { return &r.scheduled }, t)
}

// prefillStep records the start of the first serving step that runs rows
// of the request's prompt.
func (p *phaseTrace) prefillStep(t time.Time) {
	p.setOnce(func(r *phaseRecord) *time.Time { return &r.prefillStep }, t)
}

func (p *phaseTrace) setOnce(field func(*phaseRecord) *time.Time, t time.Time) {
	if p == nil {
		return
	}
	p.mu.Lock()
	if f := field(&p.rec); f.IsZero() {
		*f = t
	}
	p.mu.Unlock()
}

// token records a generated token.
func (p *phaseTrace) token(now time.Time, stream bool) {
	if p == nil {
		return
	}
	p.mu.Lock()
	r := &p.rec
	if r.firstToken.IsZero() {
		r.firstToken, r.stream = now, stream
	}
	r.lastToken = now
	r.outputTokens++
	p.mu.Unlock()
}

// fail records the error that ended the request.
func (p *phaseTrace) fail(err error) {
	if p == nil || err == nil {
		return
	}
	p.mu.Lock()
	if p.rec.err == "" {
		p.rec.err = err.Error()
	}
	p.mu.Unlock()
}

// finish ends the request and hands its record to the exporter. Only the
// first call has an effect.
func (p *phaseTrace) finish() {
	if p == nil {
		return
	}
	p.mu.Lock()
	if p.done {
		p.mu.Unlock()
		return
	}
	p.done = true
	p.rec.end = time.Now()
	r := p.rec
	p.mu.Unlock()
	p.tracer.enqueue(r)
}

// spans returns the request span and its phase spans.
func (r *phaseRecord) spans() []cudaotlp.Span {
	attrs := map[string]any{
		"span_kind":                     cudaotlp.SpanKindRequest,
		"engine":                        cudaotlp.EngineLlamaInfer,
		"request.id":                    r.requestID,
		"request.trace_mode":            "phase",
		"host.calibrated_clock":         false,
		"SampleRate":                    1,
		cudaotlp.RequestOutputTokensKey: r.outputTokens,
		"http.request.method":           r.method,
		"url.path":                      r.route,
	}
	if r.inputTokens > 0 {
		attrs[cudaotlp.RequestInputTokensKey] = r.inputTokens
	}
	if r.err != "" {
		attrs["error"] = r.err
	}
	prefillStart := r.prefillStep
	if !prefillStart.IsZero() {
		attrs["request.queue_end"] = phaseQueueEndBackend
	} else if prefillStart = r.scheduled; !prefillStart.IsZero() {
		attrs["request.queue_end"] = phaseQueueEndScheduler
	}
	root := cudaotlp.Span{
		TraceID:  r.traceID,
		SpanID:   r.spanID,
		ParentID: r.parentID,
		Name:     fmt.Sprintf("http.%s %s", strings.ToLower(r.method), r.route),
		Start:    uint64(r.arrival.UnixNano()),
		End:      uint64(max(r.end.UnixNano(), r.arrival.UnixNano()+1)),
		Attrs:    attrs,
	}
	if !r.scheduled.IsZero() {
		root.Events = append(root.Events, cudaotlp.Event{Time: uint64(r.scheduled.UnixNano()), Name: "llama_infer.request.scheduled"})
	}
	if !r.firstToken.IsZero() {
		name := "llama_infer.token"
		if r.stream {
			name = "llama_infer.sse.token"
		}
		root.Events = append(root.Events, cudaotlp.Event{Time: uint64(r.firstToken.UnixNano()), Name: name, Attrs: map[string]any{"ttft_ms": float64(r.firstToken.Sub(r.arrival)) / float64(time.Millisecond)}})
	}
	out := make([]cudaotlp.Span, 1, 7)
	out[0] = root
	add := func(name string, a, b time.Time) {
		if a.IsZero() || b.IsZero() || b.Before(a) {
			return
		}
		out = append(out, cudaotlp.Span{
			TraceID:  r.traceID,
			SpanID:   cudaotlp.DeterministicSpanID(r.traceID, r.spanID, name),
			ParentID: r.spanID,
			Name:     "llama_infer.request." + name,
			Start:    uint64(a.UnixNano()),
			End:      uint64(b.UnixNano()),
			Attrs:    map[string]any{"span_kind": "host", "request.id": r.requestID, "clock.calibration": "host_wall", "host.duration_ns": b.Sub(a).Nanoseconds()},
		})
	}
	// A phase still open when the request ended runs to its end.
	orEnd := func(t time.Time) time.Time {
		if t.IsZero() {
			return r.end
		}
		return t
	}
	add("tokenize", r.tokenStart, r.tokenEnd)
	add("queue_wait", r.queued, orEnd(prefillStart))
	add("prefill", prefillStart, orEnd(r.firstToken))
	add("ttft", r.arrival, r.firstToken)
	add("decode_loop", r.firstToken, r.lastToken)
	add("finish", r.lastToken, r.end)
	return out
}

// phaseOf returns the phase trace a State.Trace carries, or nil.
func phaseOf(trace any) *phaseTrace {
	switch t := trace.(type) {
	case *phaseTrace:
		return t
	case *requestTrace:
		return t.phase
	}
	return nil
}

// handleTraceMetrics serves the request tracing counts, with the
// phase-only tracer's under "phases".
func (s *TelemetryServer) handleTraceMetrics(w http.ResponseWriter, r *http.Request) {
	var m struct {
		requestTraceMetrics
		Phases *phaseTraceMetrics `json:"phases"`
	}
	if s.tracer != nil {
		m.requestTraceMetrics = s.tracer.metrics()
	}
	m.Phases = s.phases.metrics()
	w.Header().Set("Content-Type", "application/json")
	_ = json.NewEncoder(w).Encode(m)
}
