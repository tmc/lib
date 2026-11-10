//go:build !tpu

package main

import (
	"fmt"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
)

func (tr *requestTrace) selectStep(phase string) bool {
	tr.mu.Lock()
	defer tr.mu.Unlock()
	return tr.selectStepLocked(phase)
}
func (tr *requestTrace) selectStepLocked(phase string) bool {
	if tr.admittedAt.IsZero() {
		tr.admittedAt = time.Now()
	}
	if phase == "prefill" && tr.prefillAt.IsZero() {
		tr.prefillAt = time.Now()
	}
	if phase == "decode" {
		tr.decodeSteps++
	}
	selected := tr.opts.StepPhase == "" || tr.opts.StepPhase == phase && (phase != "decode" || tr.decodeSteps <= tr.opts.DecodeSteps)
	if !selected {
		if tr.suppressed == nil {
			tr.suppressed = map[string]int{}
		}
		tr.suppressed["step_filter"]++
	}
	return selected
}
func (tr *requestTrace) queued() {
	if tr == nil {
		return
	}
	tr.mu.Lock()
	if tr.queuedAt.IsZero() {
		tr.queuedAt = time.Now()
	}
	tr.mu.Unlock()
}
func (tr *requestTrace) httpTiming(method, route string, start, tokenStart, tokenEnd time.Time) {
	if tr == nil {
		return
	}
	tr.mu.Lock()
	defer tr.mu.Unlock()
	tr.method = method
	tr.route = route
	tr.start = start
	tr.tokenStart = tokenStart
	tr.tokenEnd = tokenEnd
}
func (tr *requestTrace) token(id int32, now time.Time, stream bool) {
	if tr == nil {
		return
	}
	tr.mu.Lock()
	defer tr.mu.Unlock()
	if tr.closed {
		return
	}
	attrs := map[string]any{"token_id": id}
	if tr.firstToken.IsZero() {
		tr.firstToken = now
		attrs["ttft_ms"] = float64(now.Sub(tr.start)) / float64(time.Millisecond)
	} else {
		attrs["itl_ms"] = float64(now.Sub(tr.lastToken)) / float64(time.Millisecond)
	}
	tr.lastToken = now
	name := "llama_infer.token"
	if stream {
		name = "llama_infer.sse.token"
	}
	tr.tokenEvents = append(tr.tokenEvents, cudaotlp.Event{Time: uint64(now.UnixNano()), Name: name, Attrs: attrs})
}

// phaseSpans is called while tr.mu is held. These are measured host intervals;
// they do not claim exclusive GPU work or subtract concurrent request time.
// A phase whose two ends are known has a span even when it took no time, so
// that a missing span means the phase was not observed, not that it was empty.
func (tr *requestTrace) phaseSpans(end time.Time) []cudaotlp.Span {
	var out []cudaotlp.Span
	add := func(name string, a, b time.Time) {
		if a.IsZero() || b.IsZero() || b.Before(a) {
			return
		}
		out = append(out, cudaotlp.Span{TraceID: tr.TraceID, SpanID: cudaotlp.DeterministicSpanID(tr.TraceID, tr.SpanID, name), ParentID: tr.SpanID, Name: "llama_infer.request." + name, Start: uint64(a.UnixNano()), End: uint64(b.UnixNano()), Attrs: map[string]any{"span_kind": "host", "request.id": tr.RequestID, "clock.calibration": "host_wall", "host.duration_ns": b.Sub(a).Nanoseconds()}})
	}
	add("tokenize", tr.tokenStart, tr.tokenEnd)
	queueEnd := tr.admittedAt
	if queueEnd.IsZero() {
		queueEnd = end
	}
	add("queue_wait", tr.queuedAt, queueEnd)
	prefillEnd := tr.firstToken
	if prefillEnd.IsZero() {
		prefillEnd = end
	}
	add("prefill", tr.prefillAt, prefillEnd)
	add("decode_loop", tr.firstToken, tr.lastToken)
	return out
}
func (tr *requestTrace) rootName() string {
	method, route := tr.method, tr.route
	if method == "" && route == "" {
		return "llama_infer.request"
	}
	if method == "" {
		method = "POST"
	}
	if route == "" {
		route = "/v1/chat/completions"
	}
	return fmt.Sprintf("http.%s %s", strings.ToLower(method), route)
}
