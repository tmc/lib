//go:build !tpu

package main

import (
	"bytes"
	"context"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// scheduledSteps returns the steps the request took part in.
func (tr *requestTrace) scheduledSteps() []int64 {
	tr.mu.Lock()
	defer tr.mu.Unlock()
	return append([]int64(nil), tr.steps...)
}

// waitDone waits for tr's trace to be written, failing the test if that
// takes more than five seconds.
func waitDone(t *testing.T, tr *requestTrace) {
	t.Helper()
	select {
	case <-tr.done:
	case <-time.After(5 * time.Second):
		t.Fatalf("trace %s not written after 5s; a step is still pending", tr.TraceID)
	}
}

// inspectTrace checks a request trace against the cudaotlp vocabulary.
func inspectTrace(t *testing.T, spans []cudaprof.Span) cudaprof.ExportStats {
	t.Helper()
	stats, err := cudaprof.InspectExport(spans)
	if err != nil {
		t.Fatalf("InspectExport: %v", err)
	}
	return stats
}

func traceHeaders(kv ...string) http.Header {
	h := http.Header{}
	for i := 0; i < len(kv); i += 2 {
		h.Set(kv[i], kv[i+1])
	}
	return h
}

func TestRequestTracerAdmit(t *testing.T) {
	on := requestTraceOptions{Enabled: true}
	for _, tt := range []struct {
		name      string
		opts      requestTraceOptions
		supported bool
		local     bool
		h         http.Header
		want      string // reason; "" traces
		traced    bool
	}{
		{"no header", on, true, true, traceHeaders(), "", false},
		{"traced", on, true, true, traceHeaders(traceHeader, "iket"), "", true},
		{"sub-stages", on, true, true, traceHeaders(traceHeader, "IKET=sub"), "", true},
		{"flag unset", requestTraceOptions{}, true, true, traceHeaders(traceHeader, "iket"), traceSuppressDisabled, false},
		{"flag unset no header", requestTraceOptions{}, true, true, traceHeaders(), "", false},
		{"invalid", on, true, true, traceHeaders(traceHeader, "everything"), traceSuppressInvalid, false},
		{"options", on, true, true, traceHeaders(traceHeader, "iket=sub;level=kernel;layers=0-3"), "", true},
		{"bad option", on, true, true, traceHeaders(traceHeader, "iket;level=bogus"), traceSuppressInvalid, false},
		{"options without iket", on, true, true, traceHeaders(traceHeader, "level=kernel"), traceSuppressInvalid, false},
		{"tracestate alone", on, true, true, traceHeaders("tracestate", "iket=level:all_warps"), "", false},
		{"unsupported backend", on, false, true, traceHeaders(traceHeader, "iket"), traceSuppressUnsupported, false},
		{"remote", on, true, false, traceHeaders(traceHeader, "iket"), traceSuppressUnsupported, false},
		{"missing token", requestTraceOptions{Enabled: true, Token: "s3"}, true, true, traceHeaders(traceHeader, "iket"), traceSuppressToken, false},
		{"wrong token", requestTraceOptions{Enabled: true, Token: "s3"}, true, true, traceHeaders(traceHeader, "iket", traceTokenHeader, "s4"), traceSuppressToken, false},
		{"token", requestTraceOptions{Enabled: true, Token: "s3"}, true, true, traceHeaders(traceHeader, "iket", traceTokenHeader, "s3"), "", true},
	} {
		t.Run(tt.name, func(t *testing.T) {
			tt.opts.Dir = t.TempDir()
			tracer := newRequestTracer(tt.opts, tt.supported)
			tr, reason := tracer.admit(tt.h, "req", tt.local)
			if reason != tt.want || (tr != nil) != tt.traced {
				t.Fatalf("admit = %v, %q; want traced %v, %q", tr != nil, reason, tt.traced, tt.want)
			}
			resp := http.Header{}
			setTraceHeaders(resp, tr, reason)
			if got := resp.Get(traceIDHeader) != ""; got != tt.traced {
				t.Errorf("%s set = %v, want %v", traceIDHeader, got, tt.traced)
			}
			m := tracer.metrics()
			if tt.want != "" {
				if got := resp.Get(traceHeader); got != "suppressed;reason="+tt.want {
					t.Errorf("%s = %q, want suppressed;reason=%s", traceHeader, got, tt.want)
				}
				if m.Suppressed[tt.want] != 1 {
					t.Errorf("suppressed[%s] = %d, want 1", tt.want, m.Suppressed[tt.want])
				}
			}
			if tr != nil {
				if len(tr.TraceID) != 32 || len(tr.SpanID) != 16 {
					t.Errorf("trace id %q span id %q, want 32 and 16 hex digits", tr.TraceID, tr.SpanID)
				}
				tr.finish()
				waitDone(t, tr)
			}
		})
	}
}

func TestRequestTracerBudget(t *testing.T) {
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, MaxConcurrent: 2, Dir: t.TempDir()}, true)
	h := traceHeaders(traceHeader, "iket")
	a, _ := tracer.admit(h, "a", true)
	b, _ := tracer.admit(h, "b", true)
	if a == nil || b == nil {
		t.Fatal("first two requests were not traced")
	}
	for range 3 {
		if tr, reason := tracer.admit(h, "c", true); tr != nil || reason != traceSuppressBudget {
			t.Fatalf("third concurrent request: admit = %v, %q; want suppressed for budget", tr != nil, reason)
		}
	}
	a.finish()
	a.finish() // a second finish must not free a second place
	c, _ := tracer.admit(h, "c", true)
	if c == nil {
		t.Fatal("request after a finish was not traced")
	}
	if tr, _ := tracer.admit(h, "d", true); tr != nil {
		t.Fatal("double finish freed two places")
	}
	m := tracer.metrics()
	if m.Traced != 3 || m.Suppressed[traceSuppressBudget] != 4 || m.Active != 2 {
		t.Errorf("metrics = %+v, want 3 traced, 4 budget suppressions, 2 active", m)
	}
	b.finish()
	c.finish()
	if err := tracer.wait(t.Context()); err != nil {
		t.Fatal(err)
	}
	if m := tracer.metrics(); m.Written != 3 {
		t.Errorf("after wait, %d traces written, want 3", m.Written)
	}
}

func TestParseTraceparent(t *testing.T) {
	for _, tt := range []struct {
		in            string
		trace, parent string
		ok            bool
	}{
		{"00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01", "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7", true},
		{"00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00", "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7", true},
		{"01-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-extra", "4bf92f3577b34da6a3ce929d0e0e4736", "00f067aa0ba902b7", true},
		{"00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01-extra", "", "", false},
		{"ff-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01", "", "", false},
		{"00-00000000000000000000000000000000-00f067aa0ba902b7-01", "", "", false},
		{"00-4bf92f3577b34da6a3ce929d0e0e4736-0000000000000000-01", "", "", false},
		{"00-4BF92F3577B34DA6A3CE929D0E0E4736-00f067aa0ba902b7-01", "", "", false},
		{"00-4bf92f3577b34da6a3ce929d0e0e47-00f067aa0ba902b7-01", "", "", false},
		{"", "", "", false},
	} {
		trace, parent, ok := parseTraceparent(tt.in)
		if trace != tt.trace || parent != tt.parent || ok != tt.ok {
			t.Errorf("parseTraceparent(%q) = %q, %q, %v; want %q, %q, %v", tt.in, trace, parent, ok, tt.trace, tt.parent, tt.ok)
		}
	}
}

func TestRequestTraceAdoptsTraceparent(t *testing.T) {
	const tp = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, MaxConcurrent: 4, Dir: t.TempDir()}, true)
	tr, _ := tracer.admit(traceHeaders(traceHeader, "iket", "traceparent", tp), "a", true)
	if tr.TraceID != "4bf92f3577b34da6a3ce929d0e0e4736" || tr.ParentSpanID != "00f067aa0ba902b7" {
		t.Errorf("trace %s parent %s, want the traceparent's", tr.TraceID, tr.ParentSpanID)
	}
	resp := http.Header{}
	setTraceHeaders(resp, tr, "")
	if got, want := resp.Get("traceresponse"), "00-4bf92f3577b34da6a3ce929d0e0e4736-"+tr.SpanID+"-01"; got != want {
		t.Errorf("traceresponse = %q, want %q", got, want)
	}
	minted, _ := tracer.admit(traceHeaders(traceHeader, "iket", "traceparent", "garbage"), "b", true)
	if minted.TraceID == tr.TraceID || minted.ParentSpanID != "" {
		t.Errorf("invalid traceparent: trace %s parent %q, want a new trace and no parent", minted.TraceID, minted.ParentSpanID)
	}
	// The sampled flag alone does not turn tracing on.
	if plain, reason := tracer.admit(traceHeaders("traceparent", tp), "c", true); plain != nil || reason != "" {
		t.Errorf("traceparent without %s: admit = %v, %q; want untraced", traceHeader, plain != nil, reason)
	}
	tr.finish()
	minted.finish()
	waitDone(t, tr)
	waitDone(t, minted)
}

func TestPlanTracedStepRingFull(t *testing.T) {
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, MaxStepsPerSecond: 100, Dir: t.TempDir()}, true)
	tr, _ := tracer.admit(traceHeaders(traceHeader, "iket"), "a", true)
	ring := newTraceRing(1)
	members := []stepTraceMember{{trace: tr, rows: 1, phase: "decode"}}
	now := time.Now()
	slot, live := planTracedStep(1, members, ring, now)
	if slot != 0 || len(live) != 1 {
		t.Fatalf("first step: slot %d, %d members; want slot 0, 1 member", slot, len(live))
	}
	done := make(chan int)
	go func() {
		s, _ := planTracedStep(2, members, ring, now)
		done <- s
	}()
	select {
	case s := <-done:
		if s != -1 {
			t.Fatalf("step with the ring full got slot %d, want -1", s)
		}
	case <-time.After(5 * time.Second):
		t.Fatal("planTracedStep blocked with the ring full")
	}
	ring.release(slot)
	tr.endStep(nil, nil)
	if s, _ := planTracedStep(3, members, ring, now); s != 0 {
		t.Fatalf("step after release got slot %d, want 0", s)
	}
	ring.release(0)
	tr.endStep(nil, nil)
	if got := tr.scheduledSteps(); !slices.Equal(got, []int64{1, 2, 3}) {
		t.Errorf("scheduled steps %v, want [1 2 3]", got)
	}
	if n := tracer.metrics().Suppressed[traceSuppressRingFull]; n != 1 {
		t.Errorf("ring_full suppressions = %d, want 1", n)
	}
	tr.finish()
	waitDone(t, tr)
}

func TestPlanTracedStepRate(t *testing.T) {
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, MaxStepsPerSecond: 2, Dir: t.TempDir()}, true)
	tr, _ := tracer.admit(traceHeaders(traceHeader, "iket"), "a", true)
	ring := newTraceRing(4)
	members := []stepTraceMember{{trace: tr, rows: 1, phase: "decode"}}
	now := time.Now()
	var got []bool
	for i, at := range []time.Time{now, now, now, now.Add(time.Second)} {
		slot, _ := planTracedStep(int64(i), members, ring, at)
		got = append(got, slot >= 0)
		if slot >= 0 {
			ring.release(slot)
			tr.endStep(nil, nil)
		}
	}
	if want := []bool{true, true, false, true}; !slices.Equal(got, want) {
		t.Errorf("traced = %v, want %v", got, want)
	}
	if n := tracer.metrics().Suppressed[traceSuppressStepRate]; n != 1 {
		t.Errorf("step_rate suppressions = %d, want 1", n)
	}
	tr.finish()
	waitDone(t, tr)
}

// TestRequestTraceWrite checks that finish waits for a pending step and
// writes the request span and the step's spans to <dir>/<trace-id>.jsonl.
func TestRequestTraceWrite(t *testing.T) {
	dir := t.TempDir()
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, Dir: dir}, true)
	tr, _ := tracer.admit(traceHeaders(traceHeader, "iket", "traceparent", "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"), "req-1", true)
	ring := newTraceRing(1)
	slot, _ := planTracedStep(7, []stepTraceMember{{trace: tr, rows: 1, phase: "decode"}}, ring, time.Now())
	if slot < 0 {
		t.Fatal("step was not traced")
	}
	tr.finish()
	select {
	case <-tr.done:
		t.Fatal("trace written with a step pending")
	case <-time.After(50 * time.Millisecond):
	}
	step := cudaprof.Span{TraceID: tr.TraceID, SpanID: "1111111111111111", ParentID: tr.SpanID, Name: "llama_infer.step.decode", Start: 1, End: 2,
		Attrs: map[string]any{"span_kind": cudaprof.SpanKindStep, "step.index": 7, "request.id": "req-1"}}
	tr.endStep([]cudaprof.Span{step}, nil)
	waitDone(t, tr)
	if tr.err != nil {
		t.Fatal(tr.err)
	}
	if want := filepath.Join(dir, tr.TraceID+".jsonl"); tr.path != want {
		t.Errorf("path %s, want %s", tr.path, want)
	}
	data, err := os.ReadFile(tr.path)
	if err != nil {
		t.Fatal(err)
	}
	spans, err := cudaprof.ReadSpansJSONL(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	if len(spans) != 2 || spans[0].Name != "llama_infer.request" || spans[0].ParentID != "00f067aa0ba902b7" || spans[1].SpanID != step.SpanID {
		t.Fatalf("spans = %+v, want the request span under the traceparent and the step span", spans)
	}
	for k, want := range map[string]string{"request.steps": "1", "request.traced_steps": "1", "request.id": "req-1", "span_kind": "request"} {
		if got := fmt.Sprint(spans[0].Attrs[k]); got != want {
			t.Errorf("%s = %v, want %s", k, got, want)
		}
	}
	if stats := inspectTrace(t, spans); stats.ByKind[cudaprof.SpanKindRequest] != 1 {
		t.Errorf("request spans = %d, want 1", stats.ByKind[cudaprof.SpanKindRequest])
	}
	if m := tracer.metrics(); m.Written != 1 {
		t.Errorf("written = %d, want 1", m.Written)
	}
}

// TestChatCompletionTraceHeaderWithoutFlag sends the header to a server
// started without -trace-requests: the request is served untraced, with no
// trace ID and a suppressed reason.
func TestChatCompletionTraceHeaderWithoutFlag(t *testing.T) {
	cfg := Config{Name: "test"}
	srv := NewTelemetryServer(nil, cfg)
	defer srv.Close()
	for _, h := range []http.Header{traceHeaders(), traceHeaders(traceHeader, "iket")} {
		req := httptest.NewRequest(http.MethodPost, "/v1/chat/completions", bytes.NewReader([]byte(`{"max_tokens":1}`)))
		for k, v := range h {
			req.Header[k] = v
		}
		rec := httptest.NewRecorder()
		srv.ServeHTTP(rec, req)
		if rec.Code != http.StatusOK {
			t.Fatalf("status %d: %s", rec.Code, rec.Body)
		}
		if id := rec.Header().Get(traceIDHeader); id != "" {
			t.Errorf("%s = %q, want none", traceIDHeader, id)
		}
		want := ""
		if h.Get(traceHeader) != "" {
			want = "suppressed;reason=" + traceSuppressDisabled
		}
		if got := rec.Header().Get(traceHeader); got != want {
			t.Errorf("%s = %q, want %q", traceHeader, got, want)
		}
	}
	if n := srv.tracer.metrics().Suppressed[traceSuppressDisabled]; n != 1 {
		t.Errorf("disabled suppressions = %d, want 1", n)
	}
}

// TestJoinStepHoldsTraceOpen finishes a request between joining a step and
// the step's spans arriving. The trace must wait for the step: when joining
// and holding the trace open took two locks, finish could write the trace
// between them and the step's spans were lost.
func TestJoinStepHoldsTraceOpen(t *testing.T) {
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, Dir: t.TempDir()}, true)
	tr, _ := tracer.admit(traceHeaders(traceHeader, "iket"), "req", true)
	if !tr.joinStep(3) {
		t.Fatal("joinStep on a live request = false")
	}
	tr.finish()
	select {
	case <-tr.done:
		t.Fatal("trace written while a joined step was pending")
	case <-time.After(50 * time.Millisecond):
	}
	step := cudaprof.Span{TraceID: tr.TraceID, SpanID: "2222222222222222", ParentID: tr.SpanID, Name: "llama_infer.step.decode", Start: 1, End: 2}
	tr.endStep([]cudaprof.Span{step}, nil)
	waitDone(t, tr)
	if tr.err != nil {
		t.Fatal(tr.err)
	}
	data, err := os.ReadFile(tr.path)
	if err != nil {
		t.Fatal(err)
	}
	if !bytes.Contains(data, []byte(step.SpanID)) {
		t.Error("trace lacks the step that was joined before finish")
	}

	// A suppressed step releases the trace too.
	tr2, _ := tracer.admit(traceHeaders(traceHeader, "iket"), "req2", true)
	tr2.joinStep(4)
	tr2.finish()
	tr2.suppressStep(traceSuppressRingFull)
	select {
	case <-tr2.done:
	case <-time.After(5 * time.Second):
		t.Fatal("suppressed step left the trace open")
	}
}

// TestJoinStepAfterFinish checks that a finished request takes no part in
// later steps: it is not recorded, and the step does not take a buffer.
func TestJoinStepAfterFinish(t *testing.T) {
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, MaxStepsPerSecond: 100, Dir: t.TempDir()}, true)
	tr, _ := tracer.admit(traceHeaders(traceHeader, "iket"), "a", true)
	tr.finish()
	waitDone(t, tr)
	if tr.joinStep(1) {
		t.Error("joinStep on a finished request = true")
	}
	ring := newTraceRing(1)
	if slot, live := planTracedStep(2, []stepTraceMember{{trace: tr, rows: 1, phase: "decode"}}, ring, time.Now()); slot != -1 || live != nil {
		t.Errorf("step of a finished request: slot %d, members %d; want -1, 0", slot, len(live))
	}
	if _, ok := ring.acquire(); !ok {
		t.Error("step of a finished request took the ring buffer")
	}
	if got := tr.scheduledSteps(); len(got) != 0 {
		t.Errorf("finished request recorded steps %v", got)
	}
	if m := tracer.metrics(); m.TracedSteps != 0 {
		t.Errorf("traced steps = %d, want 0", m.TracedSteps)
	}
}

func TestServeStepTracePlan(t *testing.T) {
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, MaxConcurrent: 4, Dir: t.TempDir()}, true)
	h := traceHeaders(traceHeader, "iket")
	a, _ := tracer.admit(h, "a", true)
	b, _ := tracer.admit(h, "b", true)
	c, _ := tracer.admit(h, "c", true)
	p := newServeStepTrace(4, []*requestTrace{nil, a, nil, b})
	p.addPrompt(nil, 4, 3)
	p.addPrompt(c, 7, 5)
	want := []stepTraceMember{
		{trace: a, firstRow: 1, rows: 1, phase: "decode"},
		{trace: b, firstRow: 3, rows: 1, phase: "decode"},
		{trace: c, firstRow: 7, rows: 5, phase: "prefill"},
	}
	if !slices.Equal(p.members, want) {
		t.Errorf("members %+v, want %+v", p.members, want)
	}
	if p.decodeRows != 4 || p.prefillRows != 8 || p.prompts != 2 {
		t.Errorf("decode %d prefill %d prompts %d, want 4 8 2", p.decodeRows, p.prefillRows, p.prompts)
	}
	states := []*continuousbatch.State{nil, {Trace: a}, {}, {Trace: "not a trace"}, {Trace: b}}
	if got, want := stateTraces(states), []*requestTrace{nil, a, nil, nil, b}; !slices.Equal(got, want) {
		t.Errorf("stateTraces = %v, want %v", got, want)
	}
	for _, tr := range []*requestTrace{a, b, c} {
		tr.finish()
		waitDone(t, tr)
	}
}

// traceBackend is a scriptBackend that records the trace each state
// carries into prefill and decode.
type traceBackend struct {
	scriptBackend
	mu   sync.Mutex
	seen map[string][]any // request ID -> State.Trace per call
}

func (b *traceBackend) record(states ...*continuousbatch.State) {
	b.mu.Lock()
	defer b.mu.Unlock()
	for _, s := range states {
		b.seen[s.ID] = append(b.seen[s.ID], s.Trace)
	}
}

func (b *traceBackend) Prefill(ctx context.Context, state *continuousbatch.State) (continuousbatch.Token, error) {
	b.record(state)
	return b.scriptBackend.Prefill(ctx, state)
}

func (b *traceBackend) PrefillBatch(requests []continuousbatch.PrefillRequest) []continuousbatch.Result {
	for _, r := range requests {
		b.record(r.State)
	}
	return b.scriptBackend.PrefillBatch(requests)
}

func (b *traceBackend) DecodeBatch(ctx context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	b.record(states...)
	return b.scriptBackend.DecodeBatch(ctx, states)
}

// TestCompletionCarriesTrace sends a traced and an untraced completion,
// streamed and not, through the HTTP handler to the continuous scheduler.
// Every prefill and decode of the traced request must carry its trace, and
// the untraced request's state must carry none (a nil interface, not a
// typed nil).
func TestCompletionCarriesTrace(t *testing.T) {
	for _, stream := range []bool{false, true} {
		t.Run(fmt.Sprintf("stream=%v", stream), func(t *testing.T) {
			backend := &traceBackend{scriptBackend: scriptBackend{text: "abcdefgh"}, seen: map[string][]any{}}
			srv := NewTelemetryServer(&ModelEngine{}, Config{Name: "test"})
			sched, err := continuousbatch.New(backend, continuousbatch.Config{MaxActive: 2, MaxQueue: 2, MaxBatch: 2, TokenBuffer: 16})
			if err != nil {
				t.Fatal(err)
			}
			t.Cleanup(func() { _ = sched.Close() })
			srv.continuous = sched
			srv.tracer = newRequestTracer(requestTraceOptions{Enabled: true, Dir: t.TempDir()}, true)
			post := func(user string, h http.Header) http.Header {
				body := fmt.Sprintf(`{"prompt":"p","max_tokens":4,"ignore_eos":true,"stream":%v,"user":%q}`, stream, user)
				req := httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(body))
				for k, v := range h {
					req.Header[k] = v
				}
				w := httptest.NewRecorder()
				srv.ServeHTTP(w, req)
				if w.Code != http.StatusOK {
					t.Fatalf("status %d: %s", w.Code, w.Body)
				}
				return w.Header()
			}
			traced := post("traced", traceHeaders(traceHeader, "iket"))
			id := traced.Get(traceIDHeader)
			if id == "" {
				t.Fatalf("traced request got no %s; %s: %q", traceIDHeader, traceHeader, traced.Get(traceHeader))
			}
			plain := post("plain", nil)
			if got := plain.Get(traceIDHeader); got != "" {
				t.Errorf("untraced request got %s %s", traceIDHeader, got)
			}

			backend.mu.Lock()
			defer backend.mu.Unlock()
			if len(backend.seen) != 2 {
				t.Fatalf("backend saw %d requests, want 2", len(backend.seen))
			}
			var tracedCalls, plainCalls int
			for _, calls := range backend.seen {
				first, _ := calls[0].(*requestTrace)
				switch {
				case first != nil && first.TraceID == id:
					tracedCalls = len(calls)
					for i, c := range calls {
						if c != any(first) {
							t.Errorf("traced call %d carried %v, want the request's trace", i, c)
						}
					}
					waitDone(t, first)
				default:
					plainCalls = len(calls)
					for i, c := range calls {
						if c != nil {
							t.Errorf("untraced call %d carried %T %v, want nil", i, c, c)
						}
					}
				}
			}
			// One prefill and three decodes each.
			if tracedCalls != 4 || plainCalls != 4 {
				t.Errorf("backend calls: traced %d, untraced %d; want 4 each", tracedCalls, plainCalls)
			}
		})
	}
}

func TestParseRequestTraceOptions(t *testing.T) {
	for _, tt := range []struct {
		in    string
		level string
		sub   bool
		ok    bool
	}{
		{"iket", IKETLevelAllWarps, false, true},
		{"IKET=sub", IKETLevelAllWarps, true, true},
		{"iket;level=exemplar", IKETLevelExemplar, false, true},
		{"iket=sub;level=kernel", IKETLevelKernel, false, true},
		{"iket;max_spans=0;layers=2", IKETLevelAllWarps, false, true},
		{"sub", "", false, false},
		{"iket;nope=1", "", false, false},
		{"iket=kernel", "", false, false},
		{"iket:sub", "", false, false},
		{"iketx", "", false, false},
	} {
		opts, ok := parseRequestTraceOptions(tt.in)
		if ok != tt.ok || ok && (opts.Level != tt.level || opts.SubStages != tt.sub || opts.Perfetto) {
			t.Errorf("parseRequestTraceOptions(%q) = level %q sub %v perfetto %v, %v; want %q %v false, %v", tt.in, opts.Level, opts.SubStages, opts.Perfetto, ok, tt.level, tt.sub, tt.ok)
		}
	}
}
