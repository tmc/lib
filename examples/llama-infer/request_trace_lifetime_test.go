//go:build !tpu

package main

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

type requestTraceHostBackend struct {
	mu   sync.Mutex
	seen []any
}

func (b *requestTraceHostBackend) record(s *continuousbatch.State) {
	b.mu.Lock()
	b.seen = append(b.seen, s.Trace)
	b.mu.Unlock()
}
func (b *requestTraceHostBackend) Prefill(_ context.Context, s *continuousbatch.State) (continuousbatch.Token, error) {
	b.record(s)
	return continuousbatch.Token{ID: 1}, nil
}
func (b *requestTraceHostBackend) DecodeBatch(_ context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	out := make([]continuousbatch.Result, len(states))
	for i, s := range states {
		b.record(s)
		out[i].Token.ID = 2
	}
	return out
}
func (b *requestTraceHostBackend) Release(s *continuousbatch.State) { b.record(s) }
func TestGenerateLocalTraceReachesBackend(t *testing.T) {
	b := new(requestTraceHostBackend)
	scheduler, err := continuousbatch.New(b, continuousbatch.Config{MaxActive: 1, MaxBatch: 1})
	if err != nil {
		t.Fatal(err)
	}
	defer scheduler.Close()
	server := &TelemetryServer{continuous: scheduler}
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, Dir: t.TempDir()}, true)
	tr, _ := tracer.admit(traceHeaders(traceHeader, "iket"), "traced", true)
	for _, trace := range []*requestTrace{tr, nil} {
		b.mu.Lock()
		b.seen = nil
		b.mu.Unlock()
		if err = server.generateLocal(context.Background(), "req", "p", nil, 2, 2, nil, trace, nil, func(continuousbatch.Token) bool { return true }); err != nil {
			t.Fatal(err)
		}
		b.mu.Lock()
		seen := append([]any(nil), b.seen...)
		b.mu.Unlock()
		if len(seen) < 2 {
			t.Fatalf("backend saw %d calls", len(seen))
		}
		for _, got := range seen {
			if trace == nil {
				if got != nil {
					t.Fatal("untraced request carried a typed nil")
				}
			} else if got != tr {
				t.Fatal("generateLocal dropped the trace before the scheduler")
			}
		}
	}
	tr.finish()
	<-tr.done
}
func TestRequestTraceFinishWaitsForReservedStep(t *testing.T) {
	tracer := newRequestTracer(requestTraceOptions{Enabled: true, Dir: t.TempDir()}, true)
	tr, _ := tracer.admit(traceHeaders(traceHeader, "iket"), "req", true)
	if !tr.joinStepForPhase(7, "decode") {
		t.Fatal("step reservation rejected")
	}
	tr.finish()
	if tr.joinStepForPhase(8, "decode") {
		t.Fatal("finished request admitted a later step")
	}
	select {
	case <-tr.done:
		t.Fatal("request written before reserved step completed")
	case <-time.After(10 * time.Millisecond):
	}
	tr.endStep([]cudaprof.Span{{TraceID: tr.TraceID, SpanID: cudaprof.DeterministicSpanID("step"), ParentID: tr.SpanID, Name: "llama_infer.step.decode", Start: 1, End: 2, Attrs: map[string]any{"span_kind": "step"}}}, nil)
	select {
	case <-tr.done:
	case <-time.After(time.Second):
		t.Fatal("request did not finish after step completion")
	}
	if tr.err != nil {
		t.Fatal(tr.err)
	}
	if got := tr.steps; len(got) != 1 || got[0] != 7 {
		t.Fatal(got)
	}
}
