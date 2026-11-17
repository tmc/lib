//go:build !tpu

package main

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/examples/internal/continuousbatch"
	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// phaseNames are the phase spans of a request that generated more than one
// token through the scheduler.
var phaseNames = []string{"tokenize", "queue_wait", "prefill", "ttft", "decode_loop", "finish"}

// slowDecodeBackend is a scriptBackend whose decode steps take a while, so
// that concurrent requests queue.
type slowDecodeBackend struct {
	scriptBackend
	step time.Duration
}

func (b *slowDecodeBackend) DecodeBatch(ctx context.Context, states []*continuousbatch.State) []continuousbatch.Result {
	time.Sleep(b.step)
	return b.scriptBackend.DecodeBatch(ctx, states)
}

// phaseSettings returns a settings manager with the given bootstrap flags.
func phaseSettings(t *testing.T, flags map[string]string) *servesettings.Manager {
	t.Helper()
	values, sources, err := servesettings.BootstrapValues(flags, nil)
	if err != nil {
		t.Fatal(err)
	}
	m, err := servesettings.New(servesettings.Options{Bootstrap: values, BootstrapSources: sources})
	if err != nil {
		t.Fatal(err)
	}
	return m
}

func getTraceMetrics(t *testing.T, srv *TelemetryServer) phaseTraceMetrics {
	t.Helper()
	w := httptest.NewRecorder()
	srv.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/debug/traces", nil))
	var m struct {
		Phases phaseTraceMetrics `json:"phases"`
	}
	if err := json.Unmarshal(w.Body.Bytes(), &m); err != nil {
		t.Fatalf("/debug/traces: %v: %s", err, w.Body)
	}
	return m.Phases
}

// TestRequestPhaseTraceConcurrent serves 64 concurrent requests, half of
// them streamed, with the phase-only trace set by its serving setting, and
// checks that every request has a request span with every phase span, that
// the phases tile the request, and that requesttrace's mapping finds every
// phase.
func TestRequestPhaseTraceConcurrent(t *testing.T) {
	const requests, maxTokens = 64, 4
	out := filepath.Join(t.TempDir(), "phases.jsonl")
	srv := NewTelemetryServer(nil, Config{Name: "test", Settings: phaseSettings(t, map[string]string{"trace-request-phases-out": out, "trace-request-phases-queue": "128"})})
	if srv.phases == nil {
		t.Fatalf("trace.request_phases_out set but no phase tracer: %v", srv.continuousInitErr)
	}
	sched, err := continuousbatch.New(&slowDecodeBackend{scriptBackend: scriptBackend{text: "abcdefgh"}, step: time.Millisecond},
		continuousbatch.Config{MaxActive: 16, MaxQueue: requests, MaxBatch: 16, TokenBuffer: 16})
	if err != nil {
		t.Fatal(err)
	}
	srv.continuous = sched

	ids := make([]string, requests)
	var wg sync.WaitGroup
	for i := range requests {
		wg.Go(func() {
			body := fmt.Sprintf(`{"prompt":"p%d","max_tokens":%d,"ignore_eos":true,"stream":%v}`, i, maxTokens, i%2 == 0)
			w := httptest.NewRecorder()
			srv.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(body)))
			if w.Code != http.StatusOK {
				t.Errorf("request %d: status %d: %s", i, w.Code, w.Body)
				return
			}
			if i%2 == 0 {
				ids[i] = sseID(t, w.Body.String())
			} else {
				var resp ChatCompletionResponse
				if err := json.Unmarshal(w.Body.Bytes(), &resp); err != nil {
					t.Error(err)
				}
				ids[i] = resp.ID
			}
		})
	}
	wg.Wait()
	if m := getTraceMetrics(t, srv); !m.Enabled || m.Started != requests || m.Dropped != 0 {
		t.Errorf("metrics before close %+v", m)
	}
	if err := srv.Close(); err != nil {
		t.Fatal(err)
	}
	if m := srv.phases.metrics(); m.Started != requests || m.Queued != requests || m.Written != requests || m.Dropped != 0 || m.WriteErrors != 0 {
		t.Errorf("metrics after close %+v", m)
	}

	f, err := os.Open(out)
	if err != nil {
		t.Fatal(err)
	}
	defer f.Close()
	spans, err := cudaprof.ReadSpansJSONL(f)
	if err != nil {
		t.Fatal(err)
	}
	children := make(map[string]map[string]cudaprof.Span)
	var roots []cudaprof.Span
	for _, s := range spans {
		if s.ParentID == "" {
			roots = append(roots, s)
			continue
		}
		if children[s.ParentID] == nil {
			children[s.ParentID] = make(map[string]cudaprof.Span)
		}
		children[s.ParentID][strings.TrimPrefix(s.Name, "llama_infer.request.")] = s
	}
	if len(roots) != requests {
		t.Fatalf("%d request spans, want %d", len(roots), requests)
	}
	seen := make(map[string]bool)
	for _, root := range roots {
		id, _ := root.Attrs["request.id"].(string)
		seen[id] = true
		phases := children[root.SpanID]
		for _, name := range phaseNames {
			if _, ok := phases[name]; !ok {
				t.Errorf("request %s has no %s span", id, name)
			}
		}
		if len(phases) != len(phaseNames) {
			t.Errorf("request %s has %d phase spans, want %d", id, len(phases), len(phaseNames))
		}
		if t.Failed() {
			continue
		}
		// The phases tile the request from submission to its end.
		for _, c := range []struct{ a, b string }{{"queue_wait", "prefill"}, {"prefill", "decode_loop"}, {"decode_loop", "finish"}} {
			if phases[c.a].End != phases[c.b].Start {
				t.Errorf("request %s: %s ends at %d, %s starts at %d", id, c.a, phases[c.a].End, c.b, phases[c.b].Start)
			}
		}
		if ttft := phases["ttft"]; ttft.Start != root.Start || ttft.End != phases["prefill"].End {
			t.Errorf("request %s: ttft [%d,%d], want [%d,%d]", id, ttft.Start, ttft.End, root.Start, phases["prefill"].End)
		}
		if phases["finish"].End != root.End || phases["queue_wait"].Start < phases["tokenize"].End {
			t.Errorf("request %s: phases do not lie in the request", id)
		}
		if got := root.Attrs["request.queue_end"]; got != phaseQueueEndScheduler {
			t.Errorf("request %s: request.queue_end %v, want %s", id, got, phaseQueueEndScheduler)
		}
	}
	for i, id := range ids {
		if !seen[id] {
			t.Errorf("request %d (%s) has no trace", i, id)
		}
	}

	if _, err := cudaprof.InspectExport(spans); err != nil {
		t.Errorf("InspectExport: %v", err)
	}
	mapped, err := cudaprof.MapRequestSpans(cudaprof.EngineLlamaInfer, spans)
	if err != nil {
		t.Fatal(err)
	}
	for _, m := range mapped {
		for _, k := range []string{cudaprof.RequestQueueKey, cudaprof.RequestPrefillKey, cudaprof.RequestTTFTKey, cudaprof.RequestDecodeKey, cudaprof.RequestE2EKey} {
			if _, ok := m.Attrs[k]; !ok {
				t.Errorf("mapped request %v has no %s", m.Attrs[cudaprof.RequestIDKey], k)
			}
		}
		if n := m.Attrs[cudaprof.RequestOutputTokensKey]; n != uint64(maxTokens) {
			t.Errorf("mapped request %v: %v output tokens, want %d", m.Attrs[cudaprof.RequestIDKey], n, maxTokens)
		}
	}
}

// sseID returns the id of the first event of a streamed response.
func sseID(t *testing.T, body string) string {
	t.Helper()
	for line := range strings.Lines(body) {
		data, ok := strings.CutPrefix(strings.TrimSpace(line), "data: ")
		if !ok || data == "[DONE]" {
			continue
		}
		var chunk struct{ ID string }
		if err := json.Unmarshal([]byte(data), &chunk); err == nil && chunk.ID != "" {
			return chunk.ID
		}
	}
	t.Errorf("no id in stream %q", body)
	return ""
}

// TestRequestPhaseTraceOff checks that the mode is off by default: no
// tracer, State.Trace stays nil, and /debug/traces says so.
func TestRequestPhaseTraceOff(t *testing.T) {
	srv := NewTelemetryServer(nil, Config{Name: "test", Settings: phaseSettings(t, nil)})
	if srv.phases != nil || srv.continuousInitErr != nil {
		t.Fatalf("trace.request_phases_out unset: phase tracer %v, init error %v", srv.phases != nil, srv.continuousInitErr)
	}
	backend := &traceBackend{scriptBackend: scriptBackend{text: "ab"}, seen: map[string][]any{}}
	sched, err := continuousbatch.New(backend, continuousbatch.Config{MaxActive: 1, MaxQueue: 1, MaxBatch: 1, TokenBuffer: 4})
	if err != nil {
		t.Fatal(err)
	}
	srv.continuous = sched
	defer srv.Close()
	w := httptest.NewRecorder()
	srv.ServeHTTP(w, httptest.NewRequest(http.MethodPost, "/v1/completions", strings.NewReader(`{"prompt":"p","max_tokens":2}`)))
	if w.Code != http.StatusOK {
		t.Fatalf("status %d: %s", w.Code, w.Body)
	}
	backend.mu.Lock()
	for _, calls := range backend.seen {
		for _, c := range calls {
			if c != nil {
				t.Errorf("untraced request carried %T", c)
			}
		}
	}
	backend.mu.Unlock()
	if m := getTraceMetrics(t, srv); m.Enabled {
		t.Errorf("/debug/traces phases %+v, want disabled", m)
	}
}

// blockingSink blocks its first Write until release is closed.
type blockingSink struct {
	entered chan struct{}
	release chan struct{}
	once    sync.Once
	mu      sync.Mutex
	data    strings.Builder
}

func (s *blockingSink) Write(p []byte) (int, error) {
	s.once.Do(func() {
		close(s.entered)
		<-s.release
	})
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.data.Write(p)
}

func (s *blockingSink) Close() error { return nil }

func testPhaseRecord(id string) phaseRecord {
	t0 := time.Unix(1000, 0)
	return phaseRecord{traceID: randomHexID(16), spanID: randomHexID(8), requestID: id, method: "POST", route: "/v1/completions",
		arrival: t0, queued: t0, scheduled: t0, firstToken: t0.Add(time.Millisecond), lastToken: t0.Add(2 * time.Millisecond), end: t0.Add(3 * time.Millisecond), outputTokens: 2}
}

// TestRequestPhaseTraceQueueFull stalls the exporter's file and checks that
// finishing requests neither blocks nor grows the queue: those that do not
// fit are dropped and counted, and the rest are written once the file
// accepts writes.
func TestRequestPhaseTraceQueueFull(t *testing.T) {
	const queue, extra = 2, 50
	sink := &blockingSink{entered: make(chan struct{}), release: make(chan struct{})}
	tr := startPhaseTracer("sink", sink, queue)
	tr.enqueue(testPhaseRecord("first"))
	<-sink.entered // the exporter holds "first" and waits on the file

	finished := make(chan struct{})
	go func() {
		defer close(finished)
		for i := range queue + extra {
			tr.enqueue(testPhaseRecord(fmt.Sprint(i)))
		}
	}()
	select {
	case <-finished:
	case <-time.After(5 * time.Second):
		t.Fatal("enqueue blocked on a stalled exporter")
	}
	if m := tr.metrics(); m.Queued != queue+1 || m.Dropped != extra {
		t.Errorf("stalled: queued %d dropped %d, want %d and %d", m.Queued, m.Dropped, queue+1, extra)
	}
	close(sink.release)
	if err := tr.close(context.Background()); err != nil {
		t.Fatal(err)
	}
	tr.enqueue(testPhaseRecord("late"))
	if m := tr.metrics(); m.Written != queue+1 || m.Dropped != extra+1 {
		t.Errorf("closed: written %d dropped %d, want %d and %d", m.Written, m.Dropped, queue+1, extra+1)
	}
	spans, err := cudaprof.ReadSpansJSONL(strings.NewReader(sink.data.String()))
	if err != nil {
		t.Fatal(err)
	}
	roots := 0
	for _, s := range spans {
		if s.ParentID == "" {
			roots++
		}
	}
	if roots != queue+1 {
		t.Errorf("%d requests written, want %d", roots, queue+1)
	}
}

func TestPhaseRecordSpans(t *testing.T) {
	t0 := time.Unix(1000, 0)
	at := func(ms int) time.Time { return t0.Add(time.Duration(ms) * time.Millisecond) }
	type span struct{ a, b int }
	for _, tt := range []struct {
		name     string
		rec      phaseRecord
		want     map[string]span // phase -> [start, end] ms; others absent
		queueEnd any
	}{
		{"backend step ends the queue",
			phaseRecord{arrival: at(0), tokenStart: at(1), tokenEnd: at(2), queued: at(3), scheduled: at(4), prefillStep: at(6), firstToken: at(20), lastToken: at(50), end: at(52)},
			map[string]span{"tokenize": {1, 2}, "queue_wait": {3, 6}, "prefill": {6, 20}, "ttft": {0, 20}, "decode_loop": {20, 50}, "finish": {50, 52}}, phaseQueueEndBackend},
		{"scheduler ends the queue",
			phaseRecord{arrival: at(0), queued: at(3), scheduled: at(4), firstToken: at(20), lastToken: at(20), end: at(21)},
			map[string]span{"queue_wait": {3, 4}, "prefill": {4, 20}, "ttft": {0, 20}, "decode_loop": {20, 20}, "finish": {20, 21}}, phaseQueueEndScheduler},
		{"canceled in the queue",
			phaseRecord{arrival: at(0), queued: at(3), end: at(9), err: "context canceled"},
			map[string]span{"queue_wait": {3, 9}}, nil},
		{"failed in prefill",
			phaseRecord{arrival: at(0), queued: at(3), scheduled: at(4), end: at(9), err: "prefill: boom"},
			map[string]span{"queue_wait": {3, 4}, "prefill": {4, 9}}, phaseQueueEndScheduler},
	} {
		t.Run(tt.name, func(t *testing.T) {
			r := tt.rec
			r.traceID, r.spanID, r.requestID, r.method, r.route = "00112233445566778899aabbccddeeff", "0011223344556677", "r", "POST", "/v1/completions"
			spans := r.spans()
			root := spans[0]
			if root.Attrs["span_kind"] != cudaprof.SpanKindRequest || root.Attrs["engine"] != cudaprof.EngineLlamaInfer || root.Start != uint64(at(0).UnixNano()) || root.End != uint64(r.end.UnixNano()) {
				t.Errorf("root %s %d..%d %v", root.Name, root.Start, root.End, root.Attrs)
			}
			if got := root.Attrs["request.queue_end"]; got != tt.queueEnd {
				t.Errorf("request.queue_end %v, want %v", got, tt.queueEnd)
			}
			if r.err != "" && root.Attrs["error"] != r.err {
				t.Errorf("error %v, want %q", root.Attrs["error"], r.err)
			}
			got := make(map[string]span)
			for _, s := range spans[1:] {
				if s.ParentID != root.SpanID {
					t.Errorf("%s parent %s", s.Name, s.ParentID)
				}
				got[strings.TrimPrefix(s.Name, "llama_infer.request.")] = span{int((s.Start - root.Start) / 1e6), int((s.End - root.Start) / 1e6)}
			}
			if len(got) != len(tt.want) {
				t.Errorf("phases %v, want %v", got, tt.want)
			}
			for name, w := range tt.want {
				if g, ok := got[name]; !ok || g != w {
					t.Errorf("%s = %v (present %v), want %v", name, g, ok, w)
				}
			}
		})
	}
}

// TestPhaseTraceThroughRequestTrace checks that a request that is also
// IKET-traced still reaches its phase trace through State.Trace.
func TestPhaseTraceThroughRequestTrace(t *testing.T) {
	p := &phaseTrace{}
	var trace any = &requestTrace{phase: p}
	o, ok := trace.(continuousbatch.PrefillObserver)
	if !ok {
		t.Fatal("*requestTrace is not a PrefillObserver")
	}
	now := time.Now()
	o.PrefillStarted(now)
	phaseOf(trace).prefillStep(now.Add(time.Millisecond))
	if !p.rec.scheduled.Equal(now) || !p.rec.prefillStep.Equal(now.Add(time.Millisecond)) {
		t.Errorf("scheduled %v prefill step %v", p.rec.scheduled, p.rec.prefillStep)
	}
	if phaseOf(&requestTrace{}) != nil || phaseOf(nil) != nil {
		t.Error("phaseOf found a phase trace where there is none")
	}
}

// TestRequestPhaseTraceOpenError checks that an unwritable output fails
// server start rather than serving untraced.
func TestRequestPhaseTraceOpenError(t *testing.T) {
	out := filepath.Join(t.TempDir(), "missing", "phases.jsonl")
	srv := NewTelemetryServer(nil, Config{Name: "test", Settings: phaseSettings(t, map[string]string{"trace-request-phases-out": out})})
	if srv.continuousInitErr == nil {
		t.Fatalf("trace.request_phases_out %s opened", out)
	}
}
