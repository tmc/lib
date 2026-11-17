//go:build linux && !tpu

package main

import (
	"bytes"
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/obs/cudaprof"
)

// requestTraceServer returns a server with request tracing on, over the
// model at LLAMA_MODEL_PATH.
func requestTraceServer(t *testing.T) (*TelemetryServer, *serveBackend) {
	t.Helper()
	return requestTraceServerRing(t, 2)
}

// requestTraceServerRing is requestTraceServer with ring device trace
// buffers.
func requestTraceServerRing(t *testing.T, ring int) (*TelemetryServer, *serveBackend) {
	t.Helper()
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	cfg.TraceRequests = requestTraceOptions{Enabled: true, Dir: t.TempDir(), MaxConcurrent: 1, MaxStepsPerSecond: 1000, Ring: ring}
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	srv := NewTelemetryServer(eng, cfg)
	t.Cleanup(func() { srv.Close() })
	if srv.continuousInitErr != nil {
		t.Fatal(srv.continuousInitErr)
	}
	b, ok := srv.continuousEngine.(*serveBackend)
	if !ok || !srv.tracer.supported {
		t.Fatalf("backend %T does not trace requests", srv.continuousEngine)
	}
	return srv, b
}

type traceReply struct {
	header http.Header
	tokens []int32
}

func postCompletion(t *testing.T, srv *TelemetryServer, prompt string, maxTokens int, h http.Header) traceReply {
	body, _ := json.Marshal(ChatCompletionRequest{Prompt: prompt, MaxTokens: maxTokens, IgnoreEOS: true})
	req := httptest.NewRequest(http.MethodPost, "/v1/completions", bytes.NewReader(body))
	for k, v := range h {
		req.Header[k] = v
	}
	rec := httptest.NewRecorder()
	srv.ServeHTTP(rec, req)
	if rec.Code != http.StatusOK {
		t.Errorf("status %d: %s", rec.Code, rec.Body)
		return traceReply{header: rec.Header()}
	}
	var resp ChatCompletionResponse
	if err := json.Unmarshal(rec.Body.Bytes(), &resp); err != nil {
		t.Error(err)
	}
	return traceReply{header: rec.Header(), tokens: resp.TokenIDs}
}

// primeTraceBuffers fills every ring buffer, on the device and in its
// pinned host copy, with the reset template, so that auditTraceBuffers can
// compare them whether or not a step used them.
func primeTraceBuffers(t *testing.T, rt *serveRequestTrace) {
	t.Helper()
	tmpl := make([]byte, rt.template.Len())
	err := rt.step.dev.WithContext(func() error {
		if err := rt.template.CopyToHost(tmpl); err != nil {
			return err
		}
		for i, b := range rt.bufs {
			if err := b.CopyFromHost(tmpl); err != nil {
				return err
			}
			host := rt.hosts[i].Slice()
			copy(host, tmpl)
			binary.LittleEndian.PutUint32(host[60:64], 0)
		}
		return nil
	})
	if err != nil {
		t.Fatalf("prime trace buffers: %v", err)
	}
}

// auditTraceBuffers reports an error if a ring buffer changed on the device
// since its last drain (or since primeTraceBuffers), as it does when an
// untraced step writes events into it. The step must be idle and its
// exports done. Neither side's sub-stage flag (header bytes 60-63) is
// compared: a traced step sets it on the device before it runs, and its
// drain copies it to the host.
func auditTraceBuffers(rt *serveRequestTrace) error {
	var bad []int
	for i, b := range rt.bufs {
		dev := make([]byte, b.Len())
		if err := rt.step.dev.WithContext(func() error { return b.CopyToHost(dev) }); err != nil {
			return fmt.Errorf("audit trace buffer %d: %w", i, err)
		}
		host := slices.Clone(rt.hosts[i].Slice())
		binary.LittleEndian.PutUint32(dev[60:64], 0)
		binary.LittleEndian.PutUint32(host[60:64], 0)
		if !bytes.Equal(dev, host) {
			bad = append(bad, i)
		}
	}
	if len(bad) > 0 {
		return fmt.Errorf("trace buffers %v changed after their traced step", bad)
	}
	return nil
}

// waitTraces waits until the tracer has written or failed to write n
// traces.
func waitTraces(t *testing.T, tracer *requestTracer, n uint64) {
	t.Helper()
	deadline := time.Now().Add(time.Minute)
	for {
		m := tracer.metrics()
		if m.Written+m.WriteErrors >= n {
			if m.WriteErrors > 0 {
				t.Fatalf("%d trace write errors", m.WriteErrors)
			}
			return
		}
		if time.Now().After(deadline) {
			t.Fatalf("traces not written after a minute: %+v", m)
		}
		time.Sleep(10 * time.Millisecond)
	}
}

// TestServeRequestTraceControl is the positive control for per-request
// tracing. It sends one traced request among 15 untraced ones. The traced
// request's file must hold a step span for each step it took part in (its
// prefill and one per decode token after the first), each with warp spans,
// and the warp spans on its row must carry its request.id; the untraced
// requests get no trace ID; and no ring buffer may change after its traced
// step, which it does if an untraced step writes events. The traced request
// asks for no span budget (max_spans=0): with sub-stages at all_warps a step
// is about 11000 spans, so the default budget of 32000 holds only two of
// its six steps and refuses the rest, which TestServeRequestTraceSpanBudget
// checks.
//
// Gate 4's mutant is a source edit: in serveRequestTrace.beforeLaunch,
// change "if words[want] == rt.cur {" to "if words[want] == rt.cur || want
// == 0 {", so serve_iket_prof is not nulled before an untraced step. The
// test must then fail.
func TestServeRequestTraceControl(t *testing.T) {
	// A ring of 2 suppresses a step as ring_full when export falls two
	// steps behind, which a loaded host does: the traced request then
	// took part in 6 steps and its trace held 5. Give every step of the
	// traced request its own buffer, so none can be suppressed.
	srv, b := requestTraceServerRing(t, 8)
	primeTraceBuffers(t, b.step.reqTrace)
	const (
		c           = 16
		tracedToks  = 6
		plainToks   = 24
		tracedInput = "The key to scalable AI architectures is"
	)
	// IKET records CTAs 0-3 only, so the traced request must sit in the
	// first rows: send it first and start the others once its first step
	// is traced, so its decode row comes before theirs.
	replies := make([]traceReply, c)
	var wg sync.WaitGroup
	wg.Add(1)
	go func() {
		defer wg.Done()
		replies[0] = postCompletion(t, srv, tracedInput, tracedToks, traceHeaders(traceHeader, "iket=sub;max_spans=0"))
	}()
	for deadline := time.Now().Add(time.Minute); srv.tracer.metrics().TracedSteps < 1; time.Sleep(time.Millisecond) {
		if time.Now().After(deadline) {
			wg.Wait()
			t.Fatalf("traced request's first step was not traced after a minute: %+v", srv.tracer.metrics())
		}
	}
	for i := 1; i < c; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			replies[i] = postCompletion(t, srv, fmt.Sprintf("Request %d asks about the weather in city number %d.", i, i), plainToks, nil)
		}()
	}
	wg.Wait()

	id := replies[0].header.Get(traceIDHeader)
	if id == "" {
		t.Fatalf("traced request got no %s; %s: %q", traceIDHeader, traceHeader, replies[0].header.Get(traceHeader))
	}
	for i, r := range replies[1:] {
		if got := r.header.Get(traceIDHeader); got != "" {
			t.Errorf("untraced request %d got %s %s", i+1, traceIDHeader, got)
		}
	}
	waitTraces(t, srv.tracer, 1)
	entries, _ := os.ReadDir(srv.tracer.opts.Dir)
	if len(entries) != 1 || entries[0].Name() != id+".jsonl" {
		t.Errorf("trace dir holds %v, want only %s.jsonl", entries, id)
	}
	data, err := os.ReadFile(filepath.Join(srv.tracer.opts.Dir, id+".jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	spans, err := cudaprof.ReadSpansJSONL(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	inspectTrace(t, spans)

	var request *cudaprof.Span
	for i := range spans {
		if spans[i].Attrs["span_kind"] == cudaprof.SpanKindRequest {
			request = &spans[i]
		}
	}
	if request == nil {
		t.Fatal("trace has no request span")
	}
	reqID := fmt.Sprint(request.Attrs["request.id"])
	children := map[string]int{} // step span ID -> iket stage spans under it
	ownRow := map[string]int{}   // step span ID -> warp spans tagged with the request
	parent := map[string]string{}
	for _, s := range spans {
		parent[s.SpanID] = s.ParentID
	}
	stepOf := func(id string) string {
		for range 8 {
			p := parent[id]
			if p == "" {
				return ""
			}
			if parent[p] == request.SpanID {
				return p
			}
			id = p
		}
		return ""
	}
	var traced []int64
	phases := map[string]int{}
	stepIDs := map[string]int64{}
	stepRows := map[string]int64{} // step span ID -> the request's first row
	for _, s := range spans {
		if s.TraceID != id {
			t.Errorf("span %s has trace %s, want %s", s.Name, s.TraceID, id)
		}
		if strings.HasPrefix(s.Name, "llama_infer.step.") {
			n, err := s.Attrs["step.index"].(json.Number).Int64()
			if err != nil {
				t.Fatalf("step span step.index %v: %v", s.Attrs["step.index"], err)
			}
			traced = append(traced, n)
			stepIDs[s.SpanID] = n
			row, err := s.Attrs["batch.row"].(json.Number).Int64()
			if err != nil {
				t.Fatalf("step %d batch.row %v: %v", n, s.Attrs["batch.row"], err)
			}
			stepRows[s.SpanID] = row
			phases[fmt.Sprint(s.Attrs["request.phase"])]++
			a := s.Attrs
			t.Logf("step %d %s: decode rows %v, prefill rows %v, prompts %v, request row %v (%v rows), decode %vns, export lag %vns",
				n, a["request.phase"], a["serve.decode_rows"], a["serve.prompt_rows"], a["serve.prompts"], a["batch.row"], a["request.rows"], a["serve.trace_decode_ns"], a["serve.trace_export_lag_ns"])
			continue
		}
		if fmt.Sprint(s.Attrs["span_kind"]) == cudaprof.SpanKindIKETStage {
			step := stepOf(s.SpanID)
			children[step]++
			if fmt.Sprint(s.Attrs["request.id"]) == reqID {
				ownRow[step]++
			}
		}
	}
	sort.Slice(traced, func(i, j int) bool { return traced[i] < traced[j] })
	t.Logf("trace %s: %d spans, traced steps %v, phases %v", id, len(spans), traced, phases)
	if got := fmt.Sprint(request.Attrs["request.steps"]); got != fmt.Sprint(len(traced)) {
		t.Errorf("request took part in %s steps, trace holds %d", got, len(traced))
	}
	for i := 1; i < len(traced); i++ {
		if traced[i] == traced[i-1] {
			t.Errorf("step %d appears twice", traced[i])
		}
	}
	if phases["decode"] != tracedToks-1 || phases["prefill"] < 1 {
		t.Errorf("phases %v, want %d decode steps and at least one prefill", phases, tracedToks-1)
	}
	for span, n := range stepIDs {
		if row := stepRows[span]; row >= 4 {
			t.Fatalf("test setup: step %d: row %d is outside the 4x2x1 recorded grid", n, row)
		}
	}
	for span, n := range stepIDs {
		if children[span] == 0 {
			t.Errorf("step %d has no warp stage spans", n)
		}
		if ownRow[span] == 0 {
			t.Errorf("step %d has no warp spans tagged with request.id %s", n, reqID)
		}
	}
	if got := fmt.Sprint(request.Attrs["request.export_errors"]); got != "0" {
		t.Errorf("request.export_errors = %s, want 0", got)
	}
	for k, v := range request.Attrs {
		if strings.HasPrefix(k, "request.suppressed_steps.") {
			t.Errorf("%s = %v, want no suppressed steps", k, v)
		}
	}
	if err := auditTraceBuffers(b.step.reqTrace); err != nil {
		t.Errorf("untraced steps wrote events: %v", err)
	}
	t.Logf("metrics %+v", srv.tracer.metrics())

	// Tracing must not change the tokens: run the traced request again,
	// alone and untraced.
	plain := postCompletion(t, srv, tracedInput, tracedToks, nil)
	if !slices.Equal(plain.tokens, replies[0].tokens) {
		t.Errorf("traced tokens %v, untraced %v", replies[0].tokens, plain.tokens)
	}
}

// TestServeRequestTraceSpanBudget sends one traced request with sub-stages
// at all_warps and the default span budget of 32000, which holds only some
// of its steps. A step over the budget must be refused whole, not cut: the
// trace stays within the budget, every step it holds is complete through
// the warp spans of its last kernel, argmax, and its traced and suppressed
// steps add up to the steps the request took part in.
//
// Its mutant is a source edit: in requestTrace.endStepFull, keep the spans
// of a step over the budget that still fit (append
// spans[:max(0, cap-len(tr.spans)-8)] instead of refusing them). The test
// must then fail.
func TestServeRequestTraceSpanBudget(t *testing.T) {
	srv, _ := requestTraceServer(t)
	const budget = 32000
	r := postCompletion(t, srv, "The key to scalable AI architectures is", 6, traceHeaders(traceHeader, "iket=sub"))
	id := r.header.Get(traceIDHeader)
	if id == "" {
		t.Fatalf("traced request got no %s; %s: %q", traceIDHeader, traceHeader, r.header.Get(traceHeader))
	}
	waitTraces(t, srv.tracer, 1)
	data, err := os.ReadFile(filepath.Join(srv.tracer.opts.Dir, id+".jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	spans, err := cudaprof.ReadSpansJSONL(bytes.NewReader(data))
	if err != nil {
		t.Fatal(err)
	}
	inspectTrace(t, spans)
	if len(spans) > budget {
		t.Fatalf("trace holds %d spans, over the budget of %d", len(spans), budget)
	}
	children := map[string][]cudaprof.Span{}
	var request *cudaprof.Span
	for i, s := range spans {
		children[s.ParentID] = append(children[s.ParentID], s)
		if s.Attrs["span_kind"] == cudaprof.SpanKindRequest {
			request = &spans[i]
		}
	}
	if request == nil {
		t.Fatal("trace has no request span")
	}
	// complete reports whether step has an argmax kernel with warp spans.
	complete := func(step cudaprof.Span) bool {
		for _, layer := range children[step.SpanID] {
			if layer.Name != "llama_infer.lm_head" {
				continue
			}
			for _, k := range children[layer.SpanID] {
				if k.Attrs["kernel.op"] == "argmax" && len(children[k.SpanID]) > 0 {
					return true
				}
			}
		}
		return false
	}
	kept := 0
	for _, s := range spans {
		if !strings.HasPrefix(s.Name, "llama_infer.step.") {
			continue
		}
		kept++
		if !complete(s) {
			t.Errorf("step %v is cut short: no argmax warp spans", s.Attrs["step.index"])
		}
	}
	number := func(k string) int64 {
		v, ok := request.Attrs[k].(json.Number)
		if !ok {
			return 0
		}
		n, err := v.Int64()
		if err != nil {
			t.Fatalf("request span %s = %v: %v", k, v, err)
		}
		return n
	}
	refused := number("request.suppressed_steps.span_budget")
	if refused == 0 {
		t.Fatalf("test setup: %d steps in %d spans did not reach the budget of %d", kept, len(spans), budget)
	}
	suppressed := int64(0)
	for k := range request.Attrs {
		if strings.HasPrefix(k, "request.suppressed_steps.") {
			suppressed += number(k)
		}
	}
	if steps := number("request.steps"); int64(kept)+suppressed != steps {
		t.Errorf("trace holds %d steps and suppressed %d, request took part in %d", kept, suppressed, steps)
	}
	if traced := number("request.traced_steps"); traced != int64(kept) {
		t.Errorf("request.traced_steps = %d, trace holds %d steps", traced, kept)
	}
	t.Logf("%d spans: %d steps kept, %d refused over the span budget, %d suppressed in all", len(spans), kept, refused, suppressed)
}

// TestServeRequestTraceBudget sends two traced requests at once to a
// server that traces one: the second is served untraced and says so.
func TestServeRequestTraceBudget(t *testing.T) {
	srv, _ := requestTraceServer(t)
	h := traceHeaders(traceHeader, "iket")
	var wg sync.WaitGroup
	replies := make([]traceReply, 2)
	for i := range replies {
		wg.Add(1)
		go func() {
			defer wg.Done()
			replies[i] = postCompletion(t, srv, "Tell me a story.", 32, h)
		}()
	}
	wg.Wait()
	ids, suppressed := 0, 0
	for _, r := range replies {
		if r.header.Get(traceIDHeader) != "" {
			ids++
		}
		if r.header.Get(traceHeader) == "suppressed;reason="+traceSuppressBudget {
			suppressed++
		}
	}
	if ids != 1 || suppressed != 1 {
		t.Errorf("%d traced and %d suppressed, want 1 of each", ids, suppressed)
	}
	if n := srv.tracer.metrics().Suppressed[traceSuppressBudget]; n != 1 {
		t.Errorf("budget suppressions = %d, want 1", n)
	}
}

// TestServeRequestTraceCost reports decode step time with request tracing
// on and no traced request (IKET compiled in, serve_iket_prof null) against
// kernels compiled with CUDAPROFILE_DISABLE, in ABBA order. It asserts
// nothing; run it with LLAMA_TEST_TRACE_COST=1 under gpu-lock.
func TestServeRequestTraceCost(t *testing.T) {
	if os.Getenv("LLAMA_TEST_TRACE_COST") == "" {
		t.Skip("LLAMA_TEST_TRACE_COST is empty")
	}
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Skip("LLAMA_MODEL_PATH is empty")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 2048
	eng, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	const slots, ctxLen, steps = 16, 256, 300
	off, err := newServeStepIKET(eng.dev, eng.memory, eng.weights, eng.mCfg, slots, false)
	if err != nil {
		t.Fatal(err)
	}
	defer off.close()
	on, err := newServeStepIKET(eng.dev, eng.memory, eng.weights, eng.mCfg, slots, true)
	if err != nil {
		t.Fatal(err)
	}
	defer on.close()
	if err := on.enableRequestTrace(2); err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	prompt := make([]serveRow, ctxLen)
	for _, s := range []*serveStep{off, on} {
		for slot := range slots {
			for i := range prompt {
				prompt[i] = serveRow{token: int32(1000 + i), slot: slot, pos: i}
			}
			if _, err := s.run(ctx, prompt, []int{ctxLen - 1}); err != nil {
				t.Fatal(err)
			}
		}
	}
	measure := func(s *serveStep, width int) time.Duration {
		rows := make([]serveRow, width)
		outs := make([]int, width)
		for i := range rows {
			rows[i] = serveRow{token: 1234, slot: i, pos: ctxLen}
			outs[i] = i
		}
		for range 20 {
			if _, err := s.run(ctx, rows, outs); err != nil {
				t.Fatal(err)
			}
		}
		ds := make([]time.Duration, steps)
		for i := range ds {
			start := time.Now()
			if _, err := s.run(ctx, rows, outs); err != nil {
				t.Fatal(err)
			}
			ds[i] = time.Since(start)
		}
		slices.Sort(ds)
		return ds[len(ds)/2]
	}
	for _, width := range []int{1, 4, 16} {
		var a, b []time.Duration
		for _, arm := range "ABBA" {
			if arm == 'A' {
				a = append(a, measure(off, width))
			} else {
				b = append(b, measure(on, width))
			}
		}
		t.Logf("decode %2d rows, median of %d steps per run: A (CUDAPROFILE_DISABLE) %v %v, B (IKET in, no traced request) %v %v",
			width, steps, a[0], a[1], b[0], b[1])
	}
}

// TestServeRequestTraceW3C16 sends 16 concurrent traced requests, each with
// its own incoming traceparent and tracestate. Each request's trace must
// adopt its trace ID and parent span, and every step span must link the
// request traces batched in that step, each link carrying the adopting
// request's root span (as reported by traceresponse), its tracestate and
// its frozen row, slot and position. Every step links its own request, and
// at least one step links more than one. It is a native gate and is not
// exercised by host vet or fixture tests.
func TestServeRequestTraceW3C16(t *testing.T) {
	srv, _ := requestTraceServer(t)
	const c = 16
	srv.tracer.opts.MaxConcurrent = c
	type client struct{ traceID, parentID, state string }
	clients := make([]client, c)
	for i := range clients {
		name := fmt.Sprintf("native-client-%d", i)
		clients[i] = client{cudaprof.DeterministicTraceID(name), cudaprof.DeterministicSpanID(name), fmt.Sprintf("native=c%d", i)}
	}
	replies := make([]traceReply, c)
	start := make(chan struct{})
	var wg sync.WaitGroup
	for i, cl := range clients {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			h := traceHeaders(traceHeader, "iket=sub;level=exemplar;max_spans=32000",
				"traceparent", cudaprof.FormatTraceparent(cl.traceID, cl.parentID, true),
				"tracestate", cl.state)
			replies[i] = postCompletion(t, srv, fmt.Sprintf("Request %d asks why kernel attribution matters.", i), 8, h)
		}()
	}
	close(start)
	wg.Wait()

	// root maps each adopted trace ID to its client and the server's
	// request span ID, as reported by traceresponse.
	type adopted struct {
		client
		rootSpan string
	}
	root := map[string]adopted{}
	for i, r := range replies {
		cl := clients[i]
		if got := r.header.Get(traceIDHeader); got != cl.traceID {
			t.Fatalf("request %d: %s = %q, want adopted %s", i, traceIDHeader, got, cl.traceID)
		}
		tid, sid, _, err := cudaprof.ParseTraceparent(r.header.Get("traceresponse"))
		if err != nil || tid != cl.traceID {
			t.Fatalf("request %d: traceresponse %q: trace %s, %v", i, r.header.Get("traceresponse"), tid, err)
		}
		root[tid] = adopted{cl, sid}
	}
	waitTraces(t, srv.tracer, c)

	shared, steps := 0, 0
	for _, cl := range clients {
		data, err := os.ReadFile(filepath.Join(srv.tracer.opts.Dir, cl.traceID+".jsonl"))
		if err != nil {
			t.Fatal(err)
		}
		spans, err := cudaprof.ReadSpansJSONL(bytes.NewReader(data))
		if err != nil {
			t.Fatal(err)
		}
		if _, err = cudaprof.InspectExport(spans); err != nil {
			t.Fatal(err)
		}
		var request *cudaprof.Span
		for i := range spans {
			if spans[i].TraceID != cl.traceID {
				t.Fatalf("trace %s holds span %s of trace %s", cl.traceID, spans[i].Name, spans[i].TraceID)
			}
			if spans[i].Attrs["span_kind"] == cudaprof.SpanKindRequest {
				if request != nil {
					t.Fatalf("trace %s has two request spans", cl.traceID)
				}
				request = &spans[i]
			}
		}
		if request == nil {
			t.Fatalf("trace %s has no request span", cl.traceID)
		}
		if request.ParentID != cl.parentID || request.SpanID != root[cl.traceID].rootSpan {
			t.Fatalf("trace %s: request span %s parent %s, want %s parent %s (the incoming traceparent)",
				cl.traceID, request.SpanID, request.ParentID, root[cl.traceID].rootSpan, cl.parentID)
		}
		own := 0
		for _, s := range spans {
			if s.Attrs["span_kind"] != "step" && s.Attrs["span_kind"] != "prefill" {
				continue
			}
			own++
			steps++
			traces := map[string]bool{}
			for _, l := range s.Links {
				a, ok := root[l.TraceID]
				if !ok {
					t.Fatalf("step %s links unknown trace %s", s.Name, l.TraceID)
				}
				if l.SpanID != a.rootSpan || l.TraceState != a.state {
					t.Fatalf("step %s link to %s: span %s state %q, want %s %q", s.Name, l.TraceID, l.SpanID, l.TraceState, a.rootSpan, a.state)
				}
				for _, k := range []string{"batch.row", "slot_id", "seq.pos"} {
					if _, ok := traceCoordinate(l.Attrs, k); !ok {
						t.Fatalf("step %s link to %s: %s = %v, want an integer", s.Name, l.TraceID, k, l.Attrs[k])
					}
				}
				traces[l.TraceID] = true
			}
			if !traces[cl.traceID] {
				t.Fatalf("step %s in trace %s does not link its own request", s.Name, cl.traceID)
			}
			if len(traces) > 1 {
				shared++
			}
		}
		if own == 0 {
			t.Fatalf("trace %s has no step spans", cl.traceID)
		}
	}
	t.Logf("%d step spans across %d traces, %d link several request traces", steps, c, shared)
	if shared == 0 {
		t.Fatal("no batched step linked more than one incoming request trace")
	}
}
