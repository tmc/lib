package spantrace

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"net/http"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/otlptest"
)

// read decodes what a tracer wrote with the independent OTLP/JSON
// reader, and checks that the spans form well-linked traces.
func read(t *testing.T, b []byte, remote ...string) []otlptest.Span {
	t.Helper()
	spans, err := otlptest.ReadTraces(bytes.NewReader(b))
	if err != nil {
		t.Fatalf("ReadTraces: %v\n%s", err, b)
	}
	if err := otlptest.Check(spans, remote...); err != nil {
		t.Fatal(err)
	}
	return spans
}

func newTracer(t *testing.T, cfg Config) *Tracer {
	t.Helper()
	tr, err := New(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return tr
}

func closeTracer(t *testing.T, tr *Tracer) {
	t.Helper()
	if err := tr.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
}

func TestNil(t *testing.T) {
	tr, err := New(Config{Service: "x"})
	if tr != nil || err != nil {
		t.Fatalf("New with no destination = %v, %v; want nil, nil", tr, err)
	}
	ctx, root := tr.Root(context.Background(), "root", "k", 1)
	if root != nil {
		t.Fatal("nil Tracer.Root returned a span")
	}
	ctx, s := Region(ctx, "child")
	if s != nil || Of(ctx) != nil {
		t.Fatal("Region on a context with no span returned a span")
	}
	s.Set("k", 1)
	s.SetStart(time.Now())
	s.Event("e")
	s.Fail(errors.New("x"))
	s.End()
	if err := tr.Flush(ctx); err != nil {
		t.Fatal(err)
	}
	if err := tr.Close(ctx); err != nil {
		t.Fatal(err)
	}
	if tr.Dropped() != 0 || tr.Exported() != 0 {
		t.Fatal("nil tracer counted spans")
	}
}

func TestNewEndpoint(t *testing.T) {
	for _, ep := range []string{"localhost:4318", "ftp://h/v1/traces", "http:///v1/traces", "://"} {
		if _, err := New(Config{Endpoint: ep}); err == nil {
			t.Errorf("New(Endpoint: %q) succeeded", ep)
		}
	}
}

func TestWriter(t *testing.T) {
	var buf bytes.Buffer
	tr := newTracer(t, Config{Service: "svc", Version: "v1.2", Writer: &buf})
	ctx, root := tr.Root(context.Background(), "load", "path", "model.bin")
	if Of(ctx) != tr {
		t.Fatal("Of(ctx) is not the tracer")
	}
	cctx, child := Region(ctx, "shard", "bytes", 4096, "ratio", 0.5, "ok", true)
	child.Event("opened", "fd", 3)
	_, grand := Region(cctx, "read")
	grand.Fail(errors.New("short read"))
	grand.End()
	child.End()
	root.End()
	closeTracer(t, tr)

	spans := read(t, buf.Bytes())
	if len(spans) != 3 {
		t.Fatalf("got %d spans, want 3", len(spans))
	}
	byName := make(map[string]otlptest.Span)
	for _, s := range spans {
		byName[s.Name] = s
		if s.Resource["service.name"] != "svc" || s.Resource["service.version"] != "v1.2" {
			t.Errorf("span %s resource = %v", s.Name, s.Resource)
		}
		if s.Scope != ScopeName {
			t.Errorf("span %s scope = %q, want %q", s.Name, s.Scope, ScopeName)
		}
	}
	load, shard, rd := byName["load"], byName["shard"], byName["read"]
	if load.ParentID != "" || shard.ParentID != load.SpanID || rd.ParentID != shard.SpanID {
		t.Fatalf("parents: load %q, shard %q (load %s), read %q (shard %s)", load.ParentID, shard.ParentID, load.SpanID, rd.ParentID, shard.SpanID)
	}
	if load.TraceID != shard.TraceID || shard.TraceID != rd.TraceID {
		t.Fatal("spans of one trace have different trace IDs")
	}
	if want := map[string]any{"path": "model.bin"}; !reflect.DeepEqual(load.Attrs, want) {
		t.Errorf("load attrs = %v, want %v", load.Attrs, want)
	}
	if want := map[string]any{"bytes": int64(4096), "ratio": 0.5, "ok": true}; !reflect.DeepEqual(shard.Attrs, want) {
		t.Errorf("shard attrs = %v, want %v", shard.Attrs, want)
	}
	if len(shard.Events) != 1 || shard.Events[0].Name != "opened" || shard.Events[0].Attrs["fd"] != int64(3) {
		t.Errorf("shard events = %v", shard.Events)
	}
	if rd.Status != 2 || rd.Message != "short read" || shard.Status != 0 {
		t.Errorf("status: read %d %q, shard %d", rd.Status, rd.Message, shard.Status)
	}
	if tr.Exported() != 3 || tr.Dropped() != 0 {
		t.Errorf("Exported %d Dropped %d, want 3 0", tr.Exported(), tr.Dropped())
	}
	// One request per line.
	for i, line := range strings.Split(strings.TrimSuffix(buf.String(), "\n"), "\n") {
		if _, err := otlptest.ReadTraces(strings.NewReader(line)); err != nil {
			t.Errorf("line %d is not one document: %v", i+1, err)
		}
	}
}

func TestFold(t *testing.T) {
	var buf bytes.Buffer
	tr := newTracer(t, Config{Writer: &buf, MaxChildren: 3})
	ctx, root := tr.Root(context.Background(), "load")
	start := time.Now().Add(-time.Hour)
	for i := range 10 {
		sctx, s := Region(ctx, "shard", "i", i)
		_, g := Region(sctx, "read")
		g.End()
		if i >= 3 {
			s.SetStart(start.Add(time.Duration(i) * time.Second))
		}
		if i == 9 {
			s.Fail(errors.New("bad"))
		}
		s.End()
	}
	for range 2 {
		_, s := Region(ctx, "other")
		s.End()
	}
	root.End()
	closeTracer(t, tr)

	spans := read(t, buf.Bytes())
	var plain, summary []otlptest.Span
	for _, s := range otlptest.Find(spans, "shard") {
		if _, ok := s.Attrs[FoldedCountKey]; ok {
			summary = append(summary, s)
		} else {
			plain = append(plain, s)
		}
	}
	if len(plain) != 3 || len(summary) != 1 {
		t.Fatalf("got %d shard spans and %d summaries, want 3 and 1", len(plain), len(summary))
	}
	sum := summary[0]
	if got := sum.Attrs[FoldedCountKey]; got != int64(7) {
		t.Errorf("%s = %v, want 7", FoldedCountKey, got)
	}
	// Folded shard i started an hour less i seconds early.
	if ms, want := sum.Attrs[FoldedTotalMsKey].(float64), float64(7*3600e3-42e3); ms < want || ms > want+60e3 {
		t.Errorf("%s = %v, want about %v", FoldedTotalMsKey, ms, want)
	}
	if want := uint64(start.Add(3 * time.Second).UnixNano()); sum.Start != want {
		t.Errorf("summary starts at %d, want the earliest folded start %d", sum.Start, want)
	}
	if got := sum.Attrs[FoldedFailedKey]; got != int64(1) {
		t.Errorf("%s = %v, want 1", FoldedFailedKey, got)
	}
	if sum.Status != 2 || sum.Message != "1 of 7 folded spans failed" {
		t.Errorf("summary status %d %q", sum.Status, sum.Message)
	}
	// Only the exported shards' children are exported.
	if n := len(otlptest.Find(spans, "read")); n != 3 {
		t.Errorf("got %d read spans, want 3", n)
	}
	if n := len(otlptest.Find(spans, "other")); n != 2 {
		t.Errorf("got %d other spans, want 2", n)
	}
	if want := 1 + 3 + 1 + 3 + 2; len(spans) != want {
		t.Errorf("got %d spans, want %d", len(spans), want)
	}
}

func TestFoldUnbounded(t *testing.T) {
	var buf bytes.Buffer
	tr := newTracer(t, Config{Writer: &buf, MaxChildren: -1})
	ctx, root := tr.Root(context.Background(), "root")
	for range 100 {
		_, s := Region(ctx, "step")
		s.End()
	}
	root.End()
	closeTracer(t, tr)
	if n := len(read(t, buf.Bytes())); n != 101 {
		t.Fatalf("got %d spans, want 101", n)
	}
}

func TestFoldAfterParentEnds(t *testing.T) {
	var buf bytes.Buffer
	tr := newTracer(t, Config{Writer: &buf, MaxChildren: 1})
	ctx, root := tr.Root(context.Background(), "root")
	_, a := Region(ctx, "c")
	_, b := Region(ctx, "c")
	a.End()
	root.End()
	b.End() // folded, but its parent's summary is gone
	closeTracer(t, tr)
	if n := len(read(t, buf.Bytes())); n != 2 {
		t.Fatalf("got %d spans, want 2", n)
	}
	if tr.Dropped() != 1 {
		t.Fatalf("Dropped = %d, want 1", tr.Dropped())
	}
}

func TestHTTP(t *testing.T) {
	for _, json := range []bool{false, true} {
		t.Run(fmt.Sprint("json=", json), func(t *testing.T) {
			sink := otlptest.NewSink()
			defer sink.Close()
			tr := newTracer(t, Config{
				Service:  "svc",
				Endpoint: sink.URL + "/v1/traces",
				Headers:  map[string]string{"x-team": "key"},
				JSON:     json,
			})
			ctx, root := tr.Root(context.Background(), "root")
			_, s := Region(ctx, "child")
			s.End()
			root.End()
			closeTracer(t, tr)

			// The exporter may send the spans in one batch or two.
			var bodies []byte
			for _, r := range sink.Requests() {
				want := "application/x-protobuf"
				if json {
					want = "application/json"
				}
				if r.Method != "POST" || r.Path != "/v1/traces" || r.Header.Get("Content-Type") != want || r.Header.Get("x-team") != "key" {
					t.Errorf("request %s %s, Content-Type %q, x-team %q", r.Method, r.Path, r.Header.Get("Content-Type"), r.Header.Get("x-team"))
				}
				if !json && (len(r.Body) == 0 || r.Body[0] != 0x0a) {
					t.Errorf("protobuf body does not start with field 1: % x", r.Body[:min(8, len(r.Body))])
				}
				bodies = append(bodies, r.Body...)
			}
			if json {
				if n := len(read(t, bodies)); n != 2 {
					t.Errorf("posted %d spans, want 2", n)
				}
			}
			if tr.Exported() != 2 || tr.Dropped() != 0 {
				t.Errorf("Exported %d Dropped %d, want 2 0", tr.Exported(), tr.Dropped())
			}
		})
	}
}

func TestRecover(t *testing.T) {
	sink := otlptest.NewSink(otlptest.Fail(503))
	defer sink.Close()
	var logs []string
	tr := newTracer(t, Config{Endpoint: sink.URL + "/v1/traces", JSON: true, Logf: func(f string, a ...any) { logs = append(logs, fmt.Sprintf(f, a...)) }})
	ctx := context.Background()
	_, a := tr.Root(ctx, "a")
	a.End()
	if err := tr.Flush(ctx); err == nil || !strings.Contains(err.Error(), "status 503") {
		t.Fatalf("Flush after a failed post = %v, want status 503", err)
	}
	_, b := tr.Root(ctx, "b")
	b.End()
	if err := tr.Flush(ctx); err != nil {
		t.Fatalf("Flush after recovery: %v", err)
	}
	closeTracer(t, tr)
	if tr.Dropped() != 1 || tr.Exported() != 1 {
		t.Errorf("Dropped %d Exported %d, want 1 1", tr.Dropped(), tr.Exported())
	}
	reqs := sink.Requests()
	if len(reqs) != 2 || reqs[0].Status != 503 || reqs[1].Status != 200 {
		t.Fatalf("requests = %v", reqs)
	}
	if spans := read(t, reqs[1].Body); spans[0].Name != "b" {
		t.Errorf("second request holds %q, want b", spans[0].Name)
	}
	if len(logs) != 1 || !strings.Contains(logs[0], "503") {
		t.Errorf("logs = %q", logs)
	}
}

func TestPartialSuccess(t *testing.T) {
	sink := otlptest.NewSink(otlptest.PartialSpans(1))
	defer sink.Close()
	tr := newTracer(t, Config{Endpoint: sink.URL + "/v1/traces", JSON: true})
	ctx, root := tr.Root(context.Background(), "root")
	for range 3 {
		_, s := Region(ctx, "c")
		s.End()
	}
	root.End()
	err := tr.Close(context.Background())
	if err == nil || !strings.Contains(err.Error(), "rejected 1 of") {
		t.Fatalf("Close = %v, want a rejection", err)
	}
	if tr.Dropped() != 1 || tr.Exported() != 3 {
		t.Errorf("Dropped %d Exported %d, want 1 3", tr.Dropped(), tr.Exported())
	}
}

// A collector that never answers must not block the program: spans that
// find the queue full are dropped, and Close gives up when ctx ends.
func TestStalled(t *testing.T) {
	sink := otlptest.NewSink()
	sink.SetDefault(otlptest.Hold())
	defer sink.Close()
	tr := newTracer(t, Config{Endpoint: sink.URL + "/v1/traces", Queue: 2, Timeout: time.Hour})
	ctx := context.Background()
	_, s := tr.Root(ctx, "first")
	s.End()
	if _, err := sink.Await(ctx, 1); err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	for range 10 {
		_, s := tr.Root(ctx, "later")
		s.End()
	}
	if d := time.Since(start); d > time.Second {
		t.Errorf("ending 10 spans took %v", d)
	}
	if tr.Dropped() != 8 {
		t.Errorf("Dropped = %d, want 8", tr.Dropped())
	}
	cctx, cancel := context.WithTimeout(ctx, 50*time.Millisecond)
	defer cancel()
	if err := tr.Close(cctx); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("Close = %v, want deadline exceeded", err)
	}
	if got := tr.Dropped() + tr.Exported(); got != 11 {
		t.Errorf("Dropped+Exported = %d, want all 11 spans", got)
	}
	_, s = tr.Root(ctx, "after")
	s.End()
	if tr.Dropped() != 12 {
		t.Errorf("a span ended after Close was not dropped")
	}
}

func TestRemote(t *testing.T) {
	const (
		traceID = "4bf92f3577b34da6a3ce929d0e0e4736"
		spanID  = "00f067aa0ba902b7"
	)
	var buf bytes.Buffer
	tr := newTracer(t, Config{Writer: &buf})
	ctx := Remote(context.Background(), "00-"+traceID+"-"+spanID+"-01")
	ctx, root := tr.Root(ctx, "handle")
	_, s := Region(ctx, "step")
	s.End()
	root.End()
	_, other := tr.Root(Remote(context.Background(), "garbage"), "fresh")
	other.End()
	closeTracer(t, tr)

	spans := read(t, buf.Bytes(), spanID)
	if err := otlptest.Check(spans); err == nil {
		t.Error("Check without the remote parent passed")
	}
	h := otlptest.Find(spans, "handle")[0]
	if h.TraceID != traceID || h.ParentID != spanID {
		t.Errorf("handle trace %s parent %s, want %s %s", h.TraceID, h.ParentID, traceID, spanID)
	}
	if f := otlptest.Find(spans, "fresh")[0]; f.TraceID == traceID || f.ParentID != "" {
		t.Errorf("an invalid traceparent was used: %+v", f)
	}
}

func TestConcurrent(t *testing.T) {
	var buf bytes.Buffer
	tr := newTracer(t, Config{Writer: &buf, MaxChildren: -1, Queue: 1 << 14})
	ctx, root := tr.Root(context.Background(), "root")
	var wg sync.WaitGroup
	for g := range 16 {
		wg.Add(1)
		go func() {
			defer wg.Done()
			gctx, gs := Region(ctx, "worker", "g", g)
			for i := range 50 {
				_, s := Region(gctx, "item", "i", i)
				s.Set("done", true)
				s.Event("tick")
				s.End()
				root.Set(fmt.Sprint("g", g), i)
			}
			gs.End()
		}()
	}
	wg.Wait()
	root.End()
	closeTracer(t, tr)
	spans := read(t, buf.Bytes())
	if want := 1 + 16 + 16*50; len(spans) != want || tr.Exported() != int64(want) {
		t.Fatalf("got %d spans, Exported %d, want %d", len(spans), tr.Exported(), want)
	}
}

func TestStampsOrdered(t *testing.T) {
	var buf bytes.Buffer
	tr := newTracer(t, Config{Writer: &buf})
	ctx, root := tr.Root(context.Background(), "root")
	_, s := Region(ctx, "late")
	future := time.Now().Add(time.Hour)
	s.SetStart(future) // ends "before" it starts by the wall clock
	s.End()
	_, e := Region(ctx, "events")
	e.Event("a")
	e.Event("b")
	e.End()
	root.End()
	closeTracer(t, tr)
	for _, sp := range read(t, buf.Bytes()) {
		if sp.End < sp.Start {
			t.Errorf("span %s ends before it starts", sp.Name)
		}
		for i, ev := range sp.Events {
			if ev.Time < sp.Start || ev.Time > sp.End || i > 0 && ev.Time < sp.Events[i-1].Time {
				t.Errorf("span %s event %s at %d is out of order (span %d-%d)", sp.Name, ev.Name, ev.Time, sp.Start, sp.End)
			}
		}
		if sp.Name == "late" && sp.Start != uint64(future.UnixNano()) {
			t.Errorf("SetStart was not kept")
		}
	}
}

func TestEndTwice(t *testing.T) {
	var buf bytes.Buffer
	tr := newTracer(t, Config{Writer: &buf})
	_, s := tr.Root(context.Background(), "once")
	s.End()
	s.Set("late", 1)
	s.End()
	closeTracer(t, tr)
	spans := read(t, buf.Bytes())
	if len(spans) != 1 || spans[0].Attrs != nil {
		t.Fatalf("spans = %+v", spans)
	}
}

type stringer struct{}

func (stringer) String() string { return "str" }

func TestSet(t *testing.T) {
	m := make(map[string]any)
	setAttrs(m, []any{
		"d", 1500 * time.Millisecond,
		"err", errors.New("e"),
		"nan", math.NaN(),
		"inf", math.Inf(1),
		"f32", float32(0.25),
		"u8", uint8(7),
		"s", stringer{},
		"slice", []int{1, 2},
		"nil", nil,
		42, "x",
		"odd",
	})
	want := map[string]any{
		"d": "1.5s", "err": "e", "nan": "NaN", "inf": "+Inf", "f32": 0.25, "u8": uint8(7),
		"s": "str", "slice": "[1 2]", "!BADKEY": 42, "x": "odd",
	}
	if !reflect.DeepEqual(m, want) {
		t.Fatalf("attrs = %v, want %v", m, want)
	}
	m = make(map[string]any)
	setAttrs(m, []any{"a", 1, "dangling"})
	if want := map[string]any{"a": 1, "!BADKEY": "dangling"}; !reflect.DeepEqual(m, want) {
		t.Fatalf("attrs = %v, want %v", m, want)
	}
}

func TestEnv(t *testing.T) {
	for _, tt := range []struct {
		name    string
		env     map[string]string
		want    Config
		wantErr string
	}{
		{name: "none", want: Config{Service: "keep", Endpoint: "http://keep"}},
		{
			name: "general",
			env: map[string]string{
				"OTEL_SERVICE_NAME":           "svc",
				"OTEL_EXPORTER_OTLP_ENDPOINT": "http://c:4318/",
				"OTEL_EXPORTER_OTLP_HEADERS":  "a=1, b = x%20y ,",
				"OTEL_EXPORTER_OTLP_PROTOCOL": "http/json",
				"OTEL_EXPORTER_OTLP_TIMEOUT":  "2500",
			},
			want: Config{Service: "svc", Endpoint: "http://c:4318/v1/traces", Headers: map[string]string{"a": "1", "b": "x y"}, JSON: true, Timeout: 2500 * time.Millisecond},
		},
		{
			name: "traces overrides",
			env: map[string]string{
				"OTEL_EXPORTER_OTLP_ENDPOINT":        "http://c:4318",
				"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://t/custom",
				"OTEL_EXPORTER_OTLP_HEADERS":         "a=1,b=2",
				"OTEL_EXPORTER_OTLP_TRACES_HEADERS":  "b=3",
				"OTEL_EXPORTER_OTLP_PROTOCOL":        "http/json",
				"OTEL_EXPORTER_OTLP_TRACES_PROTOCOL": "http/protobuf",
				"OTEL_EXPORTER_OTLP_TIMEOUT":         "1",
				"OTEL_EXPORTER_OTLP_TRACES_TIMEOUT":  "2",
			},
			want: Config{Service: "keep", Endpoint: "http://t/custom", Headers: map[string]string{"a": "1", "b": "3"}, Timeout: 2 * time.Millisecond},
		},
		{name: "grpc", env: map[string]string{"OTEL_EXPORTER_OTLP_PROTOCOL": "grpc"}, wantErr: `unsupported protocol "grpc"`},
		{name: "bad timeout", env: map[string]string{"OTEL_EXPORTER_OTLP_TRACES_TIMEOUT": "1s"}, wantErr: "OTEL_EXPORTER_OTLP_TRACES_TIMEOUT: invalid milliseconds"},
		{name: "bad header", env: map[string]string{"OTEL_EXPORTER_OTLP_HEADERS": "a=1,secretvalue"}, wantErr: "entry 2 is not key=value"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			for _, k := range []string{"OTEL_SERVICE_NAME", "OTEL_EXPORTER_OTLP_ENDPOINT", "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", "OTEL_EXPORTER_OTLP_HEADERS", "OTEL_EXPORTER_OTLP_TRACES_HEADERS", "OTEL_EXPORTER_OTLP_PROTOCOL", "OTEL_EXPORTER_OTLP_TRACES_PROTOCOL", "OTEL_EXPORTER_OTLP_TIMEOUT", "OTEL_EXPORTER_OTLP_TRACES_TIMEOUT"} {
				t.Setenv(k, tt.env[k])
			}
			c := Config{Service: "keep", Endpoint: "http://keep"}
			err := c.Env()
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("Env err = %v, want %q", err, tt.wantErr)
				}
				if strings.Contains(err.Error(), "secretvalue") {
					t.Fatalf("Env error shows a header value: %v", err)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if !reflect.DeepEqual(c, tt.want) {
				t.Fatalf("Env = %+v, want %+v", c, tt.want)
			}
		})
	}
}

func TestPost(t *testing.T) {
	for _, tt := range []struct {
		name     string
		resp     otlptest.Response
		header   http.Header
		wantType string
		want     Result
		wantErr  string
	}{
		{name: "ok", resp: otlptest.OK(), wantType: "application/x-protobuf", want: Result{Status: 200}},
		{name: "json", resp: otlptest.OK(), header: http.Header{"Content-Type": {"application/json"}}, wantType: "application/json", want: Result{Status: 200}},
		{name: "partial json", resp: otlptest.PartialSpans(2), wantType: "application/x-protobuf", want: Result{Status: 200, Rejected: 2, Message: "otlptest partial success"}},
		{name: "partial number", resp: otlptest.Response{Header: http.Header{"Content-Type": {"application/json; charset=utf-8"}}, Body: `{"partialSuccess":{"rejectedSpans":3}}`}, wantType: "application/x-protobuf", want: Result{Status: 200, Rejected: 3}},
		// field 1 { field 1 varint 5, field 2 "no" }
		{name: "partial protobuf", resp: otlptest.Response{Header: http.Header{"Content-Type": {"application/x-protobuf"}}, Body: "\x0a\x06\x08\x05\x12\x02no"}, wantType: "application/x-protobuf", want: Result{Status: 200, Rejected: 5, Message: "no"}},
		{name: "status", resp: otlptest.Response{Status: 400, Body: "bad batch\n"}, wantType: "application/x-protobuf", want: Result{Status: 400, Message: "bad batch"}, wantErr: "status 400: bad batch"},
		{name: "malformed", resp: otlptest.Malformed(), wantType: "application/x-protobuf", want: Result{Status: 200}, wantErr: "decode response"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			sink := otlptest.NewSink(tt.resp)
			defer sink.Close()
			got, err := Post(context.Background(), nil, sink.URL+"/v1/traces", tt.header, []byte("body"))
			if tt.wantErr == "" && err != nil || tt.wantErr != "" && (err == nil || !strings.Contains(err.Error(), tt.wantErr)) {
				t.Fatalf("Post err = %v, want %q", err, tt.wantErr)
			}
			if got != tt.want {
				t.Errorf("Post = %+v, want %+v", got, tt.want)
			}
			r := sink.Requests()[0]
			if r.Header.Get("Content-Type") != tt.wantType || string(r.Body) != "body" {
				t.Errorf("request Content-Type %q body %q", r.Header.Get("Content-Type"), r.Body)
			}
		})
	}
}
