package sglangserver

import (
	"bytes"
	"context"
	"testing"

	"github.com/tmc/lib/nvidia/x/otlptest"
	"github.com/tmc/lib/nvidia/x/spantrace"
)

// regionEngine adds a child span for its decode phase.
type regionEngine struct{ testEngine }

func (e *regionEngine) Generate(ctx context.Context, req *Request, emit func([]int32) error) (Finish, error) {
	_, span := spantrace.Region(ctx, "decode")
	defer span.End()
	return e.testEngine.Generate(ctx, req, emit)
}

func TestTrace(t *testing.T) {
	const (
		traceID = "0af7651916cd43dd8448eb211c80319c"
		remote  = "b7ad6b7169203331"
	)
	var buf bytes.Buffer
	tr, err := spantrace.New(spantrace.Config{Service: "sglangserver-test", Writer: &buf})
	if err != nil {
		t.Fatal(err)
	}
	ts := newTestServer(t)
	ts.Server, err = New(&regionEngine{}, Config{ModelPath: "m", ContextLength: 64, Tracer: tr})
	if err != nil {
		t.Fatal(err)
	}
	ts.grpc.Config.Handler = ts.GRPC()

	var e encoder
	e.int32s(1, []int32{4, 5, 6})
	var sp encoder
	sp.optInt32(8, 2)
	e.bytes(2, sp.buf)
	e.string(7, "traced")
	var hdr encoder
	hdr.optString(1, "traceparent")
	hdr.optString(2, "00-"+traceID+"-"+remote+"-01")
	e.bytes(11, hdr.buf)
	ts.call(t, "Generate", e.buf).ok(t)
	ts.call(t, "Generate", generateRequest("bad", false, []int32{blockToken}, 1), "Grpc-Timeout", "10m").fails(t, codeDeadlineExceeded, "")

	if err := tr.Close(context.Background()); err != nil {
		t.Fatal(err)
	}
	spans, err := otlptest.ReadTraces(&buf)
	if err != nil {
		t.Fatal(err)
	}
	if err := otlptest.Check(spans, remote); err != nil {
		t.Fatal(err)
	}
	byName := map[string][]otlptest.Span{}
	for _, s := range spans {
		byName[s.Name] = append(byName[s.Name], s)
	}
	gens, decodes := byName["generate"], byName["decode"]
	if len(gens) != 2 || len(decodes) != 2 {
		t.Fatalf("spans = %v, want 2 generate and 2 decode", byName)
	}
	var ok, failed otlptest.Span
	for _, g := range gens {
		if g.Attrs["gen_ai.request.id"] == "traced" {
			ok = g
		} else {
			failed = g
		}
	}
	if ok.TraceID != traceID || ok.ParentID != remote {
		t.Errorf("generate span in trace %s under %s, want %s under %s", ok.TraceID, ok.ParentID, traceID, remote)
	}
	for k, want := range map[string]any{
		"span_kind":                  "request",
		"gen_ai.usage.input_tokens":  int64(3),
		"gen_ai.usage.output_tokens": int64(2),
	} {
		if ok.Attrs[k] != want {
			t.Errorf("generate %s = %v (%T), want %v", k, ok.Attrs[k], ok.Attrs[k], want)
		}
	}
	for _, k := range []string{"serve.request.ttft_ms", "serve.request.e2e_ms"} {
		if _, isFloat := ok.Attrs[k].(float64); !isFloat {
			t.Errorf("generate %s = %v, want a float", k, ok.Attrs[k])
		}
	}
	if failed.Status != 2 || failed.ParentID != "" {
		t.Errorf("failed request span: status %d parent %q, want error root", failed.Status, failed.ParentID)
	}
	for _, d := range decodes {
		if d.ParentID != ok.SpanID && d.ParentID != failed.SpanID {
			t.Errorf("decode span parent %s is not a generate span", d.ParentID)
		}
	}
}
