package sglangserver

import (
	"context"
	"strings"
	"time"

	"github.com/tmc/lib/nvidia/x/spantrace"
)

// This file is the server's only use of spantrace.

// startSpan starts the span of one request. It is a child of the span in
// ctx if there is one, and otherwise the root of a trace, joining the trace
// in the request's traceparent header if it has one. The engine sees the
// span in its context, so it can add phases with [spantrace.Region].
func (s *Server) startSpan(ctx context.Context, req *Request) (context.Context, *spantrace.Span) {
	attrs := []any{
		"span_kind", "request",
		"gen_ai.request.id", req.ID,
		"gen_ai.usage.input_tokens", len(req.Input),
	}
	if spantrace.Of(ctx) != nil {
		return spantrace.Region(ctx, "generate", attrs...)
	}
	for k, v := range req.TraceHeaders {
		if strings.EqualFold(k, "traceparent") {
			ctx = spantrace.Remote(ctx, v)
		}
	}
	return s.cfg.Tracer.Root(ctx, "generate", attrs...)
}

// endSpan records the outcome of a request on its span and ends it.
func endSpan(span *spantrace.Span, g *generation, ttft time.Duration, err error) {
	if g != nil {
		span.Set(
			"gen_ai.usage.output_tokens", g.completion,
			"serve.request.e2e_ms", float64(g.elapsed)/1e6,
		)
		if ttft > 0 {
			span.Set("serve.request.ttft_ms", float64(ttft)/1e6)
		}
	}
	span.Fail(err)
	span.End()
}
