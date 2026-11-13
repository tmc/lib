// Package spantrace records the phases of a running program as
// OpenTelemetry spans and exports them as OTLP: to a writer of OTLP/JSON
// lines, to an OTLP/HTTP collector, or both.
//
// A [Tracer] starts a trace with [Tracer.Root], and [Region] starts a
// child of the span in a context:
//
//	t, err := spantrace.New(spantrace.Config{Service: "loader", Writer: f})
//	...
//	ctx, root := t.Root(ctx, "load")
//	for _, shard := range shards {
//		_, s := spantrace.Region(ctx, "shard", "bytes", shard.Size)
//		...
//		s.End()
//	}
//	root.End()
//	err = t.Close(ctx)
//
// A nil *Tracer and a nil *Span do nothing, and [Region] on a context
// with no span returns a nil *Span, so code is instrumented
// unconditionally and costs little when tracing is off. [New] returns a
// nil *Tracer when its Config names nowhere to export.
//
// A span exports at most Config.MaxChildren children of one name. The
// rest are folded: they are not exported, and when the parent ends one
// span per folded name is exported in their place, carrying their count
// in trace.folded.count, how many failed in trace.folded.failed, and
// their summed duration in trace.folded.total_ms. So a loader can start
// a span per shard, or a server one per step, and the trace stays small.
// Children of a folded span are not exported.
//
// Ending a span never blocks: spans wait in a bounded queue for a
// background exporter, and a span that finds the queue full is dropped
// and counted by [Tracer.Dropped]. A batch that fails to export is
// dropped too; later batches are still attempted.
//
// [Post] sends one encoded export request to an OTLP/HTTP collector.
// It is the OTLP/HTTP client the tracer uses, for programs that export
// spans they did not record.
package spantrace
