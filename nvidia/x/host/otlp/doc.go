// Package otlp provides hardware-neutral OpenTelemetry trace wire encoding,
// schema validation, span tracing, claim checking, and collector test sinks.
//
// It merges span production ([Tracer], [Region], [TraceSpan]), attribute and
// span-kind schema registries ([Valid], [IsFloat], [Kinds]), OTLP protobuf and
// JSON wire encoders and decoders ([Span], [MarshalTraces], [MarshalTracesJSON],
// [ReadTracesJSON], [ReadSpansJSONL]), claim verification ([Claim], [Check]),
// and in-process test collectors ([Sink], [NewSink], [ReadTraces], [CheckTraces]).
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package otlp
