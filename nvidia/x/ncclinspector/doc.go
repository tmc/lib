// Package ncclinspector reads bounded NCCL Inspector v4.1 JSON Lines and
// attributes collective stalls.
//
// It distinguishes collective, point-to-point and dump-statistics records.
// Communicator, rank, process and operation sequence identity are retained;
// collective and point-to-point sequence numbers are separate domains.
// A record is not a health verdict or proof of a complete profiling session.
// Dropped records remain explicit; absent dump statistics remain unavailable.
// Exact raw lines preserve verbose event traces and unknown fields.
//
// [TwoRankAttributor] evaluates two-rank collective observations, attributing delays
// across host enqueue, device activity, and completion stages using bounded clock
// evidence. When clock uncertainty exceeds the compared interval, rank-order and
// peer-causality claims are withheld. Communicator hashes must be full 64-bit hex
// representations; truncated hashes, swapped ranks, duplicate sequences, and rank
// restarts are rejected. Missing transport observations remain explicitly unobserved.
//
// NewDecoder supports incremental newline framing with temporary io.EOF and
// explicit Finish. Limits apply to the entire epoch. OpenFile adds an opaque
// versioned persistent resume cursor, file replacement/truncation checks and prefix binding
// on Linux and Darwin. Callers own polling, cancellation and append coordination.
// Finite Read continues to refuse incomplete captures.
//
// Two other inputs bind to Inspector records. [ReadProfilerTrace] reads the
// v7 Chrome trace JSON of the NCCL example profiler for a caller-selected
// [ProfilerProfile], and [BindProfiler] joins it to one [Record].
// [ReadProgressSnapshots] reads the [ProgressSchema] sidecar written by the
// task-owned monitor patch in testdata, which stock NCCL does not emit, and
// [SummarizeProgress] joins it to one [Record]. [NewClockTransform] and
// [ComposeClockTransforms] model caller-supplied clock calibrations; they do
// not measure them.
//
// [DecodeOTLPMetrics] decodes the Inspector's OTLP/HTTP metrics export
// (NCCL_INSPECTOR_OTEL_EXPORT=1), which is JSON, not protobuf, into
// [OTLPPoint] values; unknown metrics and attributes are kept.
// [OTLPHandler] receives those exports at POST /v1/metrics. The export
// carries no rank, and its aggregated mode carries no operation counts; set
// NCCL_INSPECTOR_OTEL_VERBOSE=1 for per-operation points with sequence
// numbers. A process exports OTLP or JSON Lines, not both.
//
// Text and Prometheus output, and Inspector format versions other than
// v4.1, are not supported. Inspector fixture provenance, for JSON Lines and
// OTLP, is in testdata/README.md; profiler provenance is in
// PROFILER-PROVENANCE.md.
package ncclinspector
