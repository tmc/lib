// Package cudaotlp encodes CUDA profiling captures, in-kernel event trace
// (IKET) stage spans and summaries, and continual-optimization candidate
// lineage as OpenTelemetry (OTLP) trace batches and newline-delimited JSON
// streams.
//
// The package uses the span and attribute schema from the lib-why-slower /
// lib-nvidia profiling pipeline and provides a dependency-free, offline OTLP
// protobuf, OTLP JSON, and JSONL reader/writer ([WriteSpansJSONL],
// [ReadSpansJSONL], [MarshalTraces], [WriteTraces], [MarshalTracesJSON],
// [WriteTracesJSON], [ReadTracesJSON], [DecodeExportResponse]) so trace batches can be streamed
// to any [io.Writer] or piped into an external OTLP collector or sender tool.
//
// # Span Hierarchy and Attribute Schema
//
// Every span carries a "span_kind" attribute ("capture", "step", "prefill",
// "kernel", "iket_stage", "gpu", or "candidate") and optional pass metadata
// ("timing", "pcsampling", "counters", or "telemetry"). Unmeasured optional
// attributes are omitted rather than emitted as zero.
//
//   - Capture spans ([StepSummarySpans], [ActivitySpans]) form the trace root
//     and carry hardware and build provenance ([SystemInfo]) plus accounting
//     margins.
//   - Step and prefill spans group kernel and memory activity within one
//     serving step, carrying wall_ms, busy_ms, idle_ms, graph_replay, and
//     per-op op_<op>_ms breakdowns.
//   - Kernel spans carry demangled kernel_name, launch configuration (grid,
//     block, threads, stream, graph_id, graph_node_id, launch_mode), roofline
//     metrics, and optional hardware counter or warp-stall attributes.
//   - IKET stage spans ([IKETChildSpans], [AppendIKETChildSpans]) nest under
//     their parent kernel span with span_kind="iket_stage", calibrated
//     wall-clock start and end timestamps
//     ([github.com/tmc/lib/nvidia/x/cudaprofile/iket.ClockCalibration]), stage
//     and stage_name, sm_id, warp_id, block_id, duration_ns, duration_us,
//     tick_resolution_ns, unresolved (< 4 timer ticks), and per-stage
//     summary statistics ([StageSummary]: stage_p50_ns, stage_p99_ns,
//     critical_path_share).
//   - Candidate lineage spans ([CandidateLineageSpan],
//     [AppendCandidateLineage]) record e-graph and serving candidate
//     evaluations (candidate_id, parent_candidate_id, generation, eclass_id,
//     enode, abba_delta_pct, aa_noise_pct, gate_status, promoted).
//   - Host CUDA API spans ([HostAPISpans]) carry span_kind="host.cuda_api",
//     one per host library call recorded by a uprobe collector, named after
//     the API, under a host.cuda_capture span holding thread coverage and
//     loss counters. Their clock is host CLOCK_MONOTONIC (clock.domain
//     host_mono), and clock.calibrated is false unless a [HostClock] built
//     from the serving IKET calibration maps them into the step spans'
//     domain, where they nest under step spans with a host.cuda_step
//     summary ([SummarizeHostSteps]).
//
// # Continuous Export Budget
//
// Package [github.com/tmc/lib/nvidia/x/spanschema] defines the span
// vocabulary; exports carry its core version as cudaotlp.schema_version.
// [InspectExport] rejects unknown span kinds
// and span/event attribute keys and reports per-kind counts and observed
// cardinality. Legacy unprefixed keys remain registered for existing consumers;
// new aggregation keys use the iket. prefix. General writers still accept
// custom producer attributes without applying the profiling vocabulary.
//
// [PrepareExport] defaults to per-kernel, per-stage summary events instead of
// individual warp spans. It retains exact device-duration totals, nearest-rank
// min/p50/p99/max, skew, and straggler coordinates. Detailed stage events are
// counted as iket.events_omitted; FullDetail retains them and every warp span.
// Step, layer, and kernel spans are retained. The default cap is 32000 spans;
// optional per-key cardinality limits reject the entire export on overflow.
// Summary events count separately in [ExportStats], so span reduction does not
// imply the same reduction in backend events or bytes.
//
// [ContinuousEventsPerMinute] proposes a shared target of 60000 events per
// minute at both c=16 and c=64, with 30000 each for continuous sampling and the
// flight recorder. These are planning allocations, not measured serving rates.
// Export preparation does not meter wall-clock rate; continuous callers must
// count spans plus events and enforce their share over time.
//
// OTLP resources carry cudaotlp.schema_version, cudaotlp.spans_emitted, and
// cudaotlp.span_counts (a JSON object of per-kind counts). JSONL has no resource
// envelope, so [WriteSpansJSONL] puts these batch fields on its first span.
// Writers compute counts for the exported batch without changing the input.
//
// # Trace Modes
//
// [TraceMode] names the serving trace tiers, cheapest first, from off
// through telemetry, step, host and kernel-timestamps to the IKET tiers that
// add probes to the device code. [TraceSample] selects which steps an IKET
// tier traces. Serving paths record both on their session span as
// trace.mode and trace.sample.
//
// # Differential Traces
//
// [DiffIKETSpans] aligns two IKET span trees, such as a bf16 and an fp8
// capture of one model, by structural path (step, layer, kernel.op, stage,
// sub-stage) and emits one trace whose root has span_kind="iket_diff". Every
// span carries diff.a_dur_ns, diff.b_dur_ns, diff.delta_ns, diff.speedup_x,
// diff.regression and diff.status, plus warp skew and achieved TFLOP/s
// comparisons where the arms record them. Per-warp stage spans merge into
// one node per stage measured by their p50.
//
// # PC Sampling Stall Attribution
//
// [ParseIKETSourceStageLineRanges] reads the source lines each IKET stage
// and sub-stage marker region covers, and [AttachIKETPCSamples] joins
// line-resolved CUPTI PC samples ([PCSampleLine]) onto the kernel and stage
// spans those lines belong to as pcsamp.* attributes. They are shares of
// samples over a whole sampling run: where warps were, and why they were not
// issuing, never how long a stage took.
//
// # Controls
//
// Any span or IKET stage range whose end timestamp precedes its start
// timestamp (before or after clock calibration) fails closed with
// [ErrInvertedStageSpan]. Exporting an empty span slice fails closed with
// [ErrEmptyOTLPBatch].
package cudaotlp
