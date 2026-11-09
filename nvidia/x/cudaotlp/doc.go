// Package cudaotlp encodes CUDA profiling captures, in-kernel event trace
// (IKET) stage spans and summaries, and continual-optimization candidate
// lineage as OpenTelemetry (OTLP) trace batches and newline-delimited JSON
// streams.
//
// The package uses the span and attribute schema from the lib-why-slower /
// lib-nvidia profiling pipeline and provides a dependency-free, offline OTLP
// protobuf, OTLP JSON, and JSONL reader/writer ([WriteSpansJSONL],
// [ReadSpansJSONL], [MarshalTraces], [WriteTraces], [MarshalTracesJSON],
// [WriteTracesJSON], [DecodeExportResponse]) so trace batches can be streamed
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
//
// # Controls
//
// Any span or IKET stage range whose end timestamp precedes its start
// timestamp (before or after clock calibration) fails closed with
// [ErrInvertedStageSpan]. Exporting an empty span slice fails closed with
// [ErrEmptyOTLPBatch].
package cudaotlp
