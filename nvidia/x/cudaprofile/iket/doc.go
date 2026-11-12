// Package iket implements CUTLASS-compatible In-Kernel Event Tracing (IKET)
// device buffers, trace and compile-time region dependency graph (DAG) JSON
// serialization, scoped dependency verification, critical-path analysis,
// multi-rank clock calibration, and Perfetto protobuf/JSON export.
//
// Device kernels include [Header] (iket.cuh) to record per-warp raw events
// into buffers allocated with [NewBuffer] for [Config] and decoded on the
// host by [Decode] using event names registered in [Names] ([NewNames]):
//
//   - iket_warp_begin and iket_warp_end record true warp entry and exit
//     timestamps into [WarpLifetime].
//   - iket_mark records point markers ([Marker]) with optional scalar
//     payloads extracted from the first active lane via __shfl_sync.
//   - iket_range_push and iket_range_pop (reserved ID [EventPop] = 31)
//     record nested LIFO ranges ([RangePushPop]) with unbounded host-decoded
//     depth.
//   - iket_range_start, iket_range_end, and iket_sentinel_token record
//     cross-iteration token ranges ([RangeStartEnd]).
//   - iket_internal_event attaches internal tracer events ([InternalEvent])
//     to the currently open range on the warp.
//   - iket_cluster_filter gates recording to a target cluster coordinate
//     with out-of-range fallback to CTA (0, 0, 0) (paired with
//     [ParseEnabledCluster], [ParseEnabledClusterConfig],
//     [ResolveEnabledCluster], and [ClampEnabledCluster]).
//   - iket_hw_trace_mark_b32 and iket_hw_trace_mark_b64 emit the PTX 9.5
//     trace.mark hardware event on sm_107f-family targets and fall back to
//     iket_mark elsewhere. Hardware events are not written to the IKET
//     buffer. [FormatPTXMetadataSection] writes the module's
//     .metadata_section naming each event-id and its label
//     ([PTXMetadataLabel]), [InsertPTXMetadataSection] splices it into the
//     compiled PTX, and [ParsePTXMetadataSection] reads the stage names
//     back from PTX for [LaunchInfo.Names].
//
// Kernels that record span rings with [github.com/tmc/lib/nvidia/x/cudaprofile]
// convert [*cudaprofile.Trace] values via [FromSpanTrace],
// [FromSpanTraceWithInfo], [WriteSpanTrace], [Trace.AppendSpanTrace],
// [Trace.AppendGraphSpanTrace], and [Trace.ToSpanTrace].
//
// On the host, [ParseTrace], [WriteTrace], [Trace.WriteJSON], and
// [Trace.SummarizeRegions] read, write, and summarize iket_pid_<pid>.trace.json
// files. [DAG], [NewDAG], [DAG.AddEdge], [ParseDAG], [DAG.CheckTrace],
// [DAG.CheckTraceScoped] (at [ScopeWarp], [ScopeBlock], and [ScopeGrid]),
// [DAG.CheckTraceWithOptions], [DAG.CheckTraceWithDefaultTolerance], and
// [DAG.CriticalPath] verify compile-time region dependency graphs
// (*.iket_dag.json) and compute critical-path schedules and per-region slack.
// [CalibrateTrace] and [MergeMultiRankTraces] align multi-GPU traces onto a
// shared timeline, [Trace.WritePerfetto], [SummarizePerfettoTrace], and
// [WritePerfettoFlowJSON] export Perfetto .pftrace and causal flow timelines,
// [StageSpans], [TraceToOTLPSpans], [AppendOTLPSpans], and [SummarizeOTLPStages]
// convert calibrated stage intervals into OpenTelemetry child spans through
// [github.com/tmc/lib/nvidia/x/cudaotlp] (rejecting inverted ranges with
// [ErrInvertedStageSpan] and resolving per-device %globaltimer tick resolution
// via [Trace.ResolveTimerResolutionNs] and [MeasureTraceTimerResolution]),
// [ABBASpanBlock], [OverheadSummary], [OverheadReport], [ComputeABBAOverhead],
// [MeasureInstrumentationOverhead], and [MeasureIKETInstrumentationOverhead]
// analyze ABBA-ordered traced vs. untraced device %globaltimer makespans with
// a two-sided binomial sign test and an untraced-vs-untraced A/A noise-floor
// control, and [ValidationReport], [DeviceTimerResolution],
// [SummarizeDeviceTimerResolution], [KnownDurationControl],
// [BuildKnownDurationControl], [PopulateAndValidateKnownDurations],
// [CrossSMReport], [SummarizeCrossSMSpread], [OverheadWithAAComparison],
// [CompareOverheadWithAA], [NegativeControlReport], and
// [RunConstantTimestampNegativeControl] validate IKET timestamps against
// independent CUDA stream event and CUPTI kernel activity clocks, cross-SM
// release skew, ABBA overhead vs. A/A noise floor, and constant-timestamp
// negative controls.
//
// Native qualification (CUDAPROFILE_NATIVE_TEST=1 under gpu-lock) verified:
//
//   - TestNativeIKETInstrumentValidation on NVIDIA GB10 (host gpu-host, sm_121a,
//     48 SMs, driver 580.173.02, CUDA 13.0 / nvcc V13.4, 2026-11-08): measured
//     %globaltimer tick resolution 32 ns (4,096 samples, min/GCD delta 32 ns);
//     verified 4 known-duration %clock64 spin controls (2 µs, 50 µs, 500 µs,
//     2 ms) against launch-overhead-adjusted CUDA events (|iket - adj_event|
//     255 ns / 8.05% at 2 µs, 448 ns / 0.88% at 50 µs, 5,152 ns / 1.02% at
//     500 µs, 6,145 ns / 0.31% at 2 ms) and CUPTI kernel activity (|iket -
//     adj_cupti| <= 34 ns / <= 0.94% across all 4 durations); measured 48-SM
//     1,000-release cross-SM %globaltimer consistency upper bound (including
//     global-flag propagation skew) p50=288 ns, p99=320 ns, max=352 ns;
//     measured N=20 ABBA pairs of off_vs_coarse (+8,256.0 ns / +173.74%,
//     p=1.907e-06) and off_vs_substage (+22,728.0 ns / +478.79%, p=1.907e-06)
//     against an A/A noise floor of 0.0 ns (0.00%, p=0.4240); and confirmed
//     constant-timestamp negative control rejection.
//
//   - TestNativeIKETInstrumentValidation on NVIDIA L4 (host
//     lib-nccl-2xl4-20261106 GPU 1, sm_89, 58 SMs, driver 580.178.04,
//     CUDA 12.9, 2026-11-08): measured %globaltimer tick resolution 1,024 ns
//     (4,096 samples, min/GCD delta 1,024 ns); verified 4 known-duration
//     %clock64 spin controls (2 µs, 50 µs, 500 µs, 2 ms) against
//     launch-overhead-adjusted CUDA events (|iket - adj_event| 575 ns at 2 µs,
//     576 ns / 1.14% at 50 µs, 31 ns / 0.01% at 500 µs, 160 ns / 0.01% at 2 ms)
//     and CUPTI kernel activity (|iket - adj_cupti| <= 479 ns across all 4
//     durations; differential CUPTI error <= 31 ns); measured 58-SM
//     1,000-release cross-SM %globaltimer consistency upper bound (including
//     global-flag propagation skew) p50=320 ns, p99=352 ns, max=384 ns;
//     measured N=20 ABBA pairs of off_vs_coarse (+9,792.0 ns / +149.63%,
//     p=1.907e-06) and off_vs_substage (+25,632.0 ns / +391.69%, p=1.907e-06)
//     against an A/A noise floor of 0.0 ns (0.00%, p=0.5078); and confirmed
//     constant-timestamp negative control rejection.
//
//   - TestNativeIKETInstrumentationOverhead on NVIDIA GB10 (host gpu-host, sm_121a,
//     48 SMs, driver 580.173.02, CUDA 13.4 / nvcc V13.4.59, 2026-11-07): over
//     N=32 ABBA-ordered pairs of a 1-CTA x 4-warp x 4-iteration x 4-stage
//     workload (16 iket_range_push/pop ranges = 32 raw events plus
//     iket_warp_begin/end per warp, 64 ranges total) vs. the identical
//     -DCUDAPROFILE_DISABLE untraced kernel timed by device %globaltimer span,
//     recorded median untraced makespan 51,536.0 ns, median traced makespan
//     57,952.0 ns, and median ABBA delta +6,512.0 ns (+12.67% overhead,
//     407.0 ns per stage range per CTA, 101.8 ns/range/warp across 4
//     concurrent warps; 32/32 blocks traced slower, two-sided sign test
//     p=4.657e-10), against an N=32 untraced-vs-untraced A/A control noise
//     floor of -176.0 ns (-0.34%, two-sided sign test p=0.8601).
//
//   - TestNativeIKETInstrumentationOverhead on NVIDIA L4 (host
//     lib-nccl-2xl4-20261106 GPU 1, sm_89, 58 SMs, driver 580.178.04,
//     CUDA 13.2 / nvcc 12.9, 2026-11-07): over the same N=32 ABBA-ordered
//     1-CTA x 4-warp x 16-range workload, recorded median untraced makespan
//     63,488.0 ns, median traced makespan 71,168.0 ns, and median ABBA delta
//     +7,680.0 ns (+12.10% overhead, 480.0 ns per stage range per CTA,
//     120.0 ns/range/warp across 4 concurrent warps; 32/32 blocks traced
//     slower, two-sided sign test p=4.657e-10), against an N=32
//     untraced-vs-untraced A/A control noise floor of 0.0 ns (0.00%,
//     two-sided sign test p=1.0).
//
//   - TestNativeIKETEndToEndMegakernel in package
//     [github.com/tmc/lib/nvidia/x/egraph/qualify] (measured 2026-11-07 over
//     N=32 ABBA-ordered pairs of an L1-instrumented 3-stage persistent
//     [github.com/tmc/lib/nvidia/x/egraph/cudalower.Megakernel]
//     rmsnorm_quant -> skinny_gemm -> swiglu_quant across 17 CTAs x 8 warps =
//     136 stage ranges + 136 warp-lifetime ranges vs. -DCUDAPROFILE_DISABLE):
//     on NVIDIA GB10 (sm_121a, driver 580.173.02, CUDA 13.4) recorded median
//     untraced makespan 9,160.0 ns, median traced makespan 14,184.0 ns, and
//     median ABBA delta +5,016.0 ns (+56.05%, 1,672.0 ns/stage,
//     209.0 ns/range/warp along the 24-warp-range critical path,
//     36.9 ns/range/warp across all 136 stage ranges; 32/32 slower,
//     p=4.657e-10; A/A control noise floor +192.0 ns / +2.24%, p=0.2153); on
//     NVIDIA L4 (sm_89, GPU 1, driver 580.178.04, CUDA 13.2 / nvcc 12.9)
//     recorded median untraced makespan 10,240.0 ns, median traced makespan
//     15,360.0 ns, and median ABBA delta +4,864.0 ns (+46.31%,
//     1,621.3 ns/stage, 202.7 ns/range/warp along the 24-warp-range critical
//     path, 35.8 ns/range/warp across all 136 stage ranges; 32/32 slower,
//     p=4.657e-10; A/A control noise floor 0.0 ns / 0.00%, p=0.1338).
package iket
