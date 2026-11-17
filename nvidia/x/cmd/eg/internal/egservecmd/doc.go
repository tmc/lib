// Live IKET stage annotations (/v1/kernels/stream), calibrated Perfetto track
// merging (/v1/flight/trace.json), and the 4-tick usefulness gate:
//
//   - /v1/kernels/stream emits per-stage IKET metrics (iket_median_ns,
//     iket_p99_ns, iket_critical_path_share, iket_warp_skew_ns,
//     iket_dropped_events, iket_tick_resolution_ns) only when measured, omitting
//     all iket_* keys when no IKET trace is attached.
//   - /v1/flight/trace.json merges calibrated *iket.Trace coarse stage ranges
//     onto the "IKET Stages" Perfetto track using iket.MergeMultiRankTraces and
//     iket.ClockCalibration while preserving byte-identical host/CUPTI events
//     when no IKET trace is attached.
//   - Every live view response carries a tracing_overhead banner quoting the L3
//     ABBA instrumentation overhead on GB10 (sm_121a: +6,512.0 ns / +12.67%,
//     407.0 ns/range/CTA, 101.8 ns/range/warp on 16-range; +5,016.0 ns /
//     +56.05%, 1,672.0 ns/stage, 209.0 ns/crit-warp-range, 36.9 ns/range/warp
//     on 3-stage cudalower.Megakernel; 32 ns tick) and L4 (sm_89: +7,680.0 ns /
//     +12.10%, 480.0 ns/range/CTA, 120.0 ns/range/warp on 16-range;
//     +4,864.0 ns / +46.31%, 1,621.3 ns/stage, 202.7 ns/crit-warp-range,
//     35.8 ns/range/warp on 3-stage cudalower.Megakernel; 1,024 ns tick), and
//     flags any stage shorter than 4 timer ticks as "unresolved (<4 ticks)"
//     with numeric durations omitted.
package egservecmd
