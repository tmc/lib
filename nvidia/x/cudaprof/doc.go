// Package cudaprof writes caller-supplied and in-process CUPTI CUDA execution
// observations as Go profiles, Perfetto traces, and bounded in-memory recordings.
//
// Callers may either supply host-measured observations to a [Session] or
// [FlightRecorder], or run an in-process [StepProfiler] ([NewStepProfiler],
// [StartStepProfiler]) that collects CUPTI activity records directly without
// LD_PRELOAD or CUDA_INJECTION64_PATH. [Do] and [DoOp] attach Go pprof labels,
// bracket the callback with an NVTX range when available, push a CUPTI external
// correlation ID when [Correlate] or [StepProfiler] is active, and retain
// bounded label and call-stack tables keyed by external correlation ID.
//
// # In-Process Step Profiling and CUDA Graph Node Attribution
//
// [StepProfiler.BeginStep] and [StepProfiler.EndStep] (or [StartStepProfiler]
// and [StepProfiler.Stop]) capture per-kernel and per-memory CUPTI activity
// records, attribute each launch to its enclosing [Do] scope, and return a
// [StepSummary] with [StepSummary.CheckAccounting], [StepSummary.WriteTable],
// [StepSummary.WritePprof], and [StepSummary.WritePerfetto]. While a capture is
// active, [StepProfiler] registers a SIGTERM handler (unless
// [StepConfig.DisableSIGTERMFinalize] is set) that flushes active CUPTI buffers
// and writes any configured finalize artifacts before re-raising SIGTERM.
//
// For CUDA Graphs, [StartGraphNodeTracker] subscribes to CUPTI resource
// callbacks (graph node creation and cloning) so nodes captured inside [Do]
// scopes retain their capture-time operation attribution when replayed via
// cuGraphLaunch with per-node kernel activity records (GraphNodeID / SourceGraphNodeID).
//
// # Measured In-Process StepProfiler Overhead (N = 20 ABBA and A/A Pairs)
//
// Measured via TestNativeStepProfilerOverheadABBA on a 7-op, 10-kernel
// transformer step (~8.48 ms device span):
//
//   - NVIDIA L4 (sm_89, driver 580.178.04, CUDA 12.9, GPU 1):
//     Eager step: Unprofiled median 8484.8 µs, Profiled median 8520.5 µs,
//     ABBA delta +35.73 µs (+0.42%), A/A noise floor -0.11 µs (-0.00%).
//     CUDA Graph replay: Unprofiled median 8487.4 µs, Profiled median 8530.2 µs,
//     ABBA delta +42.88 µs (+0.51%), A/A noise floor +0.10 µs (+0.00%).
//   - NVIDIA GB10 (sm_121a, driver 580.173.02, CUDA 13.4):
//     Eager step: Unprofiled median 8481.6 µs, Profiled median 8485.3 µs,
//     ABBA delta +3.73 µs (+0.04%), A/A noise floor -0.08 µs (-0.00%).
//     CUDA Graph replay: Unprofiled median 8470.5 µs, Profiled median 8474.8 µs,
//     ABBA delta +4.27 µs (+0.05%), A/A noise floor -0.05 µs (-0.00%).
//
// # Measured nsys 2% Oracle and Driver API Firewall (N = 20 ABBA Pairs)
//
// Measured via TestNativeStepProfilerNsysOracle (7-op, 10-kernel step) and
// TestNativeStepProfilerLlamaDecodeFirewallABBA (synthetic 148-launch bandwidth
// step (2.47 GB cold), reading 2,471,491,584 B across 148 kernels + 2 async
// memcpys, validated via cudaroofline.CheckColdBenchmark):
//
//   - nsys kernel/op duration agreement:
//     L4 (sm_89, CUDA 12.9): max per-kernel diff 0.01%, max per-op diff 0.01%,
//     total kernel span 8,460,627 ns vs nsys 8,460,754 ns (0.00% diff).
//     GB10 (sm_121a, CUDA 13.4): max per-kernel diff 0.12% (0.23% across runs),
//     max per-op diff 0.12% (0.23% across runs), total kernel span 8,460,818 ns
//     vs nsys 8,459,972 ns (0.01% diff).
//   - Driver API Firewall on synthetic 148-launch bandwidth step (2.47 GB cold,
//     2,471,491,584 B / step, L4 sm_89):
//     Firewall ON: TotalDriverAPIs=561, KeptDriverAPIs=151, DroppedDriverAPIs=410
//     (73.1% dropped), TotalRecords=861 vs 1271 unfiltered; DeviceSpan median
//     9.514 ms (259.77 GB/s, 99.3% of 261.60 GB/s ceiling) vs 9.515 ms
//     (259.75 GB/s) unfiltered (ABBA delta +0.45 µs / +0.00%, A/A +3.29 µs /
//     +0.03%); CallbackNanos median 812.50 µs vs 1142.94 µs unfiltered
//     (ABBA delta +330.44 µs / +40.7% unfiltered, A/A -378.69 µs / -37.6%).
//   - Driver API Firewall on synthetic 148-launch bandwidth step (2.47 GB cold,
//     2,471,491,584 B / step, GB10 sm_121a):
//     Firewall ON: TotalDriverAPIs=626, KeptDriverAPIs=151, DroppedDriverAPIs=475
//     (75.9% dropped), TotalRecords=926 vs 1401 unfiltered; DeviceSpan median
//     10.941 ms (225.90 GB/s, 94.3% of 239.60 GB/s ceiling) vs 10.930 ms
//     (226.12 GB/s) unfiltered (ABBA delta -10.87 µs / -0.10%, A/A -24.66 µs /
//     -0.22%); CallbackNanos median 1000.60 µs vs 1525.60 µs unfiltered on the
//     synthetic 148-launch bandwidth step (2.47 GB cold) (ABBA delta +525.00 µs /
//     +52.5% unfiltered, A/A -65.04 µs / -8.8%), and no measurable callback CPU
//     difference on GB10 (within A/A noise) on a synthetic 148-launch busy-wait
//     stand-in (0 B) (1033.05 µs vs 1088.38 µs, ABBA +55.32 µs vs A/A +49.79 µs).
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudaprof
