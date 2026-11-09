// Package cudaprofile records per-SM %globaltimer span rings from inside
// persistent CUDA kernels and exports them as Chrome Trace Event JSON for
// ui.perfetto.dev and chrome://tracing.
//
// CUPTI activity tracing records only the start and end of a kernel launch,
// so a persistent megakernel that runs thousands of training steps, serving
// tokens, and simulation frames in a single launch appears as one opaque bar.
// Package cudaprofile embeds [Header] (cudaprofile.cuh), which provides
// lock-free device-side span brackets:
//
//	unsigned long long t = cudaprofile_begin();
//	// ... work inside persistent loop ...
//	cudaprofile_end(prof, 1, t);
//
// When both endpoints have already been sampled via cudaprofile_now(),
// cudaprofile_record(prof, id, start, end) records the [start, end] span
// directly. [Header] also provides point markers (cudaprofile_mark),
// cross-iteration range tokens (cudaprofile_sentinel_token,
// cudaprofile_range_start/end), LIFO range stacks (cudaprofile_stack_init,
// cudaprofile_range_push/pop), block gating (cudaprofile_block_filter), and
// shared-memory span rings (cudaprofile_smem_ring, cudaprofile_smem_init,
// cudaprofile_smem_record, cudaprofile_smem_flush).
//
// On the host, [NewBuffer] lays out a zeroed capture buffer for [Config],
// [Decode] validates and sorts the recorded [Event] spans and reports any
// full-ring drops via [*DropError], and [Trace.WriteChromeTrace] writes a
// Perfetto-compatible timeline with one process track group per SM (%smid)
// and one thread track per warp. For long-running persistent kernels exposed
// through host-mapped or coherent memory, [NewLiveStreamConsumer] constructs
// a [LiveStreamConsumer] whose [LiveStreamConsumer.Poll] and
// [LiveStreamConsumer.DrainAndResetRing] methods incrementally decode newly
// sealed events and recycle ring slots without stopping the kernel.
//
// For CUTLASS-compatible In-Kernel Event Tracing (IKET) raw per-warp buffers,
// iket_pid_<pid>.trace.json and *.iket_dag.json serialization, compile-time
// region dependency graph verification, critical-path analysis, multi-rank
// calibration, and Perfetto flow export, see package
// [github.com/tmc/lib/nvidia/x/cudaprofile/iket].
//
// Native qualification (CUDAPROFILE_NATIVE_TEST=1 under gpu-lock) on an
// NVIDIA GB10 (sm_121a, 48 SMs, driver 580.173.02, CUDA 13.4) on 2026-11-05
// and on host lib-nccl-2xl4-20261106 (NVIDIA L4, sm_89, 58 SMs, driver
// 580.178.04, CUDA 13.2 / nvcc 12.9) on 2026-11-06 verified:
//
//   - TestNativeCaptureAndDrops: 4 blocks x 1 warp x 2 iterations of
//     100,000 clock64() cycles recorded 8 spans (first span 38.528 µs on GB10,
//     49.152 µs on L4), and a 1-ring capacity-2 buffer over 6 iterations
//     reported DropError{4}.
//   - TestNativeCudaprofileITSReconvergence (measured 2026-11-06 on host
//     lib-nccl-2xl4-20261106, NVIDIA L4 sm_89, driver 580.178.04, CUDA 13.2 /
//     nvcc 12.9): verified that __syncwarp(mask) reconvergence in
//     cudaprofile_record, cudaprofile_end, cudaprofile_smem_record and
//     cudaprofile_smem_flush records 1 event per call across 6 events in an
//     unstructured divergent warp (mask=0xF0F0F0F0), whereas without
//     __syncwarp(mask) non-elected lanes ran ahead and recorded 11 events
//     (counts 1:1, 2:1, 3:2, 4:2, 5:2, 6:3).
//   - TestNativeIKETInstrumentationOverhead in subpackage
//     [github.com/tmc/lib/nvidia/x/cudaprofile/iket] (measured 2026-11-07
//     over N=32 ABBA-ordered pairs of a 1-CTA x 4-warp x 4-iteration x
//     4-stage workload = 16 iket_range_push/pop ranges per warp, 64 ranges
//     total vs. the identical -DCUDAPROFILE_DISABLE untraced kernel timed by
//     device %globaltimer span): on NVIDIA GB10 (sm_121a, driver 580.173.02,
//     CUDA 13.4) recorded median untraced makespan 51,536.0 ns, median traced
//     makespan 57,952.0 ns, and median ABBA delta +6,512.0 ns (+12.67%,
//     407.0 ns/range per CTA, 101.8 ns/range/warp across 4 warps; 32/32
//     slower, two-sided sign test p=4.657e-10; A/A control noise floor
//     -176.0 ns / -0.34%, p=0.8601); on NVIDIA L4 (sm_89, GPU 1, driver
//     580.178.04, CUDA 13.2 / nvcc 12.9) recorded median untraced makespan
//     63,488.0 ns, median traced makespan 71,168.0 ns, and median ABBA delta
//     +7,680.0 ns (+12.10%, 480.0 ns/range per CTA, 120.0 ns/range/warp across
//     4 warps; 32/32 slower, two-sided sign test p=4.657e-10; A/A control
//     noise floor 0.0 ns / 0.00%, p=1.0).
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
package cudaprofile
