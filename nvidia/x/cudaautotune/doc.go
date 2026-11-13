// Package cudaautotune implements closed-loop PTX register-budget (.maxnreg),
// loop-unroll (#pragma unroll), and cp.async pipeline stage autotuning for
// persistent CUDA kernels.
//
// A [Campaign] combines three inputs to evaluate candidate specializations of a
// kernel:
//   - static PTX live-range and instruction counts from [github.com/tmc/lib/nvidia/x/cudaptx],
//   - per-entry register, spill-store, spill-load, and shared-memory footprints
//     parsed by [github.com/tmc/lib/nvidia/x/ptxasinfo], and
//   - optional hardware execution timings and CUPTI warp-stall observations
//     when run on a target device.
//
// Candidate evaluations distinguish three states:
//   - Measured: compiled by ptxas and timed on a named GPU under gpu-lock,
//     recording register count, spill bytes, occupancy, and paired execution
//     latency.
//   - Refused: rejected by ptxas resource ceilings or shared-memory limits,
//     wrapping [github.com/tmc/lib/nvidia/x/cudaerrors.ErrUnsupported].
//   - Pending: scored by static spill-free occupancy heuristics without device
//     execution, wrapping [github.com/tmc/lib/nvidia/x/cudaerrors.ErrHardwarePending].
//
// # Source knobs
//
// A [Loop] searches knobs in kernel source by measurement. A [Knob] is a
// list of values and the anchored [Edit]s that set one; an edit whose
// anchor is missing or ambiguous is refused, and [Space.Verify] in a test
// catches an anchor a source change left stale. Each [Loop.Round] builds
// every neighbor of the incumbent through an [Evaluator]: every knob moved
// one value, and each coupled pair moved together. A neighbor is refused
// if it breaks a [Space] rule, fails [ResourceGate] (more spills or stack,
// or no block resident by [github.com/tmc/lib/nvidia/x/cudaoccupancy]), or
// computes a different output. The rest are screened in a few ABBA blocks;
// the screen only decides which candidates are worth confirming. The
// verdict is [github.com/tmc/lib/nvidia/x/pairedtiming.Run]'s: a candidate
// is promoted when it is Faster on some bench and Slower on none.
// [RoundResult.Decisions] records each confirmed pair as a
// [github.com/tmc/lib/nvidia/x/egraph/kernelrank.Decision].
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudaautotune
