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
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudaautotune
