// Package cudamultimem plans and emits device-initiated NVLink and peer-to-peer
// multicast reductions (multimem.ld_reduce and multimem.red) for persistent
// CUDA megakernels without host-side collective launches.
//
// NewPlan validates rank topology, symmetric virtual-memory alignment, and PTX
// instruction support for Hopper (sm_90a) and Blackwell (sm_100a, sm_121a)
// targets:
//   - Targets with NVSwitch multicast fabric support admit one-instruction
//     multimem.ld_reduce.relaxed.sys.global.add and multimem.red.relaxed.sys.global.add
//     lowering over BF16x2 and FP32 vectors.
//   - Targets without NVSwitch fabric multicast (such as single-socket sm_121a
//     or PCIe-only peers) refuse hardware multimem instructions with
//     [github.com/tmc/lib/nvidia/x/cudaerrors.ErrUnsupported] and lower to
//     peer-mapped direct global atomic/load-add fallbacks when peer access is
//     admitted.
//   - Plans that have not been executed on a physical multi-rank clique report
//     device collective throughput as Unmeasured and wrap hardware execution
//     claims with [github.com/tmc/lib/nvidia/x/cudaerrors.ErrHardwarePending].
//
// Source emission and plan validation establish PTX syntax and alignment
// contracts only; they are permission to attempt, never evidence of fabric
// admission.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package cudamultimem
