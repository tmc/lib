// Package kernel models CUDA kernel artifacts, reusable kernel specifications,
// fixed-width parameter ABI schemas, CUBIN inspection, target SM capabilities,
// admission clauses, dynamic shared-memory headroom budgets, and host/device
// struct layout specs.
//
// Use [KernelSpec], [SpecRegistry], and [RegisterSpec] to declare parameterized
// kernel emitters for both direct NVRTC compilation and automatic candidate
// discovery in nvidia/x/ir/lower. Use [NewSchema] and [NewArtifact] to describe
// compiled PTX/CUBIN/LTOIR/TileIR kernels and pack parameter banks, [ParseCUBIN]
// and [TargetSM] to inspect ELF resource metadata and architecture limits,
// [Registry] to evaluate load/bind/swap admission clauses, [Inspect] and
// [PreparePlan] to check and configure per-block shared-memory ceilings, and
// [ParseLayout] to generate matching Go and CUDA C++ struct definitions with
// compile-time layout assertions.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package kernel
