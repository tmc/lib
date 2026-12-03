// Package lower provides tensor-term lowering, graph fusion, ONNX/StableHLO/TileIR
// frontends, tensor/expert-parallel megakernel builders, and KernelSpec candidate discovery.
//
// [PlanKernel.Launch] gives a step's entry point and launch shape, and
// [PlanKernel.WorkCounts] its derived work as [github.com/tmc/lib/nvidia/x/ir/rank]
// prices it: global loads and stores counted in sectors as the emitted source
// issues them, the working set, and FP32 operations. Work is derived for skinny
// gemm and row kernels; other kinds are refused with [ErrNotDescribed].
// [CubinResources] reads registers, static shared memory, stack frame and text
// size from a compiled cubin, which [github.com/tmc/lib/nvidia/x/ir/rank.DescribePlan]
// combines into each step's launch description.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package lower
