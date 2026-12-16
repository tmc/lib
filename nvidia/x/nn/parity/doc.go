// Package parity provides offline numerical comparison, bisection, router
// boundary verification, quantization bin-flip simulation, and hash-bound
// receipt emission for tensor and logit dumps.
//
// Use [Decode] or [LoadTensorFile] to read raw little-endian binary or JSON
// tensors (`f32`, `bf16`, `f16`, `fp8e4m3fn`, `q8_1`) into float64 slices,
// [CompareTensors] for Frobenius outlier-aware tensor and logit parity,
// [CompareRouters] for top-k expert routing and residual-cutoff checks,
// [SimulateQ81Flips] or [SimulateFP8Flips] for discrete rounding-cliff
// analysis, and [BuildTensorReceipt] or [WriteReceipt] to emit hash-bound
// [github.com/tmc/lib/nvidia/x/obs/cudaprof/parity.Receipt] JSON.
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package parity
