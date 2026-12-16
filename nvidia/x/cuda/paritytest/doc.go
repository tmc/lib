// Package paritytest provides a single-buffer A/B kernel parity, N-run
// bit-identical repeatability, and 128-row tail-slack canary harness emitting
// hash-bound [github.com/tmc/lib/nvidia/x/obs/cudaprof/parity.Receipt] values.
//
// Host tests can call [CompareOutputs], [FillTailCanary], [VerifyTailCanary],
// and [CheckAlignment] directly without a GPU. Device tests call
// [CompareKernels] and [CheckTailSlack], which wrap [cuda.ErrHardwarePending]
// when invoked without an open [cuda.Device].
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package paritytest
