// Package errboundcuda runs CUDA kernels as [errbound.Kernel] values, on a
// GPU through NVRTC or on the host CPU through [github.com/tmc/lib/nvidia/x/nn/hostemu], so that
// [errbound.Check] can certify them.
//
// A [Launch] gives the kernel source, its entry point and launch shape,
// and binds each kernel argument to a graph input ([Input], [InputBF16]),
// a graph output ([Output]), a scalar ([Int], [Float]) or a null pointer
// ([Null]).
//
// This package is outside the compatibility promise of github.com/tmc/lib/nvidia.
// Its API may change or be removed in patch releases.
package errboundcuda
