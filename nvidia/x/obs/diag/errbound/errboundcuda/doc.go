// Package errboundcuda runs CUDA kernels as [errbound.Kernel] values, on a
// GPU through NVRTC or on the host CPU through cudahostemu, so that
// [errbound.Check] can certify them.
//
// A [Launch] gives the kernel source, its entry point and launch shape,
// and binds each kernel argument to a graph input ([Input], [InputBF16]),
// a graph output ([Output]), a scalar ([Int], [Float]) or a null pointer
// ([Null]).
package errboundcuda
