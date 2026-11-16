// Package gemmrate measures the dense tensor-core GEMM rate a device
// achieves on one shape.
//
// [Run] multiplies an M by K matrix by a K by N matrix with cuBLASLt,
// BF16 or FP8 (E4M3) inputs, FP32 accumulation and BF16 output, and times
// each call between two CUDA events on one stream. A rate is 2*M*N*K
// floating-point operations over one call's device time; [Summarize]
// reduces the per-call rates to a median, minimum and maximum.
//
// A rate is reported only for a kernel that computes the right answer. Before
// timing, Run checks a small product of small integers exactly against a CPU
// reference, and after timing it checks two rows of the timed product within
// one BF16 unit in the last place. Either mismatch is an error, not a rate.
//
// The result is an achieved rate on one shape, layout, library version and
// clock state. It belongs beside a cited peak, such as the PrecisionPeaks of
// package obsmodel, as evidence about that peak; it never replaces one.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
package gemmrate
