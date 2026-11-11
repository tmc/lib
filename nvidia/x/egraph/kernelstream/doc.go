// Package kernelstream generates the CUDA source of egserve's simple kernel
// trajectory: 24 candidates of one fused kernel, RMSNorm (Stage s0) then a
// SwiGLU GEMV (Stage s1), each a rewrite of the baseline that the
// trajectory promotes or rejects, and the sandbox rewrites that edit a
// candidate.
//
// [Candidates] returns the candidates, [TU] joins candidates into one
// translation unit, and [Rewrite] applies sandbox rewrite rules to a
// candidate's lines. Each candidate runs in one block of [BlockThreads]
// threads with no dynamic shared memory. The source does not depend on the
// batch size.
//
// egserve compiles the translation unit with
//
//	nvcc --cubin -lineinfo -arch=<arch> -Xptxas -v
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia.
package kernelstream
