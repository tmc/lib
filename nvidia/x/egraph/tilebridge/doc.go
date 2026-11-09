// Package tilebridge lowers FP32 row kernel specifications and egraph
// normalized projections ([NormalizedProjectionToTileIR]) into NVIDIA CUDA
// Tile IR modules, formats and parses textual Tile IR, encodes Tile IR
// bytecode, and interprets the decoded bytecode. It is the only Tile IR
// lowering in egraph and its subpackages.
//
// [VerifyDualTargetAgreement] checks a row kernel's CUDA C++ (under
// cudahostemu) and its Tile IR module (comments stripped, encoded, decoded
// and interpreted) against a float64 evaluation of the kernel description.
// Passing shows that our encoder's bytecode, read back by our decoder,
// computes the kernel. It does not show that tileiras accepts the bytecode or
// that a GPU running it agrees.
//
// GEMMs, multi-stage megakernels and row kernels using features this
// package cannot express are refused with an [*UnsupportedError].
//
// Basic usage:
//
//	rk := tilebridge.NewRMSNormKernel("rmsnorm_f32", 64, 1e-5)
//	mod, err := tilebridge.StepToTileIR(tilebridge.Step{Row: &rk})
//	bc, err := tilebridge.EncodeTileIR(mod)
package tilebridge
