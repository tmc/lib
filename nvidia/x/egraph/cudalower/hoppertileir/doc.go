// Package hoppertileir lowers cudalower kernels to NVIDIA CUDA Tile IR modules
// and checks the modules against an independent reference. It is the only
// Tile IR lowering in egraph and its subpackages.
//
// [Lower] lowers a [cudalower.PlanKernel], [LowerPlan] every kernel of a
// [cudalower.Plan], and [LowerMegakernel] a one-stage [cudalower.Megakernel].
// Only FP32 row kernels lower. [LowerNormalizedProjection] lowers an egraph
// normalized projection. Every op, attribute and type emitted is in the
// Tile IR op table, and a module's meaning is its operations: comments and
// SSA names carry nothing.
//
// [Verify] checks cudalower's CUDA C++ for a row kernel (under cudahostemu)
// and its Tile IR module (comments stripped, encoded, decoded and run by
// [Eval]) against a float64 evaluation of the kernel description. Passing
// shows that our encoder's bytecode, read back by our decoder, computes the
// kernel. It does not show that tileiras accepts the bytecode or that a GPU
// running it agrees.
//
// GEMMs, multi-stage megakernels and row kernels using features the
// lowering cannot express are refused with an [*UnsupportedError] naming
// the cudalower field responsible.
//
// Basic usage:
//
//	mod, err := hoppertileir.Lower(cudalower.PlanKernel{Row: &k})
//	bc, err := mod.EncodeBytecode()
//	rep, err := hoppertileir.Verify(ctx, cudalower.PlanKernel{Row: &k, Rows: 4})
package hoppertileir
