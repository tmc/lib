// Package tilebuild constructs CUDA Tile IR operations for
// [github.com/tmc/lib/nvidia/x/isa/tileir] modules.
//
// A [Builder] appends operations in order and names their results. Each
// method emits one operation, or a short fixed sequence, with the result
// type and attributes the cuda-tile operation table requires, and returns
// the names of the values it defines. Memory operations take and return a
// token, which the caller threads from [Builder.MakeToken] through every
// load and store.
//
// The builder covers tiles of the integer types and of f16, bf16, f32 and
// f64, pointers to them and views of the memory at them, integer and
// floating-point arithmetic, and the conversions between them. The methods without a type in their
// parameters, such as [Builder.Load], are for FP32. It does not check its
// operands: use [tileir.Module.CheckOpTable]
// and [tileir.Module.Verify] on the finished module.
//
// Basic usage:
//
//	var b tilebuild.Builder
//	tok := b.MakeToken()
//	bx, _, _ := b.BlockID()
//	...
//	b.Return()
//	fn := &tileir.Function{Name: "k", Entry: true, Params: params, Operations: b.Ops()}
//
// A module the builder produced has not thereby been accepted by NVIDIA's
// tileiras assembler or run on a device.
//
// This package is outside the compatibility promise of
// github.com/tmc/lib/nvidia. Its API may change or be removed in patch releases.
//
// The import path of this package is provisional: the package may move.
package tilebuild
