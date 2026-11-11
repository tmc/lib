package tilebuild

import "github.com/tmc/lib/nvidia/x/isa/tileir"

// Exp emits cuda_tile.exp with full rounding.
func (b *Builder) Exp(x string, shape []int64) string {
	return b.ExpOf(x, tileir.NewTile(shape, tileir.Float32))
}

// ExpOf is like [Builder.Exp] for a tile of type ty, whose element type
// is f16, bf16, f32 or f64.
func (b *Builder) ExpOf(x string, ty tileir.Type) string {
	res := b.Name("exp")
	b.Emit([]string{res}, "exp", []string{x}, "{rounding_mode = full}", ty)
	return res
}

// Rsqrt emits cuda_tile.rsqrt.
func (b *Builder) Rsqrt(x string, shape []int64) string {
	return b.RsqrtOf(x, tileir.NewTile(shape, tileir.Float32))
}

// RsqrtOf is like [Builder.Rsqrt] for a tile of type ty, whose element
// type is f16, bf16, f32 or f64.
func (b *Builder) RsqrtOf(x string, ty tileir.Type) string {
	res := b.Name("rsqrt")
	b.Emit([]string{res}, "rsqrt", []string{x}, "", ty)
	return res
}

// Sigmoid emits 1/(1+exp(-x)).
func (b *Builder) Sigmoid(x string, shape []int64) string {
	ty := tileir.NewTile(shape, tileir.Float32)
	nx := b.NegF(x, ty)
	ex := b.Exp(nx, shape)
	cOne := b.ConstF32("one", 1.0, shape)
	den := b.BinaryF("addf", cOne, ex, ty)
	return b.BinaryF("divf", cOne, den, ty)
}

// SiLU emits x*sigmoid(x).
func (b *Builder) SiLU(x string, shape []int64) string {
	ty := tileir.NewTile(shape, tileir.Float32)
	sig := b.Sigmoid(x, shape)
	return b.BinaryF("mulf", x, sig, ty)
}
