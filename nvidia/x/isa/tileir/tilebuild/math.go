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

// MathF emits the elementwise function opCode of the tile x of type ty,
// whose element type is f16, bf16, f32 or f64: "exp2", "log", "log2",
// "sin", "cos", "tan", "sinh", "cosh", "floor" or "ceil", which take no
// attributes, "sqrt", rounding to nearest even, or "tanh", with full
// rounding.
func (b *Builder) MathF(opCode, x string, ty tileir.Type) string {
	attr := ""
	switch opCode {
	case "sqrt":
		attr = "{rounding_mode = nearest_even}"
	case "tanh":
		attr = "{rounding_mode = full}"
	}
	res := b.Name(opCode)
	b.Emit([]string{res}, opCode, []string{x}, attr, ty)
	return res
}

// PowF emits cuda_tile.fpowf: x raised to the power y, both of type ty.
func (b *Builder) PowF(x, y string, ty tileir.Type) string {
	res := b.Name("fpowf")
	b.Emit([]string{res}, "fpowf", []string{x, y}, "", ty)
	return res
}

// PowI emits cuda_tile.fpowi: x, of type ty, raised to the power n, a
// tile of the same shape of i8, i16 or i32 read as signed. It needs
// Tile IR 13.4.
func (b *Builder) PowI(x, n string, ty tileir.Type) string {
	res := b.Name("fpowi")
	b.Emit([]string{res}, "fpowi", []string{x, n}, "", ty)
	return res
}

// Atan2 emits cuda_tile.atan2: the arc tangent of y/x in the quadrant
// of the point (x, y), as math.Atan2(y, x). It needs Tile IR 13.2.
func (b *Builder) Atan2(y, x string, ty tileir.Type) string {
	res := b.Name("atan2")
	b.Emit([]string{res}, "atan2", []string{y, x}, "", ty)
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
