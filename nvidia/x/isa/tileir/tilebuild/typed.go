package tilebuild

import (
	"encoding/binary"
	"encoding/hex"
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// This file holds the operations on tiles of any element type: typed
// constants and memory, integer arithmetic and conversions. The
// attributes are those of cuda-tile's Ops.td at v13.4.0.

// elemBytes returns the size in bytes of a constant element of type elem.
func elemBytes(elem tileir.Type) int {
	switch elem.Kind() {
	case tileir.KindInt1, tileir.KindInt8:
		return 1
	case tileir.KindInt16, tileir.KindFloat16, tileir.KindBFloat16:
		return 2
	case tileir.KindInt32, tileir.KindFloat32:
		return 4
	}
	return 8
}

// Const emits a constant tile of the given shape whose every element has
// the encoding in the low bits of bits: two's complement for an integer
// element type, and the IEEE 754 or bfloat16 bit pattern for a
// floating-point one. An i1 element is true if bits is odd. The element
// type must be an integer or f16, bf16, f32 or f64.
func (b *Builder) Const(prefix string, elem tileir.Type, bits uint64, shape []int64) string {
	if elem.Kind() == tileir.KindInt1 {
		// One byte of all zeros or all ones is a splat.
		bits = -(bits & 1)
	}
	var raw [8]byte
	binary.LittleEndian.PutUint64(raw[:], bits)
	res := b.Name(prefix)
	attr := fmt.Sprintf(`{value = dense<"0x%s">}`, hex.EncodeToString(raw[:elemBytes(elem)]))
	b.Emit([]string{res}, "constant", nil, attr, tileir.NewTile(shape, elem))
	return res
}

// OffsetPtrOf is like [Builder.OffsetPtr] for a pointer to elem.
func (b *Builder) OffsetPtrOf(elem tileir.Type, basePtr, idxI64 string, shape []int64) string {
	ptrTileTy := tileir.NewTile(shape, tileir.NewPointer(elem))
	baseTile := basePtr
	if len(shape) > 0 {
		if len(shape) == 1 && shape[0] == 1 {
			baseTile = b.Reshape(basePtr, ptrTileTy)
		} else {
			r1 := b.Reshape(basePtr, tileir.NewTile([]int64{1}, tileir.NewPointer(elem)))
			baseTile = b.Broadcast(r1, ptrTileTy)
		}
	}
	res := b.Name("ptr")
	b.Emit([]string{res}, "offset", []string{baseTile, idxI64}, "", ptrTileTy)
	return res
}

// LoadOf is like [Builder.Load] for a tile of elem.
func (b *Builder) LoadOf(elem tileir.Type, ptrTile, tokIn string, shape []int64) (string, string) {
	val := b.Name("ld")
	tokOut := b.Name("tok")
	ty := tileir.NewTile(shape, elem)
	tupleTy := tileir.NewFunction(nil, []tileir.Type{ty, tileir.Token})
	b.Emit([]string{val, tokOut}, "load_ptr_tko", []string{ptrTile, tokIn}, "{memory_ordering_semantics = weak}", tupleTy)
	return val, tokOut
}

func signedness(signed bool) string {
	if signed {
		return "signed"
	}
	return "unsigned"
}

// WrapI emits the integer binary operation opCode, "addi", "subi" or
// "muli", with overflow = none: the result wraps around, whether its
// operands are read as signed or as unsigned.
func (b *Builder) WrapI(opCode, lhs, rhs string, ty tileir.Type) string {
	res := b.Name(opCode)
	b.Emit([]string{res}, opCode, []string{lhs, rhs}, "{overflow = none}", ty)
	return res
}

// DivI emits cuda_tile.divi rounding toward zero, reading its operands
// as signed or unsigned. Division by zero, and of the most negative
// signed value by -1, is undefined.
func (b *Builder) DivI(lhs, rhs string, signed bool, ty tileir.Type) string {
	res := b.Name("divi")
	attr := fmt.Sprintf("{signedness = %s, rounding = zero}", signedness(signed))
	b.Emit([]string{res}, "divi", []string{lhs, rhs}, attr, ty)
	return res
}

// MaxI emits cuda_tile.maxi, comparing as signed or unsigned.
func (b *Builder) MaxI(lhs, rhs string, signed bool, ty tileir.Type) string {
	res := b.Name("maxi")
	b.Emit([]string{res}, "maxi", []string{lhs, rhs}, fmt.Sprintf("{signedness = %s}", signedness(signed)), ty)
	return res
}

// MinI emits cuda_tile.mini, comparing as signed or unsigned.
func (b *Builder) MinI(lhs, rhs string, signed bool, ty tileir.Type) string {
	res := b.Name("mini")
	b.Emit([]string{res}, "mini", []string{lhs, rhs}, fmt.Sprintf("{signedness = %s}", signedness(signed)), ty)
	return res
}

// NegI emits cuda_tile.negi with overflow = none: the negation of the
// most negative value wraps around to itself.
func (b *Builder) NegI(x string, ty tileir.Type) string {
	res := b.Name("negi")
	b.Emit([]string{res}, "negi", []string{x}, "{overflow = none}", ty)
	return res
}

// AbsI emits cuda_tile.absi, which reads its operand as signed and
// gives an unsigned result: the most negative value keeps its bits.
func (b *Builder) AbsI(x string, ty tileir.Type) string {
	res := b.Name("absi")
	b.Emit([]string{res}, "absi", []string{x}, "", ty)
	return res
}

// CmpI emits cuda_tile.cmpi with predicate pred, such as "less_than",
// comparing as signed or unsigned and producing an i1 tile of the given
// shape.
func (b *Builder) CmpI(pred, lhs, rhs string, signed bool, shape []int64) string {
	res := b.Name("cmpi")
	attr := fmt.Sprintf("{comparison_predicate = %s, signedness = %s}", pred, signedness(signed))
	b.Emit([]string{res}, "cmpi", []string{lhs, rhs}, attr, tileir.NewTile(shape, tileir.Int1))
	return res
}

// CmpFUnordered is like [Builder.CmpF] with an unordered comparison,
// which is set wherever an operand is a NaN.
func (b *Builder) CmpFUnordered(pred, lhs, rhs string, shape []int64) string {
	res := b.Name("cmpf")
	attr := fmt.Sprintf("{comparison_predicate = %s, comparison_ordering = unordered}", pred)
	b.Emit([]string{res}, "cmpf", []string{lhs, rhs}, attr, tileir.NewTile(shape, tileir.Int1))
	return res
}

// FToF emits cuda_tile.ftof converting the floating-point tile x to ty,
// a tile of another floating-point type, rounding to nearest even.
func (b *Builder) FToF(x string, ty tileir.Type) string {
	res := b.Name("ftof")
	b.Emit([]string{res}, "ftof", []string{x}, "{rounding_mode = nearest_even}", ty)
	return res
}

// FToI emits a saturating cuda_tile.ftoi converting the floating-point
// tile x to the integer tile type ty, read as signed or unsigned. It
// rounds toward zero; a value out of range becomes the nearest integer
// of the type and a NaN becomes 0. The saturating form needs Tile IR
// 13.4.
func (b *Builder) FToI(x string, signed bool, ty tileir.Type) string {
	res := b.Name("ftoi")
	attr := fmt.Sprintf("{signedness = %s, rounding_mode = nearest_int_to_zero, saturating}", signedness(signed))
	b.Emit([]string{res}, "ftoi", []string{x}, attr, ty)
	return res
}

// IToF emits cuda_tile.itof converting the integer tile x, read as
// signed or unsigned, to the floating-point tile type ty, rounding to
// nearest even.
func (b *Builder) IToF(x string, signed bool, ty tileir.Type) string {
	res := b.Name("itof")
	attr := fmt.Sprintf("{signedness = %s, rounding_mode = nearest_even}", signedness(signed))
	b.Emit([]string{res}, "itof", []string{x}, attr, ty)
	return res
}

// ExtI emits cuda_tile.exti extending the integer tile x to the strictly
// wider integer tile type ty, by sign if signed and with zeros if not.
func (b *Builder) ExtI(x string, signed bool, ty tileir.Type) string {
	res := b.Name("exti")
	b.Emit([]string{res}, "exti", []string{x}, fmt.Sprintf("{signedness = %s}", signedness(signed)), ty)
	return res
}

// TruncI emits cuda_tile.trunci with overflow = none, keeping the low
// bits of the integer tile x that fit the strictly narrower integer tile
// type ty.
func (b *Builder) TruncI(x string, ty tileir.Type) string {
	res := b.Name("trunci")
	b.Emit([]string{res}, "trunci", []string{x}, "{overflow = none}", ty)
	return res
}

// Bitcast emits cuda_tile.bitcast reinterpreting the bits of x as ty, a
// tile of an element type of the same width.
func (b *Builder) Bitcast(x string, ty tileir.Type) string {
	res := b.Name("bitcast")
	b.Emit([]string{res}, "bitcast", []string{x}, "", ty)
	return res
}

// ExpOf is like [Builder.Exp] for a tile of type ty, whose element type
// is f16, bf16, f32 or f64.
func (b *Builder) ExpOf(x string, ty tileir.Type) string {
	res := b.Name("exp")
	b.Emit([]string{res}, "exp", []string{x}, "{rounding_mode = full}", ty)
	return res
}

// RsqrtOf is like [Builder.Rsqrt] for a tile of type ty, whose element
// type is f16, bf16, f32 or f64.
func (b *Builder) RsqrtOf(x string, ty tileir.Type) string {
	res := b.Name("rsqrt")
	b.Emit([]string{res}, "rsqrt", []string{x}, "", ty)
	return res
}
