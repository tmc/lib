package tilebuild

import (
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// Assert emits cuda_tile.assert: if any element of cond, a tile of i1,
// is clear, the kernel signals an error to the host with message and the
// index of the element. The kernel, and the block that failed, may keep
// running. An assert has no memory token: the compiler may move it
// against memory operations.
func (b *Builder) Assert(cond, message string) {
	b.Emit(nil, "assert", []string{cond}, "{message = "+strconv.Quote(message)+"}", nil)
}

// AssumeDivBy emits cuda_tile.assume with the predicate div_by<divisor>:
// it returns x, a tile of type ty, whose integer or pointer elements the
// compiler may take to be multiples of divisor, which is a power of two
// from 1 to 2^62. The assumption is not checked: if it is false, the
// kernel's behavior is undefined.
func (b *Builder) AssumeDivBy(x string, divisor uint64, ty tileir.Type) string {
	res := b.Name("assume")
	b.Emit([]string{res}, "assume", []string{x}, "{predicate = div_by<"+strconv.FormatUint(divisor, 10)+">}", ty)
	return res
}

// AssumeDivByEvery emits cuda_tile.assume with the predicate div_by<divisor,
// every K along D>: it returns x, a tile of type ty, in which, splitting
// the tile in groups of every elements along dimension along, the first
// element of each group is a multiple of divisor and the others increase
// by one within the group (as signed integers, with no wrap). The
// assumption is not checked: if it is false, the kernel's behavior is
// undefined.
func (b *Builder) AssumeDivByEvery(x string, divisor uint64, every, along int, ty tileir.Type) string {
	res := b.Name("assume")
	pred := "div_by<" + strconv.FormatUint(divisor, 10) + ", every " + strconv.Itoa(every) + " along " + strconv.Itoa(along) + ">"
	b.Emit([]string{res}, "assume", []string{x}, "{predicate = "+pred+"}", ty)
	return res
}

// AssumeSameElements emits cuda_tile.assume with the predicate
// same_elements<groups>: it returns x, a tile of type ty, which the
// compiler may take to have the same element throughout each group of
// groups[d] elements along dimension d, one group size for each
// dimension. The assumption is not checked: if it is false, the kernel's
// behavior is undefined.
func (b *Builder) AssumeSameElements(x string, groups []int64, ty tileir.Type) string {
	res := b.Name("assume")
	parts := make([]string, len(groups))
	for i, g := range groups {
		parts[i] = strconv.FormatInt(g, 10)
	}
	b.Emit([]string{res}, "assume", []string{x}, "{predicate = same_elements<["+strings.Join(parts, ", ")+"]>}", ty)
	return res
}

// AssumeBounded emits cuda_tile.assume with the predicate bounded<lb, ub>:
// it returns x, a tile of integers of type ty, whose elements, as signed
// integers, the compiler may take to be at least *lb and at most *ub, a
// bound that is nil being none. The assumption is not checked: if it is
// false, the kernel's behavior is undefined.
func (b *Builder) AssumeBounded(x string, lb, ub *int64, ty tileir.Type) string {
	res := b.Name("assume")
	bound := func(v *int64) string {
		if v == nil {
			return "?"
		}
		return strconv.FormatInt(*v, 10)
	}
	b.Emit([]string{res}, "assume", []string{x}, "{predicate = bounded<"+bound(lb)+", "+bound(ub)+">}", ty)
	return res
}

// Print emits cuda_tile.print_tko: the printf-style format with the
// elements of args, tiles of integers or floats, filled in, ordered
// after tokIn. It returns the new token. An empty tokIn leaves the print
// unordered against other memory operations. The format has one
// expression for each argument, and "%%" for a percent sign.
func (b *Builder) Print(format string, args []string, tokIn string) (tokOut string) {
	tokOut = b.Name("tok")
	operands := append([]string(nil), args...)
	if tokIn != "" {
		operands = append(operands, tokIn)
	}
	b.Emit([]string{tokOut}, "print_tko", operands, "{str = "+strconv.Quote(format)+"}", tileir.Token)
	return tokOut
}
