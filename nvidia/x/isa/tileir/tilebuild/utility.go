package tilebuild

import (
	"strconv"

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
