package tilebuild

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// An Ordering is the memory ordering of an atomic operation and the
// scope of the threads it is ordered against. Tile IR has no weak atomic
// operation, and an atomic operation always has a scope.
type Ordering struct {
	Semantics string // "relaxed", "acquire", "release" or "acq_rel"
	Scope     string // "tl_blk", "device" or "sys"
}

func (o Ordering) attrs() string {
	return fmt.Sprintf("memory_ordering_semantics = %s, memory_scope = %s", o.Semantics, o.Scope)
}

// AtomicRMW emits cuda_tile.atomic_rmw_tko: each element that ptrTile
// points to becomes mode(element, arg), atomically, in the lanes where
// mask is set, ordered after tokIn. The mode is "and", "or", "xor",
// "add", "max", "min", "umax" or "umin" for i32 and i64, "addf" for f16,
// bf16, f32 and f64, or "xchg" for an integer or a float of 32 or 64
// bits. It returns the elements before, a tile of elem and shape, and
// the new token. The old value of a lane where mask is clear is not
// defined. An empty mask names every lane.
func (b *Builder) AtomicRMW(o Ordering, mode string, elem tileir.Type, ptrTile, arg, mask, tokIn string, shape []int64) (old, tokOut string) {
	old, tokOut = b.Name("old"), b.Name("tok")
	operands := []string{ptrTile, arg}
	if mask != "" {
		operands = append(operands, mask)
	}
	ty := tileir.NewFunction(nil, []tileir.Type{tileir.NewTile(shape, elem), tileir.Token})
	b.Emit([]string{old, tokOut}, "atomic_rmw_tko", append(operands, tokIn), "{"+o.attrs()+", mode = "+mode+"}", ty)
	return old, tokOut
}

// AtomicCAS emits cuda_tile.atomic_cas_tko: each element that ptrTile
// points to, if its encoding is that of cmp, becomes val, atomically, in
// the lanes where mask is set, ordered after tokIn. The elements are
// integers or floats of 32 or 64 bits. It returns the elements before
// and the new token; the old value of a lane where mask is clear is cmp.
// An empty mask names every lane.
func (b *Builder) AtomicCAS(o Ordering, elem tileir.Type, ptrTile, cmp, val, mask, tokIn string, shape []int64) (old, tokOut string) {
	old, tokOut = b.Name("old"), b.Name("tok")
	operands := []string{ptrTile, cmp, val}
	if mask != "" {
		operands = append(operands, mask)
	}
	ty := tileir.NewFunction(nil, []tileir.Type{tileir.NewTile(shape, elem), tileir.Token})
	b.Emit([]string{old, tokOut}, "atomic_cas_tko", append(operands, tokIn), "{"+o.attrs()+"}", ty)
	return old, tokOut
}

// AtomicRedView emits cuda_tile.atomic_red_view_tko: each element of the
// tile of view at index becomes mode(element, the element of val),
// atomically, ordered after tokIn, and returns the token after. The
// ordering is relaxed, and the scope tl_blk or device. The mode is
// "and", "or", "xor", "add", "max", "min", "umax" or "umin" for i32 and
// i64, or "addf" for f16, bf16, f32 and f64. It needs Tile IR 13.3.
func (b *Builder) AtomicRedView(scope, mode, view, val string, index []string, tokIn string) string {
	tokOut := b.Name("tok")
	operands := append(append([]string{view}, index...), val, tokIn)
	b.Emit([]string{tokOut}, "atomic_red_view_tko", operands, "{memory_ordering_semantics = relaxed, memory_scope = "+scope+", mode = "+mode+"}", tileir.Token)
	return tokOut
}
