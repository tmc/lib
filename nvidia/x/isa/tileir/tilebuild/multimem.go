package tilebuild

import "github.com/tmc/lib/nvidia/x/isa/tileir"

// The multimem operations reach the tile of a partition view of
// multicast memory, whose tensor view and pointer have the
// classification "multicast", on every device that maps the memory.
// Each takes an Ordering: Semantics "weak" with no Scope, which assumes
// no other access to the elements runs at the same time, or another
// ordering with a scope, "sys" for one that orders accesses of other
// devices. They need Tile IR 13.5 and sm_100, sm_103 or sm_107.

func (o Ordering) multimemAttrs() string {
	if o.Scope == "" {
		return "memory_ordering_semantics = " + o.Semantics
	}
	return o.attrs()
}

// MultimemLoadReduce emits cuda_tile.multimem_load_reduce_view_tko: the
// tile of view, of type ty, at index on every device, reduced
// elementwise by reduction, ordered after tokIn. The ordering is weak,
// relaxed or acquire, and the reduction "add", "min", "max", "and",
// "or", "xor", "umin" or "umax". It returns the tile and the new token.
func (b *Builder) MultimemLoadReduce(o Ordering, reduction, view string, ty TileView, index []string, tokIn string) (val, tokOut string) {
	val, tokOut = b.Name("mld"), b.Name("tok")
	operands := append(append([]string{view}, index...), tokIn)
	ty2 := tileir.NewFunction(nil, []tileir.Type{ty.TileType(), tileir.Token})
	b.Emit([]string{val, tokOut}, "multimem_load_reduce_view_tko", operands, "{"+o.multimemAttrs()+", reduction = "+reduction+"}", ty2)
	return val, tokOut
}

// MultimemReduce emits cuda_tile.multimem_reduce_view_tko: each element
// of the tile of view at index on every device becomes reduction(element,
// the element of val), atomically, ordered after tokIn, and returns the
// new token. The ordering is relaxed or release, with a scope.
func (b *Builder) MultimemReduce(o Ordering, reduction, view, val string, index []string, tokIn string) string {
	tokOut := b.Name("tok")
	operands := append(append([]string{view, val}, index...), tokIn)
	b.Emit([]string{tokOut}, "multimem_reduce_view_tko", operands, "{"+o.attrs()+", reduction = "+reduction+"}", tileir.Token)
	return tokOut
}

// MultimemStore emits cuda_tile.multimem_store_view_tko of val to the
// tile of view at index on every device, ordered after tokIn, and
// returns the new token. The ordering is weak, relaxed or release.
func (b *Builder) MultimemStore(o Ordering, view, val string, index []string, tokIn string) string {
	tokOut := b.Name("tok")
	operands := append(append([]string{view, val}, index...), tokIn)
	b.Emit([]string{tokOut}, "multimem_store_view_tko", operands, "{"+o.multimemAttrs()+"}", tileir.Token)
	return tokOut
}
