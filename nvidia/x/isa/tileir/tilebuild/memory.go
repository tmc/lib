package tilebuild

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// MakeToken emits cuda_tile.make_token and returns the token, the start
// of a function's memory ordering.
func (b *Builder) MakeToken() string {
	tok := b.Name("tok")
	b.Emit([]string{tok}, "make_token", nil, "", tileir.Token)
	return tok
}

// JoinTokens joins tokens into one ordering token. When given a single
// token it returns tokens[0] unchanged without emitting an operation;
// otherwise (including when tokens is empty) it emits
// cuda_tile.join_tokens with tokens, leaving operand count checks to
// [tileir.Module.Verify] and bytecode encoding.
func (b *Builder) JoinTokens(tokens ...string) string {
	if len(tokens) == 1 {
		return tokens[0]
	}
	tok := b.Name("tok")
	b.Emit([]string{tok}, "join_tokens", tokens, "", tileir.Token)
	return tok
}

// OffsetPtr emits the pointers basePtr+idxI64 as a tile of the given
// shape. basePtr is a scalar pointer to f32, reshaped and broadcast to
// shape first; idxI64 is an i64 tile of that shape counting elements.
func (b *Builder) OffsetPtr(basePtr, idxI64 string, shape []int64) string {
	return b.OffsetPtrOf(tileir.Float32, basePtr, idxI64, shape)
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

// Load emits cuda_tile.load_ptr_tko of an f32 tile of the given shape
// through ptrTile, ordered after tokIn. It returns the tile and the new
// token.
func (b *Builder) Load(ptrTile, tokIn string, shape []int64) (string, string) {
	return b.LoadOf(tileir.Float32, ptrTile, tokIn, shape)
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

// Store emits cuda_tile.store_ptr_tko of val through ptrTile, ordered
// after tokIn, and returns the new token.
func (b *Builder) Store(ptrTile, val, tokIn string) string {
	tokOut := b.Name("tok")
	b.Emit([]string{tokOut}, "store_ptr_tko", []string{ptrTile, val, tokIn}, "{memory_ordering_semantics = weak}", tileir.Token)
	return tokOut
}

// LoadMasked loads the lanes of ptrTile where mask is set and pad elsewhere.
func (b *Builder) LoadMasked(ptrTile, mask, pad, tokIn string, shape []int64) (string, string) {
	return b.LoadMaskedOf(tileir.Float32, ptrTile, mask, pad, tokIn, shape)
}

// LoadMaskedOf is like [Builder.LoadMasked] for a tile of elem.
func (b *Builder) LoadMaskedOf(elem tileir.Type, ptrTile, mask, pad, tokIn string, shape []int64) (string, string) {
	val := b.Name("ld")
	tokOut := b.Name("tok")
	ty := tileir.NewTile(shape, elem)
	tupleTy := tileir.NewFunction(nil, []tileir.Type{ty, tileir.Token})
	b.Emit([]string{val, tokOut}, "load_ptr_tko", []string{ptrTile, mask, pad, tokIn}, "{memory_ordering_semantics = weak}", tupleTy)
	return val, tokOut
}

// StoreMasked stores the lanes of val where mask is set.
func (b *Builder) StoreMasked(ptrTile, val, mask, tokIn string) string {
	tokOut := b.Name("tok")
	b.Emit([]string{tokOut}, "store_ptr_tko", []string{ptrTile, val, mask, tokIn}, "{memory_ordering_semantics = weak}", tileir.Token)
	return tokOut
}

// MakeTensorView emits cuda_tile.make_tensor_view: a view of type ty of
// the memory at the scalar pointer base. dynamic names the scalar integer
// tiles, all of one type, that give the extents ty leaves dynamic: its
// dynamic shape extents in order and then its dynamic strides.
func (b *Builder) MakeTensorView(base string, ty *tileir.TensorViewType, dynamic []string) string {
	res := b.Name("tview")
	b.Emit([]string{res}, "make_tensor_view", append([]string{base}, dynamic...), "", ty)
	return res
}

// MakePartitionView emits cuda_tile.make_partition_view: the tensor view
// tview, of type ty.View, as the grid of tiles ty.
func (b *Builder) MakePartitionView(tview string, ty *tileir.PartitionViewType) string {
	res := b.Name("pview")
	b.Emit([]string{res}, "make_partition_view", []string{tview}, "", ty)
	return res
}

// MakeStridedView emits cuda_tile.make_strided_view: the tensor view
// tview, of type ty.View, as the tiles ty, which start every
// ty.TraversalStrides elements.
func (b *Builder) MakeStridedView(tview string, ty *tileir.StridedViewType) string {
	res := b.Name("sview")
	b.Emit([]string{res}, "make_strided_view", []string{tview}, "", ty)
	return res
}

// MakeGatherScatterView emits cuda_tile.make_gather_scatter_view: the
// tensor view tview, of type ty.View, as the tiles ty, whose dimension
// ty.SparseDim is reached by element index.
func (b *Builder) MakeGatherScatterView(tview string, ty *tileir.GatherScatterViewType) string {
	res := b.Name("gview")
	b.Emit([]string{res}, "make_gather_scatter_view", []string{tview}, "", ty)
	return res
}

// A TileView is the type of a view that tiles are loaded from and stored
// to: a *tileir.PartitionViewType, *tileir.StridedViewType or
// *tileir.GatherScatterViewType.
type TileView interface {
	tileir.Type
	TileType() *tileir.TileType
}

// LoadView emits cuda_tile.load_view_tko of the tile of view, of type ty,
// at index, ordered after tokIn. index names one scalar integer tile for
// each dimension of the view, all of one type, read as unsigned; for a
// gather/scatter view the index of its sparse dimension is instead a
// rank-one integer tile of the element indices, one for each row of the
// tile. It returns the tile and the new token. The load declares no
// dimension in bounds: an element of the tile outside the tensor view
// reads as the view's padding value.
func (b *Builder) LoadView(view string, ty TileView, index []string, tokIn string) (string, string) {
	val := b.Name("ld")
	tokOut := b.Name("tok")
	tile := ty.TileType()
	operands := append(append([]string{view}, index...), tokIn)
	b.Emit([]string{val, tokOut}, "load_view_tko", operands, "{memory_ordering_semantics = weak}", tileir.NewFunction(nil, []tileir.Type{tile, tileir.Token}))
	return val, tokOut
}

// StoreView emits cuda_tile.store_view_tko of val to the tile of view at
// index, ordered after tokIn, and returns the new token. An element of
// the tile outside the tensor view is not stored.
func (b *Builder) StoreView(view, val string, index []string, tokIn string) string {
	tokOut := b.Name("tok")
	operands := append(append([]string{val, view}, index...), tokIn)
	b.Emit([]string{tokOut}, "store_view_tko", operands, "{memory_ordering_semantics = weak}", tileir.Token)
	return tokOut
}

// TensorShape emits cuda_tile.get_tensor_shape of the tensor view tview,
// of type ty, and returns its extents along each dimension as scalar
// tiles of elem, i32 or i64.
func (b *Builder) TensorShape(tview string, ty *tileir.TensorViewType, elem tileir.Type) []string {
	return b.shape("get_tensor_shape", "tshape", tview, len(ty.Shape), elem)
}

// IndexSpaceShape emits cuda_tile.get_index_space_shape of the partition
// view pview, of type ty, and returns the number of tiles along each
// dimension as scalar tiles of elem, i32 or i64.
func (b *Builder) IndexSpaceShape(pview string, ty *tileir.PartitionViewType, elem tileir.Type) []string {
	return b.shape("get_index_space_shape", "ishape", pview, len(ty.TileShape), elem)
}

func (b *Builder) shape(op, name, view string, rank int, elem tileir.Type) []string {
	t := tileir.NewTile(nil, elem)
	res := make([]string, rank)
	types := make([]tileir.Type, rank)
	for i := range res {
		res[i], types[i] = b.Name(name), t
	}
	var ty tileir.Type = t
	if rank != 1 {
		ty = tileir.NewFunction(nil, types)
	}
	b.Emit(res, op, []string{view}, "", ty)
	return res
}

// GridDependencyWait emits cuda_tile.gdc_wait_tko, ordered after tokIn,
// and returns its token. With programmatic dependent launch it waits for
// the kernels this one depends on to complete and makes their stores
// visible; without it, and on a chip before sm_90, it does nothing. It
// needs Tile IR 13.4.
func (b *Builder) GridDependencyWait(tokIn string) (tokOut string) {
	tokOut = b.Name("tok")
	b.Emit([]string{tokOut}, "gdc_wait_tko", []string{tokIn}, "", tileir.Token)
	return tokOut
}

// GridDependencyLaunchDependents emits cuda_tile.gdc_launch_dependents_tko,
// ordered after tokIn, and returns its token. With programmatic dependent
// launch it lets the kernels that depend on this one start once every
// block has executed it or exited; it orders no memory access for them.
// Without that launch attribute, and on a chip before sm_90, it does
// nothing. It needs Tile IR 13.4.
func (b *Builder) GridDependencyLaunchDependents(tokIn string) (tokOut string) {
	tokOut = b.Name("tok")
	b.Emit([]string{tokOut}, "gdc_launch_dependents_tko", []string{tokIn}, "", tileir.Token)
	return tokOut
}

// Alloca emits cuda_tile.alloca of n elements of elem, aligned to align
// bytes, and returns the scalar pointer to the first. The memory belongs
// to the tile thread and lasts as long as the block the operation is in.
// It needs Tile IR 13.3.
func (b *Builder) Alloca(elem tileir.Type, n, align int64) string {
	ptr := b.Name("alloca")
	b.Emit([]string{ptr}, "alloca", nil, fmt.Sprintf("{num_elem = %d, alignment = %d}", n, align), tileir.NewTile(nil, tileir.NewPointer(elem)))
	return ptr
}

// GetGlobal emits cuda_tile.get_global of the global named name, whose
// elements are of type elem, and returns the scalar pointer to the
// first.
func (b *Builder) GetGlobal(elem tileir.Type, name string) string {
	ptr := b.Name("global")
	b.Emit([]string{ptr}, "get_global", nil, "{name = @"+name+"}", tileir.NewTile(nil, tileir.NewPointer(elem)))
	return ptr
}
