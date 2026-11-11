package tilebuild

import "github.com/tmc/lib/nvidia/x/isa/tileir"

// MakeToken emits cuda_tile.make_token and returns the token, the start
// of a function's memory ordering.
func (b *Builder) MakeToken() string {
	tok := b.Name("tok")
	b.Emit([]string{tok}, "make_token", nil, "", tileir.Token)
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
	val := b.Name("ld")
	tokOut := b.Name("tok")
	ty := tileir.NewTile(shape, tileir.Float32)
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
