package tilebuild

import "github.com/tmc/lib/nvidia/x/isa/tileir"

// Iota emits cuda_tile.iota: the i64 tile 0, 1, ..., n-1.
func (b *Builder) Iota(n int64) string {
	res := b.Name("iota")
	b.Emit([]string{res}, "iota", nil, "", tileir.NewTile([]int64{n}, tileir.Int64))
	return res
}

// Reshape emits cuda_tile.reshape of x to dstTy.
func (b *Builder) Reshape(x string, dstTy tileir.Type) string {
	res := b.Name("reshape")
	b.Emit([]string{res}, "reshape", []string{x}, "", dstTy)
	return res
}

// Broadcast emits cuda_tile.broadcast of x to dstTy.
func (b *Builder) Broadcast(x string, dstTy tileir.Type) string {
	res := b.Name("bcast")
	b.Emit([]string{res}, "broadcast", []string{x}, "", dstTy)
	return res
}
