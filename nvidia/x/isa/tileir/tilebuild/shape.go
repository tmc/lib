package tilebuild

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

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

// Permute emits cuda_tile.permute of x to dstTy: dimension i of the
// result is dimension perm[i] of x.
func (b *Builder) Permute(x string, perm []int, dstTy tileir.Type) string {
	elems := make([]string, len(perm))
	for i, p := range perm {
		elems[i] = strconv.Itoa(p)
	}
	res := b.Name("permute")
	b.Emit([]string{res}, "permute", []string{x}, "{permutation = ["+strings.Join(elems, ", ")+"]}", dstTy)
	return res
}

// Cat emits cuda_tile.cat of x and then y along dimension dim, to dstTy.
func (b *Builder) Cat(x, y string, dim int, dstTy tileir.Type) string {
	res := b.Name("cat")
	b.Emit([]string{res}, "cat", []string{x, y}, fmt.Sprintf("{dim = %d}", dim), dstTy)
	return res
}

// Extract emits cuda_tile.extract of the subtile of x of type dstTy at
// index, one scalar i32 value for each dimension. The index counts
// subtiles, not elements: index i along a dimension is the elements from
// i times the subtile's extent. An index outside x is undefined in Tile
// IR.
func (b *Builder) Extract(x string, index []string, dstTy tileir.Type) string {
	res := b.Name("extract")
	b.Emit([]string{res}, "extract", append([]string{x}, index...), "", dstTy)
	return res
}

// Insert emits cuda_tile.insert: dst, a tile of type dstTy, with its
// subtile at index replaced by src. The index is that of
// [Builder.Extract]. Insert needs Tile IR 13.4.
func (b *Builder) Insert(src, dst string, index []string, dstTy tileir.Type) string {
	res := b.Name("insert")
	b.Emit([]string{res}, "insert", append([]string{src, dst}, index...), "", dstTy)
	return res
}
