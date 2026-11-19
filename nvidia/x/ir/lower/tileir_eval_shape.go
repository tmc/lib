package lower

import (
	"fmt"
	"strconv"
	"strings"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// shapeSteps returns the operations that make or rearrange a tile's shape.
func shapeSteps() []stepOp {
	return []stepOp{
		{name: "iota", step: iotaStep},
		{name: "reshape", step: reshape},
		{name: "broadcast", step: func(c *call) ([]*tileValue, error) { return one(broadcast(c.args[0], c.rt)) }},
		{name: "permute", step: permute},
		{name: "cat", step: cat},
		{name: "extract", step: tileExtract},
		{name: "insert", step: insert},
	}
}

func iotaStep(c *call) ([]*tileValue, error) {
	v := newValue(c.rt)
	for i := range v.i {
		v.i[i] = int64(i)
	}
	return []*tileValue{v}, nil
}

func reshape(c *call) ([]*tileValue, error) {
	if elements(c.rt) != elements(c.args[0].typ) {
		return nil, fmt.Errorf("reshape changes element count")
	}
	v := *c.args[0]
	v.typ = c.rt
	return []*tileValue{&v}, nil
}

// broadcast expands the extent-one dimensions of src to the shape of t.
// Source and result have the same rank.
func broadcast(src *tileValue, t *tileir.TileType) (*tileValue, error) {
	if len(src.typ.Shape) != len(t.Shape) {
		return nil, fmt.Errorf("broadcast changes rank from %d to %d", len(src.typ.Shape), len(t.Shape))
	}
	for i, d := range src.typ.Shape {
		if d != 1 && d != t.Shape[i] {
			return nil, fmt.Errorf("broadcast of extent %d to %d", d, t.Shape[i])
		}
	}
	v := newValue(t)
	n := elements(t)
	idx := make([]int64, len(t.Shape))
	for e := range n {
		rem := int64(e)
		for d := len(t.Shape) - 1; d >= 0; d-- {
			idx[d] = rem % t.Shape[d]
			rem /= t.Shape[d]
		}
		s := int64(0)
		for d, ext := range src.typ.Shape {
			c := idx[d]
			if ext == 1 {
				c = 0
			}
			s = s*ext + c
		}
		move(v, e, src, int(s))
	}
	return v, nil
}

// move copies element s of src to element d of dst, a tile of the same
// element type.
func move(dst *tileValue, d int, src *tileValue, s int) {
	switch {
	case dst.f != nil:
		dst.f[d] = src.f[s]
		if src.rawSet != nil && src.rawSet[s] {
			if dst.rawSet == nil {
				dst.raw = make([]uint64, len(dst.f))
				dst.rawSet = make([]bool, len(dst.f))
			}
			dst.raw[d] = src.raw[s]
			dst.rawSet[d] = true
		} else if dst.rawSet != nil {
			dst.rawSet[d] = false
		}
	case dst.ptr != nil:
		dst.ptr[d] = src.ptr[s]
	default:
		dst.i[d] = src.i[s]
	}
}

// coords sets idx to the index, along each dimension of a tile of the
// given shape, of its element e in row-major order: the last dimension
// varies fastest.
func coords(idx []int64, shape []int64, e int) {
	rem := int64(e)
	for d := len(shape) - 1; d >= 0; d-- {
		idx[d] = rem % shape[d]
		rem /= shape[d]
	}
}

// position returns the position in row-major order of the element at idx
// of a tile of the given shape.
func position(idx []int64, shape []int64) int {
	s := int64(0)
	for d, ext := range shape {
		s = s*ext + idx[d]
	}
	return int(s)
}

// permute moves the dimensions of a tile: dimension d of the result is
// dimension permutation[d] of the source.
func permute(c *call) ([]*tileValue, error) {
	src := c.args[0]
	text := strings.TrimSuffix(strings.TrimPrefix(tileAttr(c.op, "permutation"), "["), "]")
	var perm []int
	for _, f := range strings.Split(text, ",") {
		p, err := strconv.Atoi(strings.TrimSpace(f))
		if err != nil || p < 0 || p >= len(src.typ.Shape) {
			return nil, fmt.Errorf("permutation %q of a rank-%d tile", tileAttr(c.op, "permutation"), len(src.typ.Shape))
		}
		perm = append(perm, p)
	}
	if len(perm) != len(src.typ.Shape) || len(perm) != len(c.rt.Shape) {
		return nil, fmt.Errorf("permutation %v of a rank-%d tile to rank %d", perm, len(src.typ.Shape), len(c.rt.Shape))
	}
	for d, p := range perm {
		if c.rt.Shape[d] != src.typ.Shape[p] {
			return nil, fmt.Errorf("permute result extent %d of dimension %d is not the source's %d", c.rt.Shape[d], d, src.typ.Shape[p])
		}
	}
	v := newValue(c.rt)
	idx := make([]int64, len(perm))
	from := make([]int64, len(perm))
	for e := range elements(c.rt) {
		coords(idx, c.rt.Shape, e)
		for d, p := range perm {
			from[p] = idx[d]
		}
		move(v, e, src, position(from, src.typ.Shape))
	}
	return []*tileValue{v}, nil
}

// cat joins two tiles along dimension dim: the first operand and then
// the second.
func cat(c *call) ([]*tileValue, error) {
	lhs, rhs := c.args[0], c.args[1]
	dim, err := strconv.Atoi(tileAttr(c.op, "dim"))
	rank := len(c.rt.Shape)
	if err != nil || dim < 0 || dim >= rank || len(lhs.typ.Shape) != rank || len(rhs.typ.Shape) != rank {
		return nil, fmt.Errorf("cat along %q of tiles of rank %d and %d to rank %d", tileAttr(c.op, "dim"), len(lhs.typ.Shape), len(rhs.typ.Shape), rank)
	}
	for d := range rank {
		want := lhs.typ.Shape[d]
		if d == dim {
			want += rhs.typ.Shape[d]
		} else if rhs.typ.Shape[d] != want {
			return nil, fmt.Errorf("cat of extents %d and %d along dimension %d", want, rhs.typ.Shape[d], d)
		}
		if c.rt.Shape[d] != want {
			return nil, fmt.Errorf("cat result extent %d of dimension %d, want %d", c.rt.Shape[d], d, want)
		}
	}
	v := newValue(c.rt)
	idx := make([]int64, rank)
	for e := range elements(c.rt) {
		coords(idx, c.rt.Shape, e)
		if src := lhs; idx[dim] < lhs.typ.Shape[dim] {
			move(v, e, src, position(idx, src.typ.Shape))
		} else {
			idx[dim] -= lhs.typ.Shape[dim]
			move(v, e, rhs, position(idx, rhs.typ.Shape))
		}
	}
	return []*tileValue{v}, nil
}

// subtile returns the position in whole, along each dimension, of the
// first element of its subtile of the shape of sub at the index the
// scalar values indices hold. An index counts subtiles, not elements,
// and is read as unsigned; one outside the tile is undefined in Tile IR
// and an error here.
func subtile(whole, sub *tileir.TileType, indices []*tileValue) ([]int64, error) {
	if len(sub.Shape) != len(whole.Shape) || len(indices) != len(whole.Shape) {
		return nil, fmt.Errorf("subtile of rank %d with %d indices in a tile of rank %d", len(sub.Shape), len(indices), len(whole.Shape))
	}
	start := make([]int64, len(indices))
	for d, index := range indices {
		if index.typ == nil || len(index.i) != 1 {
			return nil, fmt.Errorf("subtile index %d is not a scalar integer", d)
		}
		if whole.Shape[d]%sub.Shape[d] != 0 {
			return nil, fmt.Errorf("extent %d of dimension %d is not a multiple of the subtile's %d", whole.Shape[d], d, sub.Shape[d])
		}
		i := unsigned(index.i[0], intBits(index.kind()))
		if n := uint64(whole.Shape[d] / sub.Shape[d]); i >= n {
			return nil, fmt.Errorf("subtile index %d along dimension %d is outside its %d subtiles: undefined", i, d, n)
		}
		start[d] = int64(i) * sub.Shape[d]
	}
	return start, nil
}

// extract returns the subtile of its first operand at the index the
// other operands hold.
func tileExtract(c *call) ([]*tileValue, error) {
	src := c.args[0]
	start, err := subtile(src.typ, c.rt, c.args[1:])
	if err != nil {
		return nil, err
	}
	v := newValue(c.rt)
	idx := make([]int64, len(start))
	for e := range elements(c.rt) {
		coords(idx, c.rt.Shape, e)
		for d := range idx {
			idx[d] += start[d]
		}
		move(v, e, src, position(idx, src.typ.Shape))
	}
	return []*tileValue{v}, nil
}

// insert returns its second operand, the destination, with the subtile
// at the index the last operands hold replaced by its first operand.
func insert(c *call) ([]*tileValue, error) {
	src, dst := c.args[0], c.args[1]
	if elements(dst.typ) != elements(c.rt) {
		return nil, fmt.Errorf("insert result is not of the type of its destination")
	}
	start, err := subtile(dst.typ, src.typ, c.args[2:])
	if err != nil {
		return nil, err
	}
	v := newValue(c.rt)
	for e := range elements(c.rt) {
		move(v, e, dst, e)
	}
	idx := make([]int64, len(start))
	for e := range elements(src.typ) {
		coords(idx, src.typ.Shape, e)
		for d := range idx {
			idx[d] += start[d]
		}
		move(v, position(idx, dst.typ.Shape), src, e)
	}
	return []*tileValue{v}, nil
}
