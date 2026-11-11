package lower

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// shapeSteps returns the operations that make or rearrange a tile's shape.
func shapeSteps() []stepOp {
	return []stepOp{
		{name: "iota", step: iotaStep},
		{name: "reshape", step: reshape},
		{name: "broadcast", step: func(c *call) ([]*tileValue, error) { return one(broadcast(c.args[0], c.rt)) }},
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
		switch {
		case v.f != nil:
			v.f[e] = src.f[s]
		case v.ptr != nil:
			v.ptr[e] = src.ptr[s]
		default:
			v.i[e] = src.i[s]
		}
	}
	return v, nil
}
