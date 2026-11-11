package lower

import (
	"errors"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// matmulSteps returns the matrix multiplications.
func matmulSteps() []stepOp {
	return []stepOp{
		{name: "mmaf", step: func(c *call) ([]*tileValue, error) { return one(mmaf(c.args[0], c.args[1], c.args[2], c.rt)) }},
	}
}

func mmaf(a, b, c *tileValue, t *tileir.TileType) (*tileValue, error) {
	if len(a.typ.Shape) != 2 || len(b.typ.Shape) != 2 || len(t.Shape) != 2 {
		return nil, errors.New("mmaf needs rank-two tiles")
	}
	m, k, n := a.typ.Shape[0], a.typ.Shape[1], b.typ.Shape[1]
	if b.typ.Shape[0] != k || t.Shape[0] != m || t.Shape[1] != n {
		return nil, errors.New("mmaf shape mismatch")
	}
	v := newValue(t)
	rk := t.ElementType.Kind()
	for i := range m {
		for j := range n {
			acc := c.f[i*n+j]
			for l := range k {
				acc = round(rk, acc+round(rk, a.f[i*k+l]*b.f[l*n+j]))
			}
			v.f[i*n+j] = acc
		}
	}
	return v, nil
}
