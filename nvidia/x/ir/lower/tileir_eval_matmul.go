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

// mmaf multiplies the matrices a and b and adds c, for tiles of rank two
// or, batched, of rank three. Tile IR does not say how the sum of an
// element is evaluated, and warns that devices differ (Ops.td:1556-1560).
// This is one evaluation among those it allows: each product rounded to
// the accumulator's type and added to the accumulator, which starts as
// the element of c, in the order of k, with every sum rounded.
func mmaf(a, b, c *tileValue, t *tileir.TileType) (*tileValue, error) {
	rank := len(t.Shape)
	if rank != 2 && rank != 3 || len(a.typ.Shape) != rank || len(b.typ.Shape) != rank {
		return nil, errors.New("mmaf needs tiles of rank two or three")
	}
	as, bs, ts := a.typ.Shape, b.typ.Shape, t.Shape
	batch := int64(1)
	if rank == 3 {
		if as[0] != ts[0] || bs[0] != ts[0] {
			return nil, errors.New("mmaf batch mismatch")
		}
		batch, as, bs, ts = ts[0], as[1:], bs[1:], ts[1:]
	}
	m, k, n := as[0], as[1], bs[1]
	if bs[0] != k || ts[0] != m || ts[1] != n {
		return nil, errors.New("mmaf shape mismatch")
	}
	v := newValue(t)
	rk := t.ElementType.Kind()
	for p := range batch {
		ao, bo, co := p*m*k, p*k*n, p*m*n
		for i := range m {
			for j := range n {
				acc := c.f[co+i*n+j]
				for l := range k {
					acc = round(rk, acc+round(rk, a.f[ao+i*k+l]*b.f[bo+l*n+j]))
				}
				v.f[co+i*n+j] = acc
			}
		}
	}
	return v, nil
}
