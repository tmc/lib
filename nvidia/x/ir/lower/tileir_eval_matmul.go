package lower

import (
	"errors"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// matmulSteps returns the matrix multiplications.
func matmulSteps() []stepOp {
	return []stepOp{
		{name: "mmaf", step: func(c *call) ([]*tileValue, error) { return one(mmaf(c.args[0], c.args[1], c.args[2], c.rt)) }},
		{name: "mmai", step: mmai},
	}
}

// mmaf multiplies the matrices a and b and adds c, for tiles of rank two
// or, batched, of rank three. Tile IR does not say how the sum of an
// element is evaluated, and warns that devices differ (Ops.td:1556-1560).
// This is one evaluation among those it allows: each product rounded to
// the accumulator's type and added to the accumulator, which starts as
// the element of c, in the order of k, with every sum rounded.
func mmaf(a, b, c *tileValue, t *tileir.TileType) (*tileValue, error) {
	batch, m, k, n, err := dims("mmaf", a, b, t)
	if err != nil {
		return nil, err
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

// dims returns the number of matrices of a product and the extents m, k
// and n of each, for operands a and b and a result of type t.
func dims(op string, a, b *tileValue, t *tileir.TileType) (batch, m, k, n int64, err error) {
	rank := len(t.Shape)
	if rank != 2 && rank != 3 || len(a.typ.Shape) != rank || len(b.typ.Shape) != rank {
		return 0, 0, 0, 0, errors.New(op + " needs tiles of rank two or three")
	}
	as, bs, ts := a.typ.Shape, b.typ.Shape, t.Shape
	batch = 1
	if rank == 3 {
		if as[0] != ts[0] || bs[0] != ts[0] {
			return 0, 0, 0, 0, errors.New(op + " batch mismatch")
		}
		batch, as, bs, ts = ts[0], as[1:], bs[1:], ts[1:]
	}
	m, k, n = as[0], as[1], bs[1]
	if bs[0] != k || ts[0] != m || ts[1] != n {
		return 0, 0, 0, 0, errors.New(op + " shape mismatch")
	}
	return batch, m, k, n, nil
}

// mmai multiplies the int8 matrices a and b and adds the int32 matrix
// c. The operand signedness attributes say how each of a and b is read;
// the accumulator and the result are signed. The sum wraps around in 32
// bits (Ops.td:1729-1783).
func mmai(c *call) ([]*tileValue, error) {
	a, b, acc := c.args[0], c.args[1], c.args[2]
	lhs, rhs := tileAttr(c.op, "signedness_lhs"), tileAttr(c.op, "signedness_rhs")
	if lhs == "" || rhs == "" {
		return nil, errors.New("mmai needs signedness_lhs and signedness_rhs")
	}
	batch, m, k, n, err := dims("mmai", a, b, c.rt)
	if err != nil {
		return nil, err
	}
	read := func(x int64, signedness string) int64 {
		if signedness == "unsigned" {
			return int64(unsigned(x, 8))
		}
		return wrap(x, 8)
	}
	v := newValue(c.rt)
	for p := range batch {
		ao, bo, co := p*m*k, p*k*n, p*m*n
		for i := range m {
			for j := range n {
				s := acc.i[co+i*n+j]
				for l := range k {
					s += read(a.i[ao+i*k+l], lhs) * read(b.i[bo+l*n+j], rhs)
				}
				v.i[co+i*n+j] = wrap(s, 32)
			}
		}
	}
	return []*tileValue{v}, nil
}
