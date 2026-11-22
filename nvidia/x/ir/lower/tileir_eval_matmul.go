package lower

import (
	"errors"
	"fmt"
	"slices"

	"github.com/tmc/lib/nvidia/x/isa/tileir"
)

// matmulSteps returns the matrix multiplications.
func matmulSteps() []stepOp {
	return []stepOp{
		{name: "mmaf", step: func(c *call) ([]*tileValue, error) { return one(mmaf(c.args[0], c.args[1], c.args[2], c.rt)) }},
		{name: "mmaf_scaled", step: mmafScaled},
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

// mmafScaled multiplies the block-scaled matrices a and b and adds the
// f32 matrix acc (Ops.td:1641-1720; CudaTile.cpp:2919-3066). The
// operands in Tile IR order are lhs, rhs, acc, lhs_scale and rhs_scale.
// Tile IR leaves intermediate evaluation and accumulation precision
// implementation-dependent (Ops.td:1680-1686), so EvalBuffers provides
// a generic Tile IR reference rather than a target-specific hardware
// model: each scaled operand av = lhs[i, k] * lhs_scale[i, k/V] and
// bv = rhs[k, j] * rhs_scale[k/V, j] (where V = K / Ks) is formed in
// float64 without intermediate float32 overflow, each product av*bv is
// rounded to f32, and each sum is added to the f32 accumulator in k
// order, rounding each sum. Negative f8E4M3FN scales are undefined in
// Tile IR (Ops.td:1674) and return an error.
//
// Target divergence measured on NVIDIA GB10 (sm_121, driver 13050,
// tileiras 13.4/13.5): MXFP8 (f8E4M3FN/f8E5M2 with f8E8M0FNU) matches
// this extended-exponent evaluation when |a*sa| exceeds float32 max
// while |a*sa*b*sb| is finite (448*2^127 * 1*2^-127 = 448,
// 57344*2^127 * 1*2^-127 = 57344, max * 0 = 0). MXFP4 (f4E2M1FN with
// f8E8M0FNU, V=32 and V=16) overflows intermediate a*sa in float32 on
// GB10 (6*2^127 * 1*2^-127 = +Inf, 6*2^127 * 0*2^-127 = NaN), whereas
// this generic reference returns [6, 0].
func mmafScaled(c *call) ([]*tileValue, error) {
	if len(c.args) != 5 {
		return nil, fmt.Errorf("mmaf_scaled needs 5 operands, got %d", len(c.args))
	}
	a, b, acc, sa, sb := c.args[0], c.args[1], c.args[2], c.args[3], c.args[4]
	if c.rt.ElementType.Kind() != tileir.KindFloat32 || acc.kind() != tileir.KindFloat32 || !slices.Equal(acc.typ.Shape, c.rt.Shape) {
		return nil, errors.New("mmaf_scaled accumulator and result must be matching f32 tiles")
	}
	batch, m, k, n, err := dims("mmaf_scaled", a, b, c.rt)
	if err != nil {
		return nil, err
	}
	_, _, ks, _, err := dims("mmaf_scaled scale", sa, sb, c.rt)
	if err != nil {
		return nil, err
	}
	if ks <= 0 || k%ks != 0 {
		return nil, fmt.Errorf("mmaf_scaled K dimension %d is not a multiple of scale K dimension %d", k, ks)
	}
	blk := k / ks
	inKind, scaleKind := a.kind(), sa.kind()
	if b.kind() != inKind || sb.kind() != scaleKind {
		return nil, errors.New("mmaf_scaled operand or scale element types differ")
	}
	var ok bool
	switch inKind {
	case tileir.KindFloat8E4M3, tileir.KindFloat8E5M2:
		ok = scaleKind == tileir.KindFloat8E8M0 && blk == 32
	case tileir.KindFloat4E2M1:
		switch scaleKind {
		case tileir.KindFloat8E4M3:
			ok = blk == 16
		case tileir.KindFloat8E8M0:
			ok = blk == 16 || blk == 32
		}
	}
	if !ok {
		return nil, fmt.Errorf("mmaf_scaled unsupported combination of input %s, scale %s, and block size %d", a.typ.ElementType, sa.typ.ElementType, blk)
	}
	if scaleKind == tileir.KindFloat8E4M3 {
		for _, x := range sa.f {
			if x < 0 {
				return nil, errors.New("mmaf_scaled f8E4M3FN lhs_scale value must be non-negative")
			}
		}
		for _, x := range sb.f {
			if x < 0 {
				return nil, errors.New("mmaf_scaled f8E4M3FN rhs_scale value must be non-negative")
			}
		}
	}
	out := newValue(c.rt)
	for p := range batch {
		ao, bo, co := p*m*k, p*k*n, p*m*n
		sao, sbo := p*m*ks, p*ks*n
		for i := range m {
			for j := range n {
				s := acc.f[co+i*n+j]
				for l := range k {
					av := a.f[ao+i*k+l] * sa.f[sao+i*ks+l/blk]
					bv := b.f[bo+l*n+j] * sb.f[sbo+(l/blk)*n+j]
					prod := round(tileir.KindFloat32, av*bv)
					s = round(tileir.KindFloat32, s+prod)
				}
				out.setFloat(int(co+i*n+j), s)
			}
		}
	}
	return []*tileValue{out}, nil
}
