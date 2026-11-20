package errbound

import (
	"fmt"
	"math"
	"slices"
	"sort"
)

// A tensor holds one node's FP64 reference values and, per element, two
// bounds against the exact result: eh for any honest kernel at the
// declared precision and er for the FP64 reference itself.
type tensor struct {
	v, eh, er []float64
	fl        *flat // non-nil for sums, differences and matrix products
}

// A flat describes each element of a sum-like node as a sum of leaf terms,
// so that its bound holds for every association of the terms: an honest
// kernel may reorder (a+b)+c as a+(b+c), fold a bias into an accumulator,
// or tile a reduction.
type flat struct {
	abs   []float64 // Σ |computed term| bounds
	absR  []float64 // Σ |exact term| bounds
	eh    []float64 // Σ honest term errors
	er    []float64 // Σ reference term errors
	lsb   []int32   // lowest set bit among exact terms
	exact []bool    // every term exact and representable
	m     int       // leaf terms per element
	prod  bool      // terms are rounded once before they are summed
	fmt   Format    // coarsest honest format of the sum
}

func newFlat(n int, f Format) *flat {
	fl := &flat{
		abs: make([]float64, n), absR: make([]float64, n),
		eh: make([]float64, n), er: make([]float64, n),
		lsb: make([]int32, n), exact: make([]bool, n), fmt: f,
	}
	for i := range n {
		fl.lsb[i] = math.MaxInt32
		fl.exact[i] = true
	}
	return fl
}

func coarser(a, b Format) Format {
	if b.Bits < a.Bits {
		return b
	}
	return a
}

// leaf adds one term to element i.
func (fl *flat) leaf(i int, v, eh, er float64, exact bool) {
	a := math.Abs(v) + er
	fl.abs[i] += a + eh
	fl.absR[i] += a
	fl.eh[i] += eh
	fl.er[i] += er
	if exact && eh == 0 && er == 0 && fl.fmt.Representable(v) {
		fl.lsb[i] = min(fl.lsb[i], int32(lsb(v)))
	} else {
		fl.exact[i] = false
	}
}

// merge adds the terms of element j of child c to element i.
func (fl *flat) merge(i int, c *flat, j int) {
	fl.abs[i] += c.abs[j]
	fl.absR[i] += c.absR[j]
	fl.eh[i] += c.eh[j]
	fl.er[i] += c.er[j]
	fl.lsb[i] = min(fl.lsb[i], c.lsb[j])
	fl.exact[i] = fl.exact[i] && c.exact[j]
}

// term adds element j of tensor t to element i, merging t's terms if t is
// itself a sum.
func (fl *flat) term(i int, t *tensor, j int) {
	if t.fl != nil {
		fl.merge(i, t.fl, j)
		return
	}
	fl.leaf(i, t.v[j], t.eh[j], t.er[j], true)
}

// lattice reports whether every partial sum of element i's terms, in any
// order, is exactly representable in f: all terms are exact multiples of
// 2^lsb and their magnitudes sum to at most 2^(Bits+lsb).
func (fl *flat) lattice(i int, f Format, ftz bool) bool {
	if !fl.exact[i] {
		return false
	}
	if fl.lsb[i] == math.MaxInt32 {
		return true // all terms zero
	}
	q := int(fl.lsb[i])
	minq := f.MinExp - f.Bits + 1
	if ftz {
		minq = f.MinExp
	}
	return q >= minq && fl.abs[i] <= math.Ldexp(1, f.Bits+q) && fl.abs[i] <= f.MaxFinite
}

// finish turns the term sums into element bounds and the reference values
// v, which the caller computed with compensated summation.
func (fl *flat) finish(t *tensor, p Precision) {
	rounds := fl.m - 1
	if fl.prod {
		rounds++
	}
	gh := gamma(rounds, fl.fmt.Unit())
	gr := gamma(rounds, Binary64.Unit())
	eta := float64(fl.m) * fl.fmt.Eta(p.FTZ)
	for i := range t.v {
		t.er[i] = fl.er[i]
		if !fl.lattice(i, Binary64, false) {
			// Compensated summation is at least as accurate as any
			// recursive order.
			t.er[i] += gr * fl.absR[i]
		}
		t.eh[i] = fl.eh[i]
		if !fl.lattice(i, fl.fmt, p.FTZ) {
			t.eh[i] += gh*fl.abs[i] + eta
		}
	}
}

// sum adds xs with Neumaier's compensated summation.
func sum(xs []float64) float64 {
	var s, c float64
	for _, x := range xs {
		t := s + x
		if math.Abs(s) >= math.Abs(x) {
			c += (s - t) + x
		} else {
			c += (x - t) + s
		}
		s = t
	}
	return s + c
}

// strides returns row-major strides for shape.
func strides(shape []int) []int {
	s := make([]int, len(shape))
	n := 1
	for i := len(shape) - 1; i >= 0; i-- {
		s[i] = n
		n *= shape[i]
	}
	return s
}

// bindex maps each element of out to the element of in it broadcasts from.
func bindex(out, in []int) []int {
	idx := make([]int, size(out))
	so := strides(out)
	si := strides(in)
	off := len(out) - len(in)
	for o := range idx {
		r, j := o, 0
		for d := range out {
			k := r / so[d]
			r %= so[d]
			if d >= off && in[d-off] != 1 {
				j += k * si[d-off]
			}
		}
		idx[o] = j
	}
	return idx
}

// axisSplit returns the sizes outside, along, and inside axis.
func axisSplit(shape []int, axis int) (outer, n, inner int) {
	outer, inner = 1, 1
	for d := range axis {
		outer *= shape[d]
	}
	for d := axis + 1; d < len(shape); d++ {
		inner *= shape[d]
	}
	return outer, shape[axis], inner
}

// Bounds holds, for one input, a graph's FP64 reference outputs and a
// bound on how far any honest kernel's outputs can be from them.
type Bounds struct {
	Precision Precision

	// Ref holds the reference value of every output element.
	Ref [][]float64

	// Err bounds |honest - Ref| for every output element. It includes the
	// reference's own error. An element whose bound is +Inf is
	// uncertified: the bound could not be established, for example a
	// divisor whose bound includes zero.
	Err [][]float64

	// MaxLooseness is the largest ‖Err‖₂/‖Ref‖₂ for which [Bounds.Certify]
	// accepts. Above it the bound cannot tell an honest kernel from one
	// that returns zeros, and Certify abstains. Bound sets it to 0.25.
	MaxLooseness float64
}

// Bound evaluates g on inputs, given in input order and representable in
// p.Input, and bounds the error of an honest kernel at precision p.
func (g *Graph) Bound(p Precision, inputs [][]float64) (*Bounds, error) {
	ts, err := g.eval(p, inputs)
	if err != nil {
		return nil, err
	}
	b := &Bounds{Precision: p, MaxLooseness: 0.25}
	for _, o := range g.outputs {
		t := ts[o.id]
		ref := make([]float64, len(t.v))
		e := make([]float64, len(t.v))
		uo, eta := p.Output.Unit(), p.Output.Eta(p.FTZ)
		for i, v := range t.v {
			ref[i] = v
			r := 0.0
			switch {
			case t.eh[i] == 0 && t.er[i] == 0:
				r = math.Abs(p.Output.Round(v) - v)
			default:
				r = uo*(math.Abs(v)+t.er[i]+t.eh[i]) + eta
			}
			e[i] = t.eh[i] + t.er[i] + r
			if math.Abs(v)+e[i] > p.Output.MaxFinite || math.IsNaN(e[i]) {
				e[i] = math.Inf(1)
			}
		}
		b.Ref = append(b.Ref, ref)
		b.Err = append(b.Err, e)
	}
	return b, nil
}

func (g *Graph) eval(p Precision, inputs [][]float64) ([]*tensor, error) {
	if g.err != nil {
		return nil, fmt.Errorf("graph: %w", g.err)
	}
	if err := p.check(); err != nil {
		return nil, err
	}
	if len(g.outputs) == 0 {
		return nil, fmt.Errorf("graph has no outputs")
	}
	if len(inputs) != len(g.inputs) {
		return nil, fmt.Errorf("got %d inputs, graph has %d", len(inputs), len(g.inputs))
	}
	ts := make([]*tensor, len(g.nodes))
	for k, in := range g.inputs {
		if len(inputs[k]) != in.size() {
			return nil, fmt.Errorf("input %s: got %d elements, want %d", in.name, len(inputs[k]), in.size())
		}
		t := &tensor{v: make([]float64, in.size()), eh: make([]float64, in.size()), er: make([]float64, in.size())}
		for i, x := range inputs[k] {
			if !p.Input.Representable(x) {
				return nil, fmt.Errorf("input %s[%d] = %v is not a finite %s value", in.name, i, x, p.Input.Name)
			}
			t.v[i] = x
			// An honest kernel may convert inputs to the Compute format.
			t.eh[i] = math.Abs(p.Compute.Round(x) - x)
		}
		ts[in.id] = t
	}
	for _, n := range g.nodes {
		if n.op == opInput {
			continue
		}
		t, err := evalNode(p, n, ts)
		if err != nil {
			return nil, fmt.Errorf("%s: %w", n.name, err)
		}
		ts[n.id] = t
	}
	return ts, nil
}

func newTensor(n int) *tensor {
	return &tensor{v: make([]float64, n), eh: make([]float64, n), er: make([]float64, n)}
}

func evalNode(p Precision, n *Value, ts []*tensor) (*tensor, error) {
	u64 := Binary64.Unit()
	uc, etac := p.Compute.Unit(), p.Compute.Eta(p.FTZ)
	out := newTensor(n.size())
	switch n.op {
	case opConst:
		out.v[0] = n.c
		out.eh[0] = math.Abs(p.Compute.Round(n.c) - n.c)

	case opAdd, opSub:
		a, b := ts[n.args[0].id], ts[n.args[1].id]
		ia, ib := bindex(n.shape, n.args[0].shape), bindex(n.shape, n.args[1].shape)
		fl := newFlat(len(out.v), p.Compute)
		fl.m = terms(a) + terms(b)
		fl.prod = prods(a) || prods(b)
		fl.fmt = coarser(coarser(fl.fmt, fmtOf(a, p)), fmtOf(b, p))
		for i := range out.v {
			fl.term(i, a, ia[i])
			fl.term(i, b, ib[i])
			if n.op == opAdd {
				out.v[i] = sum([]float64{a.v[ia[i]], b.v[ib[i]]})
			} else {
				out.v[i] = sum([]float64{a.v[ia[i]], -b.v[ib[i]]})
			}
		}
		out.fl = fl
		fl.finish(out, p)

	case opNeg:
		a := ts[n.args[0].id]
		for i := range out.v {
			out.v[i], out.eh[i], out.er[i] = -a.v[i], a.eh[i], a.er[i]
		}
		out.fl = a.fl // negation keeps the terms' magnitudes

	case opMul:
		a, b := ts[n.args[0].id], ts[n.args[1].id]
		ia, ib := bindex(n.shape, n.args[0].shape), bindex(n.shape, n.args[1].shape)
		for i := range out.v {
			va, vb := a.v[ia[i]], b.v[ib[i]]
			ha, hb := a.eh[ia[i]], b.eh[ib[i]]
			ra, rb := a.er[ia[i]], b.er[ib[i]]
			aa, ab := math.Abs(va)+ra, math.Abs(vb)+rb
			z := va * vb
			out.v[i] = z
			out.er[i] = aa*rb + ab*ra + ra*rb
			if math.FMA(va, vb, -z) != 0 {
				out.er[i] += u64 * math.Abs(z)
			}
			prop := aa*hb + ab*ha + ha*hb
			out.eh[i] = prop
			if !(prop == 0 && out.er[i] == 0 && p.Compute.Representable(z)) {
				out.eh[i] += uc*(math.Abs(z)+out.er[i]+prop) + etac
			}
		}

	case opDiv:
		a, b := ts[n.args[0].id], ts[n.args[1].id]
		ia, ib := bindex(n.shape, n.args[0].shape), bindex(n.shape, n.args[1].shape)
		for i := range out.v {
			va, vb := a.v[ia[i]], b.v[ib[i]]
			ha, hb := a.eh[ia[i]], b.eh[ib[i]]
			ra, rb := a.er[ia[i]], b.er[ib[i]]
			aa, ab := math.Abs(va)+ra, math.Abs(vb)+rb
			lr := math.Abs(vb) - rb
			lh := lr - hb
			z := va / vb
			out.v[i] = z
			if lh <= 0 {
				out.er[i], out.eh[i] = math.Inf(1), math.Inf(1)
				continue
			}
			out.er[i] = (ra*ab + aa*rb) / (math.Abs(vb) * lr)
			if math.FMA(z, vb, -va) != 0 {
				out.er[i] += u64 * math.Abs(z)
			}
			prop := (ha*ab + aa*hb) / (lh * lr)
			out.eh[i] = prop
			// An exact quotient stays exact only for a power-of-two
			// divisor: an honest kernel may multiply by a rounded
			// reciprocal instead.
			if !(prop == 0 && out.er[i] == 0 && p.Compute.Representable(z) && pow2(vb)) {
				out.eh[i] += p.MathUnits*uc*(math.Abs(z)+out.er[i]+prop) + etac
			}
		}

	case opExp, opLog, opSqrt, opRsqrt, opSilu:
		a := ts[n.args[0].id]
		maxArg := math.Log(p.Compute.MaxFinite)
		for i := range out.v {
			v, h, r := a.v[i], a.eh[i], a.er[i]
			var z, propR, propH, units float64
			units = p.MathUnits
			switch n.op {
			case opExp:
				z = math.Exp(v)
				propR = math.Exp(v+r) * r
				propH = math.Exp(v+r+h) * h
				// exp(x) computed as exp2(x·log2 e) carries the
				// rounding of its argument as a relative error u·|x|.
				units += math.Abs(v) + r + h
				if v+r+h > maxArg {
					propH = math.Inf(1)
				}
			case opLog:
				z = math.Log(v)
				propR, propH = lipschitz(v, r, h, func(lo float64) float64 { return 1 / lo })
			case opSqrt:
				z = math.Sqrt(v)
				propR, propH = lipschitz(v, r, h, func(lo float64) float64 { return 0.5 / math.Sqrt(lo) })
				// √ is Hölder continuous: |√x - √y| <= √|x-y|.
				if v-r >= 0 {
					propR = min(propR, math.Sqrt(r))
				}
				if v-r-h >= 0 {
					propH = min(propH, math.Sqrt(h))
				}
			case opRsqrt:
				z = 1 / math.Sqrt(v)
				propR, propH = lipschitz(v, r, h, func(lo float64) float64 { return 0.5 / (lo * math.Sqrt(lo)) })
				units *= 2 // sqrt then divide
			case opSilu:
				z = v / (1 + math.Exp(-v))
				propR, propH = 1.1*r, 1.1*h // |silu'| < 1.1
				units = 2*p.MathUnits + 2 + math.Abs(v) + r + h
			}
			out.v[i] = z
			out.er[i] = propR + reference.MathUnits*u64*math.Abs(z)
			out.eh[i] = propH + units*uc*(math.Abs(z)+out.er[i]+propH) + etac
			if math.IsNaN(out.eh[i]) {
				out.eh[i] = math.Inf(1)
			}
		}

	case opMax:
		a := ts[n.args[0].id]
		outer, m, inner := axisSplit(n.args[0].shape, n.axis)
		for o := range outer {
			for in := range inner {
				i := o*inner + in
				out.v[i] = math.Inf(-1)
				for k := range m {
					j := (o*m+k)*inner + in
					out.v[i] = max(out.v[i], a.v[j])
					out.eh[i] = max(out.eh[i], a.eh[j])
					out.er[i] = max(out.er[i], a.er[j])
				}
			}
		}

	case opSum:
		a := ts[n.args[0].id]
		outer, m, inner := axisSplit(n.args[0].shape, n.axis)
		fl := newFlat(len(out.v), coarser(p.Accumulate, fmtOf(a, p)))
		fl.m = m * terms(a)
		fl.prod = prods(a)
		xs := make([]float64, m)
		for o := range outer {
			for in := range inner {
				i := o*inner + in
				for k := range m {
					j := (o*m+k)*inner + in
					fl.term(i, a, j)
					xs[k] = a.v[j]
				}
				out.v[i] = sum(xs)
			}
		}
		out.fl = fl
		fl.finish(out, p)

	case opMatMul:
		matmul(p, n, ts, out)

	case opSoftmax:
		softmax(p, n, ts[n.args[0].id], out)

	default:
		return nil, fmt.Errorf("unsupported op %s", n.op)
	}
	return out, nil
}

// lipschitz bounds |f(x̂) - f(x)| for a function whose derivative bound d
// decreases in its argument, given the reference radius r and honest radius
// h around v. It returns +Inf where the interval reaches zero.
func lipschitz(v, r, h float64, d func(lo float64) float64) (propR, propH float64) {
	propR, propH = math.Inf(1), math.Inf(1)
	if lo := v - r; lo > 0 {
		propR = d(lo) * r
	}
	if lo := v - r - h; lo > 0 {
		propH = d(lo) * h
	}
	return propR, propH
}

// pow2 reports whether |x| is a power of two.
func pow2(x float64) bool {
	m, _ := math.Frexp(math.Abs(x))
	return m == 0.5
}

func terms(t *tensor) int {
	if t.fl != nil {
		return t.fl.m
	}
	return 1
}

func prods(t *tensor) bool { return t.fl != nil && t.fl.prod }

func fmtOf(t *tensor, p Precision) Format {
	if t.fl != nil {
		return t.fl.fmt
	}
	return p.Compute
}

// matmul bounds C = A·B. Each product's operands may be rounded to
// p.Operand, and the K products accumulate in any order.
func matmul(p Precision, n *Value, ts []*tensor, out *tensor) {
	a, b := ts[n.args[0].id], ts[n.args[1].id]
	M, K, N := n.args[0].shape[0], n.args[0].shape[1], n.args[1].shape[1]
	uo, etao := p.Operand.Unit(), p.Operand.Eta(p.FTZ)
	u64 := Binary64.Unit()
	operand := func(t *tensor, j int) (v, h, r float64) {
		v, h, r = t.v[j], t.eh[j], t.er[j]
		if !(h == 0 && r == 0 && p.Operand.Representable(v)) {
			h += uo*(math.Abs(v)+r+h) + etao
		}
		return v, h, r
	}
	// Precompute operand bounds so each is rounded once.
	type opnd struct{ v, h, r float64 }
	ao := make([]opnd, M*K)
	for j := range ao {
		ao[j].v, ao[j].h, ao[j].r = operand(a, j)
	}
	bo := make([]opnd, K*N)
	for j := range bo {
		bo[j].v, bo[j].h, bo[j].r = operand(b, j)
	}
	fl := newFlat(len(out.v), p.Accumulate)
	fl.m = K
	fl.prod = true
	xs := make([]float64, K)
	for i := range M {
		for j := range N {
			o := i*N + j
			for k := range K {
				x, y := ao[i*K+k], bo[k*N+j]
				ax, ay := math.Abs(x.v)+x.r, math.Abs(y.v)+y.r
				t := x.v * y.v
				er := ax*y.r + ay*x.r + x.r*y.r
				exact := math.FMA(x.v, y.v, -t) == 0
				if !exact {
					er += u64 * math.Abs(t)
				}
				eh := ax*y.h + ay*x.h + x.h*y.h
				fl.leaf(o, t, eh, er, exact)
				xs[k] = t
			}
			out.v[o] = sum(xs)
		}
	}
	out.fl = fl
	fl.finish(out, p)
}

// softmax bounds y = e^x / Σ e^x along n.axis. Log-sum-exp is 1-Lipschitz
// in the max norm, so input errors e_j move log y_i by at most
// e_i + max_j e_j. Rounding the shifted arguments adds to that, and every
// multiplicative rounding adds its relative error in log space: the
// numerator's exp, the weighted average of the denominator terms' exps,
// the sum of positive terms, the division, and the rescales of an online
// softmax. A rescale when the running maximum reaches v multiplies only the
// mass of elements at most v, so the rescales add at most
// (MathUnits+1)·u·Σ_j y_j·rank_j, where rank_j counts the elements that
// can be larger than x_j, and their arguments telescope to 2u·max|x|.
func softmax(p Precision, n *Value, a, out *tensor) {
	outer, m, inner := axisSplit(n.shape, n.axis)
	uc, etac := p.Compute.Unit(), p.Compute.Eta(p.FTZ)
	u64 := Binary64.Unit()
	base := 3*p.MathUnits*uc + gamma(m-1, p.Accumulate.Unit())
	multR := (3*reference.MathUnits*u64 + gamma(m-1, u64)) * 1.01
	idx := make([]int, m)
	xs := make([]float64, m)
	sorted := make([]float64, m)
	for o := range outer {
		for in := range inner {
			for k := range m {
				idx[k] = (o*m+k)*inner + in
			}
			vmax := math.Inf(-1)
			cmax, rad := 0.0, 0.0
			for k, j := range idx {
				vmax = max(vmax, a.v[j])
				cmax = max(cmax, math.Abs(a.v[j])+a.er[j]+a.eh[j])
				rad = max(rad, a.er[j]+a.eh[j])
				sorted[k] = a.v[j]
			}
			slices.Sort(sorted)
			// d_j: rounding of x_j - c and exp's argument reduction.
			dh := func(j int) float64 { return a.eh[j] + 2*(uc*(math.Abs(a.v[j])+a.er[j]+a.eh[j]+cmax)+etac) }
			dr := func(j int) float64 { return a.er[j] + 2*u64*(math.Abs(a.v[j]-vmax)) }
			maxH, maxR := 0.0, 0.0
			for k, j := range idx {
				xs[k] = math.Exp(a.v[j] - vmax)
				maxH = max(maxH, dh(j))
				maxR = max(maxR, dr(j))
			}
			s := sum(xs)
			var rankSum float64
			for k, j := range idx {
				// Elements that may exceed x_j once errors are counted.
				above := m - sort.SearchFloat64s(sorted, a.v[j]-2*rad)
				for above > 0 && sorted[m-above] <= a.v[j]-2*rad {
					above--
				}
				rankSum += xs[k] / s * float64(above)
			}
			// The factor 2 covers the honest weights' deviation from y.
			mult := base + 2*(p.MathUnits+1)*uc*rankSum
			if mult < 0.5 {
				mult *= 1.01
			} else {
				mult = math.Inf(1)
			}
			for k, j := range idx {
				y := xs[k] / s
				out.v[j] = y
				lr := dr(j) + maxR + multR
				out.er[j] = y * math.Expm1(lr) * 1.01
				lh := dh(j) + maxH + 2*uc*cmax + mult
				out.eh[j] = (y+out.er[j])*math.Expm1(lh) + float64(m)*etac
			}
		}
	}
}
