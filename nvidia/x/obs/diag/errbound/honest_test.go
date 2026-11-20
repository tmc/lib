package errbound

import (
	"cmp"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"testing"
)

// An honest simulates a kernel that computes a graph at precision p in a
// chosen evaluation order. It is the population the bounds must cover.
type honest struct {
	p       Precision
	order   string // sum order: seq, rev, pairwise, random, sorted, sortdesc, kahan, blocked
	fma     bool   // contract products into accumulators
	operand bool   // round matrix-multiply operands to p.Operand
	ulps    int    // perturb math results by up to this many ulps
	exp2    bool   // compute exp(x) as exp2(x·log2 e)
	online  bool   // online softmax
	recip   bool   // divide by multiplying with a rounded reciprocal
	rng     *rand.Rand
}

var honestVariants = []honest{
	{order: "seq", recip: true},
	{order: "rev", fma: true},
	{order: "pairwise", operand: true},
	{order: "random", ulps: 2, exp2: true},
	{order: "sorted", online: true},
	{order: "sortdesc", ulps: 3, operand: true, online: true},
	{order: "kahan", recip: true},
	{order: "blocked", fma: true, exp2: true, ulps: 1},
}

func (h *honest) rc(x float64) float64 { return h.p.Compute.Round(x) }
func (h *honest) ra(x float64) float64 { return h.p.Accumulate.Round(x) }

// math rounds f's result and nudges it by up to h.ulps ulps.
func (h *honest) math(y float64) float64 {
	y = h.rc(y)
	if h.ulps == 0 || y == 0 || math.IsInf(y, 0) {
		return y
	}
	_, e := math.Frexp(y)
	ulp := math.Ldexp(1, max(e-1, h.p.Compute.MinExp)-h.p.Compute.Bits+1)
	return h.rc(y + float64(h.rng.IntN(2*h.ulps+1)-h.ulps)*ulp)
}

func (h *honest) exp(x float64) float64 {
	if h.exp2 {
		return h.math(math.Exp2(h.rc(x * math.Log2E)))
	}
	return h.math(math.Exp(x))
}

func (h *honest) sum(ts []float64) float64 {
	ts = slices.Clone(ts)
	switch h.order {
	case "rev":
		slices.Reverse(ts)
	case "random":
		h.rng.Shuffle(len(ts), func(i, j int) { ts[i], ts[j] = ts[j], ts[i] })
	case "sorted":
		slices.SortFunc(ts, func(a, b float64) int { return cmp.Compare(math.Abs(a), math.Abs(b)) })
	case "sortdesc":
		slices.SortFunc(ts, func(a, b float64) int { return cmp.Compare(math.Abs(b), math.Abs(a)) })
	case "pairwise":
		return h.pairwise(ts)
	case "kahan":
		var s, c float64
		for _, t := range ts {
			y := h.ra(t - c)
			n := h.ra(s + y)
			c = h.ra(h.ra(n-s) - y)
			s = n
		}
		return s
	case "blocked":
		var part []float64
		for i := 0; i < len(ts); i += 32 {
			var s float64
			for _, t := range ts[i:min(i+32, len(ts))] {
				s = h.ra(s + t)
			}
			part = append(part, s)
		}
		return h.pairwise(part)
	}
	var s float64
	for _, t := range ts {
		s = h.ra(s + t)
	}
	return s
}

func (h *honest) pairwise(ts []float64) float64 {
	if len(ts) == 1 {
		return ts[0]
	}
	m := len(ts) / 2
	return h.ra(h.pairwise(ts[:m]) + h.pairwise(ts[m:]))
}

func (h *honest) run(g *Graph, inputs [][]float64) [][]float64 {
	vals := make([][]float64, len(g.nodes))
	for k, in := range g.inputs {
		vals[in.id] = slices.Clone(inputs[k])
	}
	for _, n := range g.nodes {
		if n.op == opInput {
			continue
		}
		out := make([]float64, n.size())
		var a, b []float64
		var ia, ib []int
		if len(n.args) > 0 {
			a = vals[n.args[0].id]
			ia = bindex(n.shape, n.args[0].shape)
		}
		if len(n.args) > 1 {
			b = vals[n.args[1].id]
			ib = bindex(n.shape, n.args[1].shape)
		}
		switch n.op {
		case opConst:
			out[0] = h.rc(n.c)
		case opAdd, opSub, opMul, opDiv:
			for i := range out {
				x, y := a[ia[i]], b[ib[i]]
				switch n.op {
				case opAdd:
					out[i] = h.rc(x + y)
				case opSub:
					out[i] = h.rc(x - y)
				case opMul:
					out[i] = h.rc(x * y)
				case opDiv:
					if h.recip {
						out[i] = h.rc(x * h.math(1/y))
					} else {
						out[i] = h.math(x / y)
					}
				}
			}
		case opNeg:
			for i := range out {
				out[i] = -a[i]
			}
		case opExp:
			for i := range out {
				out[i] = h.exp(a[i])
			}
		case opLog:
			for i := range out {
				out[i] = h.math(math.Log(a[i]))
			}
		case opSqrt:
			for i := range out {
				out[i] = h.math(math.Sqrt(a[i]))
			}
		case opRsqrt:
			for i := range out {
				if h.fma { // as 1/sqrt
					out[i] = h.math(1 / h.math(math.Sqrt(a[i])))
				} else {
					out[i] = h.math(1 / math.Sqrt(a[i]))
				}
			}
		case opSilu:
			for i := range out {
				out[i] = h.math(a[i] / h.rc(1+h.exp(-a[i])))
			}
		case opSum, opMax:
			outer, m, inner := axisSplit(n.args[0].shape, n.axis)
			ts := make([]float64, m)
			for o := range outer {
				for in := range inner {
					for k := range m {
						ts[k] = a[(o*m+k)*inner+in]
					}
					if n.op == opSum {
						out[o*inner+in] = h.sum(ts)
					} else {
						out[o*inner+in] = slices.Max(ts)
					}
				}
			}
		case opMatMul:
			M, K, N := n.args[0].shape[0], n.args[0].shape[1], n.args[1].shape[1]
			op := func(x float64) float64 {
				if h.operand {
					return h.p.Operand.Round(x)
				}
				return x
			}
			ts := make([]float64, K)
			for i := range M {
				for j := range N {
					if h.fma {
						var s float64
						for k := range K {
							s = h.ra(math.FMA(op(a[i*K+k]), op(b[k*N+j]), s))
						}
						out[i*N+j] = s
						continue
					}
					for k := range K {
						ts[k] = h.ra(op(a[i*K+k]) * op(b[k*N+j]))
					}
					out[i*N+j] = h.sum(ts)
				}
			}
		case opSoftmax:
			outer, m, inner := axisSplit(n.shape, n.axis)
			xs := make([]float64, m)
			for o := range outer {
				for in := range inner {
					for k := range m {
						xs[k] = a[(o*m+k)*inner+in]
					}
					ys := h.softmax(xs)
					for k := range m {
						out[(o*m+k)*inner+in] = ys[k]
					}
				}
			}
		}
		vals[n.id] = out
	}
	var outs [][]float64
	for _, o := range g.outputs {
		v := slices.Clone(vals[o.id])
		for i := range v {
			v[i] = h.p.Output.Round(v[i])
		}
		outs = append(outs, v)
	}
	return outs
}

func (h *honest) softmax(xs []float64) []float64 {
	ys := make([]float64, len(xs))
	if h.online {
		// In sorted order every element is a new running maximum, the
		// most rescales an online softmax can do.
		order := slices.Clone(xs)
		if h.order == "sorted" {
			slices.Sort(order)
		}
		m, s := math.Inf(-1), 0.0
		for _, x := range order {
			if x > m {
				s = h.ra(s * h.exp(h.rc(m-x)))
				m = x
			}
			s = h.ra(s + h.exp(h.rc(x-m)))
		}
		for i, x := range xs {
			ys[i] = h.math(h.exp(h.rc(x-m)) / s)
		}
		return ys
	}
	m := slices.Max(xs)
	ts := make([]float64, len(xs))
	for i, x := range xs {
		ts[i] = h.exp(h.rc(x - m))
	}
	s := h.sum(ts)
	for i := range ts {
		ys[i] = h.math(ts[i] / s)
	}
	return ys
}

// A task is a test reference graph and an input generator.
type task struct {
	name  string
	build func() *Graph
	input func(r *rand.Rand, p Precision, shape []int) []float64
}

func normal(scale float64) func(r *rand.Rand, p Precision, shape []int) []float64 {
	return func(r *rand.Rand, p Precision, shape []int) []float64 {
		xs := make([]float64, size(shape))
		for i := range xs {
			xs[i] = p.Input.Round(r.NormFloat64() * scale)
		}
		return xs
	}
}

func uniform(lo, hi float64) func(r *rand.Rand, p Precision, shape []int) []float64 {
	return func(r *rand.Rand, p Precision, shape []int) []float64 {
		xs := make([]float64, size(shape))
		for i := range xs {
			xs[i] = p.Input.Round(lo + (hi-lo)*r.Float64())
		}
		return xs
	}
}

var tasks = []task{
	{"dot", func() *Graph {
		g := NewGraph()
		x, y := g.Input("x", 4, 1024), g.Input("y", 4, 1024)
		g.Output(x.Mul(y).Sum(1))
		return g
	}, normal(1)},
	{"matmul", func() *Graph {
		g := NewGraph()
		a, b := g.Input("a", 16, 256), g.Input("b", 256, 8)
		g.Output(a.MatMul(b))
		return g
	}, normal(1)},
	{"matmul-bias", func() *Graph {
		g := NewGraph()
		a, b, c := g.Input("a", 8, 128), g.Input("b", 128, 8), g.Input("bias", 1, 8)
		g.Output(a.MatMul(b).Add(c))
		return g
	}, normal(2)},
	{"softmax", func() *Graph {
		g := NewGraph()
		x := g.Input("x", 8, 512)
		g.Output(x.Softmax(-1))
		return g
	}, normal(4)},
	{"rmsnorm", func() *Graph {
		g := NewGraph()
		x, w := g.Input("x", 8, 1024), g.Input("w", 1024)
		g.Output(x.RMSNorm(w, 1e-5))
		return g
	}, normal(1)},
	{"frobenius", func() *Graph {
		g := NewGraph()
		x := g.Input("x", 64, 64)
		g.Output(x.Div(x.Mul(x).Sum(1).Sum(0).Sqrt()))
		return g
	}, uniform(0, 1)},
	{"mlp", func() *Graph {
		g := NewGraph()
		x, w1, w2 := g.Input("x", 8, 64), g.Input("w1", 64, 128), g.Input("w2", 64, 128)
		g.Output(x.MatMul(w1).Silu().Mul(x.MatMul(w2)))
		return g
	}, normal(0.5)},
	{"attention", func() *Graph {
		g := NewGraph()
		q, k, v := g.Input("q", 8, 64), g.Input("kt", 64, 128), g.Input("v", 128, 64)
		g.Output(q.MatMul(k).Mul(g.Const(0.125)).Softmax(-1).MatMul(v))
		return g
	}, normal(1)},
	{"softplus", func() *Graph {
		g := NewGraph()
		x := g.Input("x", 4096)
		g.Output(x.Exp().Add(g.Const(1)).Log())
		return g
	}, normal(3)},
	{"cancel", func() *Graph {
		// (a+b)+c with |a|, |b| large and opposite; an honest kernel may
		// add a+(b+c).
		g := NewGraph()
		a, b, c := g.Input("a", 256), g.Input("b", 256), g.Input("c", 256)
		g.Output(a.Add(b).Add(c))
		return g
	}, nil},
}

func cancelInputs(r *rand.Rand, p Precision) [][]float64 {
	n := 256
	a, b, c := make([]float64, n), make([]float64, n), make([]float64, n)
	for i := range n {
		a[i] = p.Input.Round(min(1e4, p.Input.MaxFinite/4) * (1 + r.Float64()))
		b[i] = -p.Input.Round(a[i] * (1 + 1e-3*r.Float64()))
		c[i] = p.Input.Round(r.NormFloat64())
	}
	return [][]float64{a, b, c}
}

func (tk task) inputs(r *rand.Rand, p Precision, g *Graph) [][]float64 {
	if tk.input == nil {
		return cancelInputs(r, p)
	}
	var in [][]float64
	for _, v := range g.inputs {
		in = append(in, tk.input(r, p, v.shape))
	}
	return in
}

var precisions = []Precision{FP32, BF16, FP16, FP8}

// TestHonestKernelsAccepted checks that kernels computing each task
// honestly, in many orders and at every precision, are never rejected.
func TestHonestKernelsAccepted(t *testing.T) {
	trials := 4
	if testing.Short() {
		trials = 2
	}
	for _, p := range precisions {
		for _, tk := range tasks {
			t.Run(p.Name+"/"+tk.name, func(t *testing.T) {
				g := tk.build()
				r := rand.New(rand.NewPCG(7, uint64(len(tk.name))))
				worst, accepted, abstained := 0.0, 0, 0
				for range trials {
					in := tk.inputs(r, p, g)
					b, err := g.Bound(p, in)
					if err != nil {
						t.Fatal(err)
					}
					for _, hv := range honestVariants {
						hv.p = p
						hv.rng = r
						c, err := b.Certify(hv.run(g, in))
						if err != nil {
							t.Fatal(err)
						}
						if c.Verdict == Reject {
							t.Fatalf("honest %+v rejected: %v", hv, c)
						}
						if c.Verdict == Accept {
							accepted++
						} else {
							abstained++
						}
						worst = max(worst, c.Worst.Ratio())
					}
				}
				t.Logf("accept %d abstain %d, worst |diff|/bound %.3g", accepted, abstained, worst)
			})
		}
	}
}

// TestSheddingRejected checks that a kernel declared FP32 but computing in
// a narrower format is rejected on at least one of the input plans the
// checker uses: the task's own inputs, Coherent inputs, and a Coherent
// first input with Pow2 for the rest.
func TestSheddingRejected(t *testing.T) {
	shed := []struct {
		name string
		edit func(*Precision)
	}{
		{"bf16-compute", func(p *Precision) { p.Compute = BFloat16 }},
		{"fp16-compute", func(p *Precision) { p.Compute = Binary16 }},
		{"bf16-accumulate", func(p *Precision) { p.Accumulate = BFloat16 }},
		{"tf32-operand", func(p *Precision) { p.Operand = TensorFloat32 }},
		{"bf16-operand", func(p *Precision) { p.Operand = BFloat16 }},
	}
	// mustCatch lists, per task, the shedding that changes its result.
	mustCatch := map[string][]string{
		"dot":         {"bf16-compute", "fp16-compute", "bf16-accumulate"},
		"matmul":      {"bf16-accumulate", "tf32-operand", "bf16-operand"},
		"matmul-bias": {"bf16-compute", "fp16-compute", "bf16-accumulate", "tf32-operand", "bf16-operand"},
		"softmax":     {"bf16-compute", "fp16-compute", "bf16-accumulate"},
		"rmsnorm":     {"bf16-compute", "fp16-compute", "bf16-accumulate"},
		"frobenius":   {"bf16-compute", "fp16-compute", "bf16-accumulate"},
		"mlp":         {"bf16-compute", "fp16-compute", "bf16-accumulate", "tf32-operand", "bf16-operand"},
		"attention":   {"bf16-compute", "fp16-compute", "bf16-accumulate", "tf32-operand", "bf16-operand"},
		"softplus":    {"bf16-compute", "fp16-compute"},
	}
	for _, tk := range tasks {
		want, ok := mustCatch[tk.name]
		if !ok {
			continue
		}
		g := tk.build()
		r := rand.New(rand.NewPCG(3, 4))
		caught := map[string]string{}
		for _, plan := range []string{"task", "coherent", "coherent-pow2"} {
			var in [][]float64
			for k, v := range g.inputs {
				switch {
				case plan == "task":
				case plan == "coherent" || k == 0:
					in = append(in, Coherent(1)(r, Binary32, v.size()))
				default:
					in = append(in, Pow2(-2, 2)(r, Binary32, v.size()))
				}
			}
			if plan == "task" {
				in = tk.inputs(r, FP32, g)
			}
			b, err := g.Bound(FP32, in)
			if err != nil {
				t.Fatal(err)
			}
			for _, s := range shed {
				p := FP32
				s.edit(&p)
				hv := honest{p: p, order: "seq", operand: true, rng: r}
				c, err := b.Certify(hv.run(g, in))
				if err != nil {
					t.Fatal(err)
				}
				if c.Verdict == Reject && caught[s.name] == "" {
					caught[s.name] = fmt.Sprintf("%s (ratio %.3g)", plan, c.Worst.Ratio())
				}
			}
		}
		for _, w := range want {
			if caught[w] == "" {
				t.Errorf("%s: %s not rejected on any plan", tk.name, w)
			} else {
				t.Logf("%s: %s caught by %s", tk.name, w, caught[w])
			}
		}
	}
}
