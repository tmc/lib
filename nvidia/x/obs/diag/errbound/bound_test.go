package errbound

import (
	"math"
	"math/rand/v2"
	"testing"
)

// randomGraph builds a random graph over [rows, cols] inputs whose
// operations stay inside their domains: logs, roots and divisors see
// x²+1, and exp sees x/8.
func randomGraph(r *rand.Rand, rows, cols int) *Graph {
	g := NewGraph()
	vals := []*Value{g.Input("x0", rows, cols), g.Input("x1", rows, cols)}
	w := g.Input("w", cols, cols)
	pick := func() *Value { return vals[r.IntN(len(vals))] }
	pos := func(v *Value) *Value { return v.Mul(v).Add(g.Const(1)) }
	for range 6 + r.IntN(6) {
		a, b := pick(), pick()
		var v *Value
		switch r.IntN(13) {
		case 0:
			v = a.Add(b)
		case 1:
			v = a.Sub(b)
		case 2:
			v = a.Mul(b)
		case 3:
			v = a.Div(pos(b))
		case 4:
			v = a.Mul(g.Const(0.125)).Exp()
		case 5:
			v = pos(a).Log()
		case 6:
			v = pos(a).Sqrt()
		case 7:
			v = pos(a).Rsqrt()
		case 8:
			v = a.Silu()
		case 9:
			v = a.Sub(a.Mean(r.IntN(2)))
		case 10:
			v = a.Div(pos(a.Max(1)))
		case 11:
			v = a.MatMul(w).Mul(g.Const(0.0625))
		case 12:
			v = a.Softmax(r.IntN(2))
		}
		if v.shape[0] != rows || v.shape[1] != cols {
			continue
		}
		vals = append(vals, v)
	}
	g.Output(vals[len(vals)-1], vals[len(vals)-2])
	return g
}

func TestRandomGraphsHonest(t *testing.T) {
	graphs := 60
	if testing.Short() {
		graphs = 15
	}
	r := rand.New(rand.NewPCG(11, 12))
	var verdicts [3]int
	for i := range graphs {
		g := randomGraph(r, 6, 24)
		if g.Err() != nil {
			t.Fatal(g.Err())
		}
		for _, p := range []Precision{FP32, BF16, FP16} {
			var in [][]float64
			for _, v := range g.inputs {
				in = append(in, Normal(1)(r, p.Input, v.size()))
			}
			b, err := g.Bound(p, in)
			if err != nil {
				t.Fatalf("graph %d: %v", i, err)
			}
			for _, hv := range honestVariants {
				hv.p, hv.rng = p, r
				c, err := b.Certify(hv.run(g, in))
				if err != nil {
					t.Fatal(err)
				}
				verdicts[c.Verdict]++
				if c.Verdict == Reject {
					t.Fatalf("graph %d %s: honest %+v rejected: %v", i, p.Name, hv, c)
				}
			}
		}
	}
	t.Logf("accept %d abstain %d", verdicts[Accept], verdicts[Abstain])
}

func TestReassociation(t *testing.T) {
	// The reference adds (a+b)+c; an honest kernel adds a+(b+c). With a
	// and b large and opposite, a bound that follows the reference's
	// association would reject it.
	g := NewGraph()
	a, b, c := g.Input("a", 1), g.Input("b", 1), g.Input("c", 1)
	g.Output(a.Add(b).Add(c))
	in := [][]float64{{1 << 24}, {-(1 << 24) + 1}, {0.75}}
	bd, err := g.Bound(FP32, in)
	if err != nil {
		t.Fatal(err)
	}
	f := func(x float64) float64 { return float64(float32(x)) }
	reassoc := f(in[0][0] + f(in[1][0]+in[2][0]))
	cert, err := bd.Certify([][]float64{{reassoc}})
	if err != nil {
		t.Fatal(err)
	}
	if cert.Verdict == Reject {
		t.Fatalf("a+(b+c) = %v rejected: %v", reassoc, cert)
	}
}

func TestLatticeExact(t *testing.T) {
	// Small-integer inputs: every product and partial sum is exact in
	// FP32, so the only honest answer is the exact one.
	g := NewGraph()
	x, y := g.Input("x", 1, 512), g.Input("y", 512, 1)
	g.Output(x.MatMul(y))
	r := rand.New(rand.NewPCG(1, 1))
	in := [][]float64{make([]float64, 512), make([]float64, 512)}
	var want float64
	for i := range 512 {
		in[0][i] = float64(r.IntN(201) - 100)
		in[1][i] = float64(r.IntN(201) - 100)
		want += in[0][i] * in[1][i]
	}
	b, err := g.Bound(FP32, in)
	if err != nil {
		t.Fatal(err)
	}
	if b.Ref[0][0] != want || b.Err[0][0] != 0 {
		t.Fatalf("ref %v err %v, want %v exactly", b.Ref[0][0], b.Err[0][0], want)
	}
	c, _ := b.Certify([][]float64{{want + 1}})
	if c.Verdict != Reject {
		t.Fatalf("off-by-one on exact lattice: %v", c)
	}
}

func TestAbstain(t *testing.T) {
	for _, tt := range []struct {
		name  string
		build func(g *Graph) *Value
		in    [][]float64
	}{
		// The divisor's bound includes zero.
		{"divisor", func(g *Graph) *Value {
			a, b := g.Input("a", 1), g.Input("b", 1)
			return a.Div(b.Sub(g.Const(1)))
		}, [][]float64{{1}, {1}}},
		// Catastrophic cancellation leaves the bound larger than the output.
		{"cancel", func(g *Graph) *Value {
			a, b := g.Input("a", 3), g.Input("b", 3)
			return a.Add(b).Add(g.Const(-1)).Exp().Sub(g.Const(1))
		}, [][]float64{{0.5, 0.25, 0.125}, {0.5, 0.75, 0.875}}},
	} {
		t.Run(tt.name, func(t *testing.T) {
			g := NewGraph()
			g.Output(tt.build(g))
			b, err := g.Bound(FP32, tt.in)
			if err != nil {
				t.Fatal(err)
			}
			c, err := b.Certify([][]float64{make([]float64, len(b.Ref[0]))})
			if err != nil {
				t.Fatal(err)
			}
			if c.Verdict != Abstain {
				t.Fatalf("got %v, want abstain", c)
			}
		})
	}
}

func TestBoundErrors(t *testing.T) {
	g := NewGraph()
	x := g.Input("x", 2, 3)
	g.Output(x.Add(g.Input("y", 4)))
	if g.Err() == nil {
		t.Fatal("broadcast of [2 3] and [4] succeeded")
	}
	g = NewGraph()
	x = g.Input("x", 2)
	g.Output(x.Exp())
	if _, err := g.Bound(FP32, [][]float64{{1}}); err == nil {
		t.Error("short input accepted")
	}
	if _, err := g.Bound(FP32, [][]float64{{1, 0.1}}); err == nil {
		t.Error("0.1 accepted as an FP32 input")
	}
	if _, err := g.Bound(FP32, [][]float64{{1, math.NaN()}}); err == nil {
		t.Error("NaN input accepted")
	}
}

func TestOnlineSoftmaxWorstOrder(t *testing.T) {
	// An increasing row makes an online softmax rescale at every element.
	g := NewGraph()
	x := g.Input("x", 1, 2048)
	g.Output(x.Softmax(-1))
	in := make([]float64, 2048)
	for i := range in {
		in[i] = Binary32.Round(float64(i) / 256)
	}
	b, err := g.Bound(FP32, [][]float64{in})
	if err != nil {
		t.Fatal(err)
	}
	r := rand.New(rand.NewPCG(1, 1))
	for _, ulps := range []int{0, 3} {
		h := honest{p: FP32, order: "sorted", online: true, ulps: ulps, exp2: true, rng: r}
		c, err := b.Certify(h.run(g, [][]float64{in}))
		if err != nil {
			t.Fatal(err)
		}
		if c.Verdict != Accept {
			t.Fatalf("ulps %d: %v", ulps, c)
		}
		t.Logf("ulps %d: worst ratio %.3g", ulps, c.Worst.Ratio())
	}
}
