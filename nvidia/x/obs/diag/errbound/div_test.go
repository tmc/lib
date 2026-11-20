package errbound

import "testing"

// TestMeanReciprocal checks lattice inputs whose mean is exact in FP64:
// an honest kernel that multiplies by fl(1/n) can miss it by an ulp, so
// the bound must not be zero.
func TestMeanReciprocal(t *testing.T) {
	for _, n := range []int{3, 5, 6, 7, 10, 12, 100} {
		g := NewGraph()
		x := g.Input("x", 1, n)
		g.Output(x.Mean(-1))
		in := make([]float64, n)
		for k := range 64 {
			for i := range in {
				in[i] = float64(k*13 + i)
			}
			b, err := g.Bound(FP32, [][]float64{in})
			if err != nil {
				t.Fatal(err)
			}
			h := honest{p: FP32, order: "seq", recip: true}
			c, err := b.Certify(h.run(g, [][]float64{in}))
			if err != nil {
				t.Fatal(err)
			}
			if c.Verdict == Reject {
				t.Fatalf("n=%d k=%d: %v", n, k, c)
			}
		}
	}
}
