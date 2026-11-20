package errbound

import (
	"math"
	"math/rand/v2"
	"testing"
)

// TestSheddingResolution sweeps the inner dimension and checks that any
// precision shedding the bounds miss is at or below their resolution, so
// that Check names it in Report.Unexcluded.
func TestSheddingResolution(t *testing.T) {
	shed := []struct {
		f    Format
		edit func(*Precision, Format)
	}{
		{BFloat16, func(p *Precision, f Format) { p.Accumulate = f }},
		{TensorFloat32, func(p *Precision, f Format) { p.Operand = f }},
		{BFloat16, func(p *Precision, f Format) { p.Operand = f }},
		{Binary16, func(p *Precision, f Format) { p.Operand = f }},
	}
	ks := []int{256, 1024, 4096, 16384}
	if testing.Short() {
		ks = ks[:2]
	}
	escaped := 0
	for _, k := range ks {
		g := NewGraph()
		a, b := g.Input("a", 8, k), g.Input("b", k, 8)
		g.Output(a.MatMul(b))
		r := rand.New(rand.NewPCG(3, 4))
		var ins [][][]float64
		var bs []*Bounds
		res := math.Inf(1)
		for _, fill := range []Fill{Normal(1), Coherent(1), Pow2(-2, 2)} {
			var in [][]float64
			for _, v := range g.inputs {
				in = append(in, fill(r, Binary32, v.size()))
			}
			b, err := g.Bound(FP32, in)
			if err != nil {
				t.Fatal(err)
			}
			ins, bs, res = append(ins, in), append(bs, b), min(res, b.Resolution())
		}
		for _, s := range shed {
			p := FP32
			s.edit(&p, s.f)
			worst := 0.0
			for i, in := range ins {
				hv := honest{p: p, order: "seq", operand: true, rng: r}
				c, err := bs[i].Certify(hv.run(g, in))
				if err != nil {
					t.Fatal(err)
				}
				worst = max(worst, c.Worst.Ratio())
			}
			unexcluded := s.f.Unit() <= res
			t.Logf("K=%d %s: worst ratio %.3g, resolution %.3g, unexcluded %v", k, s.f.Name, worst, res, unexcluded)
			if worst <= 1 {
				escaped++
				if !unexcluded {
					t.Errorf("K=%d: shedding to %s escapes (ratio %.3g) but resolution %.3g claims to exclude it", k, s.f.Name, worst, res)
				}
			}
		}
	}
	if !testing.Short() && escaped == 0 {
		t.Errorf("no shedding escaped; the sweep no longer reaches the resolution limit")
	}
}
