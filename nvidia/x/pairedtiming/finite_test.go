package pairedtiming

import (
	"fmt"
	"math"
	"math/big"
	"testing"
)

func TestRatioFiniteRange(t *testing.T) {
	tests := []struct {
		name string
		b    Block
		e    Estimator
	}{
		{"large geometric", Block{A1: 1e200, A2: 1e200, B1: 1, B2: 1}, Geometric},
		{"small geometric", Block{A1: 1e-200, A2: 1e-200, B1: 1, B2: 1}, Geometric},
		{"balanced extremes", Block{A1: 1e300, A2: 1e-300, B1: 1e-300, B2: 1e300}, Geometric},
		{"equal maximum geometric", Block{math.MaxFloat64, math.MaxFloat64, math.MaxFloat64, math.MaxFloat64}, Geometric},
		{"equal maximum sum", Block{math.MaxFloat64, math.MaxFloat64, math.MaxFloat64, math.MaxFloat64}, Sum},
		{"equal minimum sum", Block{math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat64, math.SmallestNonzeroFloat64}, Sum},
		{"unequal sum", Block{A1: 1e308, A2: 1e308, B1: 1e308, B2: 5e307}, Sum},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := func(x float64) *big.Float { return new(big.Float).SetPrec(256).SetFloat64(x) }
			var want *big.Float
			if tt.e == Geometric {
				want = f(0).Quo(f(0).Mul(f(tt.b.A1), f(tt.b.A2)), f(0).Mul(f(tt.b.B1), f(tt.b.B2)))
				want.Sqrt(want)
			} else {
				want = f(0).Quo(f(0).Add(f(tt.b.A1), f(tt.b.A2)), f(0).Add(f(tt.b.B1), f(tt.b.B2)))
			}
			reference, _ := want.Float64()
			got, err := tt.b.Ratio(0, tt.e)
			if err != nil || (math.IsNaN(got) || math.IsInf(got, 0) || got <= 0) || math.Abs(got/reference-1) > 2e-15 {
				t.Fatalf("Ratio()=%v,%v want %v", got, err, reference)
			}
		})
	}
}

func TestRatioRejectsUnrepresentableAndInvalidIntercept(t *testing.T) {
	for _, e := range []Estimator{Geometric, Sum} {
		for _, b := range []Block{{A1: math.MaxFloat64, A2: math.MaxFloat64, B1: math.SmallestNonzeroFloat64, B2: math.SmallestNonzeroFloat64}, {A1: math.SmallestNonzeroFloat64, A2: math.SmallestNonzeroFloat64, B1: math.MaxFloat64, B2: math.MaxFloat64}} {
			if _, err := b.Ratio(0, e); err == nil {
				t.Fatalf("Ratio(%+v,%v) succeeded", b, e)
			}
		}
		for _, h := range []float64{-1, math.NaN(), math.Inf(1), math.Inf(-1)} {
			if _, err := (Block{1, 1, 1, 1}).Ratio(h, e); err == nil {
				t.Fatalf("intercept %v succeeded", h)
			}
		}
	}
}

func TestPairedDerivedTimesFinite(t *testing.T) {
	for _, v := range []float64{math.MaxFloat64, math.SmallestNonzeroFloat64} {
		r, err := Paired([]Block{{v, v, v, v}}, 0, Geometric)
		if err != nil || r.Baseline != v || r.Candidate != v || r.Ratio != 1 {
			t.Fatalf("Paired(%v)=%+v,%v", v, r, err)
		}
	}
	b := Block{A1: math.MaxFloat64, A2: 1, B1: math.MaxFloat64, B2: math.MaxFloat64}
	if _, err := Paired([]Block{b}, 0, Geometric); err == nil {
		t.Fatal("unrepresentable derived candidate accepted")
	}
}

func TestInterceptFiniteRange(t *testing.T) {
	for _, v := range []float64{math.MaxFloat64, math.SmallestNonzeroFloat64} {
		got, err := Intercept([]ControlBlock{{v, v, v, v}})
		if err != nil || got != v {
			t.Fatalf("Intercept(%v)=%v,%v", v, got, err)
		}
	}
	for _, v := range []float64{0, -1, math.NaN(), math.Inf(1)} {
		if _, err := Intercept([]ControlBlock{{v, 1, 1, 1}, {4, 4, 4, 4}, {4, 4, 4, 4}}); err == nil {
			t.Fatalf("invalid sample %v masked by median", v)
		}
	}
}

func TestScoreRejectsUnrepresentableFields(t *testing.T) {
	for _, shapes := range [][]Shape{
		{{Load: "x", Weight: 1e200, Baseline: 1e200, Candidate: 1e200}},
		{{Load: "x", Weight: 1e-200, Baseline: 1e-200, Candidate: 1e-200}},
		{{Load: "x", Weight: 1, Baseline: math.MaxFloat64, Candidate: 1}, {Load: "x", Weight: 1, Baseline: math.MaxFloat64, Candidate: 1}},
		{{Load: "x", Weight: 1, Baseline: math.MaxFloat64, Candidate: math.SmallestNonzeroFloat64}},
	} {
		if got, err := Score(shapes); err == nil {
			t.Fatalf("Score accepted unrepresentable fields: %+v", got)
		}
	}
	got, err := Score([]Shape{{Load: "x", Weight: 1, Baseline: math.MaxFloat64, Candidate: math.MaxFloat64}})
	if err != nil || got.Speedup != 1 {
		t.Fatalf("healthy large score=%+v,%v", got, err)
	}
}

func TestInterceptWideRangeCancellation(t *testing.T) {
	tiny := math.SmallestNonzeroFloat64
	tests := []struct {
		name string
		b    ControlBlock
	}{
		{"wide residual", ControlBlock{One1: math.Ldexp(1, 700), Two1: math.Ldexp(1, 701), One2: math.Ldexp(1, -1000), Two2: math.Ldexp(1, -1000)}},
		{"minimum residual", ControlBlock{One1: math.Ldexp(1, 900), Two1: math.Ldexp(1, 901), One2: 2 * tiny, Two2: 2 * tiny}},
		{"half minimum unresolved", ControlBlock{One1: math.Ldexp(1, 900), Two1: math.Ldexp(1, 901), One2: tiny, Two2: tiny}},
		{"subnormal tie even down", ControlBlock{One1: math.Ldexp(1, 900), Two1: math.Ldexp(1, 901), One2: 3 * tiny, Two2: tiny}},
		{"subnormal tie even up", ControlBlock{One1: math.Ldexp(1, 900), Two1: math.Ldexp(1, 901), One2: 4 * tiny, Two2: tiny}},
		{"negative residual", ControlBlock{One1: math.Ldexp(1, 700), Two1: math.Ldexp(1, 701), One2: tiny, Two2: 4 * tiny}},
		{"zero residual", ControlBlock{One1: math.Ldexp(1, 700), Two1: math.Ldexp(1, 701), One2: tiny, Two2: 2 * tiny}},
		{"unrepresentable positive", ControlBlock{One1: math.MaxFloat64, Two1: tiny, One2: math.MaxFloat64, Two2: tiny}},
	}
	for _, tt := range tests {
		for permutation := 0; permutation < 4; permutation++ {
			b := tt.b
			if permutation&1 != 0 {
				b.One1, b.One2 = b.One2, b.One1
			}
			if permutation&2 != 0 {
				b.Two1, b.Two2 = b.Two2, b.Two1
			}
			t.Run(fmt.Sprintf("%s/%d", tt.name, permutation), func(t *testing.T) {
				// Independent4096-bit binary evaluation of the original weighted
				// expression; production uses exact rational arithmetic instead.
				f := func(x float64) *big.Float { return new(big.Float).SetPrec(4096).SetFloat64(x) }
				one := f(0).Mul(f(2), f(b.One1))
				one.Sub(one, f(b.Two1))
				two := f(0).Mul(f(2), f(b.One2))
				two.Sub(two, f(b.Two2))
				exact := f(0).Quo(f(0).Add(one, two), f(2))
				want, _ := exact.Float64()
				got, err := Intercept([]ControlBlock{b})
				if math.IsInf(want, 0) || want <= 0 {
					if err == nil {
						t.Fatalf("unrepresentable/unresolved estimate %g accepted as %g", want, got)
					}
				} else if err != nil || got != want {
					t.Fatalf("Intercept=%g,%v want exact %g", got, err, want)
				}
			})
		}
	}
}
