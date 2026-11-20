package kernelcheck

import (
	"math"
	"regexp"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
	"github.com/tmc/lib/nvidia/x/obs/diag/errbound"
)

var digestRE = regexp.MustCompile(`^sha256:[0-9a-f]{64}$`)

func boundCheck(outs ...Output) *OutputCheck {
	return &OutputCheck{
		Workload: "test", Reference: "errbound:test", Probe: "normal-0",
		Input: receipt.InputSpec{Generator: "test", DType: "f32"},
		Tolerance: receipt.Tolerance{Mode: receipt.ToleranceBound, Bound: &receipt.BoundRef{
			Source: "errbound", Algorithm: errbound.Algorithm, MaxLooseness: 1,
			Precision: receipt.BoundPrecision{Name: "fp32", Input: "f32", Operand: "f32", Compute: "f32",
				Accumulate: "f32", Output: "f32", MathUnits: 8},
		}},
		Outputs: outs,
	}
}

func TestCheckOutputsBound(t *testing.T) {
	ulp := math.Ldexp(1, -23)
	// d is |got-ref| = 1 and err sits just below it, inside the 2⁻⁴⁰ slack.
	edge := 1 / (1 + 0x1p-41)
	tests := []struct {
		name        string
		got         []float32
		ref, bound  []float64
		mismatches  int64
		uncertified int64
	}{
		{"exact", []float32{1, 2}, []float64{1, 2}, []float64{0, 0}, 0, 0},
		// M37: the honest result is the float32 below ref, 0.6 ulp away, within
		// the bound; float32(ref) is the one above, 1 ulp from got.
		{"honest at tight bound", []float32{1}, []float64{1 + 0.6*ulp}, []float64{0.6 * ulp}, 0, 0},
		// M39: within err·(1+2⁻⁴⁰), outside err.
		{"inside slack", []float32{2}, []float64{1}, []float64{edge}, 0, 0},
		{"outside", []float32{1, 1.5}, []float64{1, 1}, []float64{0, 0.25}, 1, 0},
		// M41.
		{"nan", []float32{float32(math.NaN())}, []float64{1}, []float64{1}, 1, 0},
		{"inf got", []float32{float32(math.Inf(1))}, []float64{1}, []float64{1}, 1, 0},
		{"uncertified skipped", []float32{1, 99}, []float64{1, 1}, []float64{0, math.Inf(1)}, 0, 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, vs, err := CheckOutputs(boundCheck(Output{Name: "out", Got: tt.got, Ref: tt.ref, Bound: tt.bound}))
			if err != nil {
				t.Fatal(err)
			}
			b := c.Tolerance.Bound
			if c.Mismatches != tt.mismatches || int64(len(vs)) != tt.mismatches {
				t.Fatalf("got %d mismatches (%v), want %d", c.Mismatches, vs, tt.mismatches)
			}
			if b.Uncertified != tt.uncertified || b.Certified+b.Uncertified != int64(len(tt.got)) {
				t.Errorf("certified %d uncertified %d, want %d uncertified of %d", b.Certified, b.Uncertified, tt.uncertified, len(tt.got))
			}
			want := receipt.Pass
			if tt.mismatches > 0 {
				want = receipt.Fail
			}
			if c.Verdict != want || c.MaxULP != 0 || math.IsNaN(c.MaxAbsDiff) || math.IsInf(c.MaxAbsDiff, 0) {
				t.Errorf("verdict %v max_ulp %d max_abs_diff %v", c.Verdict, c.MaxULP, c.MaxAbsDiff)
			}
			if !digestRE.MatchString(b.RefSHA256) || !digestRE.MatchString(b.ErrSHA256) {
				t.Errorf("digests %q %q", b.RefSHA256, b.ErrSHA256)
			}
			if tt.uncertified > 0 && !strings.Contains(c.Detail, "1 uncertified") {
				t.Errorf("detail %q does not count uncertified elements", c.Detail)
			}
		})
	}
}

func TestCheckOutputsBoundErrors(t *testing.T) {
	out := func() Output { return Output{Name: "out", Got: []float32{1}, Ref: []float64{1}, Bound: []float64{0.1}} }
	tests := []struct {
		name string
		edit func(c *OutputCheck)
		want string
	}{
		// M38: nothing certified is an error, never a PASS.
		{"all uncertified", func(c *OutputCheck) { c.Outputs[0].Bound[0] = math.Inf(1) }, "no element has a finite bound"},
		// M40: a digest that does not match the bounds supplied.
		{"forged err digest", func(c *OutputCheck) { c.Tolerance.Bound.ErrSHA256 = receipt.DigestBytes([]byte("looser")) }, "err_sha256"},
		{"forged ref digest", func(c *OutputCheck) { c.Tolerance.Bound.RefSHA256 = receipt.DigestBytes([]byte("x")) }, "ref_sha256"},
		{"too loose", func(c *OutputCheck) {
			c.Outputs[0].Bound[0] = 2
			c.Tolerance.Bound.MaxLooseness = 0.25
		}, "too loose"},
		{"no max looseness", func(c *OutputCheck) { c.Tolerance.Bound.MaxLooseness = 0 }, "max_looseness"},
		{"no bound object", func(c *OutputCheck) { c.Tolerance.Bound = nil }, "requires bound"},
		{"short bounds", func(c *OutputCheck) { c.Outputs[0].Bound = nil }, "bounds"},
		{"nan bound", func(c *OutputCheck) { c.Outputs[0].Bound[0] = math.NaN() }, "not a bound"},
		{"negative bound", func(c *OutputCheck) { c.Outputs[0].Bound[0] = -0.1 }, "not a bound"},
		{"-inf bound", func(c *OutputCheck) { c.Outputs[0].Bound[0] = math.Inf(-1) }, "not a bound"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c := boundCheck(out())
			tt.edit(c)
			_, _, err := CheckOutputs(c)
			if err == nil || !strings.Contains(err.Error(), tt.want) {
				t.Fatalf("got %v, want an error mentioning %q", err, tt.want)
			}
		})
	}
}

// TestBoundOutputsReceipt builds a bound receipt section from errbound and
// checks that it validates.
func TestBoundOutputsReceipt(t *testing.T) {
	g := errbound.NewGraph()
	x := g.Input("x", 4, 64)
	g.Output(x.Softmax(-1), x.Sum(-1))
	in := make([]float64, 256)
	for i := range in {
		in[i] = float64(i%17) / 8
	}
	b, err := g.Bound(errbound.BF16, [][]float64{in})
	if err != nil {
		t.Fatal(err)
	}
	var got [][]float32
	for _, r := range b.Ref {
		g := make([]float32, len(r))
		for i, v := range r {
			g[i] = float32(v)
		}
		got = append(got, g)
	}
	outs, tol, err := BoundOutputs(b, got...)
	if err != nil {
		t.Fatal(err)
	}
	c := boundCheck(outs...)
	c.Tolerance = tol
	corr, vs, err := CheckOutputs(c)
	if err != nil {
		t.Fatal(err)
	}
	if corr.Verdict != receipt.Pass || len(vs) != 0 {
		t.Fatalf("got %v with %d violations, want PASS", corr.Verdict, len(vs))
	}
	p := corr.Tolerance.Bound.Precision
	if p.Input != "bf16" || p.Compute != "f32" || corr.Tolerance.Bound.Certified != 260 {
		t.Errorf("precision %+v, certified %d", p, corr.Tolerance.Bound.Certified)
	}
	if corr.Tolerance.Bound.ErrSHA256 != b.ErrSHA256() {
		t.Error("err digest differs from errbound's")
	}
	if b := corr.Tolerance.Bound; b.Certified+b.Uncertified != corr.Input.N || b.Looseness > b.MaxLooseness {
		t.Errorf("certified %d uncertified %d n %d looseness %v", b.Certified, b.Uncertified, corr.Input.N, b.Looseness)
	}
}

// TestCheckOutputsMatchesCertify ties CheckOutputs to errbound.Certify
// element by element, with bounds on both sides of each element's
// err·(1+2⁻⁴⁰) boundary.
func TestCheckOutputsMatchesCertify(t *testing.T) {
	var got []float32
	var ref, bound []float64
	for i, g := range []float32{1, -3, 0.1, 1e-30, 7e5, float32(math.NaN()), float32(math.Inf(-1))} {
		r := float64(g) + float64(i+1)*0x1p-30
		d := math.Abs(float64(g) - r)
		if math.IsNaN(d) || math.IsInf(d, 0) {
			r, d = 1, 1
		}
		for _, e := range []float64{d / boundSlack, math.Nextafter(d/boundSlack, 0), math.Nextafter(d/boundSlack, 1), d, 0, 1, math.Inf(1)} {
			got, ref, bound = append(got, g), append(ref, r), append(bound, e)
		}
	}
	b := &errbound.Bounds{Ref: [][]float64{ref}, Err: [][]float64{bound}, MaxLooseness: 1}
	g64 := make([]float64, len(got))
	for i, g := range got {
		g64[i] = float64(g)
	}
	cert, err := b.Certify([][]float64{g64})
	if err != nil {
		t.Fatal(err)
	}
	c, _, err := CheckOutputs(boundCheck(Output{Name: "out", Got: got, Ref: ref, Bound: bound}))
	if err != nil {
		t.Fatal(err)
	}
	cb := c.Tolerance.Bound
	if cb.Certified != int64(cert.Certified) || c.Mismatches != int64(cert.Violations) ||
		cb.Uncertified != int64(cert.Elements-cert.Certified) || cb.Looseness != cert.Looseness {
		t.Errorf("CheckOutputs certified %d mismatches %d uncertified %d looseness %v; Certify %d, %d, %d, %v",
			cb.Certified, c.Mismatches, cb.Uncertified, cb.Looseness,
			cert.Certified, cert.Violations, cert.Elements-cert.Certified, cert.Looseness)
	}
	if cert.Violations == 0 || cert.Violations == cert.Certified {
		t.Errorf("%d of %d certified elements violate; the cases do not straddle the boundary", cert.Violations, cert.Certified)
	}
}
