package kernelcheck

import (
	"errors"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func TestCheckOutputs(t *testing.T) {
	one, f := uint64(1), func(x float64) *float64 { return &x }
	next := math.Nextafter32(1, 2)
	tests := []struct {
		name       string
		tol        receipt.Tolerance
		got, want  []float32
		verdict    receipt.Verdict
		mismatches int64
		maxULP     uint64
		excess     float64 // of the worst violation
	}{
		{"bit-exact-pass", receipt.Tolerance{Mode: receipt.ToleranceBitExact}, []float32{1, 2}, []float32{1, 2}, receipt.Pass, 0, 0, 0},
		{"bit-exact-ulp", receipt.Tolerance{Mode: receipt.ToleranceBitExact}, []float32{next, 2}, []float32{1, 2}, receipt.Fail, 1, 1, math.Inf(1)},
		{"ulp-within", receipt.Tolerance{Mode: receipt.ToleranceULP, MaxULP: &one}, []float32{next}, []float32{1}, receipt.Pass, 0, 1, 0},
		{"abs-rel-within", receipt.Tolerance{Mode: receipt.ToleranceAbsRel, ATol: f(1e-3), RTol: f(0)}, []float32{1.0005}, []float32{1}, receipt.Pass, 0, 4194, 0},
		{"abs-rel-out", receipt.Tolerance{Mode: receipt.ToleranceAbsRel, ATol: f(1e-3), RTol: f(0)}, []float32{1, 1.004, 1.002}, []float32{1, 1, 1}, receipt.Fail, 2, 33554, 4},
		{"nan", receipt.Tolerance{Mode: receipt.ToleranceAbsRel, ATol: f(1), RTol: f(1)}, []float32{float32(math.NaN())}, []float32{1}, receipt.Fail, 1, math.MaxUint32, 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, vs, err := CheckOutputs(&OutputCheck{
				Workload: "test", Reference: "fp64", Probe: "normal-0",
				Input:     receipt.InputSpec{Generator: "test", DType: "f32"},
				Tolerance: tt.tol,
				Outputs:   []Output{{Name: "out", Got: tt.got, Want: tt.want}},
			})
			if err != nil {
				t.Fatal(err)
			}
			if c.Verdict != tt.verdict || c.Mismatches != tt.mismatches || int64(len(vs)) != tt.mismatches {
				t.Fatalf("got verdict %v, %d mismatches, %d violations; want %v, %d", c.Verdict, c.Mismatches, len(vs), tt.verdict, tt.mismatches)
			}
			if c.MaxULP/1000 != tt.maxULP/1000 {
				t.Errorf("max ulp %d, want about %d", c.MaxULP, tt.maxULP)
			}
			if c.Input.N != int64(len(tt.got)) {
				t.Errorf("input n %d, want %d", c.Input.N, len(tt.got))
			}
			if !strings.HasPrefix(c.Detail, "probe normal-0") {
				t.Errorf("detail %q does not name the probe", c.Detail)
			}
			if len(vs) > 0 && !(math.Abs(vs[0].Excess-tt.excess) < 0.01 || vs[0].Excess == tt.excess || (tt.name == "nan" && vs[0].Excess > 1)) {
				t.Errorf("worst excess %v, want %v", vs[0].Excess, tt.excess)
			}
		})
	}
}

func TestCheckOutputsErrors(t *testing.T) {
	bitExact := receipt.Tolerance{Mode: receipt.ToleranceBitExact}
	tests := []struct {
		name string
		c    OutputCheck
		is   error
	}{
		{"no outputs", OutputCheck{Tolerance: bitExact}, nil},
		{"length", OutputCheck{Tolerance: bitExact, Outputs: []Output{{Got: []float32{1}, Want: []float32{1, 2}}}}, nil},
		{"mode", OutputCheck{Tolerance: receipt.Tolerance{Mode: "fuzzy"}, Outputs: []Output{{Got: []float32{1}, Want: []float32{1}}}}, errors.ErrUnsupported},
		{"bound without bound mode", OutputCheck{Tolerance: bitExact, Outputs: []Output{{Got: []float32{1}, Want: []float32{1}, Bound: []float64{0}}}}, nil},
		{"ulp without max", OutputCheck{Tolerance: receipt.Tolerance{Mode: receipt.ToleranceULP}, Outputs: []Output{{Got: []float32{1}, Want: []float32{1}}}}, nil},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, _, err := CheckOutputs(&tt.c)
			if err == nil {
				t.Fatal("got nil error")
			}
			if tt.is != nil && !errors.Is(err, tt.is) {
				t.Fatalf("got %v, want %v", err, tt.is)
			}
		})
	}
}

func TestCheckOutputsAnyNaN(t *testing.T) {
	gpuNaN := math.Float32frombits(0x7fffffff)
	goNaN := float32(math.NaN())
	one := uint64(0)
	ulp := receipt.Tolerance{Mode: receipt.ToleranceULP, MaxULP: &one}
	atol, rtol := 1e-6, 0.0
	absRel := receipt.Tolerance{Mode: receipt.ToleranceAbsRel, ATol: &atol, RTol: &rtol}
	inf := float32(math.Inf(1))
	tests := []struct {
		name       string
		tol        receipt.Tolerance
		anyNaN     bool
		got, want  float32
		mismatches int64
	}{
		{"payloads differ, exact", ulp, false, gpuNaN, goNaN, 1},
		{"payloads differ, any", ulp, true, gpuNaN, goNaN, 0},
		{"payloads differ, any abs_rel", absRel, true, gpuNaN, goNaN, 0},
		{"nan for a number", ulp, true, gpuNaN, 1, 1},
		{"number for a nan", ulp, true, 1, goNaN, 1},
		{"inf matches inf", ulp, true, inf, inf, 0},
		{"inf sign differs", ulp, true, -inf, inf, 1},
		{"nan for inf", absRel, true, gpuNaN, inf, 1},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			c, _, err := CheckOutputs(&OutputCheck{Tolerance: tt.tol, AnyNaN: tt.anyNaN,
				Outputs: []Output{{Name: "out", Got: []float32{tt.got}, Want: []float32{tt.want}}}})
			if err != nil {
				t.Fatal(err)
			}
			if c.Mismatches != tt.mismatches {
				t.Errorf("mismatches %d, want %d", c.Mismatches, tt.mismatches)
			}
			if got := strings.Contains(c.Detail, "any NaN matches"); got != tt.anyNaN {
				t.Errorf("detail %q", c.Detail)
			}
		})
	}
	for _, tol := range []receipt.Tolerance{{Mode: receipt.ToleranceBitExact}, {Mode: receipt.ToleranceBound}} {
		if _, _, err := CheckOutputs(&OutputCheck{Tolerance: tol, AnyNaN: true}); err == nil {
			t.Errorf("AnyNaN accepted with %s", tol.Mode)
		}
	}
}

func TestCheckOutputsMaxViolations(t *testing.T) {
	const n = 1000
	got, want := make([]float32, n), make([]float32, n)
	for i := range got {
		want[i] = 1
		got[i] = 1 + float32(i%97)/64 // many ties
	}
	atol, rtol := 0.001, 0.0
	check := func(k int) (*receipt.Correctness, []OutputViolation) {
		c, vs, err := CheckOutputs(&OutputCheck{MaxViolations: k,
			Tolerance: receipt.Tolerance{Mode: receipt.ToleranceAbsRel, ATol: &atol, RTol: &rtol},
			Outputs:   []Output{{Name: "out", Got: got, Want: want}}})
		if err != nil {
			t.Fatal(err)
		}
		return c, vs
	}
	all, allVs := check(-1)
	for _, tt := range []struct{ k, want int }{{0, 8}, {3, 3}, {-1, len(allVs)}, {5000, len(allVs)}} {
		c, vs := check(tt.k)
		if len(vs) != tt.want || c.Mismatches != all.Mismatches || c.Detail != all.Detail {
			t.Errorf("MaxViolations %d: %d violations, mismatches %d, detail %q; want %d, %d, %q",
				tt.k, len(vs), c.Mismatches, c.Detail, tt.want, all.Mismatches, all.Detail)
		}
		for i := range vs {
			if vs[i] != allVs[i] {
				t.Errorf("MaxViolations %d: violation %d is %v, want %v", tt.k, i, vs[i], allVs[i])
				break
			}
		}
	}
	if all.Mismatches != int64(n-n/97-1) {
		t.Errorf("mismatches %d", all.Mismatches)
	}
}
