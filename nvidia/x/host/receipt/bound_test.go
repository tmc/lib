package receipt_test

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/host/receipt"
)

func TestToleranceBound(t *testing.T) {
	honest := func() *receipt.Receipt {
		r, _, _ := sampleValidReceipt()
		c := r.Correctness
		c.Tolerance = receipt.Tolerance{Mode: receipt.ToleranceBound, Bound: &receipt.BoundRef{
			Source: "errbound", Algorithm: "errbound/v1",
			Precision: receipt.BoundPrecision{Name: "bf16", Input: "bf16", Operand: "bf16", Compute: "f32",
				Accumulate: "f32", Output: "bf16", MathUnits: 8},
			RefSHA256: receipt.DigestBytes([]byte("ref")), ErrSHA256: receipt.DigestBytes([]byte("err")),
			Certified: c.Input.N - 1, Uncertified: 1, Looseness: 0.003, MaxLooseness: 0.25,
		}}
		c.MaxULP, c.MaxAbsDiff = 0, 1e-6
		r.Checks[1].DefinitionDigest = receipt.DeviceParityGateDigest(*c)
		return r
	}
	tests := []struct {
		name  string
		edit  func(c *receipt.Correctness)
		valid bool
	}{
		{"honest", func(*receipt.Correctness) {}, true},
		{"tf32 operand", func(c *receipt.Correctness) { c.Tolerance.Bound.Precision.Operand = "tf32" }, true},
		{"looseness at max", func(c *receipt.Correctness) { c.Tolerance.Bound.Looseness = 0.25 }, true},
		{"max looseness 1", func(c *receipt.Correctness) { c.Tolerance.Bound.MaxLooseness = 1 }, true},
		{"fail with mismatches", func(c *receipt.Correctness) { c.Mismatches, c.Verdict = 3, receipt.Fail }, true},
		{"no bound", func(c *receipt.Correctness) { c.Tolerance.Bound = nil }, false},
		{"max_ulp set", func(c *receipt.Correctness) { u := uint64(0); c.Tolerance.MaxULP = &u }, false},
		{"rtol set", func(c *receipt.Correctness) { x := 0.0; c.Tolerance.RTol = &x }, false},
		{"bad ref digest", func(c *receipt.Correctness) { c.Tolerance.Bound.RefSHA256 = "sha256:00" }, false},
		{"bad err digest", func(c *receipt.Correctness) { c.Tolerance.Bound.ErrSHA256 = "" }, false},
		{"blank source", func(c *receipt.Correctness) { c.Tolerance.Bound.Source = " " }, false},
		{"blank algorithm", func(c *receipt.Correctness) { c.Tolerance.Bound.Algorithm = "" }, false},
		{"errbound format name", func(c *receipt.Correctness) { c.Tolerance.Bound.Precision.Input = "fp32" }, false},
		{"math_units zero", func(c *receipt.Correctness) { c.Tolerance.Bound.Precision.MathUnits = 0 }, false},
		{"math_units inf", func(c *receipt.Correctness) { c.Tolerance.Bound.Precision.MathUnits = math.Inf(1) }, false},
		{"negative uncertified", func(c *receipt.Correctness) {
			c.Input.N = 5
			c.Tolerance.Bound.Certified, c.Tolerance.Bound.Uncertified = 7, -2
		}, false},
		{"counts short of n", func(c *receipt.Correctness) { c.Tolerance.Bound.Uncertified = 0 }, false},
		{"nothing certified", func(c *receipt.Correctness) {
			c.Tolerance.Bound.Certified, c.Tolerance.Bound.Uncertified = 0, c.Input.N
		}, false},
		{"max looseness above 1", func(c *receipt.Correctness) { c.Tolerance.Bound.MaxLooseness = 1.5 }, false},
		{"max looseness zero", func(c *receipt.Correctness) { c.Tolerance.Bound.MaxLooseness = 0 }, false},
		{"looseness above max", func(c *receipt.Correctness) { c.Tolerance.Bound.Looseness = 0.26 }, false},
		{"looseness nan", func(c *receipt.Correctness) { c.Tolerance.Bound.Looseness = math.NaN() }, false},
		{"mismatches above certified", func(c *receipt.Correctness) {
			c.Mismatches, c.Verdict = c.Input.N, receipt.Fail
		}, false},
		{"pass with mismatches", func(c *receipt.Correctness) { c.Mismatches = 1 }, false},
		{"bound on abs_rel", func(c *receipt.Correctness) {
			a, r := 1e-3, 1e-3
			c.Tolerance = receipt.Tolerance{Mode: receipt.ToleranceAbsRel, ATol: &a, RTol: &r, Bound: c.Tolerance.Bound}
		}, false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			r := honest()
			tt.edit(r.Correctness)
			if r.Correctness.Verdict == receipt.Fail {
				r.Checks[1].Verdict, r.Verdict = receipt.Fail, receipt.Fail
			}
			r.Checks[1].DefinitionDigest = receipt.DeviceParityGateDigest(*r.Correctness)
			err := r.Validate()
			if tt.valid && err != nil {
				t.Fatalf("Validate: %v", err)
			}
			if !tt.valid && err == nil {
				t.Fatal("Validate accepted an invalid bound tolerance")
			}
		})
	}
}
