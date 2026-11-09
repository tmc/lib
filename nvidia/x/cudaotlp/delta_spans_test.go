package cudaotlp

import (
	"fmt"
	"math"
	"testing"
)

func ExampleDeltaSpans() {
	spans, _ := DeltaSpans(DeltaComparison{Trusted: true, Arms: []DeltaArm{{Name: "ours", WallMS: 2, IdleMS: 1, Ops: map[string]float64{"gemm": 1}}}})
	fmt.Println(spans[0].Name, spans[2].End-spans[2].Start)
	// Output: cudaprof.delta 1000000
}

func TestDeltaSpans(t *testing.T) {
	c := DeltaComparison{Arms: []DeltaArm{{Name: "a", WallMS: 2.5, IdleMS: .5, Ops: map[string]float64{"gemm": 2}}, {Name: "b", WallMS: 3, IdleMS: 1, Ops: map[string]float64{"attention": 2}}}}
	spans, err := DeltaSpans(c)
	if err != nil {
		t.Fatal(err)
	}
	ids := map[string]bool{}
	for _, s := range spans {
		if ids[s.SpanID] {
			t.Fatal("duplicate span ID")
		}
		ids[s.SpanID] = true
		if s.ParentID != "" && !ids[s.ParentID] {
			t.Fatalf("unknown parent %s", s.ParentID)
		}
		if s.End < s.Start {
			t.Fatal("inverted span")
		}
		if s.Attrs["span_kind"] == "delta_op" && s.End-s.Start != uint64(s.Attrs["ms_per_step"].(float64)*1e6) {
			t.Fatal("incorrect operation duration")
		}
	}
	for _, n := range []float64{-1, math.NaN(), math.Inf(1), 1e300} {
		if _, err := DeltaSpans(DeltaComparison{Arms: []DeltaArm{{WallMS: n}}}); err == nil {
			t.Errorf("accepted %v", n)
		}
	}
}

func TestDeltaGEMMShapeBudget(t *testing.T) {
	c := DeltaComparison{Arms: []DeltaArm{{WallMS: 1, Ops: map[string]float64{"gemm": 1}, GEMMShapes: []DeltaGEMMShape{{M: 1, N: 2, K: 3, MSPerStep: 1.1}}}}}
	if _, err := DeltaSpans(c); err == nil {
		t.Fatal("accepted shape beyond GEMM budget")
	}
	c.Arms[0].GEMMShapes[0].MSPerStep = 1
	spans, err := DeltaSpans(c)
	if err != nil {
		t.Fatal(err)
	}
	found := false
	for _, s := range spans {
		if s.Attrs["span_kind"] == "delta_gemm_shape" {
			found = true
			if s.Attrs["gemm.m"] != 1 || s.Attrs["gemm.n"] != 2 || s.Attrs["gemm.k"] != 3 {
				t.Fatalf("shape attrs: %v", s.Attrs)
			}
		}
	}
	if !found {
		t.Fatal("missing shape")
	}
}
