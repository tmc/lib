package receipt

import (
	"math"
	"strings"
	"testing"
)

func f64p(x float64) *float64 { return &x }

// gradeVec grades candidate c against oracle output o (both f64, shape
// [len]) under p, with no masks.
func gradeVec(t *testing.T, p *Parity, id string, c, o []float64, margin []float64) caseGrade {
	t.Helper()
	shape := []int64{int64(len(c))}
	primary := map[string]decoded{"o": {v: o, shape: shape}}
	if margin != nil {
		primary["topk_margin"] = decoded{v: margin, shape: shape}
	}
	g, err := newCaseGrader(p, id, []string{"N"}, shape, primary)
	if err != nil {
		t.Fatal(err)
	}
	cg, err := g.grade(c, newOracleRefs(primary))
	if err != nil {
		t.Fatal(err)
	}
	return cg
}

func simpleParity(formula string, atol, rtol float64) *Parity {
	return &Parity{
		Compare: Compare{Mode: ToleranceAbsRel, Formula: formula, Against: "o", ATol: f64p(atol), RTol: f64p(rtol),
			NonfiniteCandidate: NonfiniteBad, Source: OriginAuthor},
		Regions: []Region{{Name: "all", Select: RegionSelect{All: true}, CarriesVerdict: true}},
	}
}

func TestFsum(t *testing.T) {
	tests := []struct {
		in   []float64
		want float64
	}{
		{nil, 0},
		{[]float64{1e100, 1, -1e100}, 1},
		{[]float64{0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1}, 1},
		{[]float64{1, 0x1p-53, 0x1p-53}, 1 + 0x1p-52},
		{[]float64{1, 1e-16, 1e-16, 1e-16}, 1.0000000000000002},
		// halfway correction: 1 + 2^-53 + tiny rounds up
		{[]float64{1, 0x1p-53, 0x1p-120}, 1 + 0x1p-52},
		{[]float64{1, 0x1p-53, -0x1p-120}, 1},
	}
	for _, tt := range tests {
		var s fsum
		for _, x := range tt.in {
			s.add(x)
		}
		if got := s.sum(); got != tt.want {
			t.Errorf("fsum(%v) = %v, want %v", tt.in, got, tt.want)
		}
	}
}

// TestMeanAbsExactlyRounded is mutant M17: a naive left-to-right sum gives
// 1 for {1, 2^-53, 2^-53}; the exactly rounded sum is 1 + 2^-52.
func TestMeanAbsExactlyRounded(t *testing.T) {
	c := []float64{-1, -0x1p-53, -0x1p-53}
	o := []float64{0, 0, 0}
	cg := gradeVec(t, simpleParity(FormulaAllcloseRtolCand, 10, 0), "x", c, o, nil)
	want := (1 + 0x1p-52) / 3
	naive := 0.0
	for _, x := range c {
		naive += math.Abs(x)
	}
	naive /= 3
	if want == naive {
		t.Fatal("vector does not separate naive and exact sums")
	}
	if got := cg.metrics["all"].MeanAbs; got != want {
		t.Errorf("mean_abs = %v, want %v (naive sum gives %v)", got, want, naive)
	}
}

// TestToleranceUnfused finds a vector on which float64(rtol*|c|)+atol and a
// fused multiply-add disagree on the bad predicate, and checks the grader
// uses the unfused form.
func TestToleranceUnfused(t *testing.T) {
	const atol, rtol = 0.1, 0.1
	for i := range 1 << 20 {
		c := 1 + float64(i)*0x1p-20
		unfused := float64(rtol*c) + atol
		fused := math.FMA(rtol, c, atol)
		if unfused == fused {
			continue
		}
		d := max(unfused, fused)
		r := c + d
		if r-c != d {
			continue
		}
		cg := gradeVec(t, simpleParity(FormulaAllcloseRtolCand, atol, rtol), "x", []float64{c}, []float64{r}, nil)
		wantBad := int64(0)
		if d > unfused {
			wantBad = 1
		}
		if got := cg.metrics["all"].Bad; got != wantBad {
			t.Fatalf("c=%v r=%v: bad=%d, want %d (unfused tol %v, fused %v)", c, r, got, wantBad, unfused, fused)
		}
		return
	}
	t.Fatal("no vector separates fused and unfused tolerance")
}

func TestFormulaOrientation(t *testing.T) {
	// |r-c| = 1, atol 0, rtol 0.5: scaled by |c| = 2 passes (tol 1),
	// scaled by |r| = 1 fails (tol 0.5).
	c, o := []float64{2}, []float64{1}
	if cg := gradeVec(t, simpleParity(FormulaAllcloseRtolCand, 0, 0.5), "x", c, o, nil); cg.verdict != Pass {
		t.Errorf("allclose_rtol_cand_v1: %s, want PASS", cg.verdict)
	}
	if cg := gradeVec(t, simpleParity(FormulaAllcloseRtolRef, 0, 0.5), "x", c, o, nil); cg.verdict != Fail {
		t.Errorf("allclose_rtol_ref_v1: %s, want FAIL", cg.verdict)
	}
}

func TestNonfiniteCandidateIsBad(t *testing.T) {
	c := []float64{math.NaN(), math.Inf(1), 1}
	o := []float64{1, 1, 1}
	cg := gradeVec(t, simpleParity(FormulaAllcloseRtolCand, 100, 100), "x", c, o, nil)
	m := cg.metrics["all"]
	if m.Bad != 2 || m.Nonfinite != 2 || cg.verdict != Fail || m.MaxAbs != 0 || m.N != 3 {
		t.Errorf("got %+v verdict %s, want bad=2 nonfinite=2 FAIL", m, cg.verdict)
	}
}

func TestExactAndBitExact(t *testing.T) {
	p := simpleParity(FormulaBitExact, 0, 0)
	p.Compare.Mode = ToleranceBitExact
	p.Compare.ATol, p.Compare.RTol = nil, nil
	cg := gradeVec(t, p, "x", []float64{1, 2}, []float64{1, 2}, nil)
	if !cg.exact || cg.verdict != Pass || cg.metrics["all"].MaxTolRatio != nil {
		t.Errorf("identical: exact=%v verdict=%s", cg.exact, cg.verdict)
	}
	cg = gradeVec(t, p, "x", []float64{1, math.Copysign(0, -1)}, []float64{1, 0}, nil)
	if cg.exact || cg.verdict != Fail {
		t.Errorf("-0 vs +0: exact=%v verdict=%s, want not exact, FAIL", cg.exact, cg.verdict)
	}
	cg = gradeVec(t, simpleParity(FormulaAllcloseRtolCand, 1, 0), "x", []float64{1.5}, []float64{1}, nil)
	if cg.exact || cg.verdict != Pass {
		t.Errorf("within tolerance: exact=%v verdict=%s, want not exact, PASS", cg.exact, cg.verdict)
	}
}

func tieParity() *Parity {
	p := simpleParity(FormulaAllcloseRtolCand, 0.1, 0)
	p.Masks = []Mask{{Name: "ties", From: "topk_margin", Criterion: CriterionLT, Threshold: 1e-4}}
	p.Regions = []Region{
		{Name: "graded", Select: RegionSelect{All: true, Exclude: []string{"ties"}}, CarriesVerdict: true},
		{Name: "ties", Select: RegionSelect{Mask: "ties"}, Excluded: true, MaxFraction: f64p(0.5)},
		{Name: "all", Select: RegionSelect{All: true}},
	}
	return p
}

func TestTieMask(t *testing.T) {
	p := tieParity()
	// element 1 is a tie and bad; +Inf and the threshold itself are not ties.
	margin := []float64{math.Inf(1), 0.5e-4, 1e-4, 1}
	c := []float64{0, 5, 0, 0}
	o := []float64{0, 0, 0, 0}
	shape := []int64{4}
	g, err := newCaseGrader(p, "x", []string{"N"}, shape, map[string]decoded{"o": {o, shape}, "topk_margin": {margin, shape}})
	if err != nil {
		t.Fatal(err)
	}
	if g.frac["ties"] != 0.25 {
		t.Errorf("tie fraction %v, want 0.25", g.frac["ties"])
	}
	cg, err := g.grade(c, newOracleRefs(map[string]decoded{"o": {o, shape}}))
	if err != nil {
		t.Fatal(err)
	}
	if cg.verdict != Pass || cg.metrics["graded"].N != 3 || cg.metrics["all"].Bad != 1 {
		t.Errorf("verdict %s graded %+v all %+v", cg.verdict, cg.metrics["graded"], cg.metrics["all"])
	}
}

// TestNaNMarginIsError is mutant M19 (amendment d): a NaN tie margin is an
// error naming the case and element, never silently not-a-tie.
func TestNaNMarginIsError(t *testing.T) {
	shape := []int64{3}
	_, err := newCaseGrader(tieParity(), "s0/nominal", []string{"N"}, shape, map[string]decoded{
		"o": {[]float64{0, 0, 0}, shape}, "topk_margin": {[]float64{1, math.NaN(), 1}, shape}})
	if err == nil || !strings.Contains(err.Error(), "s0/nominal") || !strings.Contains(err.Error(), "element 1") {
		t.Errorf("err = %v, want an error naming s0/nominal and element 1", err)
	}
}

func TestBroadcastMaskAndAxis(t *testing.T) {
	// shape [2 rows, 3 channels]; margin per row; row 1 is a tie.
	p := tieParity()
	p.Masks[0].Broadcast = []string{"D"}
	p.Regions = append(p.Regions, Region{Name: "non_outlier", Select: RegionSelect{Axis: "D", ExcludeIndex: []int64{1}, Exclude: []string{"ties"}}, Against: "o"})
	shape := []int64{2, 3}
	o := []float64{0, 0, 0, 0, 0, 0}
	margin := []float64{1, 0}
	g, err := newCaseGrader(p, "x", []string{"S", "D"}, shape, map[string]decoded{"o": {o, shape}, "topk_margin": {margin, []int64{2}}})
	if err != nil {
		t.Fatal(err)
	}
	c := []float64{1, 7, 3, 9, 9, 9}
	cg, err := g.grade(c, newOracleRefs(map[string]decoded{"o": {o, shape}}))
	if err != nil {
		t.Fatal(err)
	}
	no := cg.metrics["non_outlier"]
	if no.N != 2 || no.MaxAbs != 3 || no.MeanAbs != 2 {
		t.Errorf("non_outlier %+v, want n=2 max=3 mean=2", no)
	}
	if g.frac["ties"] != 0.5 {
		t.Errorf("tie fraction %v, want 0.5", g.frac["ties"])
	}
	if _, err := newCaseGrader(p, "x", []string{"S", "D"}, shape, map[string]decoded{"o": {o, shape}, "topk_margin": {margin[:1], []int64{1}}}); err == nil {
		t.Error("wrong margin shape: no error")
	}
}

func TestPerCaseOverrides(t *testing.T) {
	p := nsaParity()
	p.PerCase = append(p.PerCase, PerCase{Cases: []string{"*/vout_scale_*"}, CarriesVerdict: []string{"non_outlier"}, Source: OriginChecker})
	if a, r := p.tolerance("s3/large_qkv"); a != 0.05 || r != 0.05 {
		t.Errorf("large_qkv tolerance (%v, %v)", a, r)
	}
	if a, r := p.tolerance("s3/nominal"); a != 0.1 || r != 0.1 {
		t.Errorf("nominal tolerance (%v, %v)", a, r)
	}
	if got := p.carriesVerdict("s1/vout_scale_128"); len(got) != 1 || got[0] != "non_outlier" {
		t.Errorf("vout_scale carries %v", got)
	}
	if got := p.carriesVerdict("s1/nominal"); len(got) != 1 || got[0] != "graded" {
		t.Errorf("nominal carries %v", got)
	}
}
