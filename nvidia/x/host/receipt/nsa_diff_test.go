package receipt

import (
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"testing"
)

// nsaParity is the tolerance spec of the NSA receipt (SLICE1 §14 with
// amendment (a)).
func nsaParity() *Parity {
	f := func(x float64) *float64 { return &x }
	return &Parity{
		Compare: Compare{Mode: ToleranceAbsRel, Formula: FormulaAllcloseRtolCand, Against: "o@bf16",
			ATol: f(0.1), RTol: f(0.1), NonfiniteCandidate: NonfiniteBad, Source: OriginAuthor},
		PerCase: []PerCase{{Cases: []string{"*/large_qkv"}, ATol: f(0.05), RTol: f(0.05), Source: OriginAuthor}},
		Masks:   []Mask{{Name: "ties", From: "topk_margin", Criterion: CriterionLT, Threshold: 1e-4, Broadcast: []string{"D"}}},
		Regions: []Region{
			{Name: "graded", Select: RegionSelect{All: true, Exclude: []string{"ties"}}, CarriesVerdict: true},
			{Name: "ties", Select: RegionSelect{Mask: "ties"}, Excluded: true, MaxFraction: f(0.002)},
			{Name: "all", Select: RegionSelect{All: true}},
			{Name: "all_fp64", Select: RegionSelect{All: true}, Against: "o"},
			{Name: "non_outlier", Select: RegionSelect{Axis: "D", ExcludeIndex: []int64{5}, Exclude: []string{"ties"}}, Against: "o"},
		},
	}
}

type nsaErr struct {
	TieRows   int `json:"_tie_rows"`
	RoundDiff int `json:"_round_diff_elems"`
	Kernels   map[string]nsaStats
}

type nsaStats struct {
	NBad   int64   `json:"n_bad"`
	TrNo   float64 `json:"tr_no"`
	TrOc   float64 `json:"tr_oc"`
	MaxAbs float64 `json:"max_abs"`
	NoMax  float64 `json:"no_max"`
	NoMean float64 `json:"no_mean"`
	NoN    int64   `json:"no_n"`
}

func readNSAErr(t *testing.T, path string, kernels []string) map[string]nsaErr {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	var raw map[string]map[string]json.RawMessage
	if err := json.Unmarshal(data, &raw); err != nil {
		t.Fatal(err)
	}
	out := make(map[string]nsaErr)
	for key, row := range raw {
		var e nsaErr
		json.Unmarshal(row["_tie_rows"], &e.TieRows)
		json.Unmarshal(row["_round_diff_elems"], &e.RoundDiff)
		e.Kernels = make(map[string]nsaStats)
		for _, k := range kernels {
			var s nsaStats
			if err := json.Unmarshal(row[k], &s); err != nil {
				t.Fatalf("%s %s: %v", key, k, err)
			}
			e.Kernels[k] = s
		}
		out[key] = e
	}
	return out
}

func readF64(t *testing.T, path string, shape []int64) decoded {
	t.Helper()
	data, err := os.ReadFile(path)
	if err != nil {
		t.Fatal(err)
	}
	n, _ := NumElements(shape)
	v, err := DecodeF64(DTypeF64, data, n)
	if err != nil {
		t.Fatalf("%s: %v", path, err)
	}
	return decoded{v: v, shape: shape}
}

// TestNSAErrDifferential recomputes the kernelcheck lane's err.json
// statistics for the 18 graded NSA cases x {neon, carbon} through the
// receipt grader. Set RECEIPT_NSA_DIFF_DIR to the directory nsa_export.py
// wrote. Maxima and counts must match err-rne.json (analyze_err with a
// single-RNE bf16 cast) exactly; the torch-ordered no_mean must lie within
// the a-priori summation bound of the exactly rounded mean.
func TestNSAErrDifferential(t *testing.T) {
	dir := os.Getenv("RECEIPT_NSA_DIFF_DIR")
	if dir == "" {
		t.Skip("RECEIPT_NSA_DIFF_DIR not set")
	}
	kernels := []string{"neon", "carbon"}
	var manifest []struct {
		Key   string  `json:"key"`
		ID    string  `json:"id"`
		Shape []int64 `json:"shape"`
		ATol  float64 `json:"atol"`
		RTol  float64 `json:"rtol"`
	}
	data, err := os.ReadFile(filepath.Join(dir, "manifest.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(data, &manifest); err != nil {
		t.Fatal(err)
	}
	if len(manifest) != 18 {
		t.Fatalf("manifest has %d cases, want 18", len(manifest))
	}
	rne := readNSAErr(t, filepath.Join(dir, "err-rne.json"), kernels)
	var legacy map[string]nsaErr
	if p := os.Getenv("RECEIPT_NSA_ERR_JSON"); p != "" {
		legacy = readNSAErr(t, p, kernels)
	}
	const u = 0x1p-53
	p := nsaParity()
	dims := []string{"B", "H", "S", "D"}
	compared := 0
	for _, m := range manifest {
		cd := filepath.Join(dir, m.Key)
		o := readF64(t, filepath.Join(cd, "o.f64"), m.Shape)
		margin := readF64(t, filepath.Join(cd, "margin.f64"), m.Shape[:3])
		g, err := newCaseGrader(p, m.ID, dims, m.Shape, map[string]decoded{"o": o, "topk_margin": margin})
		if err != nil {
			t.Fatal(err)
		}
		if g.atol != m.ATol || g.rtol != m.RTol {
			t.Errorf("%s: tolerance (%v, %v), want (%v, %v)", m.ID, g.atol, g.rtol, m.ATol, m.RTol)
		}
		want := rne[m.Key]
		if got, w := g.frac["ties"], float64(want.TieRows)/float64(m.Shape[0]*m.Shape[1]*m.Shape[2]); got != w {
			t.Errorf("%s: tie fraction %v, want %v", m.ID, got, w)
		}
		refs := newOracleRefs(map[string]decoded{"o": o, "topk_margin": margin})
		for _, k := range kernels {
			raw, err := os.ReadFile(filepath.Join(cd, k+".bf16"))
			if err != nil {
				t.Fatal(err)
			}
			c, err := decodeTensor(Tensor{Name: k, DType: DTypeBF16, Shape: m.Shape, Data: raw})
			if err != nil {
				t.Fatal(err)
			}
			cg, err := g.grade(c.v, refs)
			if err != nil {
				t.Fatal(err)
			}
			w := want.Kernels[k]
			graded, all, fp64, no := cg.metrics["graded"], cg.metrics["all"], cg.metrics["all_fp64"], cg.metrics["non_outlier"]
			check := func(field string, got, want any) {
				compared++
				if got != want {
					t.Errorf("%s %s %s: got %v, want %v", m.ID, k, field, got, want)
				}
			}
			check("max(tr_no,tr_oc)", *graded.MaxTolRatio, max(w.TrNo, w.TrOc))
			check("n_bad", all.Bad, w.NBad)
			check("max_abs", fp64.MaxAbs, w.MaxAbs)
			check("no_max", no.MaxAbs, w.NoMax)
			check("no_n", no.N, w.NoN)
			// no_mean is torch.sum()/n in an unspecified order, n the
			// divisor (kept elements). SLICE1 §5 bound (ARGUED, a hand
			// derivation): |m_torch - m| <= (n+1)·u·m·(1+2^-19) for
			// n·u <= 2^-20. The first-order (n+1)·u·m is (n-1)u·Σ|x|/n
			// plus one rounding of each division; the slack factor covers
			// the O(n·u) higher-order terms, the rounding of our own mean
			// (fsum/n, within u of the exact one) and of the bound itself.
			if float64(no.N)*u > 0x1p-20 {
				t.Fatalf("%s %s: n=%d exceeds 2^33; the mean bound does not apply", m.ID, k, no.N)
			}
			bound := float64(no.N+1) * u * no.MeanAbs * (1 + 0x1p-19)
			diff := math.Abs(no.MeanAbs - w.NoMean)
			compared++
			if diff > bound {
				t.Errorf("%s %s no_mean: got %v, torch %v, |diff| %g > bound %g", m.ID, k, no.MeanAbs, w.NoMean, diff, bound)
			}
			wantVerdict := Pass
			if max(w.TrNo, w.TrOc) > 1 {
				wantVerdict = Fail
			}
			check("verdict", cg.verdict, wantVerdict)
			t.Logf("%s %s: verdict %s ratio %.6g n_bad %d max_abs %.6g no_max %.6g no_mean %.17g (torch %.17g, %.2g of bound)",
				m.ID, k, cg.verdict, *graded.MaxTolRatio, all.Bad, fp64.MaxAbs, no.MaxAbs, no.MeanAbs, w.NoMean, diff/bound)
			if legacy != nil {
				l := legacy[m.Key].Kernels[k]
				var diffs []string
				if v := max(l.TrNo, l.TrOc); v != *graded.MaxTolRatio {
					diffs = append(diffs, fmt.Sprintf("ratio %v vs %v", v, *graded.MaxTolRatio))
				}
				if l.NBad != all.Bad {
					diffs = append(diffs, fmt.Sprintf("n_bad %v vs %v", l.NBad, all.Bad))
				}
				if diffs != nil {
					t.Logf("%s %s: legacy err.json (torch double rounding, %d elements round differently) differs: %v", m.ID, k, want.RoundDiff, diffs)
					for _, e := range doubleRoundingFlips(o.v, c.v, g.atol, g.rtol) {
						t.Logf("%s %s:   element %v: o=%.17g c=%v bf16(o) single=%v via-f32=%v", m.ID, k, unflatten(e, m.Shape), o.v[e], c.v[e], roundBinary(o.v[e], 8, 7), roundBinary(float64(float32(o.v[e])), 8, 7))
					}
				}
			}
		}
	}
	t.Logf("compared %d values", compared)
}

// doubleRoundingFlips returns the elements whose allclose_rtol_cand verdict
// differs between a single-RNE and a through-f32 bf16 rounding of o.
func doubleRoundingFlips(o, c []float64, atol, rtol float64) []int {
	var out []int
	for i := range o {
		single := roundBinary(o[i], 8, 7)
		double := roundBinary(float64(float32(o[i])), 8, 7)
		if single == double {
			continue
		}
		tol := float64(rtol*math.Abs(c[i])) + atol
		if (math.Abs(single-c[i]) > tol) != (math.Abs(double-c[i]) > tol) {
			out = append(out, i)
		}
	}
	return out
}

func unflatten(i int, shape []int64) []int64 {
	idx := make([]int64, len(shape))
	for d := len(shape) - 1; d >= 0; d-- {
		idx[d] = int64(i) % shape[d]
		i /= int(shape[d])
	}
	return idx
}
