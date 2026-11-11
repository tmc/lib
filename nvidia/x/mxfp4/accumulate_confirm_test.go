// SPDX-License-Identifier: Apache-2.0

package mxfp4

import (
	"encoding/json"
	"math"
	"math/big"
	"os"
	"slices"
	"testing"
)

// The first round of probes (accProbes, run on sm_121a with the results in
// testdata/mma_accumulate_measured_sm121a.json) matched none of the
// preregistered hypotheses. Two models outside that set fit all of them:
//
//   - align39-rz: truncModel with a 39-bit window, a width the first
//     round did not declare.
//   - flush18-rz: an exact sum truncated to FP32, in which a product
//     whose scale pair multiplies to less than 2^-17 is dropped.
//
// The one first-round probe that told them from wider windows,
// cancel-2^-40, needed both scales at 2^-9, so it cannot tell a window
// from a scale flush. The confirmation probes below can.
// testdata/mma_accumulate_confirm.json holds both models' answers; it was
// committed before the probes ran.

// accConfirmModels are the two models the first round left.
func accConfirmModels() []struct {
	name string
	eval func(*accProbe) float32
} {
	return []struct {
		name string
		eval func(*accProbe) float32
	}{
		{"align39-rz", func(p *accProbe) float32 { return truncModel(39, big.ToZero)(p.C, p.products()) }},
		{"flush18-rz", func(p *accProbe) float32 {
			var kept []float64
			for i, v := range p.products() {
				k := p.Terms[i].K / 16
				if p.SFA[k]*p.SFB[k] >= pow2(-17) {
					kept = append(kept, v)
				}
			}
			return round32(exactSum(p.C, kept), big.ToZero)
		}},
	}
}

// accConfirmProbes put a product 2^-40 below the largest term with one
// scale above 2^-9, and a lone product with both scales at 2^-9. Big36
// is 6·6·2^8·2^8 = 1.125·2^21.
func accConfirmProbes() []accProbe {
	var ps []accProbe
	small := func(p *accProbe, blk, ea, eb int) {
		p.SFA[blk], p.SFB[blk] = pow2(ea), pow2(eb)
		p.Terms = append(p.Terms, accTerm{16 * blk, 0.5, 0.5})
	}
	ones := [4]float32{1, 1, 1, 1}
	for _, e := range [][2]int{{-9, -9}, {-8, -9}} {
		p := accProbe{SFA: ones, SFB: ones}
		small(&p, 1, e[0], e[1])
		p.Name = map[int]string{-18: "lone-2^-20", -17: "lone-2^-19"}[e[0]+e[1]]
		ps = append(ps, p)
	}
	for _, e := range [][2]int{{-8, -9}, {-8, -8}} {
		name := map[int]string{-17: "2^-19", -16: "2^-18"}[e[0]+e[1]]
		// +big36 in block 0, the small product in block 1, -big36 in block 2.
		p := accProbe{SFA: ones, SFB: ones}
		p.SFA[0], p.SFB[0], p.SFA[2], p.SFB[2] = 256, 256, 256, 256
		p.Terms = append(p.Terms, accTerm{0, 6, 6})
		small(&p, 1, e[0], e[1])
		p.Terms = append(p.Terms, accTerm{32, -6, 6})
		p.Name = "big36-cancel-" + name
		ps = append(ps, p)
		// c = big36, the small product, then -big36.
		p = accProbe{Name: "c36-cancel-" + name, C: 36 * 65536, SFA: ones, SFB: ones}
		small(&p, 1, e[0], e[1])
		p.SFA[2], p.SFB[2] = 256, 256
		p.Terms = append(p.Terms, accTerm{32, -6, 6})
		ps = append(ps, p)
	}
	return ps
}

func accConfirmPredictions() []accPrediction {
	var out []accPrediction
	for _, p := range accConfirmProbes() {
		pr := accPrediction{Probe: p.Name, Exact: exactSum(p.C, p.products()).Text('g', 20), Tree: treeModel(p.C, p), MMA: map[string]float32{}}
		for _, m := range accConfirmModels() {
			pr.MMA[m.name] = m.eval(&p)
		}
		out = append(out, pr)
	}
	return out
}

const (
	accConfirmFile  = "testdata/mma_accumulate_confirm.json"
	accMeasuredFile = "testdata/mma_accumulate_measured_sm121a.json"
)

// TestAccConfirmPredictions checks the committed confirmation predictions,
// that both models fit every first-round result, and that the
// confirmation probes tell them apart.
func TestAccConfirmPredictions(t *testing.T) {
	got := accConfirmPredictions()
	b, err := json.MarshalIndent(got, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	b = append(b, '\n')
	if *updateAccProbe {
		if err := os.WriteFile(accConfirmFile, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(accConfirmFile)
	if err != nil {
		t.Fatal(err)
	}
	if string(want) != string(b) {
		t.Fatalf("%s is stale; the predictions were preregistered, so a change needs a new commit before any run", accConfirmFile)
	}

	measured := readAccMeasured(t)
	probes := accProbes()
	if len(measured) != len(probes) {
		t.Fatalf("%s has %d results, want %d", accMeasuredFile, len(measured), len(probes))
	}
	for _, m := range accConfirmModels() {
		for _, p := range probes {
			v, ok := measured[p.Name]
			if !ok {
				t.Fatalf("%s has no result for %s", accMeasuredFile, p.Name)
			}
			if got := m.eval(&p); math.Float32bits(got) != math.Float32bits(v) {
				t.Errorf("%s: %s = %v, measured %v", m.name, p.Name, got, v)
			}
		}
	}
	if got := accMatch(measured, accPredictions()); len(got) != 0 {
		t.Errorf("first-round results match preregistered %v; want none", got)
	}

	differ := slices.ContainsFunc(got, func(p accPrediction) bool {
		return math.Float32bits(p.MMA["align39-rz"]) != math.Float32bits(p.MMA["flush18-rz"])
	})
	if !differ {
		t.Error("no confirmation probe tells align39-rz from flush18-rz")
	}
}

func readAccMeasured(t *testing.T) map[string]float32 {
	t.Helper()
	return readAccMeasuredFile(t, accMeasuredFile)
}

// readAccMeasuredFile returns the MMA result of each probe in a measured
// results file.
func readAccMeasuredFile(t *testing.T, name string) map[string]float32 {
	t.Helper()
	bs, err := os.ReadFile(name)
	if err != nil {
		t.Fatal(err)
	}
	var f struct {
		Results []struct {
			Probe string  `json:"probe"`
			MMA   float32 `json:"mma"`
		} `json:"results"`
	}
	if err := json.Unmarshal(bs, &f); err != nil {
		t.Fatal(err)
	}
	m := map[string]float32{}
	for _, r := range f.Results {
		m[r.Probe] = r.MMA
	}
	return m
}

// accConfirmMatch returns the confirmation models consistent with every
// measured result.
func accConfirmMatch(measured map[string]float32, preds []accPrediction) []string {
	var out []string
	for _, m := range accConfirmModels() {
		ok := true
		for _, p := range preds {
			if math.Float32bits(measured[p.Probe]) != math.Float32bits(p.MMA[m.name]) {
				ok = false
				break
			}
		}
		if ok {
			out = append(out, m.name)
		}
	}
	return out
}

func TestAccConfirmMatch(t *testing.T) {
	preds := accConfirmPredictions()
	for _, m := range accConfirmModels() {
		r := map[string]float32{}
		for _, p := range preds {
			r[p.Probe] = p.MMA[m.name]
		}
		if got := accConfirmMatch(r, preds); !slices.Equal(got, []string{m.name}) {
			t.Errorf("results of %s match %v, want only it", m.name, got)
		}
	}
}
