// SPDX-License-Identifier: Apache-2.0

package mxfp4

import (
	"encoding/json"
	"fmt"
	"math"
	"math/big"
	"os"
	"slices"
	"testing"
)

// The confirmation round (testdata/mma_accumulate_confirm_measured_sm121a.json)
// matched neither align39-rz nor flush18-rz. A lone product with both
// scales at 2^-9 survives, so scales are not flushed. 6·6·2^16 = 1.125·2^21
// keeps a product 2^-19 that 4·4·2^16 = 2^20 drops at 2^-20: the window is
// measured from the product's unnormalised exponent
// ilogb(a)+ilogb(b)+log2(sfa)+log2(sfb), which is 20 for both. With c as
// the large term the same product is lost, so c sits higher in the window
// than its own exponent.
//
// rawModel(39, dc) fits all 51 results of both rounds for every dc in
// 1..14. The round-3 probes below pin dc: c = 1.125·2^21, a product
// 2^-s, then -6·6·2^16, for s = 4..17. Under rawModel(39, dc) the small
// product survives only if -s >= 21+dc-39. testdata/mma_accumulate_round3.json
// holds every model's answer; it was committed before the probes ran.

// rawModel aligns every product by its unnormalised exponent and c by
// ilogb(c)+dc, truncates bits more than w places below the largest of
// these, sums the rest exactly, and rounds the sum to FP32 with mode.
func rawModel(w, dc int, mode big.RoundingMode) func(*accProbe) float32 {
	return func(p *accProbe) float32 {
		anchor := math.MinInt
		var vs []float64
		if p.C != 0 {
			anchor = math.Ilogb(float64(p.C)) + dc
			vs = append(vs, float64(p.C))
		}
		prods := p.products()
		for i, t := range p.Terms {
			k := t.K / 16
			e := math.Ilogb(float64(t.A)) + math.Ilogb(float64(t.B)) + math.Ilogb(float64(p.SFA[k])) + math.Ilogb(float64(p.SFB[k]))
			anchor = max(anchor, e)
			vs = append(vs, prods[i])
		}
		if anchor == math.MinInt {
			return 0
		}
		unit := math.Ldexp(1, anchor-w)
		s := new(big.Float).SetPrec(1000)
		for _, v := range vs {
			s.Add(s, new(big.Float).SetPrec(1000).SetFloat64(math.Trunc(v/unit)*unit))
		}
		return round32(s, mode)
	}
}

// accRound3Models are rawModel(39, dc) for the dc the first two rounds
// left open.
func accRound3Models() []struct {
	name string
	eval func(*accProbe) float32
} {
	var ms []struct {
		name string
		eval func(*accProbe) float32
	}
	for dc := 1; dc <= 14; dc++ {
		ms = append(ms, struct {
			name string
			eval func(*accProbe) float32
		}{fmt.Sprintf("raw39-rz-c%+d", dc), rawModel(39, dc, big.ToZero)})
	}
	return ms
}

func accRound3Probes() []accProbe {
	var ps []accProbe
	ones := [4]float32{1, 1, 1, 1}
	for s := 4; s <= 17; s++ {
		// 0.5·0.5·2^ea·2^eb = 2^-s with ea+eb = 2-s.
		e := 2 - s
		p := accProbe{Name: fmt.Sprintf("c36-cancel-2^-%d", s), C: 36 * 65536, SFA: ones, SFB: ones}
		p.SFA[1], p.SFB[1] = pow2(e/2), pow2(e-e/2)
		p.SFA[2], p.SFB[2] = 256, 256
		p.Terms = append(p.Terms, accTerm{16, 0.5, 0.5}, accTerm{32, -6, 6})
		ps = append(ps, p)
	}
	return ps
}

func accRound3Predictions() []accPrediction {
	var out []accPrediction
	for _, p := range accRound3Probes() {
		pr := accPrediction{Probe: p.Name, Exact: exactSum(p.C, p.products()).Text('g', 20), Tree: treeModel(p.C, p), MMA: map[string]float32{}}
		for _, m := range accRound3Models() {
			pr.MMA[m.name] = m.eval(&p)
		}
		out = append(out, pr)
	}
	return out
}

const (
	accRound3File          = "testdata/mma_accumulate_round3.json"
	accConfirmMeasuredFile = "testdata/mma_accumulate_confirm_measured_sm121a.json"
	accRound3MeasuredFile  = "testdata/mma_accumulate_round3_measured_sm121a.json"
)

// TestAccRound3Predictions checks the committed round-3 predictions, that
// every model fits both earlier rounds, and that the round-3 probes tell
// every pair of models apart.
func TestAccRound3Predictions(t *testing.T) {
	got := accRound3Predictions()
	b, err := json.MarshalIndent(got, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	b = append(b, '\n')
	if *updateAccProbe {
		if err := os.WriteFile(accRound3File, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(accRound3File)
	if err != nil {
		t.Fatal(err)
	}
	if string(want) != string(b) {
		t.Fatalf("%s is stale; the predictions were preregistered, so a change needs a new commit before any run", accRound3File)
	}

	measured := readAccMeasuredFile(t, accMeasuredFile)
	confirm := readAccMeasuredFile(t, accConfirmMeasuredFile)
	probes := append(accProbes(), accConfirmProbes()...)
	if len(measured)+len(confirm) != len(probes) {
		t.Fatalf("%d results, want %d", len(measured)+len(confirm), len(probes))
	}
	for k, v := range confirm {
		measured[k] = v
	}
	for _, m := range accRound3Models() {
		for _, p := range probes {
			v, ok := measured[p.Name]
			if !ok {
				t.Fatalf("no result for %s", p.Name)
			}
			if got := m.eval(&p); math.Float32bits(got) != math.Float32bits(v) {
				t.Errorf("%s: %s = %v, measured %v", m.name, p.Name, got, v)
			}
		}
	}
	if got := accConfirmMatch(confirm, accConfirmPredictions()); len(got) != 0 {
		t.Errorf("confirmation results match %v; want none", got)
	}

	ms := accRound3Models()
	for i, m1 := range ms {
		for _, m2 := range ms[i+1:] {
			if !slices.ContainsFunc(got, func(p accPrediction) bool {
				return math.Float32bits(p.MMA[m1.name]) != math.Float32bits(p.MMA[m2.name])
			}) {
				t.Errorf("no round-3 probe tells %s from %s", m1.name, m2.name)
			}
		}
	}
}

// accRound3Match returns the round-3 models consistent with every result.
func accRound3Match(measured map[string]float32, preds []accPrediction) []string {
	var out []string
	for _, m := range accRound3Models() {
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

func TestAccRound3Match(t *testing.T) {
	preds := accRound3Predictions()
	for _, m := range accRound3Models() {
		r := map[string]float32{}
		for _, p := range preds {
			r[p.Probe] = p.MMA[m.name]
		}
		if got := accRound3Match(r, preds); !slices.Equal(got, []string{m.name}) {
			t.Errorf("results of %s match %v, want only it", m.name, got)
		}
	}
}
