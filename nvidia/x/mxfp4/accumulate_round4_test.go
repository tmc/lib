// SPDX-License-Identifier: Apache-2.0

package mxfp4

import (
	"encoding/json"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadtype"
)

// Rounds 1-3 used only power-of-two scales and nonnegative small terms, so
// they cannot say how a scale with a mantissa is anchored, or which way a
// negative term below the window is cut. Round 4 tests both, plus 64
// random probes with operands drawn as NVFP4 data is: every E2M1 code,
// UE4M3 scales with mantissas, and random c.
//
//   - 448-cancel: 4·4·448·448 cancels around 2^-19. Anchored by
//     ilogb(sfa)+ilogb(sfb) the large product's anchor is 20 and 2^-19 is
//     kept; anchored by ilogb(sfa·sfb) it is 21 and 2^-19 is lost.
//   - big-tinyneg: 2^20 - 2^-20. Cutting toward zero drops -2^-20 and
//     gives 2^20; cutting toward -inf gives 2^20 - 2^-19, truncated to
//     2^20 - 2^-4.
//
// testdata/mma_accumulate_round4.json holds every model's answer; it was
// committed before the probes ran.

func accRound4Models() []struct {
	name string
	eval func(*accProbe) float32
} {
	type model = struct {
		name string
		eval func(*accProbe) float32
	}
	var ms []model
	for _, norm := range []bool{false, true} {
		for _, floor := range []bool{false, true} {
			m := nvfp4MMAModel
			m.scaleNorm, m.floor = norm, floor
			name := "raw39-rz-c+4"
			if norm {
				name += "-scalenorm"
			}
			if floor {
				name += "-floor"
			}
			ms = append(ms, model{name, accParamsModel(m)})
		}
	}
	return ms
}

func accRound4Probes() []accProbe {
	ones := [4]float32{1, 1, 1, 1}
	var ps []accProbe
	for _, e := range [][2]int{{-8, -9}, {-8, -8}} {
		p := accProbe{Name: fmt.Sprintf("448-cancel-2^%d", e[0]+e[1]-2), SFA: ones, SFB: ones}
		p.SFA[0], p.SFB[0], p.SFA[2], p.SFB[2] = 448, 448, 448, 448
		p.SFA[1], p.SFB[1] = pow2(e[0]), pow2(e[1])
		p.Terms = []accTerm{{0, 4, 4}, {16, 0.5, 0.5}, {32, -4, 4}}
		ps = append(ps, p)
	}
	p := accProbe{Name: "big-tinyneg", SFA: ones, SFB: ones}
	p.SFA[0], p.SFB[0], p.SFA[1], p.SFB[1] = 256, 256, pow2(-9), pow2(-9)
	p.Terms = []accTerm{{0, 4, 4}, {16, -0.5, 0.5}}
	ps = append(ps, p)

	return append(ps, accRandomProbes(rand.New(rand.NewPCG(4, 121)), 64)...)
}

// accRandomProbes returns n probes drawn from r with operands as NVFP4
// data has them: every E2M1 code, normal UE4M3 scales from 2^-6 to 448,
// and, in every other probe, a random c.
func accRandomProbes(r *rand.Rand, n int) []accProbe {
	var ps []accProbe
	e2m1 := func() float32 { return cudadtype.E2M1frombits(uint8(r.IntN(16))) }
	scale := func() float32 {
		for {
			// UE4M3 bytes 0x08 (2^-6) to 0x7e (448): normal, finite.
			if v := cudadtype.E4M3frombits(uint8(8 + r.IntN(0x7e-8+1))); v > 0 {
				return v
			}
		}
	}
	for i := range n {
		p := accProbe{Name: fmt.Sprintf("rand-%02d", i)}
		for blk := range 4 {
			p.SFA[blk], p.SFB[blk] = scale(), scale()
		}
		for k := range 64 {
			if a, b := e2m1(), e2m1(); a != 0 && b != 0 {
				p.Terms = append(p.Terms, accTerm{k, a, b})
			}
		}
		if i%2 == 1 {
			p.C = float32(r.NormFloat64() * math.Ldexp(1, r.IntN(30)-5))
		}
		ps = append(ps, p)
	}
	return ps
}

func accRound4Predictions() []accPrediction {
	var out []accPrediction
	for _, p := range accRound4Probes() {
		pr := accPrediction{Probe: p.Name, Exact: exactSum(p.C, p.products()).Text('g', 20), Tree: treeModel(p.C, p), MMA: map[string]float32{}}
		for _, m := range accRound4Models() {
			pr.MMA[m.name] = m.eval(&p)
		}
		out = append(out, pr)
	}
	return out
}

const (
	accRound4File         = "testdata/mma_accumulate_round4.json"
	accRound4MeasuredFile = "testdata/mma_accumulate_round4_measured_sm121a.json"
)

// TestAccRound4Predictions checks the committed round-4 predictions, that
// every model fits rounds 1-3, and that round 4 tells every pair apart.
func TestAccRound4Predictions(t *testing.T) {
	got := accRound4Predictions()
	b, err := json.MarshalIndent(got, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	b = append(b, '\n')
	if *updateAccProbe {
		if err := os.WriteFile(accRound4File, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(accRound4File)
	if err != nil {
		t.Fatal(err)
	}
	if string(want) != string(b) {
		t.Fatalf("%s is stale; the predictions were preregistered, so a change needs a new commit before any run", accRound4File)
	}

	for _, r := range accRecordedRounds()[:3] { // the rounds before this one
		measured := readAccMeasuredFile(t, r.file)
		for _, m := range accRound4Models() {
			for _, p := range r.probes {
				if got := m.eval(&p); math.Float32bits(got) != math.Float32bits(measured[p.Name]) {
					t.Errorf("%s: %s = %v, measured %v", m.name, p.Name, got, measured[p.Name])
				}
			}
		}
	}

	ms := accRound4Models()
	for i, m1 := range ms {
		for _, m2 := range ms[i+1:] {
			if !slices.ContainsFunc(got, func(p accPrediction) bool {
				return math.Float32bits(p.MMA[m1.name]) != math.Float32bits(p.MMA[m2.name])
			}) {
				t.Errorf("no round-4 probe tells %s from %s", m1.name, m2.name)
			}
		}
	}
}

// accRound4Match returns the round-4 models consistent with every result.
func accRound4Match(measured map[string]float32, preds []accPrediction) []string {
	var out []string
	for _, m := range accRound4Models() {
		if !slices.ContainsFunc(preds, func(p accPrediction) bool {
			return math.Float32bits(measured[p.Probe]) != math.Float32bits(p.MMA[m.name])
		}) {
			out = append(out, m.name)
		}
	}
	return out
}

func TestAccRound4Match(t *testing.T) {
	preds := accRound4Predictions()
	for _, m := range accRound4Models() {
		r := map[string]float32{}
		for _, p := range preds {
			r[p.Probe] = p.MMA[m.name]
		}
		if got := accRound4Match(r, preds); !slices.Equal(got, []string{m.name}) {
			t.Errorf("results of %s match %v, want only it", m.name, got)
		}
	}
}
