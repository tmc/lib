// SPDX-License-Identifier: Apache-2.0

package mxfp4

import (
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"math/big"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// This file probes how NVFP4MMAInstr accumulates. Each probe is one
// output element, row 0 column 0 of one m16n8k64 MMA: an accumulator input
// c and up to 64 products a[k]·b[k]·sfa[k/16]·sfb[k/16], all exact in
// float32. The probes are chosen so that the candidate accumulation models
// (accHypotheses) give different, predictable answers: a large product plus
// many terms below its FP32 rounding unit, terms at fractions of that unit,
// and cancellations of two large products around a small one.
//
// testdata/mma_accumulate_predictions.json holds every model's answer to
// every probe. It was committed before any run on a device.

var updateAccProbe = flag.Bool("update-acc-probe", false, "rewrite testdata/mma_accumulate_predictions.json")

// accTerm is one product a·b at index k of the 64-element K step.
type accTerm struct {
	K    int
	A, B float32 // E2M1 values
}

// accProbe is one output element: c plus the sum over terms of
// a·b·SFA[k/16]·SFB[k/16].
type accProbe struct {
	Name     string
	C        float32
	SFA, SFB [4]float32 // per 16-element block; powers of two, E4M3-exact
	Terms    []accTerm
}

// products returns the exact products in k order.
func (p accProbe) products() []float64 {
	var out []float64
	for _, t := range p.Terms {
		out = append(out, float64(t.A)*float64(t.B)*float64(p.SFA[t.K/16])*float64(p.SFB[t.K/16]))
	}
	return out
}

func pow2(e int) float32 { return float32(math.Ldexp(1, e)) }

// accProbes returns the probes. Big is 4·4·2^8·2^8 = 2^20, whose FP32
// rounding unit (ulp) is 2^-3.
func accProbes() []accProbe {
	big := func() accProbe {
		return accProbe{SFA: [4]float32{256, 1, 1, 1}, SFB: [4]float32{256, 1, 1, 1}, Terms: []accTerm{{0, 4, 4}}}
	}
	var ps []accProbe
	add := func(name string, p accProbe) {
		p.Name = name
		ps = append(ps, p)
	}
	add("big", big())

	// One product of 0.75 ulp: nearest rounds up, toward zero does not.
	p := big()
	p.SFA[1] = pow2(-4)
	p.Terms = append(p.Terms, accTerm{16, 1.5, 1})
	add("big+0.75ulp", p)
	p = big()
	p.Terms[0].A = -4
	p.SFA[1] = pow2(-4)
	p.Terms = append(p.Terms, accTerm{16, -1.5, 1})
	add("-big-0.75ulp", p)

	// Exactly half an ulp, and one and a half: ties to even.
	p = big()
	p.SFA[1] = pow2(-4)
	p.Terms = append(p.Terms, accTerm{16, 1, 1})
	add("big+0.5ulp", p)
	p = big()
	p.SFA[1] = pow2(-4)
	p.Terms = append(p.Terms, accTerm{16, 3, 1})
	add("big+1.5ulp", p)

	// 48 products of 2^(20-j) each in blocks 1..3: a product below the
	// alignment window vanishes; their exact sum is 1.5·2^(25-j).
	for j := 22; j <= 34; j++ {
		p := big()
		e := 22 - j // 0.5·0.5·2^ea·2^eb = 2^(20-j) with ea+eb = 22-j
		for blk := 1; blk < 4; blk++ {
			p.SFA[blk], p.SFB[blk] = pow2(e/2), pow2(e-e/2)
			for k := 16 * blk; k < 16*(blk+1); k++ {
				p.Terms = append(p.Terms, accTerm{k, 0.5, 0.5})
			}
		}
		add(fmt.Sprintf("big+48x2^-%d", j), p)
	}

	// A carry out of the top bit: 2^20 + 2^20 + 0.375 = 2^21 + 1.5 ulp of
	// 2^21, a tie that only a final rounding to nearest resolves upward.
	p = big()
	p.SFA[1] = pow2(-2)
	p.Terms = append(p.Terms, accTerm{1, 4, 4}, accTerm{16, 1.5, 1})
	slices.SortFunc(p.Terms, func(a, b accTerm) int { return a.K - b.K })
	add("2big+0.375", p)

	// Cancellation: +2^20, a small product 2^(20-j), then -2^20 (or the
	// small one last). The exact sum is the small product; an alignment
	// window of w bits keeps it only if j <= w. Scales go subnormal
	// (2^-7..2^-9) for the deepest j.
	for j := 23; j <= 40; j++ {
		for _, last := range []bool{false, true} {
			if last && j%4 != 0 {
				continue
			}
			p := big()
			e := 22 - j
			sk, nk := 16, 32
			if last {
				sk, nk = 48, 16
			}
			p.SFA[sk/16], p.SFB[sk/16] = pow2(e/2), pow2(e-e/2)
			p.SFA[nk/16], p.SFB[nk/16] = 256, 256
			p.Terms = append(p.Terms, accTerm{sk, 0.5, 0.5}, accTerm{nk, -4, 4})
			slices.SortFunc(p.Terms, func(a, b accTerm) int { return a.K - b.K })
			where := "mid"
			if last {
				where = "last"
			}
			add(fmt.Sprintf("cancel-2^-%d-%s", j, where), p)
		}
	}

	// The accumulator input: c = 2^20 plus 48 products of 2^-5 (0.25 ulp),
	// and c small with two cancelling products.
	p = accProbe{C: pow2(20), SFA: [4]float32{1, pow2(-3), pow2(-3), pow2(-3)}, SFB: [4]float32{1, 1, 1, 1}}
	for k := 16; k < 64; k++ {
		p.Terms = append(p.Terms, accTerm{k, 0.5, 0.5})
	}
	add("c=big+48x0.25ulp", p)
	p = accProbe{C: pow2(20), SFA: [4]float32{pow2(-4), 1, 1, 1}, SFB: [4]float32{1, 1, 1, 1}, Terms: []accTerm{{0, 1.5, 1}}}
	add("c=big+0.75ulp", p)
	p = accProbe{C: pow2(-14), SFA: [4]float32{256, 256, 1, 1}, SFB: [4]float32{256, 256, 1, 1}, Terms: []accTerm{{0, 4, 4}, {16, -4, 4}}}
	add("c=2^-14,big-big", p)
	return ps
}

// An accModel computes a probe's FP32 result under one hypothesis.
type accModel struct {
	Name string
	Eval func(c float32, prods []float64) float32
}

// blockModel sums each 16-element block's products exactly, as a block
// whose operands share one scale pair can, then adds the four block sums
// to c in order in FP32 with mode, or (cLast) adds the four in FP32 from
// zero and c last.
func blockModel(mode big.RoundingMode, cLast bool) func(*accProbe) float32 {
	return func(p *accProbe) float32 {
		var blocks [4]float64
		prods := p.products()
		for i, t := range p.Terms {
			blocks[t.K/16] += prods[i] // exact: few significant bits
		}
		add := func(a float32, b float64) float32 {
			s := new(big.Float).SetPrec(1000).SetFloat64(float64(a))
			s.Add(s, new(big.Float).SetFloat64(b))
			return round32(s, mode)
		}
		acc := p.C
		if cLast {
			acc = 0
		}
		for _, b := range blocks {
			acc = add(acc, b)
		}
		if cLast {
			acc = add(acc, float64(p.C))
		}
		return acc
	}
}

// round rounds an exact value to float32 with mode.
func round32(x *big.Float, mode big.RoundingMode) float32 {
	f, _ := new(big.Float).SetMode(mode).SetPrec(24).Set(x).Float32()
	return f
}

func exactSum(c float32, prods []float64) *big.Float {
	s := new(big.Float).SetPrec(1000).SetFloat64(float64(c))
	for _, p := range prods {
		s.Add(s, new(big.Float).SetPrec(1000).SetFloat64(p))
	}
	return s
}

// truncModel aligns c and every product to the largest exponent among
// them, drops the bits more than w places below that exponent's leading
// bit (toward zero), sums the rest exactly, and rounds the sum to float32
// with final: the model Fasi et al. (2021) report for earlier tensor cores.
func truncModel(w int, final big.RoundingMode) func(float32, []float64) float32 {
	return func(c float32, prods []float64) float32 {
		terms := append([]float64{float64(c)}, prods...)
		emax := math.MinInt
		for _, v := range terms {
			if v != 0 {
				emax = max(emax, math.Ilogb(v))
			}
		}
		if emax == math.MinInt {
			return 0
		}
		unit := math.Ldexp(1, emax-w)
		s := new(big.Float).SetPrec(1000)
		for _, v := range terms {
			s.Add(s, new(big.Float).SetPrec(1000).SetFloat64(math.Trunc(v/unit)*unit))
		}
		return round32(s, final)
	}
}

// accHypotheses are the candidate models for the MMA's accumulation.
func accHypotheses() []accModel {
	seq := func(rz bool) func(float32, []float64) float32 {
		return func(c float32, prods []float64) float32 {
			acc := c
			for _, p := range prods {
				s := new(big.Float).SetPrec(1000).SetFloat64(float64(acc))
				s.Add(s, new(big.Float).SetFloat64(p))
				mode := big.ToNearestEven
				if rz {
					mode = big.ToZero
				}
				acc = round32(s, mode)
			}
			return acc
		}
	}
	ms := []accModel{
		{"seq-f32-rn", seq(false)}, // FP32 adds in k order from c, as cudahostemu models it
		{"seq-f32-rz", seq(true)},
		{"exact-rn", func(c float32, p []float64) float32 { return round32(exactSum(c, p), big.ToNearestEven) }},
		{"exact-rz", func(c float32, p []float64) float32 { return round32(exactSum(c, p), big.ToZero) }},
	}
	for w := 23; w <= 38; w++ {
		ms = append(ms, accModel{fmt.Sprintf("align%d-rz", w), truncModel(w, big.ToZero)})
		ms = append(ms, accModel{fmt.Sprintf("align%d-rn", w), truncModel(w, big.ToNearestEven)})
	}
	return ms
}

// accBlockHypotheses are models that need the probe's blocks.
func accBlockHypotheses() []struct {
	name string
	eval func(*accProbe) float32
} {
	return []struct {
		name string
		eval func(*accProbe) float32
	}{
		{"block-f32-rn", blockModel(big.ToNearestEven, false)},
		{"block-f32-rz", blockModel(big.ToZero, false)},
		{"block-f32-rn-clast", blockModel(big.ToNearestEven, true)},
		{"block-f32-rz-clast", blockModel(big.ToZero, true)},
	}
}

// accNames returns every hypothesis name.
func accNames() []string {
	var names []string
	for _, h := range accHypotheses() {
		names = append(names, h.Name)
	}
	for _, h := range accBlockHypotheses() {
		names = append(names, h.name)
	}
	return names
}

// treeModel is Qwen35GEMV's plain FP32 path for K = 64 (qwen35_decode.cu
// Qwen35GEMV, K/8 = 8 chunks): lane l < 8 adds products 8l..8l+7 in order
// from 0, lanes 8..31 hold 0, then a butterfly over xor offsets 16..1. The
// products are exact, so FMA and a separate multiply agree. c is added
// last.
func treeModel(c float32, p accProbe) float32 {
	var prod [64]float32
	for _, t := range p.Terms {
		prod[t.K] = float32(float64(t.A) * float64(t.B) * float64(p.SFA[t.K/16]) * float64(p.SFB[t.K/16]))
	}
	var v [32]float32
	for l := range 8 {
		for k := 8 * l; k < 8*l+8; k++ {
			v[l] += prod[k]
		}
	}
	for o := 16; o > 0; o >>= 1 {
		var n [32]float32
		for l := range v {
			n[l] = v[l] + v[l^o]
		}
		v = n
	}
	return v[0] + c
}

type accPrediction struct {
	Probe string             `json:"probe"`
	Exact string             `json:"exact"`
	Tree  float32            `json:"tree_f32_rn"`
	MMA   map[string]float32 `json:"mma"`
}

func accPredictions() []accPrediction {
	var out []accPrediction
	for _, p := range accProbes() {
		pr := accPrediction{Probe: p.Name, Exact: exactSum(p.C, p.products()).Text('g', 20), Tree: treeModel(p.C, p), MMA: map[string]float32{}}
		for _, m := range accHypotheses() {
			pr.MMA[m.Name] = m.Eval(p.C, p.products())
		}
		for _, m := range accBlockHypotheses() {
			pr.MMA[m.name] = m.eval(&p)
		}
		out = append(out, pr)
	}
	return out
}

const accPredictionsFile = "testdata/mma_accumulate_predictions.json"

// TestAccProbePredictions checks the committed predictions against the
// models and requires the probes to tell every pair of hypotheses apart,
// except pairs listed in accIndistinct.
func TestAccProbePredictions(t *testing.T) {
	got := accPredictions()
	b, err := json.MarshalIndent(got, "", "  ")
	if err != nil {
		t.Fatal(err)
	}
	b = append(b, '\n')
	if *updateAccProbe {
		if err := os.MkdirAll(filepath.Dir(accPredictionsFile), 0o755); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(accPredictionsFile, b, 0o644); err != nil {
			t.Fatal(err)
		}
	}
	want, err := os.ReadFile(accPredictionsFile)
	if err != nil {
		t.Fatal(err)
	}
	if string(want) != string(b) {
		t.Fatalf("%s is stale; the predictions were preregistered, so a change needs a new commit before any run", accPredictionsFile)
	}

	hs := accNames()
	for i, h1 := range hs {
		for _, h2 := range hs[i+1:] {
			same := true
			for _, p := range got {
				if math.Float32bits(p.MMA[h1]) != math.Float32bits(p.MMA[h2]) {
					same = false
					break
				}
			}
			if same {
				t.Errorf("no probe tells %s from %s", h1, h2)
			}
		}
	}
	// The plain FP32 path must differ from the exact sum somewhere, or the
	// tree probe cannot show that it rounds.
	if !slices.ContainsFunc(got, func(p accPrediction) bool { return p.Tree != p.MMA["exact-rn"] }) {
		t.Error("no probe separates the FP32 warp tree from the exact sum")
	}
}

// accMatch returns the hypotheses consistent with every measured result.
func accMatch(measured map[string]float32, preds []accPrediction) []string {
	var out []string
	for _, h := range accNames() {
		ok := true
		for _, p := range preds {
			if math.Float32bits(measured[p.Probe]) != math.Float32bits(p.MMA[h]) {
				ok = false
				break
			}
		}
		if ok {
			out = append(out, h)
		}
	}
	return out
}

func TestAccMatch(t *testing.T) {
	preds := accPredictions()
	for _, h := range []string{"seq-f32-rn", "exact-rz", "align25-rz", "block-f32-rz"} {
		m := map[string]float32{}
		for _, p := range preds {
			m[p.Probe] = p.MMA[h]
		}
		if got := accMatch(m, preds); !slices.Equal(got, []string{h}) {
			t.Errorf("results of %s match %v, want only it", h, got)
		}
	}
	m := map[string]float32{}
	if got := accMatch(m, preds); len(got) != 0 {
		t.Errorf("all-zero results match %v", got)
	}
}

// nvfp4MMAAccumulation names the model of NVFP4MMAInstr's accumulation
// measured on sm_121a by three rounds of probes: products aligned by their
// unnormalised exponents and c by its exponent plus 4, bits more than 39
// places below the largest truncated, the rest summed exactly and
// truncated to FP32 (accRound3Models). Every native probe test requires
// it to reproduce each probe bit for bit.
const nvfp4MMAAccumulation = "raw39-rz-c+4"

// accDeclared returns NVFP4MMAAccumulate, the implementation of the model
// nvfp4MMAAccumulation names, after checking that the name is one of the
// round-3 models.
func accDeclared(t *testing.T) func(*accProbe) float32 {
	t.Helper()
	if !slices.ContainsFunc(accRound3Models(), func(m struct {
		name string
		eval func(*accProbe) float32
	}) bool {
		return m.name == nvfp4MMAAccumulation
	}) {
		t.Fatalf("no model named %q", nvfp4MMAAccumulation)
	}
	return func(p *accProbe) float32 {
		a, b := p.operands()
		return NVFP4MMAAccumulate(p.C, &a, &b, &p.SFA, &p.SFB)
	}
}

// TestAccDeclaredFitsMeasured checks the declared model against every
// recorded device result.
func TestAccDeclaredFitsMeasured(t *testing.T) {
	m := accDeclared(t)
	for _, r := range accRecordedRounds() {
		measured := readAccMeasuredFile(t, r.file)
		if len(measured) != len(r.probes) {
			t.Fatalf("%s has %d results, want %d", r.file, len(measured), len(r.probes))
		}
		for _, p := range r.probes {
			v, ok := measured[p.Name]
			if !ok {
				t.Fatalf("%s has no result for %s", r.file, p.Name)
			}
			if got := m(&p); math.Float32bits(got) != math.Float32bits(v) {
				t.Errorf("%s: %s = %v, measured %v", nvfp4MMAAccumulation, p.Name, got, v)
			}
		}
	}
}

// accRecordedRounds are the probe rounds whose device results are in
// testdata.
func accRecordedRounds() []struct {
	file   string
	probes []accProbe
} {
	return []struct {
		file   string
		probes []accProbe
	}{
		{accMeasuredFile, accProbes()},
		{accConfirmMeasuredFile, accConfirmProbes()},
		{accRound3MeasuredFile, accRound3Probes()},
		{accRound4MeasuredFile, accRound4Probes()},
	}
}

// checkAccDeclared fails t unless the declared model reproduces every
// device result.
func checkAccDeclared(t *testing.T, probes []accProbe, mma []float32) {
	t.Helper()
	m := accDeclared(t)
	for i, p := range probes {
		if want := m(&p); math.Float32bits(mma[i]) != math.Float32bits(want) {
			t.Errorf("%s: mma = %v, %s predicts %v", p.Name, mma[i], nvfp4MMAAccumulation, want)
		}
	}
}
