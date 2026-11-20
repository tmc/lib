// SPDX-License-Identifier: Apache-2.0

package sample_test

import (
	"fmt"
	"math"
	"slices"
	"testing"

	nnsample "github.com/tmc/lib/nvidia/x/nn/sample"
)

// The frequency tests draw n tokens from SampleSeededCPU over distinct
// (seed, step) keys and compare the counts with exact probabilities
// computed here, independently of the package: a float64 softmax of v/T
// over the support, each filter applied to the whole distribution and ties
// at a boundary kept.
//
// The statistic is Pearson's chi-square over the support, rejected at
// alpha = 1e-4. At n = 200000 a token of probability p has standard error
// sqrt(p(1-p)/n): 8.9e-4 at p = 0.2, so the test resolves a probability
// error of about 4 standard errors, 3.5e-3 absolute (about 1.8% relative
// at p = 0.2). Tokens outside the support must have zero count.
const (
	freqN     = 200000
	freqAlpha = 1e-4
)

// freqLogits is the known vocabulary: ties at 2 (a top-k boundary for
// k = 2) and at -1.
var freqLogits = []float32{3, 2, 2, 1, 0.5, 0, -1, -1}

// exactProbs returns the probabilities SampleRows is specified to draw
// with: the softmax of v/T over the tokens that pass top-k (fewer than k
// tokens of larger value), top-p (larger-valued tokens hold at most top_p
// of the probability) and min-p (probability at least min_p times the
// largest), each over the whole distribution.
func exactProbs(v []float32, t float64, topK int, topP, minP float64) []float64 {
	vmax := math.Inf(-1)
	for _, x := range v {
		vmax = max(vmax, float64(x))
	}
	q := make([]float64, len(v))
	var z float64
	for i, x := range v {
		q[i] = math.Exp((float64(x) - vmax) / t)
		z += q[i]
	}
	keep := make([]bool, len(v))
	var kept float64
	for i, x := range v {
		larger, above := 0, 0.0
		for j, y := range v {
			if y > x {
				larger++
				above += q[j]
			}
		}
		ok := true
		if topK > 0 && topK < len(v) && larger >= topK {
			ok = false
		}
		if topP > 0 && topP < 1 && above > topP*z {
			ok = false
		}
		if minP > 0 && q[i] < minP {
			ok = false
		}
		keep[i] = ok
		if ok {
			kept += q[i]
		}
	}
	p := make([]float64, len(v))
	for i := range p {
		if keep[i] {
			p[i] = q[i] / kept
		}
	}
	return p
}

// chiSquareCrit is the upper alpha quantile of chi-square with df degrees
// of freedom, by the Wilson-Hilferty approximation (within about 1% of the
// exact quantile for df >= 1 at alpha = 1e-4).
func chiSquareCrit(df int, alpha float64) float64 {
	z := math.Sqrt2 * math.Erfinv(1-2*alpha)
	k := float64(df)
	c := 1 - 2/(9*k) + z*math.Sqrt(2/(9*k))
	return k * c * c * c
}

// freqChiSquare returns Pearson's statistic of counts against probabilities
// want over n draws, its degrees of freedom (cells with want > 0, minus
// one), and the number of draws that landed in cells with want == 0.
func freqChiSquare(counts []int, want []float64, n int) (stat float64, df, outside int) {
	for i, c := range counts {
		if want[i] == 0 {
			outside += c
			continue
		}
		e := want[i] * float64(n)
		stat += (float64(c) - e) * (float64(c) - e) / e
		df++
	}
	return stat, df - 1, outside
}

type freqCase struct {
	name string
	t    float32
	topK int
	topP float32
	minP float32
}

var freqCases = []freqCase{
	{"t0.5", 0.5, 0, 0, 0},
	{"t1", 1, 0, 0, 0},
	{"t2", 2, 0, 0, 0},
	{"topk2-tie", 1, 2, 0, 0},    // keeps 3 and both 2s
	{"topk4", 1.5, 4, 0, 0},      // keeps 3, 2, 2, 1
	{"topp0.9", 1, 0, 0.9, 0},    // larger mass at 1: 0.851; at 0.5: 0.917
	{"minp0.1", 1, 0, 0, 0.1},    // exp(v-3) >= 0.1: v >= 0.70
	{"all", 0.8, 6, 0.95, 0.01},  // all three filters at once
	{"topp0.6-t2", 2, 0, 0.6, 0}, // larger mass at 1: 0.613 at T=2
}

// draw returns the counts of n tokens drawn with c at keys (seed, step0+i).
func draw(t *testing.T, c freqCase, seed uint64, n int) []int {
	t.Helper()
	counts := make([]int, len(freqLogits))
	p := nnsample.SequenceSampleParams{SeqSeed: seed, Temperature: c.t, TopK: c.topK, TopP: c.topP, MinP: c.minP}
	for i := range n {
		p.StepOffset = uint64(i)
		tok, _, err := nnsample.SampleSeededCPU(freqLogits, p)
		if err != nil {
			t.Fatal(err)
		}
		counts[tok]++
	}
	return counts
}

func TestSampleFreq(t *testing.T) {
	for i, c := range freqCases {
		t.Run(c.name, func(t *testing.T) {
			want := exactProbs(freqLogits, float64(c.t), c.topK, float64(c.topP), float64(c.minP))
			counts := draw(t, c, 0x5eed0000+uint64(i), freqN)
			stat, df, outside := freqChiSquare(counts, want, freqN)
			crit := chiSquareCrit(df, freqAlpha)
			t.Logf("n=%d df=%d chi2=%.2f crit(1e-4)=%.2f support=%v counts=%v", freqN, df, stat, crit, support(want), counts)
			if outside > 0 {
				t.Errorf("%d draws outside the support %v", outside, support(want))
			}
			if stat > crit {
				t.Errorf("chi2 %.2f > %.2f: frequencies %v do not match %v", stat, crit, counts, want)
			}
		})
	}
}

func support(p []float64) []int {
	var s []int
	for i, x := range p {
		if x > 0 {
			s = append(s, i)
		}
	}
	return s
}

// TestSampleFreqPower checks that the frequency test rejects wrong
// expected distributions at freqN: a temperature 10% off, and a top-k
// support with the boundary tie dropped.
func TestSampleFreqPower(t *testing.T) {
	tests := []struct {
		name  string
		c     freqCase
		wrong []float64
	}{
		{"t1.1-for-t1", freqCases[1], exactProbs(freqLogits, 1.1, 0, 0, 0)},
		{"tie-dropped", freqCases[3], func() []float64 {
			// top-k 2 by sort order: tokens 0 and 1 only.
			p := exactProbs(freqLogits, 1, 0, 0, 0)
			z := p[0] + p[1]
			w := make([]float64, len(p))
			w[0], w[1] = p[0]/z, p[1]/z
			return w
		}()},
	}
	for i, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			counts := draw(t, tt.c, 0xbad00000+uint64(i), freqN)
			stat, df, outside := freqChiSquare(counts, tt.wrong, freqN)
			crit := chiSquareCrit(df, freqAlpha)
			t.Logf("n=%d df=%d chi2=%.2f crit=%.2f outside=%d", freqN, df, stat, crit, outside)
			if stat <= crit && outside == 0 {
				t.Errorf("wrong distribution %v accepted: chi2 %.2f <= %.2f", tt.wrong, stat, crit)
			}
		})
	}
}

// jointCounts draws m consecutive tokens per tuple, tuple i at steps
// stepOf(i, j), j < m, and counts each tuple as a base-vocab number.
func jointCounts(t *testing.T, c freqCase, seed uint64, n, m int, stepOf func(i, j int) uint64) []int {
	t.Helper()
	v := len(freqLogits)
	counts := make([]int, int(math.Pow(float64(v), float64(m))))
	p := nnsample.SequenceSampleParams{SeqSeed: seed, Temperature: c.t, TopK: c.topK, TopP: c.topP, MinP: c.minP}
	for i := range n {
		cell := 0
		for j := range m {
			p.StepOffset = stepOf(i, j)
			tok, _, err := nnsample.SampleSeededCPU(freqLogits, p)
			if err != nil {
				t.Fatal(err)
			}
			cell = cell*v + int(tok)
		}
		counts[cell]++
	}
	return counts
}

// jointWant is the product distribution of m independent draws from p.
func jointWant(p []float64, m int) []float64 {
	out := slices.Clone(p)
	for range m - 1 {
		next := make([]float64, 0, len(out)*len(p))
		for _, a := range out {
			for _, b := range p {
				next = append(next, a*b)
			}
		}
		out = next
	}
	return out
}

// TestSampleFreqJoint checks that consecutive steps of one seed draw
// independently: the joint frequencies of 2 and 3 consecutive tokens
// match the product of the exact marginals. The support has 4 tokens
// (top-k 4), so 16 and 64 cells; the smallest expected cell count is
// about n * 0.072^3 = 75 for triples at n = 200000.
func TestSampleFreqJoint(t *testing.T) {
	c := freqCase{"topk4-t1", 1, 4, 0, 0}
	marg := exactProbs(freqLogits, 1, 4, 0, 0)
	for _, m := range []int{2, 3} {
		t.Run(fmt.Sprintf("tuples%d", m), func(t *testing.T) {
			counts := jointCounts(t, c, 0x10141, freqN/m, m, func(i, j int) uint64 { return uint64(m*i + j) })
			stat, df, outside := freqChiSquare(counts, jointWant(marg, m), freqN/m)
			crit := chiSquareCrit(df, freqAlpha)
			t.Logf("n=%d tuples df=%d chi2=%.2f crit=%.2f", freqN/m, df, stat, crit)
			if outside > 0 {
				t.Errorf("%d tuples outside the support", outside)
			}
			if stat > crit {
				t.Errorf("joint chi2 %.2f > %.2f: consecutive draws are not independent", stat, crit)
			}
		})
	}
	// Power: a reused step (both draws keyed by one counter) makes the
	// pair perfectly correlated, and the joint test must reject it.
	t.Run("reused-step", func(t *testing.T) {
		counts := jointCounts(t, c, 0x10142, freqN/2, 2, func(i, j int) uint64 { return uint64(i) })
		stat, df, _ := freqChiSquare(counts, jointWant(marg, 2), freqN/2)
		crit := chiSquareCrit(df, freqAlpha)
		t.Logf("reused step: df=%d chi2=%.2f crit=%.2f", df, stat, crit)
		if stat <= crit {
			t.Errorf("correlated draws accepted: chi2 %.2f <= %.2f", stat, crit)
		}
	})
	// Power: a counter that ignores the low bit of the step gives steps
	// 2i and 2i+1 the same draw, so each pair is correlated.
	t.Run("low-bit-dropped", func(t *testing.T) {
		counts := jointCounts(t, c, 0x10143, freqN/2, 2, func(i, j int) uint64 { return uint64(2*i+j) &^ 1 })
		stat, df, _ := freqChiSquare(counts, jointWant(marg, 2), freqN/2)
		crit := chiSquareCrit(df, freqAlpha)
		t.Logf("low step bit dropped: df=%d chi2=%.2f crit=%.2f", df, stat, crit)
		if stat <= crit {
			t.Errorf("correlated draws accepted: chi2 %.2f <= %.2f", stat, crit)
		}
	})
}
