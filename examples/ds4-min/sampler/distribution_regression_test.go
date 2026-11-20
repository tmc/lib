package sampler

import (
	"math"
	"sort"
	"testing"
)

// analyticalDistribution computes the exact float64 target sampling
// distribution independently of Sampler.Sample and Sampler.Probabilities so
// frequency regression tests have an independent mathematical oracle.
func analyticalDistribution(logits []float32, p Params) []float64 {
	n := len(logits)
	out := make([]float64, n)
	if p.Temperature <= 0 {
		out[Argmax(logits)] = 1
		return out
	}
	topP := float64(p.TopP)
	if topP <= 0 || topP > 1 {
		topP = 1
	}
	minP := float64(p.MinP)
	if minP < 0 {
		minP = 0
	}
	type item struct {
		id    int
		logit float64
		raw   float64
	}
	items := make([]item, n)
	maxLogit := math.Inf(-1)
	for i, v := range logits {
		fv := float64(v)
		items[i] = item{id: i, logit: fv}
		if fv > maxLogit {
			maxLogit = fv
		}
	}
	sort.Slice(items, func(i, j int) bool {
		if items[i].logit != items[j].logit {
			return items[i].logit > items[j].logit
		}
		return items[i].id < items[j].id
	})
	if p.TopK > 0 && p.TopK < len(items) {
		items = items[:p.TopK]
	}
	temp := float64(p.Temperature)
	var sum float64
	for i := range items {
		items[i].raw = math.Exp((items[i].logit - maxLogit) / temp)
		sum += items[i].raw
	}
	topProb := items[0].raw / sum
	var keptSum float64
	end := len(items)
	for i := range items {
		prob := items[i].raw / sum
		if i > 0 && prob < topProb*minP {
			end = i
			break
		}
		keptSum += items[i].raw
		if topP < 1 && keptSum/sum >= topP {
			end = i + 1
			break
		}
	}
	for i := 0; i < end; i++ {
		out[items[i].id] = items[i].raw / keptSum
	}
	return out
}

func samplerChiSquaredCrit9999(df int) float64 {
	switch df {
	case 1:
		return 15.14
	case 2:
		return 18.42
	case 3:
		return 21.11
	case 4:
		return 23.51
	case 5:
		return 25.74
	default:
		k := float64(df)
		c := 1 - 2/(9*k) + 3.719*math.Sqrt(2/(9*k))
		return k * c * c * c
	}
}

func evalSamplerFreq(counts []int, want []float64, draws int) (chi2, tv, maxSE, crit float64, df int, zeroOK bool) {
	zeroOK = true
	support := 0
	n := float64(draws)
	for i, p := range want {
		obs := float64(counts[i])
		tv += 0.5 * math.Abs(obs/n-p)
		if p == 0 {
			if counts[i] != 0 {
				zeroOK = false
			}
			continue
		}
		support++
		exp := n * p
		diff := obs - exp
		chi2 += diff * diff / exp
		if se := math.Sqrt(p * (1 - p) / n); se > maxSE {
			maxSE = se
		}
	}
	df = max(support-1, 1)
	crit = samplerChiSquaredCrit9999(df)
	return
}

// TestSamplerDistributionChiSquaredAndTV implements Row 22 for the sampler
// package: deterministic fixed-seed chi-squared and TV frequency regression
// across temperature, top-k, top-p, and min-p regimes on a small known
// vocabulary, with explicit sample error stated.
func TestSamplerDistributionChiSquaredAndTV(t *testing.T) {
	logits := []float32{2.2, 1.7, 1.2, 0.5, -0.3, -1.4}
	const (
		draws   = 100000
		tvLimit = 0.006
	)

	cases := []struct {
		name   string
		params Params
		seed   uint64
	}{
		{"temp_0.6", Params{Temperature: 0.6, TopP: 1}, 2201},
		{"temp_1.0", Params{Temperature: 1.0, TopP: 1}, 2202},
		{"temp_1.6", Params{Temperature: 1.6, TopP: 1}, 2203},
		{"topk_3", Params{Temperature: 1.0, TopK: 3, TopP: 1}, 2204},
		{"topp_0.75", Params{Temperature: 1.0, TopP: 0.75}, 2205},
		{"minp_0.15_full", Params{Temperature: 1.0, TopP: 1, MinP: 0.15}, 2206},
		{"minp_0.15_ranked", Params{Temperature: 1.0, TopP: 0.99, MinP: 0.15}, 2207},
		{"combined_T_topk_topp_minp", Params{Temperature: 0.9, TopK: 4, TopP: 0.90, MinP: 0.10}, 2208},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			want := analyticalDistribution(logits, tc.params)
			s := New(len(logits))

			// Cross-check Sampler.Probabilities against the independent float64 oracle.
			gotProb, err := s.Probabilities(logits, tc.params)
			if err != nil {
				t.Fatal(err)
			}
			for i, w := range want {
				if math.Abs(float64(gotProb[i])-w) > 1e-5 {
					t.Fatalf("Probabilities[%d]=%g want=%g", i, gotProb[i], w)
				}
			}

			counts := make([]int, len(logits))
			rng := RNG{State: tc.seed}
			for i := 0; i < draws; i++ {
				id := s.Sample(logits, tc.params, &rng)
				if id < 0 || id >= len(logits) {
					t.Fatalf("invalid sampled token %d", id)
				}
				counts[id]++
			}
			chi2, tv, maxSE, crit, df, zeroOK := evalSamplerFreq(counts, want, draws)
			if !zeroOK {
				t.Fatalf("truncated token received non-zero count: counts=%v want=%v", counts, want)
			}
			if chi2 >= crit || tv >= tvLimit {
				t.Fatalf("distribution failed: chi2=%.2f (crit %.2f, df=%d) tv=%.4f (limit %.4f) maxSE=%.4f counts=%v want=%v",
					chi2, crit, df, tv, tvLimit, maxSE, counts, want)
			}
			t.Logf("%s: draws=%d df=%d chi2=%.2f/%.2f tv=%.4f maxSE=%.4f",
				tc.name, draws, df, chi2, crit, tv, maxSE)
		})
	}
}

// TestSamplerDistributionGateDetectionPower verifies that small planted
// sampling bugs (temperature drift, dropped TopK, dropped TopP) are caught by
// the chi-squared / TV regression gate.
func TestSamplerDistributionGateDetectionPower(t *testing.T) {
	logits := []float32{2.2, 1.7, 1.2, 0.5, -0.3, -1.4}
	const (
		draws   = 100000
		tvLimit = 0.006
	)

	mutants := []struct {
		name      string
		wantP     Params
		buggyP    Params
		seed      uint64
		wantZeroV bool // true if buggyP emits truncated tokens
	}{
		{
			name:   "small_temperature_drift_1.08_vs_1.0",
			wantP:  Params{Temperature: 1.0, TopP: 1},
			buggyP: Params{Temperature: 1.08, TopP: 1},
			seed:   2301,
		},
		{
			name:      "dropped_topk",
			wantP:     Params{Temperature: 1.0, TopK: 3, TopP: 1},
			buggyP:    Params{Temperature: 1.0, TopP: 1},
			seed:      2302,
			wantZeroV: true,
		},
		{
			name:      "dropped_topp",
			wantP:     Params{Temperature: 1.0, TopP: 0.75},
			buggyP:    Params{Temperature: 1.0, TopP: 1},
			seed:      2303,
			wantZeroV: true,
		},
	}

	for _, tc := range mutants {
		t.Run(tc.name, func(t *testing.T) {
			want := analyticalDistribution(logits, tc.wantP)
			s := New(len(logits))
			counts := make([]int, len(logits))
			rng := RNG{State: tc.seed}
			for i := 0; i < draws; i++ {
				counts[s.Sample(logits, tc.buggyP, &rng)]++
			}
			chi2, tv, _, crit, _, zeroOK := evalSamplerFreq(counts, want, draws)
			rejected := !zeroOK || chi2 >= crit || tv >= tvLimit
			if !rejected {
				t.Fatalf("mutant %s was not caught: chi2=%.2f (crit %.2f) tv=%.4f zeroOK=%v",
					tc.name, chi2, crit, tv, zeroOK)
			}
			if tc.wantZeroV && zeroOK {
				t.Fatalf("mutant %s unexpectedly respected zero support", tc.name)
			}
			t.Logf("mutant %s caught: chi2=%.1f (crit %.2f) tv=%.4f zeroOK=%v",
				tc.name, chi2, crit, tv, zeroOK)
		})
	}
}
