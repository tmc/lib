// SPDX-License-Identifier: Apache-2.0

package sample

import (
	"math"
	"math/rand/v2"
	"testing"
)

func randomLogits(rng *rand.Rand, n int) []float32 {
	l := make([]float32, n)
	for i := range l {
		l[i] = float32(rng.NormFloat64() * 3)
	}
	return l
}

func TestLogProbsCPUNormalized(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	tests := []struct {
		name   string
		params SequenceSampleParams
	}{
		{"greedy", SequenceSampleParams{}},
		{"t1", SequenceSampleParams{Temperature: 1}},
		{"t0.7-topk", SequenceSampleParams{Temperature: 0.7, TopK: 7}},
		{"t1.3-topp", SequenceSampleParams{Temperature: 1.3, TopP: 0.8}},
		{"t0.5-minp", SequenceSampleParams{Temperature: 0.5, MinP: 0.05}},
		{"all", SequenceSampleParams{Temperature: 0.9, TopK: 20, TopP: 0.9, MinP: 0.01}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			logits := randomLogits(rng, 300)
			logits[17] = float32(math.NaN())
			logits[18] = float32(math.Inf(-1))
			r, err := LogProbsCPU(logits, tt.params)
			if err != nil {
				t.Fatal(err)
			}
			for _, mode := range []LogProbMode{LogProbRaw, LogProbProcessed} {
				var sum float64
				for i := range logits {
					lp, err := r.LogProb(int32(i), mode)
					if err != nil {
						t.Fatal(err)
					}
					sum += math.Exp(lp)
				}
				if math.Abs(sum-1) > 1e-12 {
					t.Errorf("%s: probabilities sum to %v, want 1", mode, sum)
				}
			}
			for _, i := range []int32{17, 18} {
				if lp, _ := r.LogProb(i, LogProbRaw); !math.IsInf(lp, -1) {
					t.Errorf("raw logprob of excluded token %d = %v, want -Inf", i, lp)
				}
			}
		})
	}
}

// TestLogProbsCPUMatchesSampler checks that the processed distribution is
// the one SampleSeededCPU draws from: the same support, the same
// probabilities to float32 precision, and every drawn token inside it.
func TestLogProbsCPUMatchesSampler(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	for trial := range 200 {
		logits := randomLogits(rng, 64+rng.IntN(200))
		// Plant ties so the boundary tie rule is exercised.
		for range 10 {
			logits[rng.IntN(len(logits))] = logits[rng.IntN(len(logits))]
		}
		p := SequenceSampleParams{
			SeqSeed:     rng.Uint64(),
			StepOffset:  uint64(trial),
			Temperature: 0.2 + 1.6*rng.Float32(),
			TopK:        rng.IntN(40),
			TopP:        []float32{0, 0.5, 0.9, 1}[rng.IntN(4)],
			MinP:        []float32{0, 0.02, 0.2}[rng.IntN(3)],
		}
		tok, probs, err := SampleSeededCPU(logits, p)
		if err != nil {
			t.Fatal(err)
		}
		r, err := LogProbsCPU(logits, p)
		if err != nil {
			t.Fatal(err)
		}
		kept := 0
		for i, want := range probs {
			lp, err := r.LogProb(int32(i), LogProbProcessed)
			if err != nil {
				t.Fatal(err)
			}
			got := math.Exp(lp)
			if (want > 0) != (got > 0) {
				t.Fatalf("trial %d token %d: sampler prob %v, logprob support %v", trial, i, want, got)
			}
			if want > 0 {
				kept++
			}
			if math.Abs(got-float64(want)) > 1e-6*max(1, float64(want)) {
				t.Fatalf("trial %d token %d: prob %v, sampler %v", trial, i, got, want)
			}
		}
		if kept != r.Kept {
			t.Fatalf("trial %d: Kept %d, sampler support %d", trial, r.Kept, kept)
		}
		if lp, _ := r.LogProb(tok, LogProbProcessed); math.IsInf(lp, -1) {
			t.Fatalf("trial %d: drawn token %d is outside the processed support", trial, tok)
		}
	}
}

// TestLogProbModesDiffer checks that raw and processed differ whenever
// T != 1 or a filter is on, so a raw/processed swap is visible. At T = 1
// with no filter they must agree exactly.
func TestLogProbModesDiffer(t *testing.T) {
	logits := randomLogits(rand.New(rand.NewPCG(5, 6)), 100)
	same, err := LogProbsCPU(logits, SequenceSampleParams{Temperature: 1})
	if err != nil {
		t.Fatal(err)
	}
	diff, err := LogProbsCPU(logits, SequenceSampleParams{Temperature: 0.7, TopK: 10})
	if err != nil {
		t.Fatal(err)
	}
	tok := int32(same.argmax)
	raw, _ := same.LogProb(tok, LogProbRaw)
	proc, _ := same.LogProb(tok, LogProbProcessed)
	if raw != proc {
		t.Errorf("T=1, no filter: raw %v != processed %v", raw, proc)
	}
	raw, _ = diff.LogProb(tok, LogProbRaw)
	proc, _ = diff.LogProb(tok, LogProbProcessed)
	if raw == proc {
		t.Errorf("T=0.7, top_k 10: raw == processed == %v", raw)
	}
}

func TestLogProbsCPUGreedy(t *testing.T) {
	logits := []float32{1, 3, 3, -2}
	r, err := LogProbsCPU(logits, SequenceSampleParams{})
	if err != nil {
		t.Fatal(err)
	}
	if lp, _ := r.LogProb(1, LogProbProcessed); lp != 0 {
		t.Errorf("greedy processed logprob of first argmax = %v, want 0", lp)
	}
	if lp, _ := r.LogProb(2, LogProbProcessed); !math.IsInf(lp, -1) {
		t.Errorf("greedy processed logprob of tied second argmax = %v, want -Inf", lp)
	}
	want := 3 - (3 + math.Log(math.Exp(-2)+2+math.Exp(-5)))
	if lp, _ := r.LogProb(1, LogProbRaw); math.Abs(lp-want) > 1e-15 {
		t.Errorf("greedy raw logprob = %v, want %v", lp, want)
	}
	if _, err := LogProbsCPU([]float32{1, float32(math.Inf(1))}, SequenceSampleParams{}); err == nil {
		t.Error("+Inf logit: no error")
	}
}
