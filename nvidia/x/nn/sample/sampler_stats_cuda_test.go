package sample_test

import (
	"math"
	"math/rand/v2"
	"testing"

	nnsample "github.com/tmc/lib/nvidia/x/nn/sample"
)

// TestSampleRowsStats checks the support SampleRows reports in its stats
// buffer against LogProbsCPU's: the same largest value, filter threshold
// and kept count. A logprob recorded from the device's logits is scored
// over the support LogProbsCPU computes, so the two must agree for the
// recorded value to be the distribution the token was drawn from.
func TestSampleRowsStats(t *testing.T) {
	g := newGPUSampler(t)
	const vocab = 9000 // three blocks per row
	rng := rand.New(rand.NewPCG(41, 42))
	params := append([]nnsample.SampleRowParams{{}}, gpuParamSets...)
	for r := range params {
		params[r].Seed = rng.Uint64()
		params[r].Step = uint64(r)
	}
	logits := make([]float32, len(params)*vocab)
	for i := range logits {
		logits[i] = float32(rng.NormFloat64() * 3)
	}
	b := g.alloc(len(params), vocab, false)
	tokens := g.run(b, logits, nil, nil, params, nil)
	words := make([]uint32, len(params)*nnsample.SampleStatWords)
	if err := g.dev.WithContext(func() error { return b.stats.CopyToHost(words) }); err != nil {
		t.Fatal(err)
	}
	for r, p := range params {
		st := nnsample.DecodeSampleStats(words[r*nnsample.SampleStatWords:])
		if p.Temperature == 0 {
			if st.Written {
				t.Errorf("row %d: greedy row written: %+v", r, st)
			}
			continue
		}
		row := logits[r*vocab : (r+1)*vocab]
		want, err := nnsample.LogProbsCPU(row, nnsample.SequenceSampleParams{Temperature: p.Temperature, TopK: int(p.TopK), TopP: p.TopP, MinP: p.MinP})
		if err != nil {
			t.Fatal(err)
		}
		if !st.Written || st.KeptArgmax || st.VMax != want.VMax || st.Kept != want.Kept || st.Threshold != want.Threshold {
			t.Errorf("row %d %+v: device %+v, LogProbsCPU threshold %v kept %d vmax %v", r, p, st, want.Threshold, want.Kept, want.VMax)
		}
		if lp, _ := want.LogProb(tokens[r], nnsample.LogProbProcessed); math.IsInf(lp, -1) {
			t.Errorf("row %d: drawn token %d is outside LogProbsCPU's support", r, tokens[r])
		}
	}
}
