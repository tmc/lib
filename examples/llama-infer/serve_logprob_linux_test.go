//go:build linux && !tpu

package main

import (
	"context"
	"math"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/nn/logprob"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
)

// TestServeLogprobs runs a four-row bf16 serve step with -serve-logprobs
// on and checks the recorded rows: each holds the token the step drew,
// its log-probability equals the one LogProbsCPU gives the step's own
// logits bit for bit, the sampler's reported support equals LogProbsCPU's,
// and recording changes no token. The row-misalignment mutant must fail
// the bit comparison.
func TestServeLogprobs(t *testing.T) {
	dev, tracker, weights, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()
	t.Setenv("LLAMA_SERVE_DTYPE", "bf16")
	ctx := context.Background()
	rows := []serveRow{{token: 1, slot: 0}, {token: 2, slot: 1}, {token: 3, slot: 2, pos: 0, prompt: true}, {token: 4, slot: 3}}
	outputs := []int{0, 1, 2, 3}
	params := []cudasample.SampleRowParams{
		{},
		{Seed: 1, Step: 1, Temperature: 0.8, TopK: 20},
		{Seed: 2, Step: 2, Temperature: 1.2, TopP: 0.9},
		{Seed: 3, Step: 3, Temperature: 0.7, TopK: 50, TopP: 0.95, MinP: 0.02},
	}

	plain, err := newTestServeStep(t, dev, tracker, weights, cfg, 4)
	if err != nil {
		t.Fatal(err)
	}
	want, err := plain.runSampled(ctx, rows, outputs, params, nil)
	plain.close()
	if err != nil {
		t.Fatal(err)
	}

	for _, mode := range []logprob.Mode{"raw", "processed"} {
		t.Run(string(mode), func(t *testing.T) {
			old := *serveLogprobMode
			*serveLogprobMode = string(mode)
			defer func() { *serveLogprobMode = old }()
			step, err := newTestServeStep(t, dev, tracker, weights, cfg, 4)
			if err != nil {
				t.Fatal(err)
			}
			defer step.close()
			// A no-op in bf16; it keeps the logits read below scaled if
			// the dtype changes (see TestLogitReadsAreScaled).
			if err := step.setScaleLogits(true); err != nil {
				t.Fatal(err)
			}
			check := func(mutant bool) (bitDiffs, flagged int) {
				mutantLogprobRow = mutant
				defer func() { mutantLogprobRow = false }()
				got, err := step.runSampled(ctx, rows, outputs, params, nil)
				if err != nil {
					t.Fatal(err)
				}
				if !slices.Equal(got, want) {
					t.Fatalf("tokens with logprobs on %v, off %v", got, want)
				}
				vocab := cfg.VocabSize
				logits := make([]float32, 4*vocab)
				if err := step.dev.WithContext(func() error { return step.logits.Slice(0, 4*vocab).CopyToHost(logits) }); err != nil {
					t.Fatal(err)
				}
				recs := step.logprobs.last
				if len(recs) != len(outputs) {
					t.Fatalf("%d rows recorded, want %d", len(recs), len(outputs))
				}
				for i, rec := range recs {
					p := params[i]
					r, err := cudasample.LogProbsCPU(logits[i*vocab:(i+1)*vocab], cudasample.SequenceSampleParams{Temperature: p.Temperature, TopK: int(p.TopK), TopP: p.TopP, MinP: p.MinP})
					if err != nil {
						t.Fatal(err)
					}
					lp, err := r.LogProb(got[i], cudasample.LogProbMode(mode))
					if err != nil {
						t.Fatal(err)
					}
					if rec.Position.Token != got[i] || rec.Pos != rows[i].pos+1 || rec.Slot != rows[i].slot {
						t.Errorf("row %d: recorded %+v for token %d at slot %d pos %d", i, rec, got[i], rows[i].slot, rows[i].pos+1)
					}
					if math.IsInf(lp, -1) {
						t.Errorf("row %d: drawn token %d is outside the %s support", i, got[i], mode)
					}
					if uint64(rec.Position.Bits) != math.Float64bits(lp) {
						bitDiffs++
						if !mutant {
							t.Errorf("row %d: recorded logprob %v, LogProbsCPU of the step's logits %v", i, rec.Position.LogProb, lp)
						}
					}
					if p.Temperature > 0 && rec.DeviceKept != r.Kept {
						t.Errorf("row %d: device support %d, LogProbsCPU %d", i, rec.DeviceKept, r.Kept)
					}
					// The recorder compares the device's support with the
					// row it scored; misaligned, they differ unless the two
					// rows' supports happen to be the same size.
					if slices.Contains(rec.Position.Flags, "support-mismatch") {
						flagged++
						if !mutant {
							t.Errorf("row %d: flagged support-mismatch", i)
						}
					}
				}
				return bitDiffs, flagged
			}
			if n, _ := check(false); n != 0 {
				t.Fatalf("%d rows differ without the mutant", n)
			}
			if n, f := check(true); n == 0 {
				t.Error("row-misalignment mutant survives")
			} else {
				t.Logf("row-misalignment mutant: %d of 3 shifted rows differ; %d flagged support-mismatch", n, f)
			}
		})
	}
}

// TestServeLogprobsRefuseFP8 checks that a step that cannot record
// logprobs refuses every step, not just the first: fp8 serving keeps
// unscaled logits.
func TestServeLogprobsRefuseFP8(t *testing.T) {
	dev, tracker, weights, cfg, cleanup := loadOrBuildServeTestModel(t)
	defer cleanup()
	t.Setenv("LLAMA_SERVE_DTYPE", "fp8")
	old := *serveLogprobMode
	*serveLogprobMode = "raw"
	defer func() { *serveLogprobMode = old }()
	step, err := newTestServeStep(t, dev, tracker, weights, cfg, 1)
	if err != nil {
		t.Fatal(err)
	}
	defer step.close()
	for i := range 2 {
		if _, err := step.run(context.Background(), []serveRow{{token: 1}}, []int{0}); err == nil {
			t.Fatalf("step %d: fp8 step with -serve-logprobs ran", i)
		}
	}
	if step.logprobs != nil {
		t.Error("fp8 step has a logprob recorder")
	}
}

// TestServeGraphLayoutLogprobs checks that logprobs off leaves a step's
// capture key what it was before logprobs existed, and that logprobs on
// selects a different graph set.
func TestServeGraphLayoutLogprobs(t *testing.T) {
	l := testServeLayout()
	s := &serveStep{serveShared: serveShared{kvLayout: l.kv}}
	sh := serveShapeForCounts(3, 3, 3, true)
	off := s.captureKey(sh)
	if want := (serveLayout{kv: l.kv, weights: serveWeightsBF16}).captureKey(sh); off != want {
		t.Fatalf("logprobs off: key %+v, want %+v", off, want)
	}
	s.logprobs = &serveLogprobs{}
	if on := s.captureKey(sh); on == off {
		t.Fatalf("logprobs on shares the off key %+v", off)
	}
}
