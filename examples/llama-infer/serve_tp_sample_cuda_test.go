//go:build linux && !tpu

package main

import (
	"context"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/examples/internal/servesettings"
	"github.com/tmc/lib/nvidia/x/cuda"
	cudasample "github.com/tmc/lib/nvidia/x/nn/sample"
)

// requireTwoGPUs skips t unless at least two CUDA devices are visible.
// With one, newServeTPStep runs both ranks on it, and tpSampleRanks
// rejects that.
func requireTwoGPUs(t *testing.T) {
	t.Helper()
	count, err := cuda.DeviceCount()
	if err != nil {
		t.Fatalf("cuda.DeviceCount: %v", err)
	}
	if count < 2 {
		t.Skipf("native TP=2 sampling needs two GPUs; %d visible", count)
	}
}

func tpSampleRanks(t *testing.T, tp *serveTPStep) {
	t.Helper()
	a, err := tp.ranks[0].dev.Raw().Uuid()
	if err != nil {
		t.Fatal(err)
	}
	b, err := tp.ranks[1].dev.Raw().Uuid()
	if err != nil {
		t.Fatal(err)
	}
	if a == b {
		t.Fatal("native sampling gate requires two distinct GPU UUIDs")
	}
	t.Logf("rank0 ordinal=%d uuid=%x; rank1 ordinal=%d uuid=%x", tp.ranks[0].dev.Ordinal(), a.Bytes, tp.ranks[1].dev.Ordinal(), b.Bytes)
}

func tpSampleSnapshot(t *testing.T) *servesettings.Snapshot {
	t.Helper()
	manager, err := servesettings.New(servesettings.Options{Bootstrap: map[string]any{"serve.weight_dtype": "bf16", "serve.cublaslt_autotune": false, "serve.untiled_prefill_attn": true}})
	if err != nil {
		t.Fatal(err)
	}
	return manager.Snapshot()
}

func tpSampleReadLogits(t *testing.T, s *serveStep, n int) []float32 {
	t.Helper()
	if err := s.setScaleLogits(true); err != nil {
		t.Fatal(err)
	}
	out := make([]float32, n*s.cfg.VocabSize)
	if err := s.dev.WithContext(func() error { return s.logits.Slice(0, len(out)).CopyToHost(out) }); err != nil {
		t.Fatal(err)
	}
	for _, x := range out {
		if math.IsNaN(float64(x)) || math.IsInf(float64(x), 0) {
			t.Fatal("nonfinite TP sampling logit")
		}
	}
	return out
}

func tpSampleOracle(t *testing.T, logits []float32, p cudasample.SampleRowParams, got int32, rank string) []float32 {
	t.Helper()
	want, probs, err := cudasample.SampleSeededCPU(logits, cudasample.SequenceSampleParams{SeqSeed: p.Seed, StepOffset: p.Step, Temperature: p.Temperature, TopK: int(p.TopK), TopP: p.TopP, MinP: p.MinP})
	if err != nil {
		t.Fatal(err)
	}
	if got != want {
		t.Fatalf("%s seed/step semantics: seed=%d step=%d got=%d want=%d params=%+v", rank, p.Seed, p.Step, got, want, p)
	}
	return probs
}

func tpSampleVariation(t *testing.T, a, b []float32) float64 {
	t.Helper()
	if len(a) != len(b) {
		t.Fatal("distribution lengths differ")
	}
	var total float64
	for i, x := range a {
		y := b[i]
		if math.IsNaN(float64(x)) || math.IsNaN(float64(y)) || x < 0 || y < 0 {
			t.Fatal("invalid probability")
		}
		total += math.Abs(float64(x) - float64(y))
	}
	return total / 2
}

// TestServeTP2SampledEqualLogits zeros the attention/MLP output weights.
// All transformer residuals are then identical across TP sizes, while the
// replicated nonconstant full-vocabulary head still exercises real sampling.
func TestServeTP2SampledEqualLogits(t *testing.T) {
	dev := requireNativeTPTestDevice(t)
	requireTwoGPUs(t)
	cfg := ModelConfig{VocabSize: 256, HiddenSize: 512, IntermediateSize: 1024, NumHiddenLayers: 2, NumAttentionHeads: 8, NumKeyValueHeads: 2, MaxSeqLen: 64, RmsNormEps: 1e-5, RopeTheta: 500000}
	w1 := buildTPTestWeights(t, dev, nil, cfg)
	t.Cleanup(w1.Free)
	if err := dev.WithContext(func() error {
		for _, l := range w1.Layers {
			for _, w := range []WeightSlice{l.WO, l.WDown} {
				if err := w.half.CopyFromHost(make([]uint16, w.Len())); err != nil {
					return err
				}
			}
		}
		// Keep all first-half logits zero. The nonconstant second half
		// must remain visible to rank 0's full-vocabulary sampler.
		return w1.LMHead.half.Slice(0, w1.LMHead.Len()/2).CopyFromHost(make([]uint16, w1.LMHead.Len()/2))
	}); err != nil {
		t.Fatal(err)
	}
	snapshot := tpSampleSnapshot(t)
	step1, err := newServeStepWithSettings(dev, nil, w1, cfg, 3, snapshot)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { step1.close() })
	w2, err := tpShardGPUWeights(w1, cfg, 0, 1, dev, &cuda.Tracker{})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(w2.Free)
	tp, err := newServeTPStep(dev, nil, nil, w2, cfg, 3, snapshot, false)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { tp.closeAll() })
	tpSampleRanks(t, tp)
	step2 := tp.ranks[0]
	if err := step1.setScaleLogits(true); err != nil {
		t.Fatal(err)
	}
	if err := step2.setScaleLogits(true); err != nil {
		t.Fatal(err)
	}
	rows := []serveRow{{token: 1, slot: 0}, {token: 7, slot: 1}, {token: 13, slot: 2}}
	outputs := []int{0, 1, 2}
	seen := make(map[int32]bool)
	draws := 0
	for trial := 0; trial < 16; trial++ {
		params := []cudasample.SampleRowParams{{}, {Seed: uint64(trial), Step: 1<<33 + uint64(trial), Temperature: .8, TopK: 32}, {Seed: 1<<48 + uint64(trial), Step: uint64(trial), Temperature: 1.2, TopP: .9, MinP: .01}}
		a, err := step1.runSampled(context.Background(), rows, outputs, params, nil)
		if err != nil {
			t.Fatal(err)
		}
		b, err := step2.runSampled(context.Background(), rows, outputs, params, nil)
		if err != nil {
			t.Fatal(err)
		}
		la, lb := tpSampleReadLogits(t, step1, 3), tpSampleReadLogits(t, step2, 3)
		if !slices.Equal(la, lb) {
			t.Fatal("equal-logits fixture was not bit-identical")
		}
		for row, p := range params {
			tpSampleOracle(t, la[row*cfg.VocabSize:(row+1)*cfg.VocabSize], p, a[row], "TP=1")
			tpSampleOracle(t, lb[row*cfg.VocabSize:(row+1)*cfg.VocabSize], p, b[row], "TP=2")
			if a[row] != b[row] {
				t.Fatalf("equal logits: trial%d row%d TP1=%d TP2=%d", trial, row, a[row], b[row])
			}
			if row > 0 {
				seen[b[row]] = true
				draws++
			}
		}
		// Reorder output rows without changing a request's seed or step.
		reordered := []int{2, 0, 1}
		rp := []cudasample.SampleRowParams{params[2], params[0], params[1]}
		got, err := step2.runSampled(context.Background(), rows, reordered, rp, nil)
		if err != nil {
			t.Fatal(err)
		}
		for i, j := range reordered {
			if got[i] != b[j] {
				t.Fatalf("request seed changed with output row: trial%d row%d got%d want%d", trial, i, got[i], b[j])
			}
		}
	}
	if len(seen) < 2 {
		t.Fatal("fixed-seed fixture did not exercise different sampled tokens")
	}
	high := false
	for id := range seen {
		high = high || id >= int32(cfg.VocabSize/2)
	}
	if !high {
		t.Fatal("sampler never reached the second half of the vocabulary")
	}
	if tp.ranks[1].sampler != nil {
		t.Fatal("rank1 allocated a sampler")
	}
	t.Logf("equal-logits sampled draws=%d distinct_tokens=%d; greedy, output reorder, padding and64-bit seed/step PASS", draws, len(seen))
}

// TestServeTP2SampledCheckpoint teacher-forces the same input history on
// both TP sizes. Draws must match the seeded oracle for their own logits;
// TP=1/TP=2 filtered distributions may differ by at most 2% total variation.
// This avoids treating a stochastic difference as a greedy top-two tie.
func TestServeTP2SampledCheckpoint(t *testing.T) {
	requireNativeTPTestDevice(t)
	requireTwoGPUs(t)
	path := os.Getenv("LLAMA_MODEL_PATH")
	if path == "" {
		t.Fatal("pinned checkpoint required")
	}
	cfg := Llama3_2_1BConfig(path)
	cfg.Precision = "bf16"
	cfg.MaxSeqLen = 128
	engine, err := GetOrCompileEngine(cfg)
	if err != nil {
		t.Fatal(err)
	}
	snapshot := tpSampleSnapshot(t)
	step1, err := newServeStepWithSettings(engine.dev, engine.memory, engine.weights, engine.mCfg, 3, snapshot)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { step1.close() })
	w2, err := tpShardGPUWeights(engine.weights, engine.mCfg, 0, 1, engine.dev, engine.memory)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(w2.Free)
	tp, err := newServeTPStep(engine.dev, nil, engine.memory, w2, engine.mCfg, 3, snapshot, false)
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { tp.closeAll() })
	tpSampleRanks(t, tp)
	step2 := tp.ranks[0]
	if err := step1.setScaleLogits(true); err != nil {
		t.Fatal(err)
	}
	if err := step2.setScaleLogits(true); err != nil {
		t.Fatal(err)
	}
	vocab := engine.mCfg.VocabSize
	draws, differing := 0, 0
	maxTV := 0.0
	for pos := 0; pos < 4; pos++ {
		rows := []serveRow{{token: int32(1 + pos), slot: 0, pos: pos}, {token: int32(7 + pos), slot: 1, pos: pos}, {token: int32(13 + pos), slot: 2, pos: pos}}
		outputs := []int{0, 1, 2}
		for trial := 0; trial < 8; trial++ {
			params := []cudasample.SampleRowParams{{Seed: uint64(trial), Step: uint64(pos), Temperature: .8}, {Seed: 1<<48 + uint64(trial), Step: uint64(pos), Temperature: 1.2, TopK: 40}, {Seed: uint64(100 + trial), Step: uint64(pos), Temperature: .7, TopP: .9, MinP: .01}}
			a, err := step1.runSampled(context.Background(), rows, outputs, params, nil)
			if err != nil {
				t.Fatal(err)
			}
			b, err := step2.runSampled(context.Background(), rows, outputs, params, nil)
			if err != nil {
				t.Fatal(err)
			}
			la, lb := tpSampleReadLogits(t, step1, 3), tpSampleReadLogits(t, step2, 3)
			for row, p := range params {
				pa := tpSampleOracle(t, la[row*vocab:(row+1)*vocab], p, a[row], "TP=1")
				pb := tpSampleOracle(t, lb[row*vocab:(row+1)*vocab], p, b[row], "TP=2")
				tv := tpSampleVariation(t, pa, pb)
				maxTV = max(maxTV, tv)
				if tv > .02 {
					t.Fatalf("distribution divergence pos%d row%d TV=%g >.02", pos, row, tv)
				}
				if a[row] != b[row] {
					differing++
				}
				draws++
			}
		}
	}
	if tp.ranks[1].sampler != nil {
		t.Fatal("rank1 allocated a sampler")
	}
	t.Logf("checkpoint vocab=%d sampled_pairs=%d differing_draws=%d max_TV=%.9g; each draw matched own seed/step oracle", vocab, draws, differing, maxTV)
}
