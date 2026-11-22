//go:build linux && !tpu

package main

import (
	"context"
	"math"
	"os"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/lock"
)

// TestServeFeatureTap checks that a feature tap changes no step output and
// that its layer 0 rows are the RMS-normalized token embeddings.
func TestServeFeatureTap(t *testing.T) {
	if os.Getenv("LLAMA_MEGAKERNEL_NATIVE") != "1" {
		t.Skip("native: LLAMA_MEGAKERNEL_NATIVE=1 required")
	}
	if _, err := lock.Inherited(os.Getenv); err != nil {
		t.Fatalf("native gate enabled without inherited GPU lock: %v", err)
	}
	dev, err := cuda.NewDevice(0)
	if err != nil {
		t.Fatal(err)
	}
	defer dev.Close()
	f := false
	cfg := ModelConfig{
		ModelType: "qwen3", HiddenSize: 256, IntermediateSize: 512, NumHiddenLayers: 3,
		NumAttentionHeads: 4, NumKeyValueHeads: 2, ExplicitHeadDim: 128, VocabSize: 64,
		MaxSeqLen: 32, RmsNormEps: 1e-6, RopeTheta: 1e6, TieWordEmbeddings: true,
		AttentionBias: &f, QKNorm: true,
	}
	hostW := GenerateDeterministicWeights(&cfg)
	tracker := &cuda.Tracker{}
	gpuW, err := UploadModelToGPUAs(dev, tracker, hostW, &cfg, WeightBF16)
	if err != nil {
		t.Fatal(err)
	}
	defer gpuW.Free()
	t.Setenv("LLAMA_SERVE_MEGAKERNEL", "0")

	newStep := func(tap []int) *serveStep {
		s, err := newTestServeStep(t, dev, tracker, gpuW, cfg, 4)
		if err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { s.close() })
		if err := dev.WithContext(func() error {
			if err := s.setScaleLogits(true); err != nil {
				return err
			}
			return s.setFeatureTap(tap)
		}); err != nil {
			t.Fatal(err)
		}
		return s
	}
	plain, tapped := newStep(nil), newStep([]int{0, 2})

	tokens := []int32{3, 17, 5, 40, 9}
	var rows []serveRow
	for i, tok := range tokens {
		rows = append(rows, serveRow{token: tok, slot: 0, pos: i, prompt: true})
	}
	ctx := context.Background()
	outs := []int{len(rows) - 1}
	want, err := plain.run(ctx, rows, outs)
	if err != nil {
		t.Fatal(err)
	}
	got, err := tapped.run(ctx, rows, outs)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(got, want) {
		t.Fatalf("tapped step tokens %v, plain %v", got, want)
	}
	logits := func(s *serveStep) []float32 {
		out := make([]float32, cfg.VocabSize)
		if err := dev.WithContext(func() error { return s.logits.Slice(0, cfg.VocabSize).CopyToHost(out) }); err != nil {
			t.Fatal(err)
		}
		return out
	}
	if a, b := logits(tapped), logits(plain); !slices.Equal(a, b) {
		t.Fatal("tapped step logits differ from plain step")
	}

	var feats []float32
	if err := dev.WithContext(func() error {
		var err error
		feats, err = tapped.tapFeatures(len(rows))
		return err
	}); err != nil {
		t.Fatal(err)
	}
	h := cfg.HiddenSize
	bf := func(v float32) float32 { return bfloat16ToFloat32(float32ToBfloat16(v)) }
	worst := 0.0
	for r, tok := range tokens {
		x := hostW.EmbedTokens[int(tok)*h : (int(tok)+1)*h]
		var ss float64
		for _, v := range x {
			ss += float64(bf(v)) * float64(bf(v))
		}
		scale := 1 / math.Sqrt(ss/float64(h)+float64(cfg.RmsNormEps))
		row := feats[(r*2+0)*h : (r*2+1)*h]
		for c, v := range x {
			ref := float64(bf(v)) * scale * float64(bf(hostW.Layers[0].InputNorm[c]))
			worst = max(worst, math.Abs(float64(row[c])-ref)/(1e-3+math.Abs(ref)))
		}
	}
	if worst > 1e-2 {
		t.Errorf("layer 0 tap: max relative error %.3g, want ≤ 1e-2", worst)
	}
	t.Logf("layer 0 tap: max relative error %.3g", worst)
}
