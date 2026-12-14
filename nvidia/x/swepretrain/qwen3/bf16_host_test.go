package qwen3

import (
	"math"
	"testing"
)

func TestInitWeights(t *testing.T) {
	cfg := Config{
		Vocab:     256,
		Hidden:    64,
		Inter:     128,
		Layers:    2,
		Heads:     4,
		KVHeads:   2,
		HeadDim:   16,
		RoPETheta: 500000.0,
		Eps:       1e-5,
		SeqLen:    64,
	}
	w1, err := InitWeights(cfg, 0)
	if err != nil {
		t.Fatalf("InitWeights(0): %v", err)
	}
	w2, err := InitWeights(cfg, 0)
	if err != nil {
		t.Fatalf("InitWeights(0) repeat: %v", err)
	}
	w3, err := InitWeights(cfg, 1)
	if err != nil {
		t.Fatalf("InitWeights(1): %v", err)
	}

	// Determinism for same seed, distinctness for different seeds.
	for i := range w1.Embed {
		if w1.Embed[i] != w2.Embed[i] {
			t.Fatalf("InitWeights not deterministic at Embed[%d]", i)
		}
	}
	same := true
	for i := range w1.Embed {
		if w1.Embed[i] != w3.Embed[i] {
			same = false
			break
		}
	}
	if same {
		t.Fatal("InitWeights(0) and InitWeights(1) produced identical Embed weights")
	}

	// Shared initial draw: lm_head == embed * sqrt(D), bounded by 3 / sqrt(D).
	sqrtD := math.Sqrt(float64(cfg.Hidden))
	maxHead := 3.0 / sqrtD
	for i := range w1.Embed {
		wantHead := float64(w1.Embed[i]) * sqrtD
		if diff := math.Abs(float64(w1.LMHead[i]) - wantHead); diff > 1e-5 {
			t.Fatalf("LMHead[%d]=%g != Embed*sqrt(D)=%g (diff=%g)", i, w1.LMHead[i], wantHead, diff)
		}
		if math.Abs(float64(w1.LMHead[i])) > maxHead+1e-6 {
			t.Fatalf("LMHead[%d]=%g exceeds trunc_normal bound %g", i, w1.LMHead[i], maxHead)
		}
	}

	// All 1D RMSNorm weights must be 1.0.
	for _, s := range TensorSpecs(cfg) {
		if s.NDim != 1 {
			continue
		}
		vec, _ := w1.Tensor(s.Name)
		for i, v := range vec {
			if v != 1.0 {
				t.Fatalf("%s[%d]=%g, want 1.0", s.Name, i, v)
			}
		}
	}
}

func TestEmbedEpsOverride(t *testing.T) {
	cfg := Config{
		Vocab: 32, Hidden: 16, Inter: 32, Layers: 1,
		Heads: 2, KVHeads: 2, HeadDim: 8, RoPETheta: 500000.0, Eps: 1e-5, SeqLen: 8,
	}
	ids := []int32{1, 2, 3, 4, 5, 6, 7, 8}

	wBase, err := InitWeights(cfg, 9)
	if err != nil {
		t.Fatal(err)
	}
	wZero, err := InitWeights(cfg, 9)
	if err != nil {
		t.Fatal(err)
	}
	wOver, err := InitWeights(cfg, 9)
	if err != nil {
		t.Fatal(err)
	}

	optBase := DefaultOptimizerConfig()
	optZero := DefaultOptimizerConfig()
	optZero.EmbedEps = 0
	optOver := DefaultOptimizerConfig()
	optOver.EmbedEps = 1e-2

	tBase, err := NewCPUTrainer(cfg, optBase, wBase, Mutation{})
	if err != nil {
		t.Fatal(err)
	}
	tZero, err := NewCPUTrainer(cfg, optZero, wZero, Mutation{})
	if err != nil {
		t.Fatal(err)
	}
	tOver, err := NewCPUTrainer(cfg, optOver, wOver, Mutation{})
	if err != nil {
		t.Fatal(err)
	}

	if _, err := tBase.Step(ids, 1, 8, 0.01, 0.004); err != nil {
		t.Fatal(err)
	}
	if _, err := tZero.Step(ids, 1, 8, 0.01, 0.004); err != nil {
		t.Fatal(err)
	}
	if _, err := tOver.Step(ids, 1, 8, 0.01, 0.004); err != nil {
		t.Fatal(err)
	}

	// EmbedEps=0 must match default bit-for-bit.
	m, h, a, err := GroupRelL2Diff(tBase.Weights(), tZero.Weights())
	if err != nil || m != 0 || h != 0 || a != 0 {
		t.Fatalf("EmbedEps=0 diff = (%g, %g, %g, %v), want 0", m, h, a, err)
	}
	// EmbedEps=1e-2 must change embed.weight without affecting 1D norms or Muon/Head weights.
	m2, h2, a2, err := GroupRelL2Diff(tBase.Weights(), tOver.Weights())
	if err != nil || m2 != 0 || h2 != 0 || a2 == 0 {
		t.Fatalf("EmbedEps=1e-2 diff = (%g, %g, %g, %v), want muon=0 head=0 adam>0", m2, h2, a2, err)
	}
	for i := range tBase.Weights().Norm {
		if tBase.Weights().Norm[i] != tOver.Weights().Norm[i] {
			t.Fatalf("1D norm[%d] changed under EmbedEps override", i)
		}
	}
}

func TestConfigLayerWindowsAndEOS(t *testing.T) {
	cfg := DefaultConfig()
	cfg.Vocab = 32768
	cfg.EOSTokenID = 1
	cfg.LayerWindows = "4096,4096,0,4096,4096,0"
	if err := cfg.Validate(); err != nil {
		t.Fatalf("Validate valid hybrid config: %v", err)
	}
	if got := cfg.EffectiveEOSID(); got != 1 {
		t.Fatalf("EffectiveEOSID = %d, want 1", got)
	}
	wantWin := []int{4096, 4096, 0, 4096, 4096, 0}
	for l, want := range wantWin {
		if got := cfg.WindowSize(l); got != want {
			t.Fatalf("WindowSize(%d) = %d, want %d", l, got, want)
		}
	}

	// Bad length must fail validation.
	badLen := cfg
	badLen.LayerWindows = "4096,0"
	if err := badLen.Validate(); err == nil {
		t.Fatal("Validate accepted mismatched len(LayerWindows)")
	}
	// Negative window must fail validation.
	badNeg := cfg
	badNeg.LayerWindows = "-1,0,0,0,0,0"
	if err := badNeg.Validate(); err == nil {
		t.Fatal("Validate accepted negative LayerWindows")
	}
	// Out-of-range EOSTokenID must fail validation.
	badEOS := cfg
	badEOS.EOSTokenID = 32768
	if err := badEOS.Validate(); err == nil {
		t.Fatal("Validate accepted out-of-range EOSTokenID")
	}

	// DocBoundariesWithEOS splits after custom EOS token.
	ids := []int32{5, 1, 6, 7, 1, 8}
	cu, maxLen := DocBoundariesWithEOS(ids, 1, 6, 1, false)
	wantCU := []int32{0, 2, 5, 6}
	if len(cu) != len(wantCU) || maxLen != 3 {
		t.Fatalf("DocBoundariesWithEOS = (%v, %d), want (%v, 3)", cu, maxLen, wantCU)
	}
	for i := range wantCU {
		if cu[i] != wantCU[i] {
			t.Fatalf("cu[%d] = %d, want %d", i, cu[i], wantCU[i])
		}
	}
}

func TestCPUTrainerSlidingWindow(t *testing.T) {
	cfg := Config{
		Vocab: 64, Hidden: 16, Inter: 32, Layers: 2,
		Heads: 2, KVHeads: 2, HeadDim: 8, RoPETheta: 500000.0, Eps: 1e-5, SeqLen: 16,
		LayerWindows: "4,0",
		EOSTokenID:   1,
	}
	w0, err := InitWeights(cfg, 17)
	if err != nil {
		t.Fatal(err)
	}
	ids := make([]int32, 16)
	for i := range ids {
		ids[i] = int32((i*7 + 3) % cfg.Vocab)
	}
	ids[10] = 1 // EOS boundary

	trSWA, err := NewCPUTrainer(cfg, DefaultOptimizerConfig(), w0.Clone(), Mutation{})
	if err != nil {
		t.Fatal(err)
	}
	cfgFull := cfg
	cfgFull.LayerWindows = ""
	wFull := w0.Clone()
	wFull.Config = cfgFull
	trFull, err := NewCPUTrainer(cfgFull, DefaultOptimizerConfig(), wFull, Mutation{})
	if err != nil {
		t.Fatal(err)
	}
	sSWA, err := trSWA.Step(ids, 1, 16, 0.01, 0.004)
	if err != nil {
		t.Fatal(err)
	}
	sFull, err := trFull.Step(ids, 1, 16, 0.01, 0.004)
	if err != nil {
		t.Fatal(err)
	}
	if sSWA.Loss == sFull.Loss {
		t.Fatalf("sliding window W=4 matched full causal loss exactly (%v)", sSWA.Loss)
	}
}
