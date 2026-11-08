package main

import (
	"bytes"
	"encoding/json"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestSamplingTopKTopPMinPAndPenalties(t *testing.T) {
	cuSrc := SamplingCUSource()
	if strings.TrimSpace(cuSrc) == "" {
		t.Fatal("SamplingCUSource returned empty string")
	}
	for _, kName := range SamplingKernelNames() {
		if !strings.Contains(cuSrc, kName) {
			t.Errorf("sampling.cu missing kernel entrypoint %q", kName)
		}
	}

	t.Run("repetition_frequency_presence_penalties", func(t *testing.T) {
		// Token 0 has positive logit 4.0 (seen twice), token 1 has negative logit -2.0 (seen once),
		// token 2 has logit 1.5 (unseen).
		logits := []float32{4.0, -2.0, 1.5, 0.5}
		seen := []int32{0, 1, 0}
		cfg := SamplingConfig{
			Temperature:       1.0,
			TopK:              0,
			TopP:              1.0,
			MinP:              0.0,
			RepetitionPenalty: 2.0,
			FrequencyPenalty:  0.25,
			PresencePenalty:   0.5,
			Seed:              7,
		}
		scaled, err := ApplyPenaltiesAndTemperature(logits, seen, cfg)
		if err != nil {
			t.Fatalf("ApplyPenaltiesAndTemperature: %v", err)
		}
		// Token 0: 4.0 / 2.0 - 2*0.25 - 0.5 = 2.0 - 0.5 - 0.5 = 1.0
		if math.Abs(float64(scaled[0]-1.0)) > 1e-6 {
			t.Errorf("scaled[0] = %v, want 1.0", scaled[0])
		}
		// Token 1: -2.0 * 2.0 - 1*0.25 - 0.5 = -4.0 - 0.25 - 0.5 = -4.75
		if math.Abs(float64(scaled[1] - -4.75)) > 1e-6 {
			t.Errorf("scaled[1] = %v, want -4.75", scaled[1])
		}
		// Token 2 (unseen): unchanged 1.5, which now beats penalized token 0 (1.0)!
		if math.Abs(float64(scaled[2]-1.5)) > 1e-6 {
			t.Errorf("scaled[2] = %v, want 1.5", scaled[2])
		}

		// With Temperature=0 (greedy ArgMax), penalized token 2 wins instead of raw token 0.
		greedyCfg := cfg
		greedyCfg.Temperature = 0.0
		tok, prob, dist, err := SampleTokenHost(logits, seen, greedyCfg, 0)
		if err != nil {
			t.Fatalf("SampleTokenHost greedy: %v", err)
		}
		if tok != 2 || prob != 1.0 || dist[2] != 1.0 {
			t.Errorf("greedy after penalty: tok=%d prob=%v dist=%v, want tok=2 prob=1.0", tok, prob, dist)
		}
	})

	t.Run("top_k_filtering", func(t *testing.T) {
		logits := []float32{1.0, 5.0, 4.0, 2.0, -3.0}
		cfg := SamplingConfig{
			Temperature:       1.0,
			TopK:              2,
			TopP:              1.0,
			MinP:              0.0,
			RepetitionPenalty: 1.0,
			Seed:              99,
		}
		tok, _, dist, err := SampleTokenHost(logits, nil, cfg, 1)
		if err != nil {
			t.Fatalf("SampleTokenHost top_k=2: %v", err)
		}
		if tok != 1 && tok != 2 {
			t.Errorf("sampled token %d outside top-2 {1, 2}", tok)
		}
		if dist[0] != 0 || dist[3] != 0 || dist[4] != 0 {
			t.Errorf("expected non-top-2 probabilities to be zeroed, got %v", dist)
		}
		sum := dist[1] + dist[2]
		if math.Abs(float64(sum-1.0)) > 1e-5 {
			t.Errorf("top-2 renormalized sum = %v, want 1.0", sum)
		}
	})

	t.Run("top_p_nucleus_filtering", func(t *testing.T) {
		// Construct logits whose softmax probabilities are approximately [0.55, 0.30, 0.10, 0.05].
		logits := []float32{
			float32(math.Log(0.55)),
			float32(math.Log(0.30)),
			float32(math.Log(0.10)),
			float32(math.Log(0.05)),
		}
		cfg := SamplingConfig{
			Temperature:       1.0,
			TopK:              0,
			TopP:              0.80, // Cumulative of token 0 (0.55) + token 1 (0.30) = 0.85 >= 0.80
			MinP:              0.0,
			RepetitionPenalty: 1.0,
			Seed:              123,
		}
		tok, _, dist, err := SampleTokenHost(logits, nil, cfg, 0)
		if err != nil {
			t.Fatalf("SampleTokenHost top_p=0.80: %v", err)
		}
		if tok != 0 && tok != 1 {
			t.Errorf("sampled token %d outside nucleus {0, 1}", tok)
		}
		if dist[2] != 0 || dist[3] != 0 {
			t.Errorf("expected tail tokens {2, 3} to be zeroed by top_p=0.80, got %v", dist)
		}
		wantP0 := float32(0.55 / 0.85)
		if math.Abs(float64(dist[0]-wantP0)) > 1e-4 {
			t.Errorf("dist[0] = %v, want %v", dist[0], wantP0)
		}
	})

	t.Run("min_p_filtering", func(t *testing.T) {
		// Unnormalized probs proportional to [0.60, 0.25, 0.10, 0.05]; p_max = 0.60.
		// With min_p = 0.30, cutoff is 0.30 * 0.60 = 0.18, keeping tokens {0, 1} and dropping {2, 3}.
		logits := []float32{
			float32(math.Log(0.60)),
			float32(math.Log(0.25)),
			float32(math.Log(0.10)),
			float32(math.Log(0.05)),
		}
		cfg := SamplingConfig{
			Temperature:       1.0,
			TopK:              0,
			TopP:              1.0,
			MinP:              0.30,
			RepetitionPenalty: 1.0,
			Seed:              42,
		}
		tok, _, dist, err := SampleTokenHost(logits, nil, cfg, 0)
		if err != nil {
			t.Fatalf("SampleTokenHost min_p=0.30: %v", err)
		}
		if tok != 0 && tok != 1 {
			t.Errorf("sampled token %d outside min_p survivor set {0, 1}", tok)
		}
		if dist[2] != 0 || dist[3] != 0 {
			t.Errorf("expected tokens {2, 3} below min_p*p_max (0.18) to be zeroed, got %v", dist)
		}
	})

	t.Run("must_fail_nan_and_invalid_config", func(t *testing.T) {
		badLogits := []float32{1.0, float32(math.NaN()), 0.5}
		if _, _, _, err := SampleTokenHost(badLogits, nil, DefaultSamplingConfig(), 0); err == nil {
			t.Fatal("expected error for NaN logit, got nil")
		}
		badCfg := DefaultSamplingConfig()
		badCfg.TopP = 1.5
		if _, _, _, err := SampleTokenHost([]float32{1.0, 2.0}, nil, badCfg, 0); err == nil {
			t.Fatal("expected error for TopP > 1.0, got nil")
		}
	})
}

func TestLosslessStochasticSpeculativeRejection(t *testing.T) {
	// Divergent 8-token distributions p_draft and p_target.
	pDraft := []float32{0.35, 0.25, 0.15, 0.10, 0.05, 0.04, 0.03, 0.03}
	pTarget := []float32{0.05, 0.10, 0.30, 0.25, 0.12, 0.08, 0.06, 0.04}

	const numTrials = 2000
	counts := make([]int, len(pTarget))
	seed := uint64(20261101)

	for trial := 0; trial < numTrials; trial++ {
		// Sample draft token x ~ p_draft using an independent substep stream.
		uDraft := SampleUniform01(seed, uint64(trial), 99)
		draftTok := SampleCategoricalFromUniform(pDraft, uDraft)

		res, err := VerifySpeculativeStochasticHost(
			[]int32{draftTok},
			[][]float32{pDraft},
			[][]float32{pTarget},
			seed,
			uint64(trial),
		)
		if err != nil {
			t.Fatalf("trial %d VerifySpeculativeStochasticHost: %v", trial, err)
		}
		if len(res.EmittedTokens) == 0 {
			t.Fatalf("trial %d emitted 0 tokens", trial)
		}
		emitted := res.EmittedTokens[0]
		if int(emitted) < 0 || int(emitted) >= len(pTarget) {
			t.Fatalf("trial %d emitted out-of-range token %d", trial, emitted)
		}
		counts[emitted]++
	}

	// Compute empirical Total Variation Distance D_TV = 0.5 * sum_v |p_hat(v) - p_target(v)|.
	var tvDist float64
	for v, want := range pTarget {
		got := float64(counts[v]) / float64(numTrials)
		tvDist += 0.5 * math.Abs(got-float64(want))
	}
	t.Logf("2000-trial Monte Carlo speculative rejection D_TV = %.5f (threshold < 0.025)", tvDist)
	if tvDist >= 0.025 {
		t.Fatalf("total variation distance D_TV = %.5f >= 0.025 (counts=%v, want=%v)", tvDist, counts, pTarget)
	}

	// Verify K=4 multi-token acceptance + bonus token sampling when p_draft == p_target.
	k4Drafts := []int32{2, 3, 1, 4}
	k4DraftProbs := [][]float32{pTarget, pTarget, pTarget, pTarget}
	k4TargetProbs := [][]float32{pTarget, pTarget, pTarget, pTarget, pTarget}
	resAll, err := VerifySpeculativeStochasticHost(k4Drafts, k4DraftProbs, k4TargetProbs, seed, 777)
	if err != nil {
		t.Fatalf("VerifySpeculativeStochasticHost K=4 identical distributions: %v", err)
	}
	if resAll.AcceptedCount != 4 || len(resAll.EmittedTokens) != 5 || resAll.ResampledFrom != "target_bonus" {
		t.Fatalf("expected all 4 drafts accepted + 1 bonus token, got accepted=%d emitted=%v from=%q",
			resAll.AcceptedCount, resAll.EmittedTokens, resAll.ResampledFrom)
	}
}

func TestEndToEndCheckpointDirectoryInferAndCLI(t *testing.T) {
	ckptDir := t.TempDir()

	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology: %v", err)
	}
	topo.HiddenSize = 64
	topo.IntermediateSize = 128
	topo.NumLayers = 4
	topo.NumAttentionHeads = 4
	topo.NumKeyValueHeads = 2
	topo.HeadDim = 16
	topo.VocabSize = 256
	topo.SlidingWindow = 64
	topo.MoE.NumExperts = 4
	topo.MoE.TopK = 2
	topo.MoE.ExpertInterSize = 64
	topo.Draft.HiddenSize = 64
	topo.PopulateLayers()

	if err := WriteSyntheticCheckpointDir(ckptDir, topo, 2); err != nil {
		t.Fatalf("WriteSyntheticCheckpointDir: %v", err)
	}

	// Verify required checkpoint artifacts exist on disk.
	requiredFiles := []string{
		"config.json",
		"tokenizer.json",
		"model-00001-of-00002.safetensors",
		"model-00002-of-00002.safetensors",
		"model.safetensors.index.json",
	}
	for _, name := range requiredFiles {
		p := filepath.Join(ckptDir, name)
		info, err := os.Stat(p)
		if err != nil {
			t.Fatalf("missing expected checkpoint file %s: %v", name, err)
		}
		if info.Size() == 0 {
			t.Fatalf("checkpoint file %s is empty", name)
		}
	}

	// Verify tokenizer round-trip on "Hello world".
	tok, err := LoadTokenizerJSON(filepath.Join(ckptDir, "tokenizer.json"))
	if err != nil {
		t.Fatalf("LoadTokenizerJSON: %v", err)
	}
	ids := tok.Encode("Hello world")
	if len(ids) == 0 {
		t.Fatal("Tokenizer.Encode returned empty slice")
	}
	decoded := tok.Decode(ids)
	if decoded != "Hello world" {
		t.Errorf("Tokenizer round-trip = %q, want %q (ids=%v)", decoded, "Hello world", ids)
	}

	// Load multi-shard checkpoint directory end-to-end.
	model, err := LoadCheckpointDirectory(ckptDir)
	if err != nil {
		t.Fatalf("LoadCheckpointDirectory: %v", err)
	}
	defer func() {
		if closeErr := model.Close(); closeErr != nil {
			t.Errorf("model.Close: %v", closeErr)
		}
	}()

	// 1. Greedy non-speculative inference (SpecK = 0, Temp = 0.0).
	greedyRes, err := model.Infer(InferRequest{
		Prompt:    "Hello world",
		MaxTokens: 8,
		SpecK:     0,
		Sampling:  DefaultSamplingConfig(),
	})
	if err != nil {
		t.Fatalf("Infer greedy (SpecK=0): %v", err)
	}
	if len(greedyRes.GeneratedTokens) != 8 {
		t.Fatalf("greedy GeneratedTokens len = %d, want 8", len(greedyRes.GeneratedTokens))
	}

	// 2. Greedy speculative inference (SpecK = 4, Temp = 0.0): must match greedy tokens bit-for-bit.
	specGreedyRes, err := model.Infer(InferRequest{
		Prompt:    "Hello world",
		MaxTokens: 8,
		SpecK:     4,
		Sampling:  DefaultSamplingConfig(),
	})
	if err != nil {
		t.Fatalf("Infer speculative greedy (SpecK=4): %v", err)
	}
	for i := range greedyRes.GeneratedTokens {
		if specGreedyRes.GeneratedTokens[i] != greedyRes.GeneratedTokens[i] {
			t.Fatalf("speculative greedy token[%d] = %d != greedy %d (spec=%v, greedy=%v)",
				i, specGreedyRes.GeneratedTokens[i], greedyRes.GeneratedTokens[i],
				specGreedyRes.GeneratedTokens, greedyRes.GeneratedTokens)
		}
	}

	// 3. Stochastic speculative inference (SpecK = 4, Temp = 0.8, TopP = 0.9, MinP = 0.05).
	stochRes, err := model.Infer(InferRequest{
		Prompt:    "Hello world",
		MaxTokens: 8,
		SpecK:     4,
		Sampling: SamplingConfig{
			Temperature:       0.8,
			TopK:              16,
			TopP:              0.9,
			MinP:              0.05,
			RepetitionPenalty: 1.1,
			FrequencyPenalty:  0.05,
			PresencePenalty:   0.05,
			Seed:              1337,
		},
	})
	if err != nil {
		t.Fatalf("Infer stochastic speculative: %v", err)
	}
	if len(stochRes.GeneratedTokens) != 8 {
		t.Fatalf("stochastic GeneratedTokens len = %d, want 8", len(stochRes.GeneratedTokens))
	}
	if stochRes.DecodedText == "" {
		t.Error("expected non-empty DecodedText from stochastic inference")
	}

	// 4. Test `mk infer` CLI output (human-readable and JSON).
	var stdout, stderr bytes.Buffer
	code := run([]string{
		"infer",
		"-model", ckptDir,
		"-prompt", "Hello world",
		"-max-tokens", "6",
		"-temp", "0.0",
		"-top-p", "0.9",
		"-min-p", "0.05",
		"-spec-k", "4",
	}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("mk infer CLI failed with code %d: stderr=%s", code, stderr.String())
	}
	if !strings.Contains(stdout.String(), "=== MK Checkpoint & Tokenizer Inference ===") {
		t.Errorf("unexpected CLI output:\n%s", stdout.String())
	}

	stdout.Reset()
	stderr.Reset()
	code = run([]string{
		"infer",
		"-synthetic-dir",
		"-prompt", "Hello world",
		"-max-tokens", "6",
		"-temp", "0.7",
		"-top-p", "0.9",
		"-min-p", "0.05",
		"-spec-k", "3",
		"-json",
	}, &stdout, &stderr)
	if code != 0 {
		t.Fatalf("mk infer -synthetic-dir -json failed with code %d: stderr=%s", code, stderr.String())
	}
	var cliRes InferResult
	if err := json.Unmarshal(stdout.Bytes(), &cliRes); err != nil {
		t.Fatalf("unmarshal CLI JSON output: %v\nraw:\n%s", err, stdout.String())
	}
	if len(cliRes.GeneratedTokens) != 6 || cliRes.SpecK != 3 {
		t.Errorf("CLI JSON result: GeneratedTokens=%v (want 6), SpecK=%d (want 3)", cliRes.GeneratedTokens, cliRes.SpecK)
	}
}
