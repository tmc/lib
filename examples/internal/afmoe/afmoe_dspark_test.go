package afmoe

import (
	"slices"
	"strings"
	"testing"
)

func makeSyntheticDSparkWeights(cfg AfmoeDSparkConfig) *AfmoeDSparkWeights {
	h := cfg.HiddenSize
	q := cfg.NumHeads * cfg.HeadDim
	kv := cfg.NumKVHeads * cfg.HeadDim
	inter := cfg.IntermediateSize

	fill := func(n int, scale float32, seed int) []float32 {
		out := make([]float32, n)
		for i := range out {
			v := float32(((i*31+seed*17)%19)-9) * scale
			out[i] = afmoeBF16(v)
		}
		return out
	}
	ones := func(n int) []float32 {
		out := make([]float32, n)
		for i := range out {
			out[i] = afmoeBF16(1.0)
		}
		return out
	}

	return &AfmoeDSparkWeights{
		EmbedTokens: fill(cfg.VocabSize*h, 0.02, 1),
		TapNormWeights: [3][]float32{
			ones(h),
			ones(h),
			ones(h),
		},
		FuseWeight:   fill(h*3*h, 0.01, 2),
		InputNorm:    ones(h),
		QProj:        fill(q*h, 0.015, 3),
		KProj:        fill(kv*h, 0.015, 4),
		VProj:        fill(kv*h, 0.015, 5),
		GateProj:     fill(q*h, 0.01, 6),
		OProj:        fill(h*q, 0.015, 7),
		QNorm:        ones(cfg.HeadDim),
		KNorm:        ones(cfg.HeadDim),
		PostAttnNorm: ones(h),
		PreMLPNorm:   ones(h),
		MLPGateProj:  fill(inter*h, 0.015, 8),
		MLPUpProj:    fill(inter*h, 0.015, 9),
		MLPDownProj:  fill(h*inter, 0.015, 10),
		PostMLPNorm:  ones(h),
		FinalNorm:    ones(h),
		LMHead:       fill(cfg.VocabSize*h, 0.02, 11),
	}
}

func makeSyntheticTargetLayerStates(numLayers, hiddenSize, seed int) [][]float32 {
	layers := make([][]float32, numLayers)
	for l := 0; l < numLayers; l++ {
		row := make([]float32, hiddenSize)
		for i := 0; i < hiddenSize; i++ {
			v := float32(((l*13+i*7+seed*23)%29)-14) * 0.03
			row[i] = afmoeBF16(v)
		}
		layers[l] = row
	}
	return layers
}

func TestAfmoeDSparkEmbeddedCUDASource(t *testing.T) {
	if len(afmoeDSparkSource) == 0 {
		t.Fatal("afmoeDSparkSource is empty")
	}
	for _, sym := range AfmoeDSparkKernelNames {
		if !strings.Contains(afmoeDSparkSource, sym) {
			t.Errorf("embedded afmoe_dspark.cu missing kernel symbol %q", sym)
		}
	}
}

func TestAfmoeDSparkConfigPresetsAndParse(t *testing.T) {
	ext := NewAfmoeDSparkExtendedConfig(48, 4096, 12288, 32, 8)
	if err := ext.Validate(); err != nil {
		t.Fatalf("Extended config validate: %v", err)
	}
	if ext.NumTargetLayers != 48 || ext.TapLayers != ([3]int{45, 46, 47}) || ext.DraftLen != 8 {
		t.Fatalf("unexpected Extended preset: %+v", ext)
	}

	mini := NewAfmoeDSparkMiniConfig()
	if err := mini.Validate(); err != nil {
		t.Fatalf("Mini config validate: %v", err)
	}
	if mini.NumTargetLayers != 32 || mini.TapLayers != ([3]int{29, 30, 31}) || mini.DraftLen != 8 {
		t.Fatalf("unexpected Mini preset: %+v", mini)
	}

	rawJSON := []byte(`{
		"hidden_size": 4096,
		"num_target_layers": 48,
		"num_attention_heads": 32,
		"num_key_value_heads": 8,
		"head_dim": 128,
		"intermediate_size": 12288,
		"sliding_window": 2048,
		"vocab_size": 200192,
		"max_position_embeddings": 131072,
		"rope_theta": 10000,
		"rms_norm_eps": 1e-5,
		"mup_enabled": true
	}`)
	parsed, err := ParseAfmoeDSparkConfig(rawJSON)
	if err != nil {
		t.Fatalf("ParseAfmoeDSparkConfig: %v", err)
	}
	if parsed.DraftLen != 8 || parsed.TapLayers != ([3]int{45, 46, 47}) {
		t.Fatalf("ParseAfmoeDSparkConfig defaults mismatch: got DraftLen=%d TapLayers=%v", parsed.DraftLen, parsed.TapLayers)
	}
}

func TestAfmoeDSparkDraft8TokensExtendedAndMini(t *testing.T) {
	cases := []struct {
		name string
		cfg  AfmoeDSparkConfig
		taps [3]int
	}{
		{
			name: "Extended_48L_Taps45_46_47",
			cfg: AfmoeDSparkConfig{
				HiddenSize:       64,
				NumTargetLayers:  48,
				TapLayers:        [3]int{45, 46, 47},
				DraftLen:         8,
				NumHeads:         4,
				NumKVHeads:       2,
				HeadDim:          16,
				IntermediateSize: 128,
				SlidingWindow:    64,
				VocabSize:        128,
				MaxSeqLen:        256,
				RopeTheta:        10000,
				RmsNormEps:       1e-5,
				MupEnabled:       true,
			},
			taps: [3]int{45, 46, 47},
		},
		{
			name: "TrinityMini_32L_Taps29_30_31",
			cfg: AfmoeDSparkConfig{
				HiddenSize:       48,
				NumTargetLayers:  32,
				TapLayers:        [3]int{29, 30, 31},
				DraftLen:         8,
				NumHeads:         4,
				NumKVHeads:       2,
				HeadDim:          12,
				IntermediateSize: 96,
				SlidingWindow:    64,
				VocabSize:        96,
				MaxSeqLen:        256,
				RopeTheta:        10000,
				RmsNormEps:       1e-5,
				MupEnabled:       true,
			},
			taps: [3]int{29, 30, 31},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			weights := makeSyntheticDSparkWeights(tc.cfg)
			drafter, err := NewAfmoeDSparkDrafter(tc.cfg, weights, 64)
			if err != nil {
				t.Fatalf("NewAfmoeDSparkDrafter: %v", err)
			}

			layerStates := makeSyntheticTargetLayerStates(tc.cfg.NumTargetLayers, tc.cfg.HiddenSize, 5)
			extractedTaps, err := ExtractAfmoeDSparkTaps(layerStates, tc.cfg)
			if err != nil {
				t.Fatalf("ExtractAfmoeDSparkTaps: %v", err)
			}
			if len(extractedTaps) != 3*tc.cfg.HiddenSize {
				t.Fatalf("extractedTaps len=%d, want %d", len(extractedTaps), 3*tc.cfg.HiddenSize)
			}
			// Verify each tap segment came from the expected layer index.
			for i, layerIdx := range tc.taps {
				gotSeg := extractedTaps[i*tc.cfg.HiddenSize : (i+1)*tc.cfg.HiddenSize]
				wantSeg := layerStates[layerIdx]
				if !slices.Equal(gotSeg, wantSeg) {
					t.Fatalf("tap segment %d does not match layer %d", i, layerIdx)
				}
			}

			draftTokens, draftHiddens, err := drafter.DraftKTokensCPU(extractedTaps, 7, 4, 8)
			if err != nil {
				t.Fatalf("DraftKTokensCPU: %v", err)
			}
			if len(draftTokens) != 8 || len(draftHiddens) != 8 {
				t.Fatalf("got %d draft tokens and %d hidden states, want 8", len(draftTokens), len(draftHiddens))
			}
			for step, tok := range draftTokens {
				if tok < 0 || int(tok) >= tc.cfg.VocabSize {
					t.Errorf("step %d: invalid draft token %d", step, tok)
				}
				if len(draftHiddens[step]) != tc.cfg.HiddenSize {
					t.Errorf("step %d: hidden state len %d, want %d", step, len(draftHiddens[step]), tc.cfg.HiddenSize)
				}
			}
			if drafter.ValidPos() != 12 {
				t.Errorf("drafter.ValidPos() = %d, want 12 (startPos=4 + 8 steps)", drafter.ValidPos())
			}

			// Test RollbackDraftKV on partial acceptance.
			if err := drafter.RollbackDraftKV(7); err != nil {
				t.Fatalf("RollbackDraftKV: %v", err)
			}
			if drafter.ValidPos() != 7 {
				t.Errorf("drafter.ValidPos() after rollback = %d, want 7", drafter.ValidPos())
			}

			// Verify GPU execution plan for K=8 steps.
			plan, err := DraftKTokensGPUPlan(tc.cfg, 4, 8)
			if err != nil {
				t.Fatalf("DraftKTokensGPUPlan: %v", err)
			}
			if plan.DraftSteps != 8 || len(plan.Ops) != 8*20 {
				t.Fatalf("unexpected GPU plan: steps=%d ops=%d", plan.DraftSteps, len(plan.Ops))
			}
		})
	}
}

func TestAfmoeDSparkSpeculativeLoopBitIdenticalToGreedyTarget(t *testing.T) {
	cfg := AfmoeDSparkConfig{
		HiddenSize:       32,
		NumTargetLayers:  32,
		TapLayers:        [3]int{29, 30, 31},
		DraftLen:         8,
		NumHeads:         4,
		NumKVHeads:       2,
		HeadDim:          8,
		IntermediateSize: 64,
		SlidingWindow:    32,
		VocabSize:        64,
		MaxSeqLen:        128,
		RopeTheta:        10000,
		RmsNormEps:       1e-5,
		MupEnabled:       true,
	}
	weights := makeSyntheticDSparkWeights(cfg)

	// Build a deterministic target model that also produces 32 pre-norm layer
	// hidden states per token and matches the drafter on a subset of positions
	// so we exercise partial acceptance (e.g. a in [1, 8]), 0 acceptance, and
	// full 8-token acceptance.
	referenceDrafter, err := NewAfmoeDSparkDrafter(cfg, weights, 128)
	if err != nil {
		t.Fatalf("NewAfmoeDSparkDrafter: %v", err)
	}

	targetStep := func(d *AfmoeDSparkDrafter, tok int32, pos int) (int32, [][]float32, error) {
		states := makeSyntheticTargetLayerStates(cfg.NumTargetLayers, cfg.HiddenSize, int(tok)*11+pos*5)
		taps, err := ExtractAfmoeDSparkTaps(states, cfg)
		if err != nil {
			return 0, nil, err
		}
		pred, preNorm, _, err := d.StepDraftCPU(taps, tok, pos)
		if err != nil {
			return 0, nil, err
		}
		// Override every 5th position to force partial rejection and KV rollback.
		if pos%5 == 3 {
			pred = (pred + 7) % int32(cfg.VocabSize)
		}
		for _, tapIdx := range cfg.TapLayers {
			copy(states[tapIdx], preNorm)
		}
		return pred, states, nil
	}

	const totalGenerateBudget = 25
	const startToken = int32(3)

	// 1. Standard greedy target decoding baseline.
	greedyTokens := make([]int32, 0, totalGenerateBudget)
	curTok := startToken
	for pos := 0; pos < totalGenerateBudget; pos++ {
		greedyTokens = append(greedyTokens, curTok)
		nextTok, _, stepErr := targetStep(referenceDrafter, curTok, pos)
		if stepErr != nil {
			t.Fatalf("greedy step %d: %v", pos, stepErr)
		}
		curTok = nextTok
	}

	// 2. D-Spark speculative decoding loop (K=8 draft tokens -> target verify -> KV rollback).
	specDrafter, err := NewAfmoeDSparkDrafter(cfg, weights, 128)
	if err != nil {
		t.Fatalf("NewAfmoeDSparkDrafter spec: %v", err)
	}
	verifyTargetDB, err := NewAfmoeDSparkDrafter(cfg, weights, 128)
	if err != nil {
		t.Fatalf("NewAfmoeDSparkDrafter verifyTargetDB: %v", err)
	}

	specTokens := make([]int32, 0, totalGenerateBudget)
	pending := startToken
	pos := 0
	initialStates := makeSyntheticTargetLayerStates(cfg.NumTargetLayers, cfg.HiddenSize, 0)
	curTaps, err := ExtractAfmoeDSparkTaps(initialStates, cfg)
	if err != nil {
		t.Fatalf("ExtractAfmoeDSparkTaps initial: %v", err)
	}

	rounds := 0
	for len(specTokens) < totalGenerateBudget {
		rounds++
		remaining := totalGenerateBudget - len(specTokens)
		emitted, nextPending, nextTaps, newPos, verr := VerifyAfmoeDSparkStep(
			specDrafter,
			func(tok int32, p int) (int32, [][]float32, error) {
				if err := verifyTargetDB.RollbackDraftKV(p); err != nil {
					return 0, nil, err
				}
				return targetStep(verifyTargetDB, tok, p)
			},
			pending,
			curTaps,
			pos,
			128,
			remaining,
		)
		if verr != nil {
			t.Fatalf("VerifyAfmoeDSparkStep at pos %d: %v", pos, verr)
		}
		if len(emitted) == 0 {
			t.Fatalf("round %d emitted 0 tokens with remaining budget %d", rounds, remaining)
		}
		specTokens = append(specTokens, emitted...)
		pending = nextPending
		curTaps = nextTaps
		pos = newPos
	}

	if !slices.Equal(specTokens, greedyTokens) {
		t.Fatalf("D-Spark speculative sequence != greedy target sequence:\nspec  =%v\ngreedy=%v", specTokens, greedyTokens)
	}
}
