package cudamega_test

import (
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudamega"
)

func TestTransformerSpecConfigValidate(t *testing.T) {
	validCfg := cudamega.TransformerSpecConfig{
		Dim:        128,
		HiddenDim:  512,
		NumHeads:   8,
		NumKVHeads: 2,
		VocabSize:  96,
		DraftK:     4,
		PageSize:   16,
	}

	tests := []struct {
		name    string
		mutate  func(*cudamega.TransformerSpecConfig)
		wantErr string
	}{
		{
			name:   "valid_gqa_8_to_2",
			mutate: func(c *cudamega.TransformerSpecConfig) {},
		},
		{
			name:    "non_positive_dim",
			mutate:  func(c *cudamega.TransformerSpecConfig) { c.Dim = 0 },
			wantErr: "Dim 0 must be > 0",
		},
		{
			name:    "non_positive_hidden_dim",
			mutate:  func(c *cudamega.TransformerSpecConfig) { c.HiddenDim = -1 },
			wantErr: "HiddenDim -1 must be > 0",
		},
		{
			name:    "non_positive_num_heads",
			mutate:  func(c *cudamega.TransformerSpecConfig) { c.NumHeads = 0 },
			wantErr: "NumHeads 0 must be > 0",
		},
		{
			name:    "dim_not_multiple_of_num_heads",
			mutate:  func(c *cudamega.TransformerSpecConfig) { c.Dim = 130 },
			wantErr: "must be a multiple of NumHeads",
		},
		{
			name: "odd_head_dim_rejected_for_rope",
			mutate: func(c *cudamega.TransformerSpecConfig) {
				c.Dim = 24
				c.NumHeads = 8
			},
			wantErr: "must be even for RoPE",
		},
		{
			name:    "non_positive_num_kv_heads",
			mutate:  func(c *cudamega.TransformerSpecConfig) { c.NumKVHeads = 0 },
			wantErr: "NumKVHeads 0 must be > 0",
		},
		{
			name:    "num_kv_heads_does_not_divide_num_heads",
			mutate:  func(c *cudamega.TransformerSpecConfig) { c.NumKVHeads = 3 },
			wantErr: "must divide NumHeads",
		},
		{
			name:    "non_positive_vocab_size",
			mutate:  func(c *cudamega.TransformerSpecConfig) { c.VocabSize = 0 },
			wantErr: "VocabSize 0 must be > 0",
		},
		{
			name:    "draft_k_zero",
			mutate:  func(c *cudamega.TransformerSpecConfig) { c.DraftK = 0 },
			wantErr: "DraftK 0 must be in 1..16",
		},
		{
			name:    "draft_k_exceeds_max",
			mutate:  func(c *cudamega.TransformerSpecConfig) { c.DraftK = 17 },
			wantErr: "DraftK 17 must be in 1..16",
		},
		{
			name:    "non_positive_page_size",
			mutate:  func(c *cudamega.TransformerSpecConfig) { c.PageSize = 0 },
			wantErr: "PageSize 0 must be > 0",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			cfg := validCfg
			tc.mutate(&cfg)
			_, err := cudamega.NewTransformerSpecEngine(cfg)
			if tc.wantErr == "" {
				if err != nil {
					t.Fatalf("unexpected error: %v", err)
				}
				if got := cfg.HeadDim(); got != 16 {
					t.Errorf("HeadDim() = %d, want 16", got)
				}
				if got := cfg.GQARatio(); got != 4 {
					t.Errorf("GQARatio() = %d, want 4", got)
				}
				if got := cfg.KVDim(); got != 32 {
					t.Errorf("KVDim() = %d, want 32", got)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
				t.Fatalf("err = %v, want substring %q", err, tc.wantErr)
			}
		})
	}
}

func TestForwardRMSNormGQAHeadSharing(t *testing.T) {
	cfg := cudamega.TransformerSpecConfig{
		Dim:        16,
		HiddenDim:  64,
		NumHeads:   4,
		NumKVHeads: 2,
		VocabSize:  32,
		DraftK:     4,
		PageSize:   4,
	}
	eng, err := cudamega.NewTransformerSpecEngine(cfg)
	if err != nil {
		t.Fatalf("NewTransformerSpecEngine: %v", err)
	}

	// HeadDim = 4, GQARatio = 2 (heads 0 & 1 share KV head 0; heads 2 & 3 share KV head 1).
	// Make query head 0 and query head 1 identical in x and rmsWeight, and query head 2 and 3 identical.
	x := []float32{
		1.0, 2.0, -1.0, 0.5, // head 0
		1.0, 2.0, -1.0, 0.5, // head 1 (shares KV head 0 with head 0)
		0.5, -1.5, 2.5, 1.0, // head 2
		0.5, -1.5, 2.5, 1.0, // head 3 (shares KV head 1 with head 2)
	}
	rmsWeight := []float32{
		1.0, 1.0, 1.0, 1.0,
		1.0, 1.0, 1.0, 1.0,
		1.25, 0.75, 1.0, 0.5,
		1.25, 0.75, 1.0, 0.5,
	}

	// KVDim = 2 * 4 = 8. Each token entry has 2*KVDim = 16 floats ([K, V]).
	kvPage0 := make([]float32, 2*2*cfg.KVDim()) // 2 tokens in page 0
	for i := range kvPage0 {
		kvPage0[i] = float32((i%7)-3) * 0.3
	}
	kvPage1 := make([]float32, 2*2*cfg.KVDim()) // 2 tokens in page 1
	for i := range kvPage1 {
		kvPage1[i] = float32((i%5)-2) * 0.4
	}

	out, err := eng.ForwardRMSNormGQA(x, rmsWeight, [][]float32{kvPage0, kvPage1}, 3)
	if err != nil {
		t.Fatalf("ForwardRMSNormGQA: %v", err)
	}
	if len(out) != cfg.Dim {
		t.Fatalf("len(out) = %d, want %d", len(out), cfg.Dim)
	}

	headDim := cfg.HeadDim()
	// Heads 0 and 1 have identical Q and share KV head 0 -> must produce identical outputs.
	for d := 0; d < headDim; d++ {
		if math.Abs(float64(out[d]-out[headDim+d])) > 1e-6 {
			t.Errorf("GQA head 0 and 1 mismatch at d=%d: %v vs %v", d, out[d], out[headDim+d])
		}
	}
	// Heads 2 and 3 have identical Q and share KV head 1 -> must produce identical outputs.
	for d := 0; d < headDim; d++ {
		if math.Abs(float64(out[2*headDim+d]-out[3*headDim+d])) > 1e-6 {
			t.Errorf("GQA head 2 and 3 mismatch at d=%d: %v vs %v", d, out[2*headDim+d], out[3*headDim+d])
		}
	}
}

func TestSimulateSpeculativeStep(t *testing.T) {
	cfg := cudamega.TransformerSpecConfig{
		Dim:        128,
		HiddenDim:  512,
		NumHeads:   8,
		NumKVHeads: 2,
		VocabSize:  8,
		DraftK:     4,
		PageSize:   16,
	}
	eng, err := cudamega.NewTransformerSpecEngine(cfg)
	if err != nil {
		t.Fatalf("NewTransformerSpecEngine: %v", err)
	}

	tests := []struct {
		name         string
		draftProbs   [][]float32
		targetProbs  [][]float32
		seed         uint32
		wantAccepted []int
		wantBonus    int
		wantSaved    int
		wantSpeedup  float64
	}{
		{
			name: "100_percent_acceptance_identical_draft_and_target_yields_DraftK_plus_1_tokens",
			draftProbs: [][]float32{
				{0.05, 0.80, 0.05, 0.02, 0.02, 0.02, 0.02, 0.02}, // argmax = 1
				{0.02, 0.02, 0.85, 0.03, 0.02, 0.02, 0.02, 0.02}, // argmax = 2
				{0.02, 0.02, 0.02, 0.82, 0.04, 0.02, 0.03, 0.03}, // argmax = 3
				{0.02, 0.02, 0.02, 0.02, 0.84, 0.02, 0.03, 0.03}, // argmax = 4
			},
			targetProbs: [][]float32{
				{0.05, 0.80, 0.05, 0.02, 0.02, 0.02, 0.02, 0.02},
				{0.02, 0.02, 0.85, 0.03, 0.02, 0.02, 0.02, 0.02},
				{0.02, 0.02, 0.02, 0.82, 0.04, 0.02, 0.03, 0.03},
				{0.02, 0.02, 0.02, 0.02, 0.84, 0.02, 0.03, 0.03},
				{0.00, 0.00, 0.00, 0.00, 0.00, 1.00, 0.00, 0.00}, // bonus row: token 5 with prob 1.0
			},
			seed:         42,
			wantAccepted: []int{1, 2, 3, 4},
			wantBonus:    5,
			wantSaved:    4,
			wantSpeedup:  5.0,
		},
		{
			name: "partial_rejection_at_step_2_samples_residual_bonus_token",
			draftProbs: [][]float32{
				{0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, // step 0: draft picks 1
				{0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0}, // step 1: draft picks 2
				{0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0}, // step 2: draft picks 3, but target has p(3)=0 -> rejected!
				{0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0}, // step 3: never reached
			},
			targetProbs: [][]float32{
				{0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0}, // step 0: p(1)=1.0 -> accepted
				{0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0}, // step 1: p(2)=1.0 -> accepted
				{0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0}, // step 2: p(3)=0.0 -> rejected; residual mass 100% on token 6
				{0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0},
				{0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0},
			},
			seed:         7,
			wantAccepted: []int{1, 2},
			wantBonus:    6,
			wantSaved:    2,
			wantSpeedup:  3.0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			res, err := eng.SimulateSpeculativeStep([]int{0, 1}, tc.draftProbs, tc.targetProbs, tc.seed)
			if err != nil {
				t.Fatalf("SimulateSpeculativeStep: %v", err)
			}
			if len(res.AcceptedTokens) != len(tc.wantAccepted) {
				t.Fatalf("AcceptedTokens = %v, want %v", res.AcceptedTokens, tc.wantAccepted)
			}
			for i, got := range res.AcceptedTokens {
				if got != tc.wantAccepted[i] {
					t.Errorf("AcceptedTokens[%d] = %d, want %d", i, got, tc.wantAccepted[i])
				}
			}
			if res.BonusToken != tc.wantBonus {
				t.Errorf("BonusToken = %d, want %d", res.BonusToken, tc.wantBonus)
			}
			if res.WeightReadsSaved != tc.wantSaved {
				t.Errorf("WeightReadsSaved = %d, want %d", res.WeightReadsSaved, tc.wantSaved)
			}
			if res.EffectiveSpeedup != tc.wantSpeedup {
				t.Errorf("EffectiveSpeedup = %v, want %v", res.EffectiveSpeedup, tc.wantSpeedup)
			}
		})
	}
}

func TestEmitCUDATransformerSpec(t *testing.T) {
	cfg := cudamega.TransformerSpecConfig{
		Dim:        128,
		HiddenDim:  512,
		NumHeads:   8,
		NumKVHeads: 2,
		VocabSize:  96,
		DraftK:     4,
		PageSize:   16,
	}
	eng, err := cudamega.NewTransformerSpecEngine(cfg)
	if err != nil {
		t.Fatalf("NewTransformerSpecEngine: %v", err)
	}

	if _, err := eng.EmitCUDA("9invalid"); err == nil {
		t.Fatal("expected error for invalid C identifier funcName")
	}

	src, err := eng.EmitCUDA("cudamega_role_serve_transformer")
	if err != nil {
		t.Fatalf("EmitCUDA: %v", err)
	}

	wantSnippets := []string{
		"__device__ void cudamega_role_serve_transformer(",
		"constexpr int kDim = 128;",
		"constexpr int kHiddenDim = 512;",
		"constexpr int kNumHeads = 8;",
		"constexpr int kNumKVHeads = 2;",
		"constexpr int kGQARatio = 4;",
		"constexpr int kDraftK = 4;",
		"constexpr int kBatchVerify = 5;",
		"constexpr int kPageSize = 16;",
		"__shfl_xor_sync(0xffffffffu, local_sq, offset)",
		"sincosf(theta, &sin_t, &cos_t)",
		"int kv_head = q_head / kGQARatio;",
		"fminf(1.0f, p_prob / q_prob)",
	}
	for _, want := range wantSnippets {
		if !strings.Contains(src, want) {
			t.Errorf("EmitCUDA missing snippet %q", want)
		}
	}
}
