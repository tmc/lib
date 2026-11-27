package dfly

import (
	"math"
	"strings"
	"testing"
)

const (
	v4TokenizerSHA256    = "8f9f37ca37fdc4f5fd36d5cf4d3b0e8392edb4e894fd10cc0d70b4957c8633cf"
	testTargetCkptSHA256 = "1111111111111111111111111111111111111111111111111111111111111111"
	testDraftCkptSHA256  = "2222222222222222222222222222222222222222222222222222222222222222"
)

func TestPairedTargetContractCanonicalV41(t *testing.T) {
	c := CanonicalV41PairedTargetContract()
	if err := c.Validate(); err != nil {
		t.Fatalf("canonical V4.1 contract rejected: %v", err)
	}
	if got := c.PairingLabel(); got != "deepseek-v4.1-flash" {
		t.Fatalf("PairingLabel = %q, want deepseek-v4.1-flash", got)
	}
}

func TestPairedTargetContractRejectsV4Mismatch(t *testing.T) {
	cases := []struct {
		name   string
		mutate func(*PairedTargetContract)
		want   string
	}{
		{
			name:   "v4 hidden size 4096",
			mutate: func(c *PairedTargetContract) { c.HiddenSize = 4096 },
			want:   "hidden_size",
		},
		{
			name:   "v4 layer count 43",
			mutate: func(c *PairedTargetContract) { c.NumHiddenLayers = 43 },
			want:   "num_hidden_layers",
		},
		{
			name:   "wrong Q LoRA rank",
			mutate: func(c *PairedTargetContract) { c.QLoRARank = 1536 },
			want:   "q_lora_rank",
		},
		{
			name:   "wrong RMS norm eps",
			mutate: func(c *PairedTargetContract) { c.RMSNormEps = 1e-6 },
			want:   "rms_norm_eps",
		},
		{
			name:   "NaN RMS norm eps",
			mutate: func(c *PairedTargetContract) { c.RMSNormEps = math.NaN() },
			want:   "rms_norm_eps",
		},
		{
			name:   "v4 mask token id mismatch",
			mutate: func(c *PairedTargetContract) { c.MaskTokenID = 128001 },
			want:   "mask_token_id",
		},
		{
			name:   "v4 tokenizer sha256 mismatch",
			mutate: func(c *PairedTargetContract) { c.TokenizerSHA256 = v4TokenizerSHA256 },
			want:   "tokenizer SHA-256",
		},
		{
			name:   "uppercase tokenizer sha256 rejected",
			mutate: func(c *PairedTargetContract) { c.TokenizerSHA256 = strings.ToUpper(V41TokenizerSHA256) },
			want:   "invalid target tokenizer SHA-256",
		},
		{
			name:   "wrong CED candidate source layer",
			mutate: func(c *PairedTargetContract) { c.CandidateSourceLayer = 24 },
			want:   "CED candidate source",
		},
		{
			name:   "compressed CED source layer 20",
			mutate: func(c *PairedTargetContract) { c.CompressionRatios[20] = 2 },
			want:   "CED candidate source",
		},
		{
			name:   "compressed CED decoder layer 32",
			mutate: func(c *PairedTargetContract) { c.CompressionRatios[32] = 2 },
			want:   "compression ratio",
		},
		{
			name:   "wrong KV source mapping",
			mutate: func(c *PairedTargetContract) { c.KVSourceLayers = append(c.KVSourceLayers, 28) },
			want:   "KV source",
		},
		{
			name:   "shared index source mapping",
			mutate: func(c *PairedTargetContract) { c.IndexSourceLayers = []int{20, 28, 36} },
			want:   "index source",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			c := CanonicalV41PairedTargetContract()
			tc.mutate(&c)
			err := c.Validate()
			if err == nil {
				t.Fatalf("expected rejection containing %q, got nil", tc.want)
			}
			if !strings.Contains(err.Error(), tc.want) {
				t.Fatalf("error = %q, want substring %q", err.Error(), tc.want)
			}
		})
	}
}

func TestPairedTargetContractCrossVersionStillChecksCED(t *testing.T) {
	c := CanonicalV41PairedTargetContract()
	c.TokenizerSHA256 = v4TokenizerSHA256
	c.CrossVersion = true
	if err := c.Validate(); err != nil {
		t.Fatalf("cross-version with valid CED rejected: %v", err)
	}
	if got := c.PairingLabel(); got != "cross-version" {
		t.Fatalf("PairingLabel = %q, want cross-version", got)
	}
	c.CompressionRatios[20] = 2
	if err := c.Validate(); err == nil {
		t.Fatal("cross-version bypassed CED 1:1 compression guard")
	}
}

func TestPairedRunSheetGB300(t *testing.T) {
	validSheet := func() PairedRunSheet {
		return PairedRunSheet{
			Target:              CanonicalV41PairedTargetContract(),
			DraftBlockSize:      V41DraftBlockSize,
			LocalWindow:         V41CEDWindow,
			TopK:                V41CEDTopK,
			TargetCheckpointSHA: testTargetCkptSHA256,
			DraftCheckpointSHA:  testDraftCkptSHA256,
		}
	}

	if err := ValidatePairedRunSheet(validSheet()); err != nil {
		t.Fatalf("valid GB300 run sheet rejected: %v", err)
	}

	// Cross-version without explicit run-sheet opt-in must fail closed.
	s := validSheet()
	s.Target.TokenizerSHA256 = v4TokenizerSHA256
	s.Target.CrossVersion = true
	if err := ValidatePairedRunSheet(s); err == nil {
		t.Fatal("accepted cross-version target without AllowCrossVersion")
	}
	s.AllowCrossVersion = true
	if err := ValidatePairedRunSheet(s); err != nil {
		t.Fatalf("explicit cross-version run sheet rejected: %v", err)
	}

	// Wrong draft block size must fail closed.
	s = validSheet()
	s.DraftBlockSize = 4
	if err := ValidatePairedRunSheet(s); err == nil {
		t.Fatal("accepted non-B6 draft block size")
	}

	// Identical target/draft digests must fail closed.
	s = validSheet()
	s.DraftCheckpointSHA = s.TargetCheckpointSHA
	if err := ValidatePairedRunSheet(s); err == nil {
		t.Fatal("accepted identical target and draft checkpoint digests")
	}
}
