package cudaoptim

import (
	"math"
	"strings"
	"testing"
)

func TestReLUMaskConfigValidation(t *testing.T) {
	tests := []struct {
		name      string
		cfg       ReLUMaskConfig
		wantErr   bool
		wantWords int
		wantBytes int
	}{
		{
			name: "valid_mlp_512x256",
			cfg: ReLUMaskConfig{
				FuncPrefix:            "cudaoptim",
				HiddenDim:             512,
				BatchSize:             256,
				UseBF16WorkingWeights: true,
			},
			wantErr:   false,
			wantWords: 4096,
			wantBytes: 16384,
		},
		{
			name: "empty_prefix",
			cfg: ReLUMaskConfig{
				FuncPrefix: "",
				HiddenDim:  512,
				BatchSize:  256,
			},
			wantErr: true,
		},
		{
			name: "invalid_prefix_digit",
			cfg: ReLUMaskConfig{
				FuncPrefix: "9bad",
				HiddenDim:  512,
				BatchSize:  256,
			},
			wantErr: true,
		},
		{
			name: "non_positive_hidden_dim",
			cfg: ReLUMaskConfig{
				FuncPrefix: "cudaoptim",
				HiddenDim:  0,
				BatchSize:  256,
			},
			wantErr: true,
		},
		{
			name: "non_positive_batch_size",
			cfg: ReLUMaskConfig{
				FuncPrefix: "cudaoptim",
				HiddenDim:  512,
				BatchSize:  -1,
			},
			wantErr: true,
		},
		{
			name: "unaligned_warp_multiple",
			cfg: ReLUMaskConfig{
				FuncPrefix: "cudaoptim",
				HiddenDim:  15,
				BatchSize:  3,
			},
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tt.cfg.Validate()
			if (err != nil) != tt.wantErr {
				t.Fatalf("Validate() error = %v, wantErr %v", err, tt.wantErr)
			}
			if !tt.wantErr {
				if got := tt.cfg.MaskWords(); got != tt.wantWords {
					t.Errorf("MaskWords() = %d, want %d", got, tt.wantWords)
				}
				if got := tt.cfg.MaskBytes(); got != tt.wantBytes {
					t.Errorf("MaskBytes() = %d, want %d", got, tt.wantBytes)
				}
			}
		})
	}
}

func TestReLUMaskPackAndBackwardEquivalence(t *testing.T) {
	const total = 512 * 256
	activations := make([]float32, total)
	upstream := make([]float32, total)
	for i := range total {
		activations[i] = float32(math.Sin(float64(i)*0.173)) - 0.05
		upstream[i] = float32(math.Cos(float64(i)*0.097)) * 0.5
	}

	mask, post := PackReLUMaskHost(activations)
	if len(mask) != total/32 {
		t.Fatalf("len(mask) = %d, want %d", len(mask), total/32)
	}
	if len(post) != total {
		t.Fatalf("len(post) = %d, want %d", len(post), total)
	}

	dx, err := ApplyReLUMaskBackwardHost(upstream, mask)
	if err != nil {
		t.Fatalf("ApplyReLUMaskBackwardHost: %v", err)
	}

	for i := range total {
		wantPost := float32(0)
		wantDX := float32(0)
		if activations[i] > 0 {
			wantPost = activations[i]
			wantDX = upstream[i]
		}
		if math.Float32bits(post[i]) != math.Float32bits(wantPost) {
			t.Fatalf("index %d: post = %v, want %v", i, post[i], wantPost)
		}
		if math.Float32bits(dx[i]) != math.Float32bits(wantDX) {
			t.Fatalf("index %d: dx = %v, want %v", i, dx[i], wantDX)
		}
	}

	if _, err := ApplyReLUMaskBackwardHost(upstream, mask[:10]); err == nil {
		t.Fatal("expected error for truncated mask, got nil")
	}
}

func TestReLUMaskEmitPackedSource(t *testing.T) {
	cfg := ReLUMaskConfig{
		FuncPrefix:            "cudaoptim",
		HiddenDim:             512,
		BatchSize:             256,
		UseBF16WorkingWeights: true,
	}
	src, err := EmitPackedReLUMaskSource(cfg)
	if err != nil {
		t.Fatalf("EmitPackedReLUMaskSource: %v", err)
	}

	wantSubstrings := []string{
		"cudaoptim_relu_forward_pack",
		"__ballot_sync(0xffffffffu, pos)",
		"cudaoptim_relu_backward_masked",
		"cudaoptim_f32_to_bf16_bits",
		"cudaoptim_bf16_bits_to_f32",
	}
	for _, want := range wantSubstrings {
		if !strings.Contains(src, want) {
			t.Errorf("emitted source missing %q", want)
		}
	}
}
