package cudaoptim

import (
	"math"
	"strings"
	"testing"
)

func TestLoRAConfigValidate(t *testing.T) {
	tests := []struct {
		name      string
		cfg       LoRAConfig
		wantErr   bool
		wantScale float32
		wantBytes int
	}{
		{
			name: "valid_tensorcore_double_buffered_128x96_r16",
			cfg: LoRAConfig{
				InDim:                128,
				OutDim:               96,
				Rank:                 16,
				Alpha:                32.0,
				LearningRate:         0.05,
				WeightDecay:          0.01,
				UseTensorCoreMMA:     true,
				DoubleBufferedShadow: true,
			},
			wantErr:   false,
			wantScale: 2.0,
			// params = 16*128 + 96*16 = 2048 + 1536 = 3584
			// master = 3584 * 4 = 14336; 2 shadow banks = 3584 * 4 = 14336 -> total 28672
			wantBytes: 28672,
		},
		{
			name: "valid_single_bank_64x32_r8",
			cfg: LoRAConfig{
				InDim:                64,
				OutDim:               32,
				Rank:                 8,
				Alpha:                16.0,
				LearningRate:         0.01,
				WeightDecay:          0.0,
				UseTensorCoreMMA:     false,
				DoubleBufferedShadow: false,
			},
			wantErr:   false,
			wantScale: 2.0,
			// params = 8*64 + 32*8 = 512 + 256 = 768
			// master = 768 * 4 = 3072; 1 working bank = 768 * 2 = 1536 -> total 4608
			wantBytes: 4608,
		},
		{
			name: "invalid_in_dim_not_multiple_of_16",
			cfg: LoRAConfig{
				InDim:        24,
				OutDim:       32,
				Rank:         8,
				Alpha:        16.0,
				LearningRate: 0.01,
			},
			wantErr: true,
		},
		{
			name: "invalid_out_dim_not_multiple_of_8",
			cfg: LoRAConfig{
				InDim:        32,
				OutDim:       20,
				Rank:         8,
				Alpha:        16.0,
				LearningRate: 0.01,
			},
			wantErr: true,
		},
		{
			name: "invalid_rank_not_multiple_of_8",
			cfg: LoRAConfig{
				InDim:        32,
				OutDim:       32,
				Rank:         4,
				Alpha:        8.0,
				LearningRate: 0.01,
			},
			wantErr: true,
		},
		{
			name: "invalid_non_positive_alpha",
			cfg: LoRAConfig{
				InDim:        32,
				OutDim:       32,
				Rank:         8,
				Alpha:        0,
				LearningRate: 0.01,
			},
			wantErr: true,
		},
		{
			name: "invalid_non_positive_lr",
			cfg: LoRAConfig{
				InDim:        32,
				OutDim:       32,
				Rank:         8,
				Alpha:        8.0,
				LearningRate: -1e-3,
			},
			wantErr: true,
		},
		{
			name: "invalid_negative_weight_decay",
			cfg: LoRAConfig{
				InDim:        32,
				OutDim:       32,
				Rank:         8,
				Alpha:        8.0,
				LearningRate: 1e-3,
				WeightDecay:  -0.01,
			},
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			task, err := NewLoRATask(tt.cfg)
			if (err != nil) != tt.wantErr {
				t.Fatalf("NewLoRATask() error = %v, wantErr %v", err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}
			if got := task.Config().Scale(); got != tt.wantScale {
				t.Errorf("Scale() = %v, want %v", got, tt.wantScale)
			}
			if got := task.AdapterBytes(); got != tt.wantBytes {
				t.Errorf("AdapterBytes() = %d, want %d", got, tt.wantBytes)
			}
			if flops := task.FLOPsPerToken(16); flops <= 0 {
				t.Errorf("FLOPsPerToken(16) = %d, want > 0", flops)
			}
			if flops := task.FLOPsPerToken(0); flops != 0 {
				t.Errorf("FLOPsPerToken(0) = %d, want 0", flops)
			}
		})
	}
}

func TestLoRATaskSimulateStepConvergenceAndFrozenBase(t *testing.T) {
	cfg := LoRAConfig{
		InDim:                32,
		OutDim:               16,
		Rank:                 8,
		Alpha:                16.0,
		LearningRate:         0.08,
		WeightDecay:          1e-3,
		UseTensorCoreMMA:     true,
		DoubleBufferedShadow: true,
	}
	task, err := NewLoRATask(cfg)
	if err != nil {
		t.Fatalf("NewLoRATask: %v", err)
	}

	const batchSize = 4
	x := make([]float32, batchSize*cfg.InDim)
	for i := range x {
		x[i] = float32(math.Sin(float64(i+1)*0.19)) * 0.4
	}

	baseWBF16 := make([]uint16, cfg.OutDim*cfg.InDim)
	baseSnapshot := make([]uint16, len(baseWBF16))
	for i := range baseWBF16 {
		w := float32(math.Cos(float64(i+3)*0.11)) * 0.25
		baseWBF16[i] = Float32ToBF16(w)
		baseSnapshot[i] = baseWBF16[i]
	}

	target := make([]float32, batchSize*cfg.OutDim)
	for i := range target {
		target[i] = float32(math.Sin(float64(i+7)*0.23)) * 0.5
	}

	aMaster := make([]float32, cfg.Rank*cfg.InDim)
	bMaster := make([]float32, cfg.OutDim*cfg.Rank)
	for i := range aMaster {
		aMaster[i] = float32(math.Sin(float64(i+1)*0.31)) * 0.08
	}
	// B starts at zero (standard LoRA initialization), with small symmetry-breaking perturbation
	// after step 1 via upstream gradient from x @ A^T.

	var initialLoss, finalLoss float32
	const steps = 25
	dy := make([]float32, batchSize*cfg.OutDim)

	for step := range steps {
		// Probe current forward prediction by running with zero dy first or computing MSE on y:
		// SimulateStep returns y from the pre-update weights of that step.
		// To supply the exact MSE gradient dy = y - target, we compute the residual iteratively.
		yPre, _, _, err := task.SimulateStep(x, make([]float32, len(dy)), baseWBF16, append([]float32(nil), aMaster...), append([]float32(nil), bMaster...))
		if err != nil {
			t.Fatalf("probe SimulateStep(%d): %v", step, err)
		}
		var mse float32
		for i := range dy {
			diff := yPre[i] - target[i]
			dy[i] = diff
			mse += diff * diff
		}
		mse /= float32(len(dy))
		if step == 0 {
			initialLoss = mse
		}
		if step == steps-1 {
			finalLoss = mse
		}

		y, dx, gradNorm, err := task.SimulateStep(x, dy, baseWBF16, aMaster, bMaster)
		if err != nil {
			t.Fatalf("SimulateStep(%d): %v", step, err)
		}
		if len(y) != batchSize*cfg.OutDim || len(dx) != batchSize*cfg.InDim {
			t.Fatalf("unexpected output lengths: y=%d dx=%d", len(y), len(dx))
		}
		if !(gradNorm > 0) {
			t.Fatalf("step %d: expected positive gradNorm, got %v", step, gradNorm)
		}
	}

	if !(finalLoss < initialLoss*0.5) {
		t.Fatalf("expected finalLoss (%v) < 0.5 * initialLoss (%v)", finalLoss, initialLoss)
	}

	// Verify baseWBF16 remained bit-for-bit untouched across all steps.
	for i := range baseWBF16 {
		if baseWBF16[i] != baseSnapshot[i] {
			t.Fatalf("baseWBF16[%d] mutated: got 0x%04x, want 0x%04x", i, baseWBF16[i], baseSnapshot[i])
		}
	}
}

func TestLoRATaskEmitCUDA(t *testing.T) {
	tests := []struct {
		name           string
		funcName       string
		cfg            LoRAConfig
		wantErr        bool
		wantSubstrings []string
	}{
		{
			name:     "tensorcore_mma_with_double_buffered_shadow",
			funcName: "ofa_lora_mma_step",
			cfg: LoRAConfig{
				InDim:                128,
				OutDim:               96,
				Rank:                 16,
				Alpha:                32.0,
				LearningRate:         1e-3,
				WeightDecay:          1e-2,
				UseTensorCoreMMA:     true,
				DoubleBufferedShadow: true,
			},
			wantErr: false,
			wantSubstrings: []string{
				"mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
				"ofa_lora_mma_step_mma_m16n8k16_bf16",
				"A_serve[2]",
				"B_serve[2]",
				"(step + 1) & 1",
				"__threadfence()",
			},
		},
		{
			name:     "simt_single_bank",
			funcName: "ofa_lora_simt_step",
			cfg: LoRAConfig{
				InDim:                64,
				OutDim:               32,
				Rank:                 8,
				Alpha:                16.0,
				LearningRate:         1e-3,
				WeightDecay:          0.0,
				UseTensorCoreMMA:     false,
				DoubleBufferedShadow: false,
			},
			wantErr: false,
			wantSubstrings: []string{
				"__device__ __forceinline__ void ofa_lora_simt_step(",
				"a_work_bf16",
				"b_work_bf16",
			},
		},
		{
			name:     "invalid_func_name",
			funcName: "123_invalid",
			cfg: LoRAConfig{
				InDim:        64,
				OutDim:       32,
				Rank:         8,
				Alpha:        16.0,
				LearningRate: 1e-3,
			},
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			task, err := NewLoRATask(tt.cfg)
			if err != nil {
				t.Fatalf("NewLoRATask: %v", err)
			}
			src, err := task.EmitCUDA(tt.funcName)
			if (err != nil) != tt.wantErr {
				t.Fatalf("EmitCUDA() error = %v, wantErr %v", err, tt.wantErr)
			}
			if tt.wantErr {
				return
			}
			for _, sub := range tt.wantSubstrings {
				if !strings.Contains(src, sub) {
					t.Errorf("emitted CUDA missing %q", sub)
				}
			}
		})
	}
}
