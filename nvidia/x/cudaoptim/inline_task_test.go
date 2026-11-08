package cudaoptim

import (
	"math"
	"strings"
	"testing"
)

func TestEncodeDecodeBF16RNE(t *testing.T) {
	tests := []struct {
		name     string
		inBits   uint32
		wantBF16 uint16
	}{
		{
			name:     "positive_zero",
			inBits:   0x00000000,
			wantBF16: 0x0000,
		},
		{
			name:     "negative_zero",
			inBits:   0x80000000,
			wantBF16: 0x8000,
		},
		{
			name:     "exact_one",
			inBits:   0x3f800000,
			wantBF16: 0x3f80,
		},
		{
			name:     "tie_to_even_lsb0_rounds_down",
			inBits:   0x3f808000, // 1.0 + half-ULP of bf16 (lsb of bf16 mantissa is 0)
			wantBF16: 0x3f80,
		},
		{
			name:     "tie_to_even_lsb1_rounds_up",
			inBits:   0x3f818000, // 1.0078125 + half-ULP of bf16 (lsb of bf16 mantissa is 1)
			wantBF16: 0x3f82,
		},
		{
			name:     "above_tie_lsb0_rounds_up",
			inBits:   0x3f808001,
			wantBF16: 0x3f81,
		},
		{
			name:     "below_tie_lsb1_rounds_down",
			inBits:   0x3f817fff,
			wantBF16: 0x3f81,
		},
		{
			name:     "negative_tie_to_even_lsb1_rounds_away",
			inBits:   0xbf818000,
			wantBF16: 0xbf82,
		},
		{
			name:     "positive_inf",
			inBits:   0x7f800000,
			wantBF16: 0x7f80,
		},
		{
			name:     "negative_inf",
			inBits:   0xff800000,
			wantBF16: 0xff80,
		},
		{
			name:     "quiet_nan_preserves_nan",
			inBits:   0x7f800001, // signaling/low-payload NaN that truncation would turn into +Inf without NaN guard
			wantBF16: 0x7fc0,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			f := math.Float32frombits(tt.inBits)
			got := EncodeBF16RNE(f)
			if got != tt.wantBF16 {
				t.Fatalf("EncodeBF16RNE(0x%08x) = 0x%04x, want 0x%04x", tt.inBits, got, tt.wantBF16)
			}
			dec := DecodeBF16(got)
			wantDecBits := uint32(tt.wantBF16) << 16
			if math.Float32bits(dec) != wantDecBits {
				t.Fatalf("DecodeBF16(0x%04x) bits = 0x%08x, want 0x%08x", got, math.Float32bits(dec), wantDecBits)
			}
		})
	}
}

func TestStepAdamWMasterToBF16QuadraticLoss(t *testing.T) {
	target := []float32{1.25, -0.75, 2.5, -1.5}
	w32 := []float32{-1.0, 2.0, 0.0, 1.0}
	grad := make([]float32, len(w32))
	m := make([]float32, len(w32))
	v := make([]float32, len(w32))
	wBF16 := make([]uint16, len(w32))

	loss := func() float64 {
		var s float64
		for i := range w32 {
			d := float64(w32[i] - target[i])
			s += 0.5 * d * d
		}
		return s
	}

	cfg := Config{
		LR:          0.1,
		Beta1:       0.9,
		Beta2:       0.999,
		Eps:         1e-8,
		WeightDecay: 1e-4,
		MaxNorm:     1.0,
	}

	prevLoss := loss()
	for step := 1; step <= 25; step++ {
		for i := range w32 {
			grad[i] = w32[i] - target[i]
		}
		if err := StepAdamWMasterToBF16(w32, grad, m, v, wBF16, step, cfg); err != nil {
			t.Fatalf("step %d: unexpected error: %v", step, err)
		}
		for i := range w32 {
			wantBF16 := EncodeBF16RNE(w32[i])
			if wBF16[i] != wantBF16 {
				t.Fatalf("step %d index %d: wBF16 = 0x%04x, want 0x%04x", step, i, wBF16[i], wantBF16)
			}
		}
		curLoss := loss()
		if curLoss >= prevLoss {
			t.Fatalf("step %d: quadratic loss did not decrease: %v -> %v", step, prevLoss, curLoss)
		}
		prevLoss = curLoss
	}
}

func TestStepAdamWMasterToBF16Validation(t *testing.T) {
	validCfg := Config{
		LR:          1e-3,
		Beta1:       0.9,
		Beta2:       0.999,
		Eps:         1e-8,
		WeightDecay: 0.01,
		MaxNorm:     1.0,
	}

	tests := []struct {
		name  string
		w32   []float32
		grad  []float32
		m     []float32
		v     []float32
		wBF16 []uint16
		step  int
		cfg   Config
	}{
		{
			name:  "step_zero",
			w32:   []float32{1},
			grad:  []float32{1},
			m:     []float32{0},
			v:     []float32{0},
			wBF16: []uint16{0},
			step:  0,
			cfg:   validCfg,
		},
		{
			name:  "negative_step",
			w32:   []float32{1},
			grad:  []float32{1},
			m:     []float32{0},
			v:     []float32{0},
			wBF16: []uint16{0},
			step:  -3,
			cfg:   validCfg,
		},
		{
			name:  "empty_slices",
			w32:   nil,
			grad:  nil,
			m:     nil,
			v:     nil,
			wBF16: nil,
			step:  1,
			cfg:   validCfg,
		},
		{
			name:  "mismatched_grad_len",
			w32:   []float32{1, 2},
			grad:  []float32{1},
			m:     []float32{0, 0},
			v:     []float32{0, 0},
			wBF16: []uint16{0, 0},
			step:  1,
			cfg:   validCfg,
		},
		{
			name:  "mismatched_wbf16_len",
			w32:   []float32{1, 2},
			grad:  []float32{1, 2},
			m:     []float32{0, 0},
			v:     []float32{0, 0},
			wBF16: []uint16{0},
			step:  1,
			cfg:   validCfg,
		},
		{
			name:  "nan_gradient",
			w32:   []float32{1, 2},
			grad:  []float32{1, float32(math.NaN())},
			m:     []float32{0, 0},
			v:     []float32{0, 0},
			wBF16: []uint16{0, 0},
			step:  1,
			cfg:   validCfg,
		},
		{
			name:  "inf_gradient",
			w32:   []float32{1, 2},
			grad:  []float32{float32(math.Inf(1)), 2},
			m:     []float32{0, 0},
			v:     []float32{0, 0},
			wBF16: []uint16{0, 0},
			step:  1,
			cfg:   validCfg,
		},
		{
			name:  "nan_weight",
			w32:   []float32{float32(math.NaN()), 2},
			grad:  []float32{1, 2},
			m:     []float32{0, 0},
			v:     []float32{0, 0},
			wBF16: []uint16{0, 0},
			step:  1,
			cfg:   validCfg,
		},
		{
			name:  "nonpositive_lr",
			w32:   []float32{1},
			grad:  []float32{1},
			m:     []float32{0},
			v:     []float32{0},
			wBF16: []uint16{0},
			step:  1,
			cfg:   Config{LR: 0, Beta1: 0.9, Beta2: 0.999, Eps: 1e-8},
		},
		{
			name:  "invalid_beta1",
			w32:   []float32{1},
			grad:  []float32{1},
			m:     []float32{0},
			v:     []float32{0},
			wBF16: []uint16{0},
			step:  1,
			cfg:   Config{LR: 1e-3, Beta1: 1.0, Beta2: 0.999, Eps: 1e-8},
		},
		{
			name:  "invalid_beta2",
			w32:   []float32{1},
			grad:  []float32{1},
			m:     []float32{0},
			v:     []float32{0},
			wBF16: []uint16{0},
			step:  1,
			cfg:   Config{LR: 1e-3, Beta1: 0.9, Beta2: -0.1, Eps: 1e-8},
		},
		{
			name:  "nonpositive_eps",
			w32:   []float32{1},
			grad:  []float32{1},
			m:     []float32{0},
			v:     []float32{0},
			wBF16: []uint16{0},
			step:  1,
			cfg:   Config{LR: 1e-3, Beta1: 0.9, Beta2: 0.999, Eps: 0},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if err := StepAdamWMasterToBF16(tt.w32, tt.grad, tt.m, tt.v, tt.wBF16, tt.step, tt.cfg); err == nil {
				t.Fatalf("expected error for %s, got nil", tt.name)
			}
		})
	}
}

func TestInlineAdamWBF16HeaderSymbols(t *testing.T) {
	hdr := InlineAdamWBF16Header()
	wantSymbols := []string{
		"cudaoptim_encode_bf16_rne",
		"cudaoptim_decode_bf16",
		"cudaoptim_adamw_bf16_tile",
		"__device__ __forceinline__",
		"__syncthreads()",
		"__threadfence()",
	}
	for _, sym := range wantSymbols {
		if !strings.Contains(hdr, sym) {
			t.Errorf("InlineAdamWBF16Header() missing %q", sym)
		}
	}
}
