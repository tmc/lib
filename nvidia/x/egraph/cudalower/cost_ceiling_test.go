package cudalower

import (
	"strings"
	"testing"
)

// TestEstimateNsRefusesMissingTensorPeak checks that a tensor kernel is
// priced only with its own architecture's tensor peak. The sm_121 arch
// row has none, so it is refused unless the caller supplies one; the GB10
// device has a measured BF16 peak and is priced with it, not with
// Hopper's 778 or its FP32 peak.
func TestEstimateNsRefusesMissingTensorPeak(t *testing.T) {
	plan := &Plan{Name: "tile", Kernels: []PlanKernel{{
		Tile: &TileGEMM{Name: "proj", N: 4096, K: 4096, Weight: WeightBF16, Out: BF16},
		M:    4096,
	}}}
	tests := []struct {
		name    string
		cfg     CostConfig
		wantErr string
		minNs   float64 // bounds on the estimate when priced
		maxNs   float64
	}{
		{name: "no device", cfg: CostConfig{}, wantErr: "names no device"},
		{name: "sm_121 without tensor peak", cfg: CostConfig{Device: "sm_121"}, wantErr: "no tensor peak for sm_121"},
		{name: "sm_121 with tensor peak", cfg: CostConfig{Device: "sm_121", TensorTFLOPS: 88}},
		// The 778 is H200's table entry, not an sm_90 default: sm_90 is
		// the H100s' and the H200's, and has no ceiling of its own.
		{name: "sm_90 has no ceiling", cfg: CostConfig{Device: "sm_90"}, wantErr: `unknown architecture "sm_90"`},
		// 2*4096^3 FLOPs at 0.65 * 778 TFLOPS is about 0.27 ms.
		{name: "h200 table tensor peak", cfg: CostConfig{Device: "NVIDIA H200"}, minNs: 2.5e5, maxNs: 3e5},
		// 2*4096^3 FLOPs at 0.65 * 88.46 TFLOPS is about 2.4 ms; at
		// Hopper's 778 it would be 0.27 ms, at GB10's FP32 40 5.3 ms.
		{name: "gb10 measured tensor peak", cfg: CostConfig{Device: "NVIDIA GB10"}, minNs: 2e6, maxNs: 3e6},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ns, err := plan.EstimateNs(tt.cfg)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("EstimateNs = %v, %v; want error containing %q", ns, err, tt.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("EstimateNs: %v", err)
			}
			if ns <= tt.minNs || tt.maxNs > 0 && ns >= tt.maxNs {
				t.Errorf("EstimateNs = %v ns, want in (%v, %v)", ns, tt.minNs, tt.maxNs)
			}
		})
	}
}
