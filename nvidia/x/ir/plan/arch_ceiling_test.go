package plan

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// TestEstimateLayerCostDeviceCeiling checks that a layer is priced at its own
// device's ceilings: GB10 at its measured 88.46 BF16 TFLOPS, not 778; H200
// at its table entry's 778, labelled unverified; and a
// device with no ceiling, or none named, refused rather than priced as H200.
func TestEstimateLayerCostDeviceCeiling(t *testing.T) {
	cfg := ArchConfig{
		HiddenSize: 2048, IntermediateSize: 8192, NumHiddenLayers: 1,
		NumAttentionHeads: 16, NumKeyValueHeads: 4, HeadDim: 128,
		RMSNormEps: 1e-5, WeightDType: cuda.BF16, KVDType: cuda.BF16,
	}
	tests := []struct {
		device     string
		wantErr    bool
		wantBW     float64
		wantTFLOPS float64
		wantLabel  string
	}{
		{device: "", wantErr: true},
		{device: "NVIDIA B200", wantErr: true},
		{device: "NVIDIA GB10", wantBW: 239.6, wantTFLOPS: 88.46, wantLabel: "bf16_tensor 88.46 TFLOPS (measured)"},
		{device: "NVIDIA GB300", wantBW: 7545.0, wantTFLOPS: 2416.14, wantLabel: "bf16_tensor 2416.14 TFLOPS (measured)"},
		{device: "NVIDIA GB300 Max-Q", wantBW: 7545.0, wantTFLOPS: 2416.14, wantLabel: "bf16_tensor 2416.14 TFLOPS (measured)"},
		{device: "NVIDIA L4", wantBW: 261.6, wantTFLOPS: 80.08, wantLabel: "bf16_tensor 80.08 TFLOPS (measured)"},
		{device: "NVIDIA H200", wantBW: 2740.48, wantTFLOPS: 778, wantLabel: "bf16_tensor 778.00 TFLOPS (unverified)"},
	}
	for _, tt := range tests {
		t.Run(tt.device, func(t *testing.T) {
			b, err := EstimateLayerCost(cfg, 1, 1024, tt.device)
			if tt.wantErr {
				if err == nil {
					t.Fatalf("EstimateLayerCost(%q) = %+v, want error", tt.device, b)
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if b.MemoryGBps != tt.wantBW || b.TensorTFLOPS != tt.wantTFLOPS {
				t.Errorf("ceilings = %v GB/s, %v TFLOPS, want %v, %v", b.MemoryGBps, b.TensorTFLOPS, tt.wantBW, tt.wantTFLOPS)
			}
			if !strings.HasPrefix(b.ComputeCeiling, tt.wantLabel) {
				t.Errorf("ComputeCeiling = %q, want prefix %q", b.ComputeCeiling, tt.wantLabel)
			}
			if len(b.Steps) == 0 || b.TotalNs <= 0 {
				t.Fatalf("no cost: %+v", b)
			}
			for _, s := range b.Steps {
				if mem := float64(s.Bytes) / b.MemoryGBps; s.EstimatedNs < mem {
					t.Errorf("%s: %v ns is below its memory time %v ns", s.Name, s.EstimatedNs, mem)
				}
			}
		})
	}
}
