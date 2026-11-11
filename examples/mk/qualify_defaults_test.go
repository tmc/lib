package main

import "testing"

// TestArchDefaultsRefuseUnknown checks that a GPU whose architecture is not
// recognized gets no other part's bandwidth or FP8 peak (an A100's 2039 GB/s
// and 624 TFLOPS, or an H100's 3350 and 1979), and that an A100 gets no FP8
// peak, which it does not have.
func TestArchDefaultsRefuseUnknown(t *testing.T) {
	tests := []struct {
		name     string
		product  string
		wantArch string
		wantBW   float64
		wantFP8  float64
	}{
		{"unknown gpu", "NVIDIA RTX 9999", "", 0, 0},
		{"empty name", "", "", 0, 0},
		{"a100", "NVIDIA A100-SXM4-80GB", "sm_80", 2039, 0},
		{"h100", "NVIDIA H100 SXM", "sm_90a", 3350, 1979},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			snap, err := ParseHardwareSnapshot(RawHardwareInputs{NvidiaSmiQ: "Attached GPUs : 1\n    Product Name : " + tt.product + "\n"})
			if err != nil {
				t.Fatal(err)
			}
			if snap.Arch != tt.wantArch || snap.MemBandwidthGBs != tt.wantBW || snap.PeakFP8TFLOPS != tt.wantFP8 {
				t.Fatalf("arch %q bw %v fp8 %v, want %q %v %v", snap.Arch, snap.MemBandwidthGBs, snap.PeakFP8TFLOPS, tt.wantArch, tt.wantBW, tt.wantFP8)
			}
			_, err = CalibrateRoofline(snap, 0, 0, 0, []int{1})
			if (err == nil) != (tt.wantFP8 > 0) {
				t.Errorf("CalibrateRoofline error = %v, want error %v", err, tt.wantFP8 == 0)
			}
		})
	}
}

// TestHardwareRooflineParamsNoFP8Peak checks that Normalize refuses an
// architecture with no FP8 peak instead of planning with zero or a guess.
func TestHardwareRooflineParamsNoFP8Peak(t *testing.T) {
	p := HardwareRooflineParams{Arch: "sm_80"}
	if err := p.Normalize(); err == nil {
		t.Fatalf("Normalize(sm_80) = %+v, want error", p)
	}
	p = HardwareRooflineParams{Arch: "sm_90a"}
	if err := p.Normalize(); err != nil || p.TFLOPS != 1979 {
		t.Fatalf("Normalize(sm_90a) = %v, TFLOPS %v, want 1979", err, p.TFLOPS)
	}
}
