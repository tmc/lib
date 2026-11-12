package main

import (
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

// TestKernelReportComputeCeilingRefusesOtherPrecision checks that a tensor
// kernel on a device with no peak for its precision is not judged against
// the FP32 peak: the compute ceiling is reported unknown.
func TestKernelReportComputeCeilingRefusesOtherPrecision(t *testing.T) {
	tests := []struct {
		name       string
		device     string
		arch       string
		precision  cudaroofline.Precision
		wantPeak   float64
		wantSource string
	}{
		{"h200 fp16 tensor", "NVIDIA H200", "sm_90a", cudaroofline.FP16Tensor, 0, "compute ceiling unknown"},
		{"h200 bf16", "NVIDIA H200", "sm_90a", cudaroofline.BF16Tensor, 778, "device table NVIDIA H200"},
		{"l4 fp16 tensor", "NVIDIA L4", "sm_89", cudaroofline.FP16Tensor, 0, "compute ceiling unknown"},
		{"l4 fp8", "NVIDIA L4", "sm_89", cudaroofline.FP8Tensor, 242.5, "device table NVIDIA L4"},
		{"h200 fp32", "NVIDIA H200", "sm_90a", cudaroofline.FP32, 67, "device table NVIDIA H200"},
		{"l4 bf16", "NVIDIA L4", "sm_89", cudaroofline.BF16Tensor, 80.08, "device table NVIDIA L4"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			in := sampleMegakernelInput("TiledGEMM", 50000, 22000, 1.0e7, 28.5)
			in.DeviceName, in.Arch, in.Precision = tt.device, tt.arch, tt.precision
			rep, err := BuildKernelReport(in)
			if err != nil {
				t.Fatal(err)
			}
			if rep.SoL.CeilingPeakTFLOPS != tt.wantPeak {
				t.Errorf("CeilingPeakTFLOPS = %v, want %v", rep.SoL.CeilingPeakTFLOPS, tt.wantPeak)
			}
			if !strings.Contains(rep.SoL.CeilingSource, tt.wantSource) {
				t.Errorf("CeilingSource = %q, want it to contain %q", rep.SoL.CeilingSource, tt.wantSource)
			}
			if rep.SoL.CeilingPeakMemoryGBps <= 0 {
				t.Errorf("CeilingPeakMemoryGBps = %v, want the device's memory ceiling", rep.SoL.CeilingPeakMemoryGBps)
			}
			unknown := slices.Contains(rep.Unavailable, "speed_of_light.ceiling_peak_tflops")
			if unknown != (tt.wantPeak == 0) {
				t.Errorf("ceiling_peak_tflops unavailable = %v, want %v", unknown, tt.wantPeak == 0)
			}
			if tt.wantPeak > 0 {
				return
			}
			if rep.SoL.RooflineComputePct != 0 || rep.SoL.RidgeFLOPPerByte != 0 {
				t.Errorf("RooflineComputePct = %v, RidgeFLOPPerByte = %v, want 0 with no compute ceiling",
					rep.SoL.RooflineComputePct, rep.SoL.RidgeFLOPPerByte)
			}
			if len(rep.IKETStages.Stages) == 0 {
				t.Fatal("no IKET stages to check")
			}
			for _, s := range rep.IKETStages.Stages {
				if s.ComputeCeilingPct != 0 || s.Classification != "" {
					t.Errorf("IKET stage %s: ComputeCeilingPct = %v, Classification = %q, want none with no compute ceiling",
						s.Name, s.ComputeCeilingPct, s.Classification)
				}
				if s.MemoryCeilingPct <= 0 {
					t.Errorf("IKET stage %s: MemoryCeilingPct = %v, want a memory percentage", s.Name, s.MemoryCeilingPct)
				}
			}
		})
	}
}
