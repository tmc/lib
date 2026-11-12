package main

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
)

func TestResolveTarget(t *testing.T) {
	tests := []struct {
		name, arch, device string
		want, wantErr      string
	}{
		{name: "arch", arch: "sm_90a", want: "sm_90a"},
		{name: "device", device: "NVIDIA H200", want: "sm_90a"},
		{name: "both agree", arch: "sm_90a", device: "NVIDIA H200", want: "sm_90a"},
		{name: "both disagree", arch: "sm_100a", device: "NVIDIA H200", wantErr: "not sm_100a"},
		{name: "neither", wantErr: "no target"},
		{name: "unknown device", device: "NVIDIA Nonesuch", wantErr: "target device"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := resolveTarget(tt.arch, tt.device)
			if tt.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
					t.Fatalf("resolveTarget(%q, %q) = %q, %v; want error containing %q", tt.arch, tt.device, got, err, tt.wantErr)
				}
				return
			}
			if err != nil || got != tt.want {
				t.Fatalf("resolveTarget(%q, %q) = %q, %v; want %q", tt.arch, tt.device, got, err, tt.want)
			}
		})
	}
}

func TestScoreCandidatePeakPrecision(t *testing.T) {
	bf16 := CandidateRecord{CandidateID: "bf16", Kind: "gate_up_swiglu_ffn", DType: "mxfp8", Fusion: "unfused_bf16", Tiling: "scalar", HiddenDim: 1024, InterDim: 4096, BatchSize: 1}
	fp8 := CandidateRecord{CandidateID: "fp8", Kind: "gate_up_swiglu_ffn", DType: "mxfp8", Fusion: "small_m_gemm_mxfp8", Tiling: "tcgen05_mxfp8", HiddenDim: 1024, InterDim: 4096, BatchSize: 1}
	if isFP8Candidate(bf16) {
		t.Errorf("isFP8Candidate(unfused_bf16 baseline) = true, want false")
	}
	if !isFP8Candidate(fp8) {
		t.Errorf("isFP8Candidate(mxfp8 kernel) = false, want true")
	}
	if _, err := scoreCandidateAnalytically(bf16, "NVIDIA H200", "sm_90a"); err != nil {
		t.Errorf("score BF16 on H200: %v", err)
	}
	// The table holds no BF16 tensor peak for sm_103a's products, so a
	// BF16 candidate there has nothing to be priced against.
	if _, err := scoreCandidateAnalytically(bf16, "NVIDIA GB300", "sm_103a"); err == nil || !strings.Contains(err.Error(), "no BF16 tensor peak") {
		t.Errorf("score BF16 on sm_103a: err = %v, want no BF16 tensor peak", err)
	}
	if _, err := scoreCandidateAnalytically(bf16, "", ""); err == nil {
		t.Errorf("score with no target succeeded")
	}
}

// TestCeilingsForTwinProducts covers an architecture with two products
// that agree on bandwidth, which no current table row has: one of them
// has a cudaroofline ceiling, and that ceiling may price it only when it
// is named or is its architecture's only product.
func TestCeilingsForTwinProducts(t *testing.T) {
	h200, err := cudadevicetable.LookupProfile("H200")
	if err != nil {
		t.Fatal(err)
	}
	twin := h200
	twin.Product = "H200 twin"
	both := []cudadevicetable.Profile{h200, twin}
	tests := []struct {
		name       string
		device     string
		products   []cudadevicetable.Profile
		wantSource string
	}{
		{"named", "NVIDIA H200", both, "cudaroofline NVIDIA H200"},
		{"only product", "", []cudadevicetable.Profile{h200}, "cudaroofline NVIDIA H200"},
		{"unnamed twin", "", both, "cudadevicetable H200 H200 twin"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			d := ceilingsFor(tt.device, h200, tt.products, 4)
			if d.Source != tt.wantSource {
				t.Fatalf("Source = %q, want %q", d.Source, tt.wantSource)
			}
			if strings.HasPrefix(tt.wantSource, "cudadevicetable") && (d.PeakBF16TFLOPS != 0 || d.PeakFP8TFLOPS != 0) {
				t.Fatalf("unnamed twin priced with H200 peaks: BF16 %v FP8 %v", d.PeakBF16TFLOPS, d.PeakFP8TFLOPS)
			}
		})
	}
}
