package main

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
)

// TestRooflineSpecForTwinProducts covers an architecture with two
// products that agree on bandwidth, which no current table row has: the
// H200's cudaroofline ceiling may set the spec only when the H200 is
// named or is its architecture's only product.
func TestRooflineSpecForTwinProducts(t *testing.T) {
	h200, err := cudadevicetable.LookupProfile("H200")
	if err != nil {
		t.Fatal(err)
	}
	twin := h200
	twin.Product = "H200 twin"
	both := []cudadevicetable.Profile{h200, twin}
	tests := []struct {
		name        string
		device      string
		products    []cudadevicetable.Profile
		wantName    string
		wantCompute bool
	}{
		{"named", "NVIDIA H200", both, "NVIDIA H200", true},
		{"only product", "", []cudadevicetable.Profile{h200}, "NVIDIA H200", true},
		{"unnamed twin", "", both, "NVIDIA H200 or H200 twin", false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			spec, err := rooflineSpecFor("sm_90a", tt.device, h200, tt.products)
			if err != nil {
				t.Fatal(err)
			}
			if spec.DeviceName != tt.wantName {
				t.Fatalf("DeviceName = %q, want %q", spec.DeviceName, tt.wantName)
			}
			if got := spec.PeakFP32GFLOPS > 0; got != tt.wantCompute {
				t.Fatalf("PeakFP32GFLOPS = %v, want compute ceiling %v", spec.PeakFP32GFLOPS, tt.wantCompute)
			}
		})
	}
}
