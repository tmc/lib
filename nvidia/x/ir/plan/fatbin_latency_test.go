package plan

import (
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

// TestEstimateTargetLatencyUsesProductCeiling checks that each target's
// latency divides by its own product's bandwidth and BF16 tensor peak, and
// that a target whose product has no tensor peak, or whose products differ
// (sm_90a's H100 and H200), is left unknown rather than priced at another
// product's.
func TestEstimateTargetLatencyUsesProductCeiling(t *testing.T) {
	cfg := ArchConfig{
		HiddenSize:        4096,
		IntermediateSize:  14336,
		NumAttentionHeads: 32,
		NumKeyValueHeads:  8,
		HeadDim:           128,
		WeightDType:       cuda.BF16,
		KVDType:           cuda.BF16,
	}
	bytes, flops, err := layerTraffic(cfg, 1, 1024)
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		target  string
		gbps    float64 // cudadevicetable bandwidth; 0 for unknown
		tflops  float64 // cudaroofline BF16 tensor peak
		unknown string  // substring of the error when unknown
	}{
		{target: "sm_90a", unknown: "differ in bandwidth"},
		{target: "sm_121a", gbps: 273, tflops: 88.46},
		{target: "sm_100a", unknown: "no measured ceiling"},
		{target: "sm_103a", unknown: "differ in bandwidth"}, // GB300 and GB300 Max-Q
		{target: "sm_107a", unknown: "no measured ceiling"}, // a listed bandwidth, no tensor peak
		{target: "sm_120a", unknown: "no measured ceiling"},
	}
	bundle, err := BuildMultiArchBundle("layer", cfg, []string{"sm_90a", "sm_121a", "sm_100a", "sm_103a", "sm_107a", "sm_120a"})
	if err != nil {
		t.Fatalf("BuildMultiArchBundle: %v", err)
	}
	// A named product is priced as itself.
	h200, err := LookupArchTarget("sm_90a")
	if err != nil {
		t.Fatal(err)
	}
	h200.Product = "H200"
	got, basis, err := estimateTargetLatencyUs(cfg, h200)
	if want := max(float64(bytes)/(4800*1e3), float64(flops)/(778*1e6)) + 2; err != nil || math.Abs(got-want) > 1e-9*want {
		t.Errorf("H200 latency = %v, %v; want %v", got, err, want)
	}
	if !strings.Contains(basis, "4800 GB/s memory bandwidth (cudadevicetable unverified: [product] H200") {
		t.Errorf("H200 latency basis = %q, want the datasheet bandwidth and its source", basis)
	}
	for i, tt := range tests {
		u := bundle.Units[i]
		if u.Spec.Target != tt.target {
			t.Fatalf("Units[%d].Spec.Target = %s, want %s", i, u.Spec.Target, tt.target)
		}
		if tt.unknown != "" {
			if u.EstimatedLatencyUs != 0 || !strings.Contains(u.LatencyUnknown, tt.unknown) {
				t.Errorf("%s: latency %v, unknown %q; want 0 and an error containing %q",
					tt.target, u.EstimatedLatencyUs, u.LatencyUnknown, tt.unknown)
			}
			continue
		}
		want := max(float64(bytes)/(tt.gbps*1e3), float64(flops)/(tt.tflops*1e6)) + 2
		if u.LatencyUnknown != "" || math.Abs(u.EstimatedLatencyUs-want) > 1e-9*want {
			t.Errorf("%s: latency %v (%s), want %v", tt.target, u.EstimatedLatencyUs, u.LatencyUnknown, want)
		}
		if !strings.Contains(u.LatencyBasis, "cudadevicetable unverified") {
			t.Errorf("%s: latency basis %q names no bandwidth source", tt.target, u.LatencyBasis)
		}
	}
}
