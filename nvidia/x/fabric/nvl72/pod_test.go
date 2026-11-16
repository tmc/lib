package nvl72

import (
	"fmt"
	"testing"
)

func TestLookupPodSpec(t *testing.T) {
	cases := []struct {
		gen        string
		wantCapGB  int
		wantNIC    string
		wantRDMA   float64
		wantTFLOPS float64
		wantErr    bool
	}{
		{
			gen:        "GB200",
			wantCapGB:  186,
			wantNIC:    "ConnectX-7",
			wantRDMA:   0, // no source gives GB200's scale-out bandwidth
			wantTFLOPS: 2500.0,
		},
		{
			gen:        "gb300",
			wantCapGB:  277,
			wantNIC:    "ConnectX-8",
			wantRDMA:   100.0,
			wantTFLOPS: 2500.0,
		},
		{
			gen:     "B100",
			wantErr: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.gen, func(t *testing.T) {
			spec, err := LookupPodSpec(tc.gen)
			if tc.wantErr {
				if err == nil {
					t.Fatalf("LookupPodSpec(%q) succeeded, want error", tc.gen)
				}
				return
			}
			if err != nil {
				t.Fatalf("LookupPodSpec(%q): %v", tc.gen, err)
			}
			if spec.Rack.GPUs() != 72 || spec.Rack.Trays != 18 || spec.Rack.SpareTrays != 0 {
				t.Fatalf("rack = %+v, want 18 trays of 4 and no spares", spec.Rack)
			}
			if spec.HBM3eCapacityGB != tc.wantCapGB {
				t.Fatalf("HBM3eCapacityGB = %d, want %d", spec.HBM3eCapacityGB, tc.wantCapGB)
			}
			if spec.Tier1HBM3eGBps != 8000.0 || spec.Tier2NVLink5GBps != 1800.0 || spec.Tier3GraceC2CGBps != 900.0 {
				t.Fatalf("unexpected 4-tier bandwidths: %+v", spec)
			}
			if spec.Tier4ScaleOutNIC != tc.wantNIC || spec.Tier4ScaleOutGBps != tc.wantRDMA {
				t.Fatalf("Tier4 = (%q, %v GB/s), want (%q, %v GB/s)",
					spec.Tier4ScaleOutNIC, spec.Tier4ScaleOutGBps, tc.wantNIC, tc.wantRDMA)
			}
			if spec.TensorTFLOPS != tc.wantTFLOPS {
				t.Fatalf("TensorTFLOPS = %v, want %v", spec.TensorTFLOPS, tc.wantTFLOPS)
			}
		})
	}
}

func TestEstimateMultiRackPodEP(t *testing.T) {
	cases := []struct {
		name         string
		numRacks     int
		tokensPerGPU int
		hiddenSize   int
		topK         int
		totalExperts int
		wantGPUs     int
	}{
		{
			name:         "1Rack_72GPUs_IntraRackOnly",
			numRacks:     1,
			tokensPerGPU: 64,
			hiddenSize:   4096,
			topK:         8,
			totalExperts: 288,
			wantGPUs:     72,
		},
		{
			name:         "2Racks_144GPUs_Pod",
			numRacks:     2,
			tokensPerGPU: 64,
			hiddenSize:   4096,
			topK:         8,
			totalExperts: 288,
			wantGPUs:     144,
		},
		{
			name:         "4Racks_288GPUs_Pod",
			numRacks:     4,
			tokensPerGPU: 64,
			hiddenSize:   7168,
			topK:         8,
			totalExperts: 288,
			wantGPUs:     288,
		},
		{
			name:         "8Racks_576GPUs_Pod",
			numRacks:     8,
			tokensPerGPU: 64,
			hiddenSize:   7168,
			topK:         8,
			totalExperts: 576,
			wantGPUs:     576,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			gb300, err := EstimateMultiRackPodEP(GenGB300, tc.numRacks, tc.tokensPerGPU, tc.hiddenSize, tc.topK, tc.totalExperts)
			if err != nil {
				t.Fatalf("EstimateMultiRackPodEP(GB300): %v", err)
			}
			gb200, err := EstimateMultiRackPodEP(GenGB200, tc.numRacks, tc.tokensPerGPU, tc.hiddenSize, tc.topK, tc.totalExperts)
			if tc.numRacks > 1 {
				// No source gives GB200's scale-out bandwidth.
				if err == nil {
					t.Fatalf("EstimateMultiRackPodEP(GB200, %d racks) succeeded, want a refusal", tc.numRacks)
				}
				gb200 = PodEPEstimate{}
			} else if err != nil {
				t.Fatalf("EstimateMultiRackPodEP(GB200): %v", err)
			}

			if gb300.TotalGPUs != tc.wantGPUs {
				t.Fatalf("TotalGPUs = %d, want %d", gb300.TotalGPUs, tc.wantGPUs)
			}
			if gb300.HBM3eCapacityPerGPUGB != 277 || gb300.Tier4RDMAGBps != 100.0 {
				t.Fatalf("GB300 HBM3eCapacityPerGPUGB, Tier4RDMAGBps = %d, %v, want 277, 100",
					gb300.HBM3eCapacityPerGPUGB, gb300.Tier4RDMAGBps)
			}

			if tc.numRacks == 1 {
				if gb200.HierarchicalInterRackDispatchBytes != 0 || gb300.HierarchicalInterRackDispatchBytes != 0 {
					t.Fatalf("expected 0 inter-rack RDMA bytes for 1 rack, got (%d, %d)",
						gb200.HierarchicalInterRackDispatchBytes, gb300.HierarchicalInterRackDispatchBytes)
				}
			} else {
				// Multi-rack pod checks:
				// 1. Hierarchical rack-deduped dispatch sends strictly fewer bytes over RDMA than flat routing when TopK > 1.
				if gb300.HierarchicalInterRackDispatchBytes >= gb300.FlatInterRackDispatchBytes {
					t.Fatalf("expected hierarchical rack-deduped RDMA bytes (%d) < flat RDMA bytes (%d)",
						gb300.HierarchicalInterRackDispatchBytes, gb300.FlatInterRackDispatchBytes)
				}
				if gb300.RackDedupSavingsRatio <= 0 {
					t.Fatalf("expected positive RackDedupSavingsRatio, got %v", gb300.RackDedupSavingsRatio)
				}
				if gb300.HierarchicalDispatchNs >= gb300.FlatDispatchNs {
					t.Fatalf("expected HierarchicalDispatchNs (%v) < FlatDispatchNs (%v)",
						gb300.HierarchicalDispatchNs, gb300.FlatDispatchNs)
				}
			}

			// 2. Two-Batch Overlap (TBO) strictly reduces 2-microbatch latency.
			ests := []PodEPEstimate{gb300}
			if tc.numRacks == 1 {
				ests = append(ests, gb200)
			}
			for _, est := range ests {
				if est.TBOTwoBatchNs >= est.SequentialTwoBatchNs || est.TBOOverlapSavingsNs <= 0 || est.TBOSpeedup <= 1.0 {
					t.Fatalf("%s TBO invalid: seq=%v tbo=%v savings=%v speedup=%v",
						est.Generation, est.SequentialTwoBatchNs, est.TBOTwoBatchNs, est.TBOOverlapSavingsNs, est.TBOSpeedup)
				}
			}
		})
	}
}

func TestEstimateMultiRackPodEPErrors(t *testing.T) {
	badCases := []struct {
		name string
		gen  string
		r    int
		s    int
		h    int
		k    int
		e    int
	}{
		{"bad_gen", "GB100", 2, 64, 4096, 8, 288},
		{"gb200_scale_out_unknown", GenGB200, 2, 64, 4096, 8, 288},
		{"zero_racks", GenGB300, 0, 64, 4096, 8, 288},
		{"zero_tokens", GenGB300, 2, 0, 4096, 8, 288},
		{"odd_hidden", GenGB300, 2, 64, 4095, 8, 288},
		{"zero_experts", GenGB300, 2, 64, 4096, 8, 0},
		{"topk_gt_experts", GenGB300, 2, 64, 4096, 16, 8},
	}
	for _, tc := range badCases {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := EstimateMultiRackPodEP(tc.gen, tc.r, tc.s, tc.h, tc.k, tc.e); err == nil {
				t.Fatalf("EstimateMultiRackPodEP(%+v) succeeded, want error", tc)
			}
		})
	}
}

func ExampleEstimateMultiRackPodEP() {
	gb300, _ := EstimateMultiRackPodEP(GenGB300, 4, 64, 4096, 8, 288)
	_, err := EstimateMultiRackPodEP(GenGB200, 4, 64, 4096, 8, 288)
	fmt.Println(
		gb300.TotalGPUs,
		gb300.HBM3eCapacityPerGPUGB,
		gb300.Tier4RDMAGBps,
		gb300.HierarchicalInterRackDispatchBytes < gb300.FlatInterRackDispatchBytes,
		err != nil,
	)
	// Output:
	// 288 277 100 true true
}

// TestLookupPodSpecPerGPUCapacity checks that each generation states its
// per-GPU HBM capacity: a zero one sends every PD plan to the C2C spill
// path.
func TestLookupPodSpecPerGPUCapacity(t *testing.T) {
	for gen, want := range map[string]int{GenGB200: GB200HBM3eCapGB, GenGB300: GB300HBM3eCapGB} {
		spec, err := LookupPodSpec(gen)
		if err != nil {
			t.Fatal(err)
		}
		if spec.HBM3eCapacityGB != want {
			t.Errorf("%s HBM3eCapacityGB = %d, want %d", gen, spec.HBM3eCapacityGB, want)
		}
	}
}
