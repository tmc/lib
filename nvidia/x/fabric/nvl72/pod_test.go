package nvl72

import (
	"fmt"
	"strings"
	"testing"
)

func TestLookupPodSpec(t *testing.T) {
	cases := []struct {
		gen         string
		wantCapGB   int
		wantHBMGBps float64
		wantNIC     string
		wantRDMA    float64
		wantTFLOPS  float64
		wantErr     bool
	}{
		{
			gen:         "GB200",
			wantCapGB:   186,
			wantHBMGBps: 8000.0,
			wantNIC:     "ConnectX-7",
			wantRDMA:    0, // no source gives GB200's scale-out bandwidth
			wantTFLOPS:  2500.0,
		},
		{
			gen:         "gb300",
			wantCapGB:   277,
			wantHBMGBps: 7545.0,
			wantNIC:     "ConnectX-8",
			wantRDMA:    100.0,
			wantTFLOPS:  2500.0,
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
			if spec.HBMCapacityGB != tc.wantCapGB {
				t.Fatalf("HBMCapacityGB = %d, want %d", spec.HBMCapacityGB, tc.wantCapGB)
			}
			if spec.Tier1HBMGBps != tc.wantHBMGBps || spec.Tier2NVLinkGBps != 1800.0 || spec.Tier3C2CGBps != 900.0 {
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
			if gb300.HBMCapacityPerGPUGB != 277 || gb300.Tier4RDMAGBps != 100.0 {
				t.Fatalf("GB300 HBMCapacityPerGPUGB, Tier4RDMAGBps = %d, %v, want 277, 100",
					gb300.HBMCapacityPerGPUGB, gb300.Tier4RDMAGBps)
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
		gb300.HBMCapacityPerGPUGB,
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
	for gen, want := range map[string]int{GenGB200: GB200HBM3eCapGB, GenGB300: GB300HBM3eCapGB, GenVeraRubinNVL72: VeraRubinHBM4CapGB} {
		spec, err := LookupPodSpec(gen)
		if err != nil {
			t.Fatal(err)
		}
		if spec.HBMCapacityGB != want {
			t.Errorf("%s HBMCapacityGB = %d, want %d", gen, spec.HBMCapacityGB, want)
		}
	}
}

// TestLookupPodSpecVeraRubinNVL72 pins the Vera Rubin NVL72's figures to the
// product page's table: the per-GPU memory and NVLink bandwidths through
// cudadevicetable's Rubin, the rest from this package.
func TestLookupPodSpecVeraRubinNVL72(t *testing.T) {
	spec, err := LookupPodSpec("verarubinnvl72")
	if err != nil {
		t.Fatal(err)
	}
	got := []any{spec.Generation, spec.Rack.Trays, spec.Rack.GPUsPerTray, spec.HBMCapacityGB, spec.RackHBMCapacityTB,
		spec.Tier1HBMGBps, spec.Tier2NVLinkGBps, spec.Tier3C2CGBps, spec.Tier4ScaleOutNIC, spec.Tier4ScaleOutGbps, spec.Tier4ScaleOutGBps, spec.TensorTFLOPS}
	want := []any{GenVeraRubinNVL72, 18, 4, 288, 20.7,
		19200.0, 3000.0, 1800.0, "ConnectX-9", 1800.0, 225.0, 4000.0}
	for i := range got {
		if got[i] != want[i] {
			t.Fatalf("Vera Rubin NVL72 spec = %v, want %v", got, want)
		}
	}
	// The derived figures agree with the rack column they derive from:
	// "20.7 TB HBM4 | 1,400 TB/s", "216 TB/s" NVLink, "32.4 TB/s"
	// bidirectional networking.
	if tb := float64(spec.Rack.GPUs()*spec.HBMCapacityGB) / 1000; tb < 20.7 || tb >= 20.75 {
		t.Errorf("72 x %d GB = %v TB, want the page's 20.7", spec.HBMCapacityGB, tb)
	}
	for _, c := range []struct {
		name      string
		perGPU    float64
		rackTBps  float64
		tolerance float64
	}{
		{"HBM4", spec.Tier1HBMGBps, 1400, 0.02}, // 72 x 19.2 = 1382.4, the page rounds to 1,400
		{"NVLink", spec.Tier2NVLinkGBps, 216, 0},
		{"networking", 2 * spec.Tier4ScaleOutGBps, 32.4, 0},
	} {
		rack := 72 * c.perGPU / 1000
		if d := (rack - c.rackTBps) / c.rackTBps; d < -c.tolerance-1e-9 || d > c.tolerance+1e-9 {
			t.Errorf("%s: 72 x %v GB/s = %v TB/s, want the rack's %v", c.name, c.perGPU, rack, c.rackTBps)
		}
	}
}

// TestEstimateMultiRackPodEPVeraRubin checks that the pod-wide EP estimate
// plans Vera Rubin racks from the cited bandwidths: the same traffic as a
// GB300 pod, moved at Rubin's rates.
func TestEstimateMultiRackPodEPVeraRubin(t *testing.T) {
	vr, err := EstimateMultiRackPodEP(GenVeraRubinNVL72, 4, 64, 4096, 8, 288)
	if err != nil {
		t.Fatal(err)
	}
	gb, err := EstimateMultiRackPodEP(GenGB300, 4, 64, 4096, 8, 288)
	if err != nil {
		t.Fatal(err)
	}
	if vr.TotalGPUs != 288 || vr.Tier4RDMAGBps != 225 || vr.HBMCapacityPerGPUGB != 288 {
		t.Fatalf("Vera Rubin estimate: GPUs=%d RDMA=%v HBM=%d", vr.TotalGPUs, vr.Tier4RDMAGBps, vr.HBMCapacityPerGPUGB)
	}
	if vr.HierarchicalInterRackDispatchBytes != gb.HierarchicalInterRackDispatchBytes || vr.LocalHBMBytes != gb.LocalHBMBytes {
		t.Fatalf("traffic differs: Vera Rubin %+v, GB300 %+v", vr, gb)
	}
	// Each stage is bytes over bandwidth, so its time scales by the
	// bandwidth ratio exactly.
	for _, c := range []struct {
		name   string
		vr, gb float64
		ratio  float64
	}{
		{"inter-rack dispatch", vr.Stage1InterRackDispatchNs, gb.Stage1InterRackDispatchNs, 100.0 / 225.0},
		{"intra-rack dispatch", vr.Stage2IntraRackDispatchNs, gb.Stage2IntraRackDispatchNs, 1800.0 / 3000.0},
		{"expert compute", vr.ExpertComputeNs, gb.ExpertComputeNs, 2500.0 / 4000.0}, // tensor-bound at this shape on both
	} {
		if got := c.vr / c.gb; got < c.ratio*(1-1e-9) || got > c.ratio*(1+1e-9) {
			t.Errorf("%s: Vera Rubin / GB300 = %v, want %v", c.name, got, c.ratio)
		}
	}
}

// TestPodConflicts checks that the Vera Rubin figures the sources disagree
// on (HBM4, NVLink 6, scale-out) reach the spec and every estimate priced
// from them, and that GB300 reports none.
func TestPodConflicts(t *testing.T) {
	spec, err := LookupPodSpec(GenVeraRubinNVL72)
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range []string{"Tier1HBMGBps", "Tier2NVLinkGBps", "Tier4ScaleOutGBps"} {
		if !strings.Contains(spec.Conflicts[f], "priced at [vr]") {
			t.Errorf("Conflicts[%s] = %q", f, spec.Conflicts[f])
		}
	}
	for _, tc := range []struct {
		gen   string
		racks int
		want  int
	}{
		{GenVeraRubinNVL72, 1, 2},
		{GenVeraRubinNVL72, 2, 3},
		{GenGB300, 2, 0},
	} {
		est, err := EstimateMultiRackPodEP(tc.gen, tc.racks, 64, 4096, 8, 288)
		if err != nil {
			t.Fatal(err)
		}
		if len(est.Conflicts) != tc.want {
			t.Errorf("%s, %d racks: Conflicts = %q, want %d", tc.gen, tc.racks, est.Conflicts, tc.want)
		}
	}
}
