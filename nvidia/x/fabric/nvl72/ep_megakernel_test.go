package nvl72

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/ir/lower"
)

// testC2C is example C2C figures for the tests. No source states a doorbell
// latency or a CPU's vector peak, nor GB300's or Vera's other missing
// figures; a caller would measure them.
var testC2C = C2CHybridConfig{DoorbellLatencyNs: 1000, ArmTFLOPS: 4, GPUTFLOPS: 5000, LPDDR5XBandwidthGB: 512, C2CBandwidthGB: 450}

func TestRackEPMegakernel(t *testing.T) {
	cases := []struct {
		gen       string
		racks     int
		wantArch  string
		wantCTAs  int // cudadevicetable's SM count
		wantRDMA  float64
		wantRubin bool
	}{
		{GenGB200, 1, "sm_100a", 148, 0, false},
		{GenGB300, 1, "sm_103a", 152, 100, false},
		{GenGB300, 4, "sm_103a", 152, 100, false},
		{GenVeraRubinNVL72, 1, RubinTargetArch, 224, 225, true},
		{GenVeraRubinNVL72, 4, RubinTargetArch, 224, 225, true},
	}
	for _, tc := range cases {
		t.Run(fmt.Sprintf("%s_%d", tc.gen, tc.racks), func(t *testing.T) {
			plan, err := CompileRackEPMegakernel(RackEPMegakernelConfig{
				Generation:      tc.gen,
				NumRacks:        tc.racks,
				TokensPerRank:   64,
				HiddenSize:      4096,
				TopK:            8,
				TotalExperts:    288,
				EnableC2CHybrid: true,
				C2C:             testC2C,
			})
			if err != nil {
				t.Fatal(err)
			}
			if plan.TotalGPUs != 72*tc.racks || plan.TargetArch != tc.wantArch || plan.IsRubin != tc.wantRubin {
				t.Fatalf("TotalGPUs, TargetArch, IsRubin = %d, %q, %v; want %d, %q, %v",
					plan.TotalGPUs, plan.TargetArch, plan.IsRubin, 72*tc.racks, tc.wantArch, tc.wantRubin)
			}
			if plan.TotalCTAs != tc.wantCTAs || !strings.HasPrefix(plan.TotalCTAsSource, "cudadevicetable ") {
				t.Fatalf("TotalCTAs = %d (%s), want cudadevicetable's %d", plan.TotalCTAs, plan.TotalCTAsSource, tc.wantCTAs)
			}
			if plan.PodEstimate.Tier4RDMAGBps != tc.wantRDMA {
				t.Fatalf("Tier4RDMAGBps = %v, want %v", plan.PodEstimate.Tier4RDMAGBps, tc.wantRDMA)
			}
			if inter := plan.PodEstimate.HierarchicalInterRackDispatchBytes; (inter > 0) != (tc.racks > 1) {
				t.Fatalf("inter-rack dispatch bytes = %d with %d racks", inter, tc.racks)
			}
			if plan.ComputeCTAs+plan.DispatchCTAs+plan.CombineCTAs != plan.TotalCTAs {
				t.Fatalf("CTA partition %d+%d+%d != %d", plan.ComputeCTAs, plan.DispatchCTAs, plan.CombineCTAs, plan.TotalCTAs)
			}
			if plan.C2CDoorbellCTAs != 1 || plan.RoleForCTA(plan.ComputeCTAs+plan.DispatchCTAs-1) != lower.WarpgroupRoleC2CDoorbell {
				t.Fatalf("doorbell CTA: %d, role %v", plan.C2CDoorbellCTAs, plan.RoleForCTA(plan.ComputeCTAs+plan.DispatchCTAs-1))
			}
			if plan.RoleForCTA(0) != lower.WarpgroupRoleCompute || plan.RoleForCTA(plan.TotalCTAs-1) != lower.WarpgroupRoleFabricCombine {
				t.Fatalf("first and last roles = %v, %v", plan.RoleForCTA(0), plan.RoleForCTA(plan.TotalCTAs-1))
			}
			if plan.TBOSpeedup <= 1 || plan.TBOTwoBatchUs >= plan.SequentialTwoBatchUs {
				t.Fatalf("TBO speedup %v: seq %v us, tbo %v us", plan.TBOSpeedup, plan.SequentialTwoBatchUs, plan.TBOTwoBatchUs)
			}
			if err := AuditC2CCoherence(plan.Source); err != nil {
				t.Fatalf("AuditC2CCoherence(Source): %v", err)
			}
			want := []string{plan.Name, "const int slot = step & 1;", "stage1_rdma_ready", "stage2_nvlink_ready",
				"st.release.sys.global.u32", "ld.acquire.sys.global.u32", "eg_rack_ep_c2c_doorbell_handoff", "NVLink=5"}
			if tc.wantRubin {
				want[len(want)-1] = "NVLink=6"
			}
			for _, w := range want {
				if !strings.Contains(plan.Source, w) {
					t.Fatalf("Source missing %q", w)
				}
			}
		})
	}
}

// TestRackEPMegakernelUsesCitedRates checks that a Vera Rubin plan's stage
// times are the pod estimate's, from the cited bandwidths, and that the C2C
// model starts from the cited Vera preset.
func TestRackEPMegakernelUsesCitedRates(t *testing.T) {
	plan, err := CompileRackEPMegakernel(RackEPMegakernelConfig{
		Generation: GenVeraRubinNVL72, NumRacks: 2, TokensPerRank: 64, HiddenSize: 4096, TopK: 8, TotalExperts: 288,
		EnableC2CHybrid: true, C2C: C2CHybridConfig{DoorbellLatencyNs: 1000, ArmTFLOPS: 4, GPUTFLOPS: 17500},
	})
	if err != nil {
		t.Fatal(err)
	}
	est := plan.PodEstimate
	if plan.DispatchLatencyUs != est.HierarchicalDispatchNs/1e3 || plan.ComputeLatencyUs != est.ExpertComputeNs/1e3 ||
		plan.CombineLatencyUs != est.HierarchicalCombineNs/1e3 {
		t.Fatalf("stage times %v/%v/%v us differ from the pod estimate %+v", plan.DispatchLatencyUs, plan.ComputeLatencyUs, plan.CombineLatencyUs, est)
	}
	if c := plan.C2CConfig; c.ArmCores != 88 || c.LPDDR5XBandwidthGB != 1200 || c.C2CBandwidthGB != 900 {
		t.Fatalf("C2C config %+v, want the vr200 preset's 88 cores, 1200 and 900 GB/s", c)
	}
}

func TestRackEPMegakernelDeclines(t *testing.T) {
	base := RackEPMegakernelConfig{Generation: GenGB300, TokensPerRank: 64, HiddenSize: 4096, TopK: 8, TotalExperts: 288}
	for _, tc := range []struct {
		name string
		edit func(*RackEPMegakernelConfig)
	}{
		{"unknown_generation", func(c *RackEPMegakernelConfig) { c.Generation = "VeraRubin-NVL144" }},
		{"rubin_ultra_nvl576", func(c *RackEPMegakernelConfig) { c.Generation = "RubinUltra-NVL576" }},
		{"gb200_multi_rack_scale_out_unknown", func(c *RackEPMegakernelConfig) { c.Generation, c.NumRacks = GenGB200, 2 }},
		{"c2c_without_doorbell_latency", func(c *RackEPMegakernelConfig) {
			c.EnableC2CHybrid, c.C2C = true, C2CHybridConfig{ArmTFLOPS: 4, LPDDR5XBandwidthGB: 512, C2CBandwidthGB: 450}
		}},
		{"c2c_without_arm_tflops", func(c *RackEPMegakernelConfig) {
			c.EnableC2CHybrid, c.C2C = true, C2CHybridConfig{DoorbellLatencyNs: 1000, LPDDR5XBandwidthGB: 512, C2CBandwidthGB: 450}
		}},
		{"rubin_c2c_without_gpu_tflops", func(c *RackEPMegakernelConfig) {
			c.Generation, c.EnableC2CHybrid, c.C2C = GenVeraRubinNVL72, true, C2CHybridConfig{DoorbellLatencyNs: 1000, ArmTFLOPS: 4}
		}},
		{"no_experts", func(c *RackEPMegakernelConfig) { c.TotalExperts = 0 }},
		{"too_many_racks", func(c *RackEPMegakernelConfig) { c.NumRacks = 33 }},
		{"ranks_over_rack", func(c *RackEPMegakernelConfig) { c.RanksPerRack = 73 }},
		{"two_ctas", func(c *RackEPMegakernelConfig) { c.TotalCTAs = 2 }},
		{"bad_name", func(c *RackEPMegakernelConfig) { c.Name = "1bad" }},
	} {
		t.Run(tc.name, func(t *testing.T) {
			cfg := base
			tc.edit(&cfg)
			if _, err := CompileRackEPMegakernel(cfg); err == nil {
				t.Fatalf("CompileRackEPMegakernel(%+v) succeeded, want error", cfg)
			}
		})
	}
	// Without the C2C model, nothing uncited is needed.
	if _, err := CompileRackEPMegakernel(base); err != nil {
		t.Fatalf("CompileRackEPMegakernel without C2C: %v", err)
	}
}
