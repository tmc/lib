package nvl72

import (
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/racktopology"
)

func TestMultiRackHierarchicalCollective(t *testing.T) {
	spec := MultiRackClusterSpec{
		NumRacks:             8,
		Rack:                 racktopology.GB300NVL72,
		IntraRackBWGBps:      900.0,
		InterRackRDMA_BWGBps: 100.0,
		EnableIBGDA:          true,
		EnableSHARPv4:        true,
		StragglerDeadlineNs:  50_000,
	}

	plan, err := PlanMultiRackHierarchicalCollective(spec, 64<<20) // 64 MiB
	if err != nil {
		t.Fatalf("PlanMultiRackHierarchicalCollective failed: %v", err)
	}
	if plan.TotalGPUs != 576 {
		t.Fatalf("TotalGPUs = %d, want 576", plan.TotalGPUs)
	}
	if plan.SHARPTreeDepth != 3 {
		t.Fatalf("SHARPTreeDepth = %d, want 3", plan.SHARPTreeDepth)
	}
	if plan.SpeedupFactor <= 1.0 {
		t.Errorf("expected SpeedupFactor > 1.0 with IBGDA + SHARP v4, got %v", plan.SpeedupFactor)
	}
	if plan.SHARPv4TrafficSavingRatio <= 0 {
		t.Errorf("expected positive SHARPv4TrafficSavingRatio, got %v", plan.SHARPv4TrafficSavingRatio)
	}
	if plan.CPUProxyOverheadSavedUs <= 0 {
		t.Errorf("expected positive CPUProxyOverheadSavedUs, got %v", plan.CPUProxyOverheadSavedUs)
	}

	// Compare against non-IBGDA, non-SHARP baseline.
	baseSpec := spec
	baseSpec.EnableIBGDA = false
	baseSpec.EnableSHARPv4 = false
	basePlan, err := PlanMultiRackHierarchicalCollective(baseSpec, 64<<20)
	if err != nil {
		t.Fatalf("baseline PlanMultiRackHierarchicalCollective failed: %v", err)
	}
	if plan.TotalLatencyUs >= basePlan.TotalLatencyUs {
		t.Errorf("IBGDA+SHARPv4 latency (%v us) should be strictly less than baseline (%v us)",
			plan.TotalLatencyUs, basePlan.TotalLatencyUs)
	}

	// Test Rubin NVL144 16-rack scale. The repo records NVL144 as 72
	// dual-die packages but not its tray count; this plan reads only the
	// 144 dies per rack.
	rubinSpec := MultiRackClusterSpec{
		NumRacks:             16,
		Rack:                 racktopology.Topology{Trays: RubinNVL144PackagesPerRack, GPUsPerTray: RubinNVL144DiesPerPackage},
		IntraRackBWGBps:      1800.0,
		InterRackRDMA_BWGBps: 200.0,
		EnableIBGDA:          true,
		EnableSHARPv4:        true,
		StragglerDeadlineNs:  25_000,
	}
	rubinPlan, err := PlanMultiRackHierarchicalCollective(rubinSpec, 128<<20)
	if err != nil {
		t.Fatalf("Rubin PlanMultiRackHierarchicalCollective failed: %v", err)
	}
	if rubinPlan.TotalGPUs != 2304 {
		t.Errorf("Rubin TotalGPUs = %d, want 2304", rubinPlan.TotalGPUs)
	}
}

func TestMultiRackIBGDADoorbellCUDA(t *testing.T) {
	spec := MultiRackClusterSpec{
		NumRacks:             4,
		Rack:                 racktopology.GB300NVL72,
		IntraRackBWGBps:      900.0,
		InterRackRDMA_BWGBps: 100.0,
		EnableIBGDA:          true,
		EnableSHARPv4:        true,
		StragglerDeadlineNs:  40_000,
	}
	plan, err := PlanMultiRackHierarchicalCollective(spec, 16<<20)
	if err != nil {
		t.Fatal(err)
	}

	cudaSrc := plan.IBGDADoorbellCUDA()
	requiredSubstrings := []string{
		"eg_ibgda_wqe_ctrl_seg",
		"eg_ibgda_post_wqe_doorbell",
		"st.release.sys.global.u64",
		"ld.acquire.sys.global.u64",
		"eg_ready_wait_sys_deadline",
		"%globaltimer",
		"eg_multirack_straggler_resilient_moe_combine",
		"40000ull",
	}
	for _, sub := range requiredSubstrings {
		if !strings.Contains(cudaSrc, sub) {
			t.Errorf("IBGDADoorbellCUDA missing expected substring %q", sub)
		}
	}

	// Verify .sys memory coherence on emitted CUDA source.
	if err := AuditC2CCoherence(cudaSrc); err != nil {
		t.Errorf("AuditC2CCoherence failed on IBGDADoorbellCUDA: %v", err)
	}
}

func TestMultiRackElasticRankMigration(t *testing.T) {
	spec := MultiRackClusterSpec{
		NumRacks:             4,
		Rack:                 racktopology.GB300NVL72,
		IntraRackBWGBps:      900.0,
		InterRackRDMA_BWGBps: 100.0,
		EnableIBGDA:          true,
		EnableSHARPv4:        true,
		StragglerDeadlineNs:  50_000,
	}

	failedRank := 145 // Rack 2, local rank 1
	receipt, err := PlanElasticRankMigration(spec, failedRank, 1024)
	if err != nil {
		t.Fatalf("PlanElasticRankMigration failed: %v", err)
	}
	if receipt.FailedRank != failedRank {
		t.Errorf("FailedRank = %d, want %d", receipt.FailedRank, failedRank)
	}
	if receipt.FailedRack != 2 {
		t.Errorf("FailedRack = %d, want 2", receipt.FailedRack)
	}
	if receipt.HealthyRanksRemaining != 287 {
		t.Errorf("HealthyRanksRemaining = %d, want 287", receipt.HealthyRanksRemaining)
	}
	if receipt.ReplacementRank == failedRank {
		t.Errorf("ReplacementRank %d must differ from failedRank", receipt.ReplacementRank)
	}
	if receipt.RoutingTable[failedRank] != receipt.ReplacementRank {
		t.Errorf("RoutingTable[%d] = %d, want %d", failedRank, receipt.RoutingTable[failedRank], receipt.ReplacementRank)
	}
	if len(receipt.ShardReRoutes) == 0 {
		t.Fatal("expected non-empty ShardReRoutes")
	}
	for _, sr := range receipt.ShardReRoutes {
		if sr.OldOwnerRank != failedRank {
			t.Errorf("shard %d OldOwnerRank = %d, want %d", sr.ShardID, sr.OldOwnerRank, failedRank)
		}
		if sr.NewOwnerRank == failedRank {
			t.Errorf("shard %d NewOwnerRank must not be failedRank %d", sr.ShardID, failedRank)
		}
		if !sr.SameRack {
			t.Errorf("shard %d expected intra-rack NVSwitch replica migration", sr.ShardID)
		}
	}
	if !receipt.EpochSwap.ZeroDowntimeVerified || receipt.DowntimeMs != 0.0 {
		t.Errorf("expected zero-downtime CUgraphExec epoch swap, got Verified=%v DowntimeMs=%v",
			receipt.EpochSwap.ZeroDowntimeVerified, receipt.DowntimeMs)
	}
	if receipt.EpochSwap.NewEpoch <= receipt.EpochSwap.OldEpoch {
		t.Errorf("expected NewEpoch (%d) > OldEpoch (%d)", receipt.EpochSwap.NewEpoch, receipt.EpochSwap.OldEpoch)
	}
}

func TestMultiRackValidationErrors(t *testing.T) {
	badSpecs := []MultiRackClusterSpec{
		{NumRacks: 0, Rack: racktopology.GB300NVL72, IntraRackBWGBps: 900, InterRackRDMA_BWGBps: 100},
		{NumRacks: 4, Rack: racktopology.Topology{Trays: 18}, IntraRackBWGBps: 900, InterRackRDMA_BWGBps: 100},
		{NumRacks: 4, Rack: racktopology.GB300NVL72, IntraRackBWGBps: 0, InterRackRDMA_BWGBps: 100},
		{NumRacks: 4, Rack: racktopology.GB300NVL72, IntraRackBWGBps: 900, InterRackRDMA_BWGBps: -5},
	}
	for i, s := range badSpecs {
		if _, err := PlanMultiRackHierarchicalCollective(s, 1024); err == nil {
			t.Errorf("case %d: expected error for invalid spec %+v", i, s)
		}
	}

	validSpec := MultiRackClusterSpec{
		NumRacks:             2,
		Rack:                 racktopology.GB300NVL72,
		IntraRackBWGBps:      900,
		InterRackRDMA_BWGBps: 100,
	}
	if _, err := PlanMultiRackHierarchicalCollective(validSpec, 0); err == nil {
		t.Error("expected error for zero payloadBytes")
	}
	if _, err := PlanElasticRankMigration(validSpec, -1, 100); err == nil {
		t.Error("expected error for negative failedRank")
	}
	if _, err := PlanElasticRankMigration(validSpec, 144, 100); err == nil {
		t.Error("expected error for out-of-range failedRank")
	}
	if _, err := PlanElasticRankMigration(validSpec, 0, 0); err == nil {
		t.Error("expected error for zero activeDecodeStreams")
	}
}

// TestElasticFailoverOtherTray checks that a failed rank's replacement and
// shard owners are on another tray of its rack, since a tray fails as a
// unit, and that the replacement keeps the failed rank's slot.
func TestElasticFailoverOtherTray(t *testing.T) {
	spare := racktopology.GB300NVL72
	spare.SpareTrays = 2
	for _, tt := range []struct {
		name   string
		rack   racktopology.Topology
		racks  int
		failed int
		want   int
	}{
		{"tray 0 slot 0", racktopology.GB300NVL72, 4, 0, 4},
		{"tray 0 slot 1", racktopology.GB300NVL72, 4, 1, 5},
		{"tray 0 last slot", racktopology.GB300NVL72, 4, 3, 7},
		{"rack 2 tray 0", racktopology.GB300NVL72, 4, 145, 149},
		{"mid tray", racktopology.GB200NVL72, 1, 42, 46},
		{"last tray wraps", racktopology.GB300NVL72, 4, 69, 1},
		{"last rank wraps", racktopology.GB300NVL72, 4, 287, 219},
		{"active to first spare", spare, 1, 9, 65},
		{"first spare to last spare", spare, 1, 64, 68},
		{"last spare wraps", spare, 1, 71, 3},
		{"two trays", racktopology.Topology{Trays: 2, GPUsPerTray: 2}, 1, 3, 1},
		{"one tray per rack", racktopology.Topology{Trays: 1, GPUsPerTray: 4}, 3, 10, 2},
	} {
		t.Run(tt.name, func(t *testing.T) {
			spec := MultiRackClusterSpec{NumRacks: tt.racks, Rack: tt.rack, IntraRackBWGBps: 900, InterRackRDMA_BWGBps: 100}
			rc, err := PlanElasticRankMigration(spec, tt.failed, 1024)
			if err != nil {
				t.Fatal(err)
			}
			if rc.ReplacementRank != tt.want {
				t.Errorf("ReplacementRank = %d, want %d", rc.ReplacementRank, tt.want)
			}
			n := tt.rack.GPUs()
			tray := func(r int) int { return r/n*tt.rack.Trays + tt.rack.Tray(r%n) }
			if tray(rc.ReplacementRank) == tray(tt.failed) {
				t.Errorf("ReplacementRank %d shares tray %d with failed rank %d", rc.ReplacementRank, tray(tt.failed), tt.failed)
			}
			var owners []int
			for _, sr := range rc.ShardReRoutes {
				if tray(sr.NewOwnerRank) == tray(tt.failed) {
					t.Errorf("shard %d owner %d shares tray %d with failed rank %d", sr.ShardID, sr.NewOwnerRank, tray(tt.failed), tt.failed)
				}
				owners = append(owners, sr.NewOwnerRank)
			}
			if len(slices.Compact(slices.Sorted(slices.Values(owners)))) != len(owners) {
				t.Errorf("shard owners %v repeat a rank", owners)
			}
		})
	}
}

func TestElasticFailoverNoOtherTray(t *testing.T) {
	spec := MultiRackClusterSpec{NumRacks: 1, Rack: racktopology.Topology{Trays: 1, GPUsPerTray: 4}, IntraRackBWGBps: 900, InterRackRDMA_BWGBps: 100}
	if rc, err := PlanElasticRankMigration(spec, 1, 64); err == nil {
		t.Errorf("1 rack of 1 tray: replacement %d, want an error", rc.ReplacementRank)
	}
}
