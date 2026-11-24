package timeline

import (
	"testing"

	"github.com/tmc/lib/nvidia/cupti"
)

func TestAnalyzeLaunchesAndGraphsSpeculativePhases(t *testing.T) {
	records := Records{
		Ranges: []Range{
			// Optional SGLang NVTX markers for draft, verify, rollback.
			{Journal: "j0", Process: 10, Thread: 1, Name: "sglang/eagle_draft_step", Start: 1_000_000, End: 1_100_000},
			{Journal: "j0", Process: 10, Thread: 1, Name: "sglang/target_verify", Start: 1_200_000, End: 1_400_000},
			{Journal: "j0", Process: 10, Thread: 1, Name: `cudaprof:v1 {"phase":"decode","spec_stage":"rollback","spec_algo":"eagle","draft_tokens":4,"accepted_tokens":2}`, Start: 1_500_000, End: 1_600_000},
		},
		Calls: []Call{
			// Graph 101: draft model graph replay (corr 10)
			{Journal: "j0", Process: 10, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 10, Start: 1_005_000, End: 1_010_000},
			// Graph 102: verify graph replay with verify_tree_greedy + SpecTpSync (corr 11)
			{Journal: "j0", Process: 10, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 11, Start: 1_205_000, End: 1_210_000},
			// Graph 103: verify graph replay classified solely by constituent kernel tree_speculative_sampling (no NVTX) (corr 12)
			{Journal: "j0", Process: 10, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuGraphLaunch), Correlation: 12, Start: 2_000_000, End: 2_005_000},
			// Eager rollback kernel launch (corr 13)
			{Journal: "j0", Process: 10, Thread: 1, Domain: "driver", CallbackID: uint32(cupti.DriverCBIDCuLaunchKernel), Correlation: 13, Start: 1_510_000, End: 1_515_000},
		},
		Activities: []Activity{
			// Draft graph 101: draft-model kernel + neutral GEMM
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "eagle_draft_decode_kernel", Start: 1_010_000, End: 1_040_000, Correlation: 10, GraphID: 101},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "nvjet_bf16_16x64_gemm", Start: 1_040_000, End: 1_060_000, Correlation: 10, GraphID: 101},

			// Verify graph 102: decode-like attention + verify_tree_greedy + SpecTpSync
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "BatchDecodeWithPagedKVCacheKernel", Start: 1_210_000, End: 1_270_000, Correlation: 11, GraphID: 102},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "verify_tree_greedy_kernel", Start: 1_270_000, End: 1_300_000, Correlation: 11, GraphID: 102},
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "SpecTpSync_broadcast", Start: 1_300_000, End: 1_320_000, Correlation: 11, GraphID: 102},

			// Verify graph 103 (no NVTX): tree_speculative_sampling
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "tree_speculative_sampling_kernel", Start: 2_010_000, End: 2_050_000, Correlation: 12, GraphID: 103},

			// Eager rollback kernel
			{Journal: "j0", Device: 0, Subtype: "kernel", Name: "kv_cache_rollback_kernel", Start: 1_520_000, End: 1_545_000, Correlation: 13},
		},
	}

	launches := AnalyzeLaunches(records, LaunchOptions{})
	dr := launches.PhaseStats(PhaseDraft)
	if dr.GraphReplays != 1 || dr.GraphedKernels != 2 || dr.GPUNanos != 50_000 {
		t.Errorf("launches draft = %+v, want replays=1 graphed=2 gpu_nanos=50000", dr)
	}
	vr := launches.PhaseStats(PhaseVerify)
	if vr.GraphReplays != 2 || vr.GraphedKernels != 4 || vr.GPUNanos != 150_000 {
		t.Errorf("launches verify = %+v, want replays=2 graphed=4 gpu_nanos=150000", vr)
	}
	rb := launches.PhaseStats(PhaseRollback)
	if rb.EagerKernels != 1 || rb.GraphedKernels != 0 || rb.GPUNanos != 25_000 {
		t.Errorf("launches rollback = %+v, want eager=1 graphed=0 gpu_nanos=25000", rb)
	}

	graphs := AnalyzeRecordsGraphs(records, GraphAnalysisOptions{})
	phaseByGraph := make(map[uint32]Phase)
	for _, g := range graphs.Graphs {
		phaseByGraph[g.GraphID] = g.Phase
	}
	if phaseByGraph[101] != PhaseDraft {
		t.Errorf("graph 101 phase = %q, want %q", phaseByGraph[101], PhaseDraft)
	}
	if phaseByGraph[102] != PhaseVerify {
		t.Errorf("graph 102 phase = %q, want %q", phaseByGraph[102], PhaseVerify)
	}
	if phaseByGraph[103] != PhaseVerify {
		t.Errorf("graph 103 phase = %q, want %q", phaseByGraph[103], PhaseVerify)
	}

	var foundDraft, foundVerify bool
	for _, ps := range graphs.Phases {
		if ps.Phase == PhaseDraft && ps.Graphs == 1 && ps.GPUNanos == 50_000 {
			foundDraft = true
		}
		if ps.Phase == PhaseVerify && ps.Graphs == 2 && ps.GPUNanos == 150_000 {
			foundVerify = true
		}
	}
	if !foundDraft || !foundVerify {
		t.Errorf("graphs.Phases = %+v, want draft(1, 50000) and verify(2, 150000)", graphs.Phases)
	}
}
