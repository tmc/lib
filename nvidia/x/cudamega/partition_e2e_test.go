package cudamega_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaflightrecorder"
	"github.com/tmc/lib/nvidia/x/cudamega"
	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/cudaroofline"
	"github.com/tmc/lib/nvidia/x/nccldev"
)

func buildPipelineTestTrace(tmaDur, mmaDur uint64) *iket.Trace {
	tmaEnd := uint64(1000) + tmaDur
	mmaStart := tmaEnd + 500
	mmaEnd := mmaStart + mmaDur
	markTs := mmaEnd + 100
	tr := &cudaprofile.Trace{
		Events: []cudaprofile.Event{
			{Start: 1000, End: tmaEnd, Block: 0, Warp: 0, ID: 1},
			{Start: mmaStart, End: mmaEnd, Block: 0, Warp: 0, ID: 2},
			{Start: markTs, End: markTs, Block: 0, Warp: 0, ID: 3},
		},
	}
	names := map[uint16]string{
		1: "tma_load",
		2: "mma_compute",
		3: "gin_signal_sent",
	}
	it, err := iket.FromSpanTrace(tr, "megakernel_step", [3]int{1, 1, 1}, [3]int{128, 1, 1}, names)
	if err != nil {
		panic(err)
	}
	return it
}

func TestRunIKETEndToEndPipeline(t *testing.T) {
	baseline := buildPipelineTestTrace(10000, 20000)
	candidate := buildPipelineTestTrace(6000, 12000)

	dag, err := iket.NewDAG("step_dag")
	if err != nil {
		t.Fatalf("NewDAG: %v", err)
	}
	if err := dag.AddEdge("tma_load", "mma_compute", "tile", "mbarrier"); err != nil {
		t.Fatalf("AddEdge: %v", err)
	}

	model, err := cudaroofline.NewModel("sm_121a", cudaroofline.DeviceResident)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	work := map[string]cudaroofline.RegionWork{
		"tma_load":    {FLOPs: 0, Bytes: 2_000_000},
		"mma_compute": {FLOPs: 500_000_000, Bytes: 2_000_000},
	}
	policy := cudaflightrecorder.IKETTriggerPolicy{
		DAG: dag,
		MaxRegionP99Ns: map[string]uint64{
			"tma_load":    50_000,
			"mma_compute": 50_000,
		},
	}
	ginDesc := &nccldev.GinDescriptor{
		WindowIndex:  0,
		Context:      0,
		SignalCount:  2,
		CounterCount: 2,
	}

	rep, flowBytes, err := cudamega.RunIKETEndToEndPipeline(
		baseline,
		candidate,
		dag,
		"",
		model,
		work,
		policy,
		ginDesc,
	)
	if err != nil {
		t.Fatalf("RunIKETEndToEndPipeline: %v", err)
	}
	if rep == nil || rep.Bundle == nil || rep.CriticalPath == nil || rep.Comparison == nil || rep.Incident == nil {
		t.Fatalf("RunIKETEndToEndPipeline returned incomplete report: %+v", rep)
	}
	if rep.Bundle.DAGViolations != 0 {
		t.Errorf("Bundle.DAGViolations = %d, want 0", rep.Bundle.DAGViolations)
	}
	if len(rep.Bundle.RooflinePoints) != 2 {
		t.Errorf("len(Bundle.RooflinePoints) = %d, want 2", len(rep.Bundle.RooflinePoints))
	}
	if !rep.Bundle.HasGINDescriptor {
		t.Error("Bundle.HasGINDescriptor = false, want true")
	}
	if rep.CriticalPath.MakespanNs != 18000 || rep.CriticalPath.BottleneckRegion != "mma_compute" {
		t.Errorf("CriticalPath = %+v, want makespan=18000 bottleneck=mma_compute", rep.CriticalPath)
	}
	if !(rep.Comparison.OverallSpeedup > 1.0) {
		t.Errorf("Comparison.OverallSpeedup = %f, want > 1.0", rep.Comparison.OverallSpeedup)
	}
	if rep.Incident.Triggered {
		t.Errorf("Incident.Triggered = true (%s), want false", rep.Incident.Reason)
	}
	if rep.PerfettoFlowBytes != len(flowBytes) || len(flowBytes) == 0 {
		t.Errorf("PerfettoFlowBytes = %d, len(flowBytes) = %d", rep.PerfettoFlowBytes, len(flowBytes))
	}
	if !strings.Contains(string(flowBytes), `"iket_flow"`) {
		t.Errorf("Perfetto flow JSON missing \"iket_flow\":\n%s", string(flowBytes))
	}

	// Error validation cases.
	errCases := []struct {
		name      string
		baseline  *iket.Trace
		candidate *iket.Trace
		dag       *iket.DAG
		scope     iket.DAGScope
		ginDesc   *nccldev.GinDescriptor
	}{
		{
			name:      "nil_candidate",
			candidate: nil,
			dag:       dag,
		},
		{
			name:      "nil_dag",
			candidate: candidate,
			dag:       nil,
		},
		{
			name:      "invalid_scope",
			candidate: candidate,
			dag:       dag,
			scope:     iket.DAGScope("invalid_scope"),
		},
		{
			name:      "invalid_gin_descriptor",
			candidate: candidate,
			dag:       dag,
			ginDesc:   &nccldev.GinDescriptor{WindowIndex: -1},
		},
	}

	for _, tc := range errCases {
		t.Run("error_"+tc.name, func(t *testing.T) {
			if _, _, err := cudamega.RunIKETEndToEndPipeline(
				tc.baseline,
				tc.candidate,
				tc.dag,
				tc.scope,
				model,
				work,
				policy,
				tc.ginDesc,
			); err == nil {
				t.Fatalf("expected error for %s, got nil", tc.name)
			}
		})
	}
}

func TestEndToEndMegakernelGINIKETLifecycle(t *testing.T) {
	baseSplit := cudamega.RoleSplit{
		TrainSMs:      36,
		ServeSMs:      8,
		SimSMs:        4,
		BlocksPerSM:   1,
		ThreadsPerCTA: 128,
	}
	baseProg, err := cudamega.DefaultPartitionedProgram(baseSplit, 6, 4, 3)
	if err != nil {
		t.Fatalf("DefaultPartitionedProgram(base): %v", err)
	}

	ginSpec := cudamega.GINCollectiveSpec{
		Desc: nccldev.GinDescriptor{
			WindowIndex:  0,
			Context:      0,
			Signal0:      0,
			SignalCount:  4,
			Counter0:     0,
			CounterCount: 2,
		},
		NRanks:           2,
		PeerRank:         1,
		DataWindowSlot:   0,
		SignalWindowSlot: 1,
	}

	baseTrace, err := baseProg.SimulateGINIKETTrace(ginSpec)
	if err != nil {
		t.Fatalf("SimulateGINIKETTrace(base): %v", err)
	}
	dag, err := baseProg.GINIKETDAG(ginSpec)
	if err != nil {
		t.Fatalf("GINIKETDAG: %v", err)
	}

	reb, err := cudamega.RecommendRoleSplitIKET(baseSplit, baseTrace, cudamega.RoleSplitTarget{
		TotalSMs:      baseSplit.TotalSMs(),
		MaxServeP99Ns: 100,
		MaxSimP99Ns:   1000,
		MinTrainSMs:   4,
		MinServeSMs:   2,
		MinSimSMs:     2,
	})
	if err != nil {
		t.Fatalf("RecommendRoleSplitIKET: %v", err)
	}
	if !reb.Changed || !(reb.Recommended.ServeSMs > baseSplit.ServeSMs) {
		t.Fatalf("RecommendRoleSplitIKET did not increase ServeSMs: %+v", reb)
	}

	candProg, err := cudamega.NewPartitionedProgram(
		reb.Recommended,
		baseProg.TrainPhases,
		baseProg.ServePhases,
		baseProg.SimPhases,
		baseProg.TrainSteps,
		baseProg.ServeTokens,
		baseProg.SimFrames,
	)
	if err != nil {
		t.Fatalf("NewPartitionedProgram(cand): %v", err)
	}
	candTrace, err := candProg.SimulateGINIKETTrace(ginSpec)
	if err != nil {
		t.Fatalf("SimulateGINIKETTrace(cand): %v", err)
	}

	model, err := cudaroofline.NewModel("sm_121a", cudaroofline.DeviceResident)
	if err != nil {
		t.Fatalf("NewModel: %v", err)
	}
	work := map[string]cudaroofline.RegionWork{
		"train_Forward":       {FLOPs: 400_000_000, Bytes: 2_000_000, PerInvocation: true},
		"train_GINGradSync":   {FLOPs: 0, Bytes: 1_000_000, PerInvocation: true},
		"serve_DecodeProj":    {FLOPs: 150_000_000, Bytes: 1_000_000, PerInvocation: true},
		"serve_GINExpertSync": {FLOPs: 0, Bytes: 500_000, PerInvocation: true},
		"sim_RaycastColumns":  {FLOPs: 80_000_000, Bytes: 500_000, PerInvocation: true},
	}
	policy := cudaflightrecorder.IKETTriggerPolicy{
		DAG: dag,
		MaxRegionP99Ns: map[string]uint64{
			"serve_DecodeProj":    10_000,
			"serve_GINExpertSync": 10_000,
		},
	}

	rep, flowBytes, err := cudamega.RunIKETEndToEndPipeline(
		baseTrace,
		candTrace,
		dag,
		iket.ScopeWarp,
		model,
		work,
		policy,
		&ginSpec.Desc,
	)
	if err != nil {
		t.Fatalf("RunIKETEndToEndPipeline: %v", err)
	}
	if rep == nil || rep.Bundle == nil || rep.CriticalPath == nil || rep.Comparison == nil || rep.Incident == nil {
		t.Fatalf("incomplete end-to-end report: %+v", rep)
	}
	if rep.Bundle.DAGViolations != 0 {
		t.Errorf("Bundle.DAGViolations = %d, want 0", rep.Bundle.DAGViolations)
	}
	if !rep.Bundle.HasGINDescriptor {
		t.Error("Bundle.HasGINDescriptor = false, want true")
	}
	if len(rep.CriticalPath.CriticalChain) == 0 {
		t.Error("CriticalPath.CriticalChain is empty")
	}
	if rep.Comparison.BaselineViolations != 0 || rep.Comparison.CandidateViolations != 0 {
		t.Errorf("Comparison violations = (%d, %d), want (0, 0)",
			rep.Comparison.BaselineViolations, rep.Comparison.CandidateViolations)
	}
	if len(rep.Comparison.Regions) == 0 || len(rep.Comparison.Edges) == 0 {
		t.Errorf("Comparison regions=%d edges=%d, want non-empty",
			len(rep.Comparison.Regions), len(rep.Comparison.Edges))
	}
	if len(rep.Bundle.RooflinePoints) != len(work) {
		t.Errorf("len(RooflinePoints) = %d, want %d", len(rep.Bundle.RooflinePoints), len(work))
	}
	if rep.Incident.Triggered {
		t.Errorf("Incident.Triggered = true (%s), want false", rep.Incident.Reason)
	}
	if !strings.Contains(string(flowBytes), `"iket_flow"`) {
		t.Errorf("Perfetto flow JSON missing \"iket_flow\"")
	}
}

func ExampleRunIKETEndToEndPipeline() {
	baseline := buildPipelineTestTrace(10000, 20000)
	candidate := buildPipelineTestTrace(5000, 10000)

	dag, err := iket.NewDAG("step_dag")
	if err != nil {
		panic(err)
	}
	if err := dag.AddEdge("tma_load", "mma_compute", "tile", "mbarrier"); err != nil {
		panic(err)
	}
	model, err := cudaroofline.NewModel("sm_121a", cudaroofline.DeviceResident)
	if err != nil {
		panic(err)
	}
	work := map[string]cudaroofline.RegionWork{
		"tma_load":    {FLOPs: 0, Bytes: 2_000_000},
		"mma_compute": {FLOPs: 500_000_000, Bytes: 2_000_000},
	}
	policy := cudaflightrecorder.IKETTriggerPolicy{
		DAG:            dag,
		MaxRegionP99Ns: map[string]uint64{"mma_compute": 50_000},
	}
	ginDesc := &nccldev.GinDescriptor{WindowIndex: 0, Context: 0, SignalCount: 2, CounterCount: 2}

	rep, flowBytes, err := cudamega.RunIKETEndToEndPipeline(
		baseline,
		candidate,
		dag,
		iket.ScopeWarp,
		model,
		work,
		policy,
		ginDesc,
	)
	if err != nil {
		panic(err)
	}
	fmt.Printf("makespan=%d bottleneck=%s speedup=%.1fx pts=%d triggered=%v flow=%v\n",
		rep.CriticalPath.MakespanNs,
		rep.CriticalPath.BottleneckRegion,
		rep.Comparison.OverallSpeedup,
		len(rep.Bundle.RooflinePoints),
		rep.Incident.Triggered,
		strings.Contains(string(flowBytes), `"iket_flow"`),
	)
	// Output:
	// makespan=15000 bottleneck=mma_compute speedup=2.0x pts=2 triggered=false flow=true
}
