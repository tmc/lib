package qualify

import (
	"errors"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaprofile"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
	"github.com/tmc/lib/nvidia/x/egraph"
	"github.com/tmc/lib/nvidia/x/egraph/cudalower"
)

func TestObserveIKETTraceShiftsBeam(t *testing.T) {
	bGraph, root := buildTransformerFFNGraph(64, 256, 256)
	g := bGraph.G

	// 1. Baseline uncalibrated extraction.
	uncalModel := NewCalibratedCostModel(nil)
	uncalBeam, err := ExtractCalibratedStructuralBeam(g, root, 8, uncalModel)
	if err != nil {
		t.Fatalf("ExtractCalibratedStructuralBeam (uncalibrated): %v", err)
	}
	if len(uncalBeam) < 2 {
		t.Fatalf("expected >= 2 beam candidates, got %d", len(uncalBeam))
	}
	uncalTop := uncalBeam[0]

	// Find an alternative candidate that uses mma_sync (wgmma=false) instead of wgmma=true.
	altIdx := -1
	for i, c := range uncalBeam {
		if i == 0 || c.Plan == nil {
			continue
		}
		for _, st := range c.Plan.Kernels {
			if st.Tile != nil && !st.Tile.WGMMA {
				altIdx = i
				break
			}
		}
		if altIdx >= 0 {
			break
		}
	}
	if altIdx < 0 {
		t.Fatalf("no wgmma=false alternative found in beam of %d candidates", len(uncalBeam))
	}
	altCand := uncalBeam[altIdx]

	dag, err := iket.NewDAG("ffn_prefill_dag")
	if err != nil {
		t.Fatal(err)
	}
	if err := dag.AddEdge("tma_load_stage", "wgmma_main_stage", "smem_pipe", "mbarrier"); err != nil {
		t.Fatal(err)
	}

	bindings := []IKETRegionBinding{
		{
			Region:         "tma_load_stage",
			EClass:         root,
			ChosenENode:    "tile_Load",
			FusedMembers:   []string{"tile_Load"},
			Node:           egraph.ENode{Op: "tile_Load", Data: "tma"},
			Shape:          []int{64, 256, 256},
			Stage:          "stage_0_tma",
			AnalyticalCost: 500.0,
		},
		{
			Region:         "wgmma_main_stage",
			EClass:         root,
			ChosenENode:    cudalower.OpGEMM,
			FusedMembers:   []string{cudalower.OpGEMM, "fn:(silu $0)"},
			Node:           egraph.ENode{Op: cudalower.OpGEMM, Data: "wgmma=true", Children: []egraph.Id{1, 2, 3}},
			Op:             "tile_gemm",
			ScheduleKey:    "wgmma=true",
			Shape:          []int{64, 256, 256},
			Stage:          uncalTop.PlanSignature,
			AnalyticalCost: 1500.0,
		},
		{
			// Unmeasured alternative schedule: 0 ranges in trace -> must keep Multiplier == 1.0.
			Region:         "mma_sync_alt_stage",
			EClass:         root,
			ChosenENode:    cudalower.OpGEMM,
			FusedMembers:   []string{cudalower.OpGEMM},
			Node:           egraph.ENode{Op: cudalower.OpGEMM, Data: "wgmma=false", Children: []egraph.Id{1, 2, 3}},
			Op:             "tile_gemm",
			ScheduleKey:    "wgmma=false",
			Shape:          []int{64, 256, 256},
			Stage:          altCand.PlanSignature,
			AnalyticalCost: 1800.0,
		},
	}

	makeTrace := func(wgmmaDurNs, barrierWaitGapNs uint64) *iket.Trace {
		t0 := uint64(10_000)
		t1 := t0 + 500
		t2 := t1 + barrierWaitGapNs
		t3 := t2 + wgmmaDurNs
		tr := &cudaprofile.Trace{
			Config: cudaprofile.Config{Rings: 1, Capacity: 8},
			Events: []cudaprofile.Event{
				{Start: t0, End: t1, Block: 0, Warp: 0, ID: 1},
				{Start: t2, End: t3, Block: 0, Warp: 0, ID: 2},
			},
		}
		it, err := iket.FromSpanTraceWithInfo(tr, iket.LaunchInfo{
			KernelName: "ffn_prefill_mega",
			Grid:       [3]int{1, 1, 1},
			Block:      [3]int{256, 1, 1},
			Names: map[uint16]string{
				1: "tma_load_stage",
				2: "wgmma_main_stage",
			},
		})
		if err != nil {
			t.Fatalf("FromSpanTraceWithInfo: %v", err)
		}
		return it
	}

	// 2. Control: without planted slow region (measured == analytical 1500 ns, 0 wait gap),
	// the original analytical pick holds.
	ctrlTrace := makeTrace(1500, 0)
	ctrlModel := NewCalibratedCostModel(nil)
	if err := ctrlModel.ObserveIKETTrace(ctrlTrace, dag, bindings); err != nil {
		t.Fatalf("ObserveIKETTrace (control): %v", err)
	}
	if got := ctrlModel.Multiplier("tile_gemm", "wgmma=true"); got != 1.0 {
		t.Fatalf("control Multiplier(tile_gemm, wgmma=true) = %v, want 1.0", got)
	}
	if got := ctrlModel.Multiplier("tile_gemm", "wgmma=false"); got != 1.0 {
		t.Fatalf("control unmeasured Multiplier(tile_gemm, wgmma=false) = %v, want 1.0", got)
	}
	ctrlBeam, err := ExtractCalibratedStructuralBeam(g, root, 8, ctrlModel)
	if err != nil {
		t.Fatalf("ExtractCalibratedStructuralBeam (control): %v", err)
	}
	if ctrlBeam[0].PlanSignature != uncalTop.PlanSignature {
		t.Fatalf("control top-1 signature = %s, want original analytical pick %s",
			ctrlBeam[0].PlanSignature, uncalTop.PlanSignature)
	}

	// 3. Planted slow region: wgmma_main_stage takes 9,000 ns + 3,000 ns incoming
	// mbarrier wait gap = 12,000 ns vs 1,500 ns analytical (ratio = 0.125).
	slowTrace := makeTrace(9000, 3000)

	runExtraction := func(feedConnected bool) ([]StructuralBeamCandidate, *CalibratedCostModel) {
		cal := NewCalibratedCostModel(nil)
		if feedConnected {
			if err := cal.ObserveIKETTrace(slowTrace, dag, bindings); err != nil {
				t.Fatalf("ObserveIKETTrace (planted slow): %v", err)
			}
		}
		beam, err := ExtractCalibratedStructuralBeam(g, root, 8, cal)
		if err != nil {
			t.Fatalf("ExtractCalibratedStructuralBeam: %v", err)
		}
		return beam, cal
	}

	calBeam, calModel := runExtraction(true)
	if got := calModel.Multiplier("tile_gemm", "wgmma=true"); !(got > 1.0) {
		t.Fatalf("planted slow Multiplier(tile_gemm, wgmma=true) = %v, want > 1.0", got)
	}
	if got := calModel.Multiplier("tile_gemm", "fn:(silu $0)@64x256x256"); !(got > 1.0) {
		t.Fatalf("planted slow absorbed member Multiplier(tile_gemm, fn:(silu $0)@64x256x256) = %v, want > 1.0", got)
	}
	// Unmeasured alternative schedule must keep Multiplier == 1.0.
	if got := calModel.Multiplier("tile_gemm", "wgmma=false"); got != 1.0 {
		t.Fatalf("unmeasured alternative Multiplier(tile_gemm, wgmma=false) = %v, want 1.0", got)
	}
	if calBeam[0].PlanSignature == uncalTop.PlanSignature {
		t.Fatalf("planted slow region in IKETTrace did not change top extracted program (still %s)",
			calBeam[0].PlanSignature)
	}

	// 4. Mutation control: disconnecting ObserveIKETTrace feed must fail to shift the top program.
	disconnectedBeam, _ := runExtraction(false)
	if disconnectedBeam[0].PlanSignature != uncalTop.PlanSignature {
		t.Fatalf("mutation control: disconnected ObserveIKETTrace unexpectedly shifted top program to %s",
			disconnectedBeam[0].PlanSignature)
	}
}

func TestObserveIKETTraceValidation(t *testing.T) {
	tr := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 4},
		Events: []cudaprofile.Event{{Start: 100, End: 200, Block: 0, Warp: 0, ID: 1}},
	}
	it, err := iket.FromSpanTraceWithInfo(tr, iket.LaunchInfo{
		KernelName: "k",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{32, 1, 1},
		Names:      map[uint16]string{1: "r0"},
	})
	if err != nil {
		t.Fatal(err)
	}
	var nilModel *CalibratedCostModel
	if err := nilModel.ObserveIKETTrace(it, nil, []IKETRegionBinding{{Region: "r0", Op: "op", AnalyticalCost: 100}}); err == nil {
		t.Fatal("expected error on nil CalibratedCostModel")
	}
	cal := NewCalibratedCostModel(nil)
	if err := cal.ObserveIKETTrace(nil, nil, []IKETRegionBinding{{Region: "r0", Op: "op", AnalyticalCost: 100}}); err == nil {
		t.Fatal("expected error on nil IKETTrace")
	}
	if err := cal.ObserveIKETTrace(it, nil, nil); err == nil {
		t.Fatal("expected error on empty bindings")
	}
	if err := cal.ObserveIKETTrace(it, nil, []IKETRegionBinding{{Region: "r0", Op: "op", AnalyticalCost: 0}}); err == nil {
		t.Fatal("expected error on non-positive AnalyticalCost")
	}
	if err := cal.ObserveIKETTrace(it, nil, []IKETRegionBinding{{Region: "r0", AnalyticalCost: 100}}); err == nil {
		t.Fatal("expected error on binding without ENode/Op or ScheduleKey")
	}
}

func TestObserveIKETTraceRejectsDAGViolations(t *testing.T) {
	bGraph, root := buildTransformerFFNGraph(64, 256, 256)
	g := bGraph.G

	uncalBeam, err := ExtractCalibratedStructuralBeam(g, root, 4, NewCalibratedCostModel(nil))
	if err != nil {
		t.Fatalf("ExtractCalibratedStructuralBeam: %v", err)
	}
	if len(uncalBeam) < 2 {
		t.Fatalf("expected >= 2 beam candidates, got %d", len(uncalBeam))
	}

	dag, err := iket.NewDAG("ffn_barrier_dag")
	if err != nil {
		t.Fatal(err)
	}
	if err := dag.AddEdge("tma_load_stage", "wgmma_main_stage", "smem_pipe", "mbarrier"); err != nil {
		t.Fatal(err)
	}

	bindings := []IKETRegionBinding{
		{
			Region:         "tma_load_stage",
			EClass:         root,
			Node:           egraph.ENode{Op: "tile_Load", Data: "tma"},
			Shape:          []int{64, 256, 256},
			AnalyticalCost: 500.0,
		},
		{
			Region:         "wgmma_main_stage",
			EClass:         root,
			Node:           egraph.ENode{Op: cudalower.OpGEMM, Data: "wgmma=true", Children: []egraph.Id{1, 2, 3}},
			Op:             "tile_gemm",
			ScheduleKey:    "wgmma=true",
			Shape:          []int{64, 256, 256},
			Stage:          uncalBeam[0].PlanSignature,
			AnalyticalCost: 1500.0,
		},
	}

	// Candidate 0 trace violates DAG: consumer wgmma_main_stage starts at t=1100
	// before producer tma_load_stage finishes at t=1500 (gap = -400 ns < -32 ns tolerance).
	violatingRaw := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 8},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1500, Block: 0, Warp: 0, ID: 1},
			{Start: 1100, End: 1400, Block: 0, Warp: 1, ID: 2},
		},
	}
	violatingTrace, err := iket.FromSpanTraceWithInfo(violatingRaw, iket.LaunchInfo{
		KernelName: "ffn_violating",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{256, 1, 1},
		Names: map[uint16]string{
			1: "tma_load_stage",
			2: "wgmma_main_stage",
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	// Candidate 1 trace satisfies DAG: consumer starts at t=1600 after producer ends at t=1500.
	validRaw := &cudaprofile.Trace{
		Config: cudaprofile.Config{Rings: 1, Capacity: 8},
		Events: []cudaprofile.Event{
			{Start: 1000, End: 1500, Block: 0, Warp: 0, ID: 1},
			{Start: 1600, End: 3100, Block: 0, Warp: 1, ID: 2},
		},
	}
	validTrace, err := iket.FromSpanTraceWithInfo(validRaw, iket.LaunchInfo{
		KernelName: "ffn_valid",
		Grid:       [3]int{1, 1, 1},
		Block:      [3]int{256, 1, 1},
		Names: map[uint16]string{
			1: "tma_load_stage",
			2: "wgmma_main_stage",
		},
	})
	if err != nil {
		t.Fatal(err)
	}

	// 1. ObserveIKETTrace must reject the violating trace with ErrIKETDAGViolation
	// and leave the cost model uncalibrated (Multiplier == 1.0).
	cal := NewCalibratedCostModel(nil)
	err = cal.ObserveIKETTrace(violatingTrace, dag, bindings)
	if !errors.Is(err, ErrIKETDAGViolation) {
		t.Fatalf("ObserveIKETTrace(violatingTrace) error = %v, want errors.Is(_, ErrIKETDAGViolation)", err)
	}
	if got := cal.Multiplier("tile_gemm", "wgmma=true"); got != 1.0 {
		t.Fatalf("Multiplier after rejected violating trace = %v, want 1.0 (unmodified)", got)
	}

	// 2. QualifyCandidateIKETTrace and FilterCandidatesByIKETDAG must reject the
	// violating candidate and select only the valid candidate.
	if err := QualifyCandidateIKETTrace(violatingTrace, dag); !errors.Is(err, ErrIKETDAGViolation) {
		t.Fatalf("QualifyCandidateIKETTrace(violatingTrace) = %v, want ErrIKETDAGViolation", err)
	}
	if err := QualifyCandidateIKETTrace(validTrace, dag); err != nil {
		t.Fatalf("QualifyCandidateIKETTrace(validTrace) unexpected error: %v", err)
	}

	kept, err := FilterCandidatesByIKETDAG([]IKETCandidateTrace{
		{Candidate: uncalBeam[0], Trace: violatingTrace},
		{Candidate: uncalBeam[1], Trace: validTrace},
	}, dag)
	if err != nil {
		t.Fatalf("FilterCandidatesByIKETDAG: %v", err)
	}
	if len(kept) != 1 || kept[0].PlanSignature != uncalBeam[1].PlanSignature {
		t.Fatalf("FilterCandidatesByIKETDAG kept %d candidates, want only valid candidate %s",
			len(kept), uncalBeam[1].PlanSignature)
	}
}
