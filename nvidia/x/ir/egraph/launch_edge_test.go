package egraph_test

import (
	"fmt"
	"strings"
	"testing"

	cudakernel "github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/tile/mega"
)

func TestPDLEdgeSpecValidate(t *testing.T) {
	tests := []struct {
		name    string
		spec    egraph.PDLEdgeSpec
		wantErr string
	}{
		{
			name:    "empty_dep_tensors",
			spec:    egraph.PDLEdgeSpec{PreambleWork: true, BatchM: 32},
			wantErr: "dep_tensor",
		},
		{
			name:    "blank_dep_tensor_name",
			spec:    egraph.PDLEdgeSpec{DepTensors: []string{"act", ""}, PreambleWork: true, BatchM: 32},
			wantErr: "empty",
		},
		{
			name:    "zero_batch_m",
			spec:    egraph.PDLEdgeSpec{DepTensors: []string{"act"}, PreambleWork: true, BatchM: 0},
			wantErr: "BatchM",
		},
		{
			name:    "negative_max_m",
			spec:    egraph.PDLEdgeSpec{DepTensors: []string{"act"}, PreambleWork: true, MaxM: -1, BatchM: 16},
			wantErr: "MaxM",
		},
		{
			name:    "batch_m_exceeds_default_256",
			spec:    egraph.PDLEdgeSpec{DepTensors: []string{"act"}, PreambleWork: true, BatchM: 257},
			wantErr: "exceeds MaxM 256",
		},
		{
			name:    "batch_m_512_rejected",
			spec:    egraph.PDLEdgeSpec{DepTensors: []string{"act"}, PreambleWork: true, BatchM: 512},
			wantErr: "exceeds MaxM 256",
		},
		{
			name:    "batch_m_exceeds_custom_max_m",
			spec:    egraph.PDLEdgeSpec{DepTensors: []string{"act"}, PreambleWork: true, MaxM: 128, BatchM: 129},
			wantErr: "exceeds MaxM 128",
		},
		{
			name: "accept_m_1",
			spec: egraph.PDLEdgeSpec{DepTensors: []string{"act"}, PreambleWork: true, BatchM: 1},
		},
		{
			name: "accept_m_32",
			spec: egraph.PDLEdgeSpec{DepTensors: []string{"act"}, PreambleWork: true, BatchM: 32},
		},
		{
			name: "accept_m_256",
			spec: egraph.PDLEdgeSpec{DepTensors: []string{"act", "norm_out"}, PreambleWork: true, BatchM: 256},
		},
		{
			name: "accept_custom_max_m_128",
			spec: egraph.PDLEdgeSpec{DepTensors: []string{"act"}, PreambleWork: true, MaxM: 128, BatchM: 128},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.spec.Validate()
			if tc.wantErr != "" {
				if err == nil || !strings.Contains(err.Error(), tc.wantErr) {
					t.Fatalf("Validate() = %v, want error containing %q", err, tc.wantErr)
				}
				return
			}
			if err != nil {
				t.Fatalf("Validate() unexpected error: %v", err)
			}
		})
	}
}

func TestPDLEdgeSpecCheckEligibility(t *testing.T) {
	prodDesc := mega.KernelDesc{
		Name:                "prod_matmul",
		HasLaunchDependents: true,
		ThreadsPerBlock:     128,
		Resources: &cudakernel.ResourceRequirements{
			StaticSharedMemory: 4096,
			AllocatedRegisters: 32,
			PeakLiveGPR:        24,
		},
		Effects: mega.KernelEffects{
			TriggerPlacement: mega.TriggerAfterSharedWrites,
			BeforeLaunchDependents: []mega.PhaseEffect{
				{Kind: mega.EffectMemory, Resource: "x", Access: mega.AccessRead, Bytes: 4096},
				{Kind: mega.EffectMemory, Resource: "act", Access: mega.AccessWrite, Bytes: 4096},
			},
			AfterLaunchDependents: []mega.PhaseEffect{
				{Kind: mega.EffectPureCompute},
			},
		},
	}
	consDesc := mega.KernelDesc{
		Name:               "cons_matmul",
		HasWait:            true,
		HasIndependentWork: true,
		ThreadsPerBlock:    128,
		Resources: &cudakernel.ResourceRequirements{
			StaticSharedMemory: 4096,
			AllocatedRegisters: 32,
			PeakLiveGPR:        24,
		},
		Effects: mega.KernelEffects{
			WaitPlacement: mega.WaitAfterIndependentPreamble,
			BeforeWait: []mega.PhaseEffect{
				{Kind: mega.EffectMemory, Resource: "w2", Access: mega.AccessRead, Bytes: 16384},
			},
			AfterWait: []mega.PhaseEffect{
				{Kind: mega.EffectMemory, Resource: "act", Access: mega.AccessRead, Bytes: 4096},
				{Kind: mega.EffectMemory, Resource: "out", Access: mega.AccessWrite, Bytes: 4096},
			},
		},
	}

	t.Run("eligible_sm90", func(t *testing.T) {
		spec := egraph.PDLEdgeSpec{
			DepTensors:   []string{"act"},
			PreambleWork: true,
			BatchM:       32,
		}
		el := spec.CheckEligibility("sm_90", prodDesc, consDesc)
		if !el.Eligible || el.Policy != mega.PolicyProgrammatic {
			t.Fatalf("CheckEligibility(sm_90) = %+v, want Eligible with PolicyProgrammatic", el)
		}
	})

	t.Run("rejected_m_over_256", func(t *testing.T) {
		spec := egraph.PDLEdgeSpec{
			DepTensors:   []string{"act"},
			PreambleWork: true,
			BatchM:       512,
		}
		el := spec.CheckEligibility("sm_90", prodDesc, consDesc)
		if el.Eligible || el.Policy != mega.PolicyStandardFallback {
			t.Fatalf("CheckEligibility(M=512) = %+v, want PolicyStandardFallback", el)
		}
		if !strings.Contains(el.FallbackReason, "256") {
			t.Errorf("FallbackReason = %q, want mention of 256", el.FallbackReason)
		}
	})

	t.Run("rejected_pre_hopper_sm80", func(t *testing.T) {
		spec := egraph.PDLEdgeSpec{
			DepTensors:   []string{"act"},
			PreambleWork: true,
			BatchM:       32,
		}
		el := spec.CheckEligibility("sm_80", prodDesc, consDesc)
		if el.Eligible || el.Policy != mega.PolicyStandardFallback {
			t.Fatalf("CheckEligibility(sm_80) = %+v, want PolicyStandardFallback", el)
		}
	})
}

func TestLaunchEdgeConstructorsAndParsers(t *testing.T) {
	prod := egraph.NewNodeExpr("matmul", egraph.NewLeafNode("x"), egraph.NewLeafNode("w1"))
	cons := egraph.NewNodeExpr("matmul", egraph.NewLeafNode("act"), egraph.NewLeafNode("w2"))

	spec := egraph.PDLEdgeSpec{
		DepTensors:   []string{"act"},
		PreambleWork: true,
		BatchM:       32,
	}
	pdlExpr, err := egraph.NewPDLEdgeExpr(prod, cons, spec)
	if err != nil {
		t.Fatalf("NewPDLEdgeExpr: %v", err)
	}
	parsedPDL, err := egraph.ParsePDLEdge(pdlExpr)
	if err != nil {
		t.Fatalf("ParsePDLEdge: %v", err)
	}
	if parsedPDL.Producer.Op != "matmul" || parsedPDL.Consumer.Op != "matmul" {
		t.Fatalf("parsed PDL producer/consumer = %s/%s, want matmul/matmul", parsedPDL.Producer.Op, parsedPDL.Consumer.Op)
	}
	if parsedPDL.Spec.BatchM != 32 || len(parsedPDL.Spec.DepTensors) != 1 || parsedPDL.Spec.DepTensors[0] != "act" {
		t.Fatalf("parsed PDL spec = %+v", parsedPDL.Spec)
	}

	streamExpr, err := egraph.NewStreamEdgeExpr(prod, cons, egraph.StreamEdgeSpec{Stream: "compute0"})
	if err != nil {
		t.Fatalf("NewStreamEdgeExpr: %v", err)
	}
	parsedStream, err := egraph.ParseStreamEdge(streamExpr)
	if err != nil {
		t.Fatalf("ParseStreamEdge: %v", err)
	}
	if parsedStream.Spec.Stream != "compute0" {
		t.Fatalf("parsed Stream = %q, want compute0", parsedStream.Spec.Stream)
	}

	gnodeExpr, err := egraph.NewGraphNodeExpr(cons, egraph.GraphNodeSpec{ID: "node_cons"}, prod)
	if err != nil {
		t.Fatalf("NewGraphNodeExpr: %v", err)
	}
	parsedGNode, err := egraph.ParseGraphNode(gnodeExpr)
	if err != nil {
		t.Fatalf("ParseGraphNode: %v", err)
	}
	if parsedGNode.Spec.ID != "node_cons" || len(parsedGNode.Deps) != 1 || parsedGNode.Op.Op != "matmul" {
		t.Fatalf("parsed GraphNode = %+v", parsedGNode)
	}

	// Verify graph Add helpers round-trip through extraction.
	eg := egraph.New()
	x := eg.Add(egraph.NewLeaf("x"))
	w1 := eg.Add(egraph.NewLeaf("w1"))
	w2 := eg.Add(egraph.NewLeaf("w2"))
	act := eg.Add(egraph.NewLeaf("act"))
	pID := eg.Add(egraph.NewNode("matmul", x, w1))
	cID := eg.Add(egraph.NewNode("matmul", act, w2))

	pdlID, err := egraph.AddPDLEdge(eg, pID, cID, spec)
	if err != nil {
		t.Fatalf("AddPDLEdge: %v", err)
	}
	extracted, _, err := egraph.ExtractBest(eg, pdlID, egraph.LaunchChoiceCostModel{})
	if err != nil {
		t.Fatalf("ExtractBest(pdl): %v", err)
	}
	if _, err := egraph.ParsePDLEdge(extracted); err != nil {
		t.Fatalf("ParsePDLEdge(extracted): %v", err)
	}

	if _, err := egraph.AddGraphNode(eg, cID, egraph.GraphNodeSpec{ID: ""}, pID); err == nil {
		t.Fatalf("AddGraphNode with empty ID succeeded, want error")
	}
	if _, err := egraph.AddPDLEdge(eg, pID, cID, egraph.PDLEdgeSpec{BatchM: 32}); err == nil {
		t.Fatalf("AddPDLEdge with empty DepTensors succeeded, want error")
	}
}

func TestThreeWayLaunchExtraction(t *testing.T) {
	buildMatmulChain := func() (*egraph.EGraph, egraph.Id) {
		eg := egraph.New()
		x := eg.Add(egraph.NewLeaf("x"))
		w1 := eg.Add(egraph.NewLeaf("w1"))
		w2 := eg.Add(egraph.NewLeaf("w2"))
		mm1 := eg.Add(egraph.NewNode("matmul", x, w1))
		mm2 := eg.Add(egraph.NewNode("matmul", mm1, w2))
		return eg, mm2
	}

	t.Run("fusible_low_reg_chooses_fused", func(t *testing.T) {
		eg, root := buildMatmulChain()
		rules := egraph.LaunchStructureRules(egraph.LaunchStructureConfig{
			PDL: egraph.PDLEdgeSpec{
				DepTensors:   []string{"act"},
				PreambleWork: true,
				BatchM:       32,
			},
			Stream:  egraph.StreamEdgeSpec{Stream: "s0"},
			Fusible: true,
		})
		egraph.Saturate(eg, rules, 10)

		best, cost, err := egraph.ExtractBest(eg, root, egraph.LaunchChoiceCostModel{})
		if err != nil {
			t.Fatalf("ExtractBest: %v", err)
		}
		if !strings.HasPrefix(best.Op, "fused_") {
			t.Errorf("got op %q (%s), want fused_* (cost=%.1f)", best.Op, best, cost)
		}
		t.Logf("fusible -> %s (cost=%.1f ns)", best, cost)
	})

	t.Run("unfusible_m_le_256_with_preamble_chooses_pdl_edge", func(t *testing.T) {
		eg, root := buildMatmulChain()
		rules := egraph.LaunchStructureRules(egraph.LaunchStructureConfig{
			PDL: egraph.PDLEdgeSpec{
				DepTensors:   []string{"act"},
				PreambleWork: true,
				BatchM:       32,
			},
			Stream:  egraph.StreamEdgeSpec{Stream: "s0"},
			Fusible: false,
		})
		egraph.Saturate(eg, rules, 10)

		best, cost, err := egraph.ExtractBest(eg, root, egraph.LaunchChoiceCostModel{})
		if err != nil {
			t.Fatalf("ExtractBest: %v", err)
		}
		if best.Op != egraph.OpPDLEdge {
			t.Errorf("got op %q (%s), want %q (cost=%.1f)", best.Op, best, egraph.OpPDLEdge, cost)
		}
		edge, err := egraph.ParsePDLEdge(best)
		if err != nil {
			t.Fatalf("ParsePDLEdge: %v", err)
		}
		if edge.Spec.BatchM != 32 || !edge.Spec.PreambleWork {
			t.Errorf("unexpected extracted PDLEdgeSpec: %+v", edge.Spec)
		}
		t.Logf("unfusible M=32 preamble -> %s (cost=%.1f ns)", best, cost)
	})

	t.Run("high_reg_pressure_on_fused_chooses_pdl_edge", func(t *testing.T) {
		eg, root := buildMatmulChain()
		rules := egraph.LaunchStructureRules(egraph.LaunchStructureConfig{
			PDL: egraph.PDLEdgeSpec{
				DepTensors:   []string{"act"},
				PreambleWork: true,
				BatchM:       256,
			},
			Stream:  egraph.StreamEdgeSpec{Stream: "s0"},
			Fusible: true,
		})
		egraph.Saturate(eg, rules, 10)

		cm := egraph.LaunchChoiceCostModel{
			RegisterPressurePenaltyNs: 5000,
		}
		best, cost, err := egraph.ExtractBest(eg, root, cm)
		if err != nil {
			t.Fatalf("ExtractBest: %v", err)
		}
		if best.Op != egraph.OpPDLEdge {
			t.Errorf("got op %q (%s), want %q when fused has high register pressure (cost=%.1f)", best.Op, best, egraph.OpPDLEdge, cost)
		}
		t.Logf("high-reg M=256 preamble -> %s (cost=%.1f ns)", best, cost)
	})

	t.Run("m_gt_256_chooses_stream_edge", func(t *testing.T) {
		eg, root := buildMatmulChain()
		rules := egraph.LaunchStructureRules(egraph.LaunchStructureConfig{
			PDL: egraph.PDLEdgeSpec{
				DepTensors:   []string{"act"},
				PreambleWork: true,
				BatchM:       512,
			},
			Stream:  egraph.StreamEdgeSpec{Stream: "s0"},
			Fusible: false,
		})
		egraph.Saturate(eg, rules, 10)

		best, cost, err := egraph.ExtractBest(eg, root, egraph.LaunchChoiceCostModel{})
		if err != nil {
			t.Fatalf("ExtractBest: %v", err)
		}
		if best.Op != egraph.OpStreamEdge {
			t.Errorf("got op %q (%s), want %q for M=512 (cost=%.1f)", best.Op, best, egraph.OpStreamEdge, cost)
		}
		t.Logf("unfusible M=512 -> %s (cost=%.1f ns)", best, cost)
	})

	t.Run("no_preamble_work_chooses_stream_edge", func(t *testing.T) {
		eg, root := buildMatmulChain()
		rules := egraph.LaunchStructureRules(egraph.LaunchStructureConfig{
			PDL: egraph.PDLEdgeSpec{
				DepTensors:   []string{"act"},
				PreambleWork: false,
				BatchM:       32,
			},
			Stream:  egraph.StreamEdgeSpec{Stream: "s0"},
			Fusible: false,
		})
		egraph.Saturate(eg, rules, 10)

		best, cost, err := egraph.ExtractBest(eg, root, egraph.LaunchChoiceCostModel{})
		if err != nil {
			t.Fatalf("ExtractBest: %v", err)
		}
		if best.Op != egraph.OpStreamEdge {
			t.Errorf("got op %q (%s), want %q when PreambleWork=false (cost=%.1f)", best.Op, best, egraph.OpStreamEdge, cost)
		}
		t.Logf("unfusible M=32 no-preamble -> %s (cost=%.1f ns)", best, cost)
	})

	t.Run("cost_model_rejects_ineligible_pdl_node_in_same_eclass", func(t *testing.T) {
		eg := egraph.New()
		x := eg.Add(egraph.NewLeaf("x"))
		w1 := eg.Add(egraph.NewLeaf("w1"))
		w2 := eg.Add(egraph.NewLeaf("w2"))
		act := eg.Add(egraph.NewLeaf("act"))
		prod := eg.Add(egraph.NewNode("matmul", x, w1))
		cons := eg.Add(egraph.NewNode("matmul", act, w2))

		streamID := eg.Add(egraph.NewStreamEdgeNode(prod, cons, egraph.StreamEdgeSpec{Stream: "s0"}))
		// Directly insert an ineligible pdl_edge (BatchM=512 > 256) into the same e-class.
		ineligiblePDL := eg.Add(egraph.ENode{
			Op:       egraph.OpPDLEdge,
			Children: []egraph.Id{prod, cons},
			Data: egraph.PDLEdgeSpec{
				DepTensors:   []string{"act"},
				PreambleWork: true,
				BatchM:       512,
			},
		})
		eg.Union(streamID, ineligiblePDL)
		eg.Rebuild()

		best, _, err := egraph.ExtractBest(eg, streamID, egraph.LaunchChoiceCostModel{})
		if err != nil {
			t.Fatalf("ExtractBest: %v", err)
		}
		if best.Op != egraph.OpStreamEdge {
			t.Errorf("got op %q, want %q when pdl_edge has BatchM=512", best.Op, egraph.OpStreamEdge)
		}
	})
}

func Example_launchStructureExtraction() {
	eg := egraph.New()
	x := eg.Add(egraph.NewLeaf("x"))
	w1 := eg.Add(egraph.NewLeaf("w1"))
	w2 := eg.Add(egraph.NewLeaf("w2"))
	root := eg.Add(egraph.NewNode("matmul", eg.Add(egraph.NewNode("matmul", x, w1)), w2))

	rules := egraph.LaunchStructureRules(egraph.LaunchStructureConfig{
		PDL: egraph.PDLEdgeSpec{
			DepTensors:   []string{"act"},
			PreambleWork: true,
			BatchM:       32,
		},
		Stream:  egraph.StreamEdgeSpec{Stream: "s0"},
		Fusible: false,
	})
	egraph.Saturate(eg, rules, 10)

	best, _, err := egraph.ExtractBest(eg, root, egraph.LaunchChoiceCostModel{})
	if err != nil {
		panic(err)
	}
	fmt.Println(best.Op)
	// Output:
	// pdl_edge
}
