package egraph_test

import (
	"fmt"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
)

func TestCommAttrAndMultimemArch(t *testing.T) {
	t.Run("arch_support", func(t *testing.T) {
		for _, tc := range []struct {
			target string
			want   bool
		}{
			{"sm_103a", true},
			{"sm_103", true},
			{"sm_100a", true},
			{"sm_100", true},
			{"sm_107", true},
			{"sm_121a", false},
			{"sm_120", false},
			{"sm_90a", false},
			{"sm_80", false},
			{"", false},
		} {
			if got := egraph.SupportsMultimemArch(tc.target); got != tc.want {
				t.Errorf("SupportsMultimemArch(%q) = %v, want %v", tc.target, got, tc.want)
			}
		}
	})

	t.Run("validate_and_rewrite_order", func(t *testing.T) {
		base := egraph.CommAttr{
			Group:       egraph.RankGroup{Comm: "tp4", Gen: 1, Axis: "tp", WorldSize: 4, Rank: 1},
			Topology:    ncclx.TopologyNVLink,
			EffectToken: 7,
			Reduction:   "sum",
			DType:       "bf16",
			Count:       32 * 4096,
			Target:      "sm_103a",
			HasMultimem: true,
			HasGIN:      true,
		}
		if err := base.Validate(); err != nil {
			t.Fatalf("Validate: %v", err)
		}
		if !base.SupportsMultimem() {
			t.Fatal("expected SupportsMultimem() == true for sm_103a TP4")
		}
		if !base.SupportsGIN() {
			t.Fatal("expected SupportsGIN() == true for TP4")
		}
		desc, err := base.OperationDescriptor()
		if err != nil {
			t.Fatalf("OperationDescriptor: %v", err)
		}
		if desc.Kind != ncclx.KindAllReduce || desc.Count != 32*4096 {
			t.Fatalf("unexpected OperationDescriptor: %+v", desc)
		}

		// Rewriting topology from NVLink to NVSwitchMulticast preserves epoch.
		fused := base
		fused.Topology = ncclx.TopologyNVSwitchMulticast
		if !egraph.CanRewriteTPCollective(base, fused) {
			t.Fatal("expected CanRewriteTPCollective == true for same epoch")
		}

		// Changing effect token or rank must fail rewrite check.
		diffEpoch := fused
		diffEpoch.EffectToken = 8
		if egraph.CanRewriteTPCollective(base, diffEpoch) {
			t.Fatal("expected CanRewriteTPCollective == false for different EffectToken")
		}
		diffRank := fused
		diffRank.Group.Rank = 2
		if egraph.CanRewriteTPCollective(base, diffRank) {
			t.Fatal("expected CanRewriteTPCollective == false for different Rank")
		}

		// Non-sum reduction is rejected.
		badRed := base
		badRed.Reduction = "max"
		if err := badRed.Validate(); err == nil {
			t.Fatal("expected error for non-sum reduction")
		}
	})
}

func TestTPCollectiveConstructorsAndParsers(t *testing.T) {
	comm := egraph.CommAttr{
		Group:       egraph.RankGroup{Comm: "tp4", Gen: 1, Axis: "tp", WorldSize: 4, Rank: 0},
		Topology:    ncclx.TopologyNVSwitchMulticast,
		EffectToken: 1,
		Reduction:   "sum",
		DType:       "bf16",
		Count:       32 * 4096,
		Target:      "sm_103a",
		HasMultimem: true,
		HasGIN:      true,
	}
	ginSpec := egraph.GINSignalSpec{
		Group:        comm.Group,
		WindowIndex:  0,
		ContextIndex: 0,
		Signal0:      0,
		SignalCount:  4,
		SignalValue:  1,
		Bytes:        32 * 4096 * 2,
		DType:        "bf16",
		EffectToken:  1,
	}

	eg := egraph.New()
	a := eg.Add(egraph.NewLeaf("a"))
	b := eg.Add(egraph.NewLeaf("b"))
	mm := eg.Add(egraph.NewNode("matmul", a, b))

	if _, err := egraph.AddGemmMultimemEpilogue(eg, a, b, comm); err != nil {
		t.Fatalf("AddGemmMultimemEpilogue: %v", err)
	}
	if _, err := egraph.AddMultimemAllReduce(eg, mm, comm); err != nil {
		t.Fatalf("AddMultimemAllReduce: %v", err)
	}
	putID, err := egraph.AddGINPutSignal(eg, mm, ginSpec)
	if err != nil {
		t.Fatalf("AddGINPutSignal: %v", err)
	}
	if _, err := egraph.AddGINWaitSignal(eg, putID, ginSpec); err != nil {
		t.Fatalf("AddGINWaitSignal: %v", err)
	}

	// Verify round-trip parse on Expr constructors.
	aExpr := &egraph.Expr{Op: "a"}
	bExpr := &egraph.Expr{Op: "b"}
	fusedExpr, err := egraph.NewGemmMultimemEpilogueExpr(aExpr, bExpr, comm)
	if err != nil {
		t.Fatalf("NewGemmMultimemEpilogueExpr: %v", err)
	}
	parsedFused, err := egraph.ParseGemmMultimemEpilogue(fusedExpr)
	if err != nil {
		t.Fatalf("ParseGemmMultimemEpilogue: %v", err)
	}
	if parsedFused.Attr.Group.WorldSize != 4 {
		t.Fatalf("parsed WorldSize = %d, want 4", parsedFused.Attr.Group.WorldSize)
	}

	putExpr, err := egraph.NewGINPutSignalExpr(fusedExpr, ginSpec)
	if err != nil {
		t.Fatalf("NewGINPutSignalExpr: %v", err)
	}
	waitExpr, err := egraph.NewGINWaitSignalExpr(putExpr, ginSpec)
	if err != nil {
		t.Fatalf("NewGINWaitSignalExpr: %v", err)
	}
	parsedWait, err := egraph.ParseGINWaitSignal(waitExpr)
	if err != nil {
		t.Fatalf("ParseGINWaitSignal: %v", err)
	}
	if _, err := egraph.ParseGINPutSignal(parsedWait.Input); err != nil {
		t.Fatalf("ParseGINPutSignal: %v", err)
	}

	// Multimem must be rejected when TP=1 or !HasMultimem or unsupported arch.
	noMM := comm
	noMM.HasMultimem = false
	if _, err := egraph.NewGemmMultimemEpilogueNode(a, b, noMM); err == nil {
		t.Fatal("expected error when HasMultimem=false")
	}
	tp1 := comm
	tp1.Group.WorldSize = 1
	if _, err := egraph.NewGemmMultimemEpilogueNode(a, b, tp1); err == nil {
		t.Fatal("expected error when WorldSize=1")
	}
	sm121 := comm
	sm121.Target = "sm_121a"
	if _, err := egraph.NewMultimemAllReduceNode(mm, sm121); err == nil {
		t.Fatal("expected error when Target=sm_121a")
	}
}

func TestTPCollectiveExtractionStrategies(t *testing.T) {
	buildTPGemmAllReduce := func() (*egraph.EGraph, egraph.Id) {
		eg := egraph.New()
		x := eg.Add(egraph.NewLeaf("x"))
		w := eg.Add(egraph.NewLeaf("w"))
		mm := eg.Add(egraph.NewNode("matmul", x, w))
		ar := eg.Add(egraph.NewNode(egraph.OpAllReduce, mm))
		return eg, ar
	}

	tests := []struct {
		name        string
		m, n, k     int
		tpSize      int
		target      string
		hasMultimem bool
		hasGIN      bool
		preamble    bool
		regPenalty  float64
		wantOp      string
	}{
		{
			name:        "tp4_gb300_decode_m32_picks_gemm_multimem_epilogue",
			m:           32,
			n:           4096,
			k:           4096,
			tpSize:      4,
			target:      "sm_103a",
			hasMultimem: true,
			hasGIN:      true,
			preamble:    true,
			wantOp:      egraph.OpGemmMultimemEpilogue,
		},
		{
			name:        "tp4_gb300_decode_m1_picks_gemm_multimem_epilogue",
			m:           1,
			n:           4096,
			k:           4096,
			tpSize:      4,
			target:      "sm_103a",
			hasMultimem: true,
			hasGIN:      true,
			preamble:    true,
			wantOp:      egraph.OpGemmMultimemEpilogue,
		},
		{
			name:        "tp4_no_multimem_with_gin_picks_gin_put_signal",
			m:           32,
			n:           4096,
			k:           4096,
			tpSize:      4,
			target:      "sm_103a",
			hasMultimem: false,
			hasGIN:      true,
			preamble:    true,
			wantOp:      egraph.OpGINWaitSignal,
		},
		{
			name:        "tp4_no_multimem_no_gin_m32_picks_pdl_edge",
			m:           32,
			n:           4096,
			k:           4096,
			tpSize:      4,
			target:      "sm_103a",
			hasMultimem: false,
			hasGIN:      false,
			preamble:    true,
			wantOp:      egraph.OpPDLEdge,
		},
		{
			name:        "tp4_no_multimem_no_gin_m512_picks_stream_edge",
			m:           512,
			n:           4096,
			k:           4096,
			tpSize:      4,
			target:      "sm_103a",
			hasMultimem: false,
			hasGIN:      false,
			preamble:    true,
			wantOp:      egraph.OpStreamEdge,
		},
		{
			name:        "tp4_sm121a_no_multimem_no_gin_m64_falls_back_to_pdl",
			m:           64,
			n:           4096,
			k:           4096,
			tpSize:      4,
			target:      "sm_121a",
			hasMultimem: true, // arch does not support multimem
			hasGIN:      false,
			preamble:    true,
			wantOp:      egraph.OpPDLEdge,
		},
		{
			name:        "tp4_high_multimem_reg_pressure_falls_back_to_gin",
			m:           32,
			n:           4096,
			k:           4096,
			tpSize:      4,
			target:      "sm_103a",
			hasMultimem: true,
			hasGIN:      true,
			preamble:    true,
			regPenalty:  5000,
			wantOp:      egraph.OpGINWaitSignal,
		},
		{
			name:        "tp1_eliminates_collective",
			m:           32,
			n:           4096,
			k:           4096,
			tpSize:      1,
			target:      "sm_103a",
			hasMultimem: true,
			hasGIN:      true,
			preamble:    true,
			wantOp:      "matmul",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			eg, root := buildTPGemmAllReduce()
			group := egraph.RankGroup{
				Comm:      fmt.Sprintf("tp%d", tc.tpSize),
				Gen:       1,
				Axis:      "tp",
				WorldSize: tc.tpSize,
				Rank:      0,
			}
			cfg := egraph.TPCollectiveConfig{
				Comm: egraph.CommAttr{
					Group:       group,
					Topology:    ncclx.TopologyNVLink,
					EffectToken: 1,
					Reduction:   "sum",
					DType:       "bf16",
					Count:       uint64(tc.m * tc.n),
					Target:      tc.target,
					HasMultimem: tc.hasMultimem,
					HasGIN:      tc.hasGIN,
				},
				GIN: egraph.GINSignalSpec{
					Group:       group,
					WindowIndex: 0,
					SignalCount: max(tc.tpSize, 1),
					SignalValue: 1,
					Bytes:       uint64(tc.m * tc.n * 2),
					DType:       "bf16",
					EffectToken: 1,
				},
				PDL: egraph.PDLEdgeSpec{
					DepTensors:   []string{"partial_c"},
					PreambleWork: tc.preamble,
					MaxM:         egraph.DefaultPDLMaxM,
					BatchM:       tc.m,
				},
				Stream: egraph.StreamEdgeSpec{Stream: "s0"},
			}

			rules := egraph.TPCollectiveRules(cfg)
			egraph.Saturate(eg, rules, 10)

			cm := egraph.TPCollectiveCostModel{
				M:                    tc.m,
				N:                    tc.n,
				K:                    tc.k,
				ElemBytes:            2,
				TPSize:               tc.tpSize,
				Target:               tc.target,
				HasMultimem:          tc.hasMultimem,
				HasGIN:               tc.hasGIN,
				MultimemRegPenaltyNs: tc.regPenalty,
			}
			best, cost, err := egraph.ExtractBest(eg, root, cm)
			if err != nil {
				t.Fatalf("ExtractBest: %v", err)
			}
			if best.Op != tc.wantOp {
				t.Fatalf("extracted op = %q (%s, cost=%.1f ns), want %q", best.Op, best, cost, tc.wantOp)
			}
			if tc.wantOp == egraph.OpGINWaitSignal {
				if len(best.Children) != 1 || best.Children[0].Op != egraph.OpGINPutSignal {
					t.Fatalf("expected gin_wait_signal(gin_put_signal(...)), got %s", best)
				}
			}
			t.Logf("%s -> %s (cost=%.1f ns)", tc.name, best, cost)
		})
	}
}

func TestTPCollectiveCostModelRejectsIllegalNodes(t *testing.T) {
	eg := egraph.New()
	x := eg.Add(egraph.NewLeaf("x"))
	w := eg.Add(egraph.NewLeaf("w"))
	dep := eg.Add(egraph.NewLeaf("partial_c"))
	prod := eg.Add(egraph.NewNode("matmul", x, w))

	comm := egraph.CommAttr{
		Group:       egraph.RankGroup{Comm: "tp4", Gen: 1, Axis: "tp", WorldSize: 4, Rank: 0},
		Topology:    ncclx.TopologyNVLink,
		EffectToken: 1,
		Reduction:   "sum",
		DType:       "bf16",
		Count:       32 * 4096,
		Target:      "sm_103a",
		HasMultimem: false,
	}
	cons, err := egraph.AddNCCLAllReduce(eg, dep, comm)
	if err != nil {
		t.Fatalf("AddNCCLAllReduce: %v", err)
	}
	streamID := eg.Add(egraph.NewStreamEdgeNode(prod, cons, egraph.StreamEdgeSpec{Stream: "s0"}))
	// Force-insert a gemm_multimem_epilogue into the same e-class even though model says HasMultimem=false.
	illegalMM := eg.Add(egraph.ENode{
		Op:       egraph.OpGemmMultimemEpilogue,
		Children: []egraph.Id{x, w},
		Data:     comm,
	})
	eg.Union(streamID, illegalMM)
	eg.Rebuild()

	cm := egraph.TPCollectiveCostModel{
		M: 32, N: 4096, K: 4096, ElemBytes: 2, TPSize: 4, Target: "sm_103a", HasMultimem: false,
	}
	best, _, err := egraph.ExtractBest(eg, streamID, cm)
	if err != nil {
		t.Fatalf("ExtractBest: %v", err)
	}
	if best.Op != egraph.OpStreamEdge {
		t.Fatalf("got %q, want %q when HasMultimem=false", best.Op, egraph.OpStreamEdge)
	}
	if strings.Contains(best.String(), egraph.OpGemmMultimemEpilogue) {
		t.Fatalf("unexpected multimem node in extracted expr: %s", best)
	}
}

func Example_tpCollectiveExtraction() {
	eg := egraph.New()
	x := eg.Add(egraph.NewLeaf("x"))
	w := eg.Add(egraph.NewLeaf("w"))
	root := eg.Add(egraph.NewNode(egraph.OpAllReduce, eg.Add(egraph.NewNode("matmul", x, w))))

	egraph.Saturate(eg, egraph.TPCollectiveRules(), 10)
	best, _, err := egraph.ExtractBest(eg, root, egraph.TPCollectiveCostModel{
		M: 32, N: 4096, K: 4096, ElemBytes: 2, TPSize: 4, Target: "sm_103a", HasMultimem: true, HasGIN: true,
	})
	if err != nil {
		panic(err)
	}
	fmt.Println(best.Op)
	// Output:
	// gemm_multimem_epilogue
}
