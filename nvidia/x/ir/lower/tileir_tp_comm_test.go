package lower_test

import (
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
	"github.com/tmc/lib/nvidia/x/ir/lower"
)

// makeTP4RowParallelInputs creates deterministic row-parallel GEMM shards for
// 4 TP ranks: A_r is [M, K/4], B_r is [K/4, N], and global C = sum_r (A_r @ B_r).
func makeTP4RowParallelInputs(m, n, k, tp int) (aShards, bShards [][]float32, refC []float32) {
	kLocal := k / tp
	aShards = make([][]float32, tp)
	bShards = make([][]float32, tp)
	for r := range tp {
		a := make([]float32, m*kLocal)
		for i := range m {
			for j := range kLocal {
				a[i*kLocal+j] = float32(((r+1)*3+i*5+j)%11-5) * 0.25
			}
		}
		b := make([]float32, kLocal*n)
		for i := range kLocal {
			for j := range n {
				b[i*n+j] = float32(((r+2)*7+i+j*3)%9-4) * 0.25
			}
		}
		aShards[r] = a
		bShards[r] = b
	}
	refC = make([]float32, m*n)
	for r := range tp {
		for i := range m {
			for j := range n {
				var sum float32
				for p := range kLocal {
					sum += aShards[r][i*kLocal+p] * bShards[r][p*n+j]
				}
				refC[i*n+j] += sum
			}
		}
	}
	return aShards, bShards, refC
}

func assertSliceClose(t *testing.T, label string, got, want []float32, tol float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: len=%d, want %d", label, len(got), len(want))
	}
	for i := range want {
		diff := math.Abs(float64(got[i] - want[i]))
		if diff > tol {
			t.Fatalf("%s[%d] = %g, want %g (diff=%g > tol=%g)", label, i, got[i], want[i], diff, tol)
		}
	}
}

// TestTP4SimulatedCollectivesMatchStandalone proves on host CPU across 4
// simulated TP ranks that:
//  1. standalone gemm + allreduce (strategy a),
//  2. PDL-chained gemm -> multimem_allreduce (strategy b),
//  3. fused gemm_multimem_epilogue (strategy c1, Tile IR 13.5 multimem_reduce_view_tko),
//  4. overlapped gin_put_signal + gin_wait_signal (strategy c2, ncclx.GinDescriptor RMA),
//
// all lower cleanly to valid Tile IR bytecode + collective descriptors and
// produce identical numerical results on every TP rank.
func TestTP4SimulatedCollectivesMatchStandalone(t *testing.T) {
	const (
		tp     = 4
		M      = 16
		N      = 32
		K      = 64
		kLocal = K / tp
		BM     = 16
		BN     = 16
		BK     = 16
	)

	aShards, bShards, refC := makeTP4RowParallelInputs(M, N, K, tp)

	baseMatmul := lower.Matmul{
		Name: "tp4_row_proj",
		M:    M,
		N:    N,
		K:    kLocal,
		BM:   BM,
		BN:   BN,
		BK:   BK,
	}

	// Strategy (a): standalone GEMM per rank via Tile IR EvalBuffers + host all-reduce.
	standaloneMod, err := lower.LowerMatmul(baseMatmul)
	if err != nil {
		t.Fatalf("LowerMatmul: %v", err)
	}
	standaloneGrid, err := baseMatmul.Grid()
	if err != nil {
		t.Fatalf("Grid: %v", err)
	}
	standalonePartials := make([][]float32, tp)
	for r := range tp {
		cBuf := make([]float32, M*N)
		if err := lower.EvalBuffers(standaloneMod, standaloneGrid, map[string]any{
			"C": cBuf,
			"A": aShards[r],
			"B": bShards[r],
		}); err != nil {
			t.Fatalf("standalone EvalBuffers rank %d: %v", r, err)
		}
		standalonePartials[r] = cBuf
	}
	standaloneReduced := make([]float32, M*N)
	for r := range tp {
		for i := range standaloneReduced {
			standaloneReduced[i] += standalonePartials[r][i]
		}
	}
	assertSliceClose(t, "standalone_vs_ref", standaloneReduced, refC, 1e-5)

	// Strategy (c1): fused gemm_multimem_epilogue via e-graph extraction + Tile IR 13.5 lowering.
	t.Run("gemm_multimem_epilogue_tp4_sim", func(t *testing.T) {
		eg := egraph.New()
		x := eg.Add(egraph.NewLeaf("x"))
		w := eg.Add(egraph.NewLeaf("w"))
		root := eg.Add(egraph.NewNode(egraph.OpAllReduce, eg.Add(egraph.NewNode("matmul", x, w))))

		comm := egraph.CommAttr{
			Group:       egraph.RankGroup{Comm: "tp4", Gen: 1, Axis: "tp", WorldSize: tp, Rank: 0},
			Topology:    ncclx.TopologyNVSwitchMulticast,
			EffectToken: 1,
			Reduction:   "sum",
			DType:       "f32",
			Count:       uint64(M * N),
			Target:      "sm_103a",
			HasMultimem: true,
			HasGIN:      true,
		}
		rules := egraph.TPCollectiveRules(egraph.TPCollectiveConfig{
			Comm: comm,
			PDL:  egraph.PDLEdgeSpec{DepTensors: []string{"partial_c"}, PreambleWork: true, BatchM: M},
		})
		egraph.Saturate(eg, rules, 10)

		best, _, err := egraph.ExtractBest(eg, root, egraph.TPCollectiveCostModel{
			M: M, N: N, K: K, ElemBytes: 4, TPSize: tp, Target: "sm_103a", HasMultimem: true, HasGIN: true,
		})
		if err != nil {
			t.Fatalf("ExtractBest: %v", err)
		}
		if best.Op != egraph.OpGemmMultimemEpilogue {
			t.Fatalf("extracted %q, want %q", best.Op, egraph.OpGemmMultimemEpilogue)
		}

		art, err := lower.LowerTPCollectiveExpr(best, baseMatmul)
		if err != nil {
			t.Fatalf("LowerTPCollectiveExpr: %v", err)
		}
		if len(art.Bytecode) == 0 {
			t.Fatal("expected non-empty Tile IR 13.5 bytecode")
		}
		if !art.Descriptor.MulticastBuf || art.Descriptor.TileIRVersion != lower.TileIRMultimemVersion {
			t.Fatalf("unexpected descriptor: %+v", art.Descriptor)
		}
		if !strings.Contains(art.Module.String(), "cuda_tile.multimem_reduce_view_tko") {
			t.Fatalf("module missing multimem_reduce_view_tko:\n%s", art.Module.String())
		}

		// Simulate 4 TP ranks sharing multicast output replicas.
		replicas := make(lower.Replicas, tp)
		for r := range tp {
			replicas[r] = make([]float32, M*N)
		}
		for r := range tp {
			if err := lower.EvalBuffers(art.Module, art.Grid, map[string]any{
				"C": replicas,
				"A": aShards[r],
				"B": bShards[r],
			}); err != nil {
				t.Fatalf("gemm_multimem_epilogue EvalBuffers rank %d: %v", r, err)
			}
		}
		for r := range tp {
			got := replicas[r].([]float32)
			assertSliceClose(t, "gemm_multimem_epilogue_rank", got, standaloneReduced, 1e-5)
		}
	})

	// Strategy (b): PDL-chained gemm -> multimem_allreduce.
	t.Run("pdl_chained_multimem_allreduce_tp4_sim", func(t *testing.T) {
		comm := egraph.CommAttr{
			Group:       egraph.RankGroup{Comm: "tp4", Gen: 1, Axis: "tp", WorldSize: tp, Rank: 0},
			Topology:    ncclx.TopologyNVSwitchMulticast,
			EffectToken: 2,
			Reduction:   "sum",
			DType:       "f32",
			Count:       uint64(M * N),
			Target:      "sm_103a",
			HasMultimem: true,
		}
		prodExpr := &egraph.Expr{Op: "matmul", Children: []*egraph.Expr{{Op: "x"}, {Op: "w"}}}
		consExpr, err := egraph.NewMultimemAllReduceExpr(&egraph.Expr{Op: "partial_c"}, comm)
		if err != nil {
			t.Fatalf("NewMultimemAllReduceExpr: %v", err)
		}
		pdlExpr, err := egraph.NewPDLEdgeExpr(prodExpr, consExpr, egraph.PDLEdgeSpec{
			DepTensors:   []string{"partial_c"},
			PreambleWork: true,
			BatchM:       M,
		})
		if err != nil {
			t.Fatalf("NewPDLEdgeExpr: %v", err)
		}

		art, err := lower.LowerTPCollectiveExpr(pdlExpr, baseMatmul)
		if err != nil {
			t.Fatalf("LowerTPCollectiveExpr(pdl_edge): %v", err)
		}
		if art.Strategy != "pdl_chained" || len(art.Descriptor.PDLStages) != 2 {
			t.Fatalf("unexpected PDL artifact: strategy=%q stages=%d", art.Strategy, len(art.Descriptor.PDLStages))
		}
		if art.SecondaryModule == nil || len(art.SecondaryBytecode) == 0 {
			t.Fatal("expected secondary multimem_allreduce module and bytecode")
		}
		if !strings.Contains(art.Module.String(), "cuda_tile.gdc_launch_dependents_tko") {
			t.Fatal("producer missing gdc_launch_dependents_tko")
		}
		if !strings.Contains(art.SecondaryModule.String(), "cuda_tile.gdc_wait_tko") {
			t.Fatal("consumer missing gdc_wait_tko")
		}

		// Stage 1: run PDL producer GEMM on each rank into its local partial buffer.
		partials := make(lower.Replicas, tp)
		for r := range tp {
			buf := make([]float32, M*N)
			if err := lower.EvalBuffers(art.Module, art.Grid, map[string]any{
				"C": buf,
				"A": aShards[r],
				"B": bShards[r],
			}); err != nil {
				t.Fatalf("pdl producer rank %d: %v", r, err)
			}
			partials[r] = buf
		}
		// Stage 2: run PDL consumer multimem_allreduce on each rank reading all replicas.
		for r := range tp {
			out := make([]float32, M*N)
			if err := lower.EvalBuffers(art.SecondaryModule, art.SecondaryGrid, map[string]any{
				"M":   partials,
				"Out": out,
			}); err != nil {
				t.Fatalf("pdl consumer multimem_allreduce rank %d: %v", r, err)
			}
			assertSliceClose(t, "pdl_multimem_allreduce_rank", out, standaloneReduced, 1e-5)
		}
	})

	// Strategy (c2): overlapped gin_put_signal + gin_wait_signal via e-graph extraction + host RMA simulation.
	t.Run("gin_put_signal_tp4_sim", func(t *testing.T) {
		eg := egraph.New()
		x := eg.Add(egraph.NewLeaf("x"))
		w := eg.Add(egraph.NewLeaf("w"))
		root := eg.Add(egraph.NewNode(egraph.OpAllReduce, eg.Add(egraph.NewNode("matmul", x, w))))

		group := egraph.RankGroup{Comm: "tp4", Gen: 1, Axis: "tp", WorldSize: tp, Rank: 0}
		cfg := egraph.TPCollectiveConfig{
			Comm: egraph.CommAttr{
				Group:       group,
				Topology:    ncclx.TopologyNVLink,
				EffectToken: 3,
				Reduction:   "sum",
				DType:       "f32",
				Count:       uint64(M * N),
				Target:      "sm_103a",
				HasMultimem: false,
				HasGIN:      true,
			},
			GIN: egraph.GINSignalSpec{
				Group:        group,
				WindowIndex:  0,
				ContextIndex: 0,
				Signal0:      0,
				SignalCount:  tp,
				Counter0:     0,
				CounterCount: tp,
				Barrier:      1,
				SignalValue:  1,
				Bytes:        uint64(M * N * 4),
				DType:        "f32",
				EffectToken:  3,
			},
			PDL: egraph.PDLEdgeSpec{DepTensors: []string{"partial_c"}, PreambleWork: true, BatchM: M},
		}
		egraph.Saturate(eg, egraph.TPCollectiveRules(cfg), 10)

		best, _, err := egraph.ExtractBest(eg, root, egraph.TPCollectiveCostModel{
			M: M, N: N, K: K, ElemBytes: 4, TPSize: tp, Target: "sm_103a", HasMultimem: false, HasGIN: true,
		})
		if err != nil {
			t.Fatalf("ExtractBest: %v", err)
		}
		if best.Op != egraph.OpGINWaitSignal {
			t.Fatalf("extracted %q, want %q", best.Op, egraph.OpGINWaitSignal)
		}

		art, err := lower.LowerTPCollectiveExpr(best, baseMatmul)
		if err != nil {
			t.Fatalf("LowerTPCollectiveExpr(gin): %v", err)
		}
		if art.Strategy != "gin_put_signal" || len(art.Descriptor.GINDescBytes) != ncclx.GinDescriptorSize {
			t.Fatalf("unexpected GIN artifact: strategy=%q descLen=%d", art.Strategy, len(art.Descriptor.GINDescBytes))
		}
		decodedDesc, err := ncclx.DecodeGinDescriptor(art.Descriptor.GINDescBytes)
		if err != nil {
			t.Fatalf("DecodeGinDescriptor: %v", err)
		}
		if decodedDesc.SignalCount != tp || decodedDesc.WindowIndex != 0 {
			t.Fatalf("decoded GIN descriptor mismatch: %+v", decodedDesc)
		}

		// Simulate 4 TP ranks with per-rank GIN RMA windows and monotonic signal counters.
		// windows[dstRank][srcRank] receives srcRank's RMA put payload.
		windows := make([][][]float32, tp)
		signals := make([]uint64, tp)
		for r := range tp {
			windows[r] = make([][]float32, tp)
			for s := range tp {
				windows[r][s] = make([]float32, M*N)
			}
		}

		sigInc := art.Descriptor.GINPutSpec.EffectiveSignalValue()
		for src := range tp {
			// Compute local GEMM partial via lowered Tile IR module.
			localOut := make([]float32, M*N)
			if err := lower.EvalBuffers(art.Module, art.Grid, map[string]any{
				"C": localOut,
				"A": aShards[src],
				"B": bShards[src],
			}); err != nil {
				t.Fatalf("gin gemm rank %d: %v", src, err)
			}
			// Keep local partial and issue device-initiated gin_put_signal to all peers.
			copy(windows[src][src], localOut)
			for dst := range tp {
				if dst == src {
					continue
				}
				copy(windows[dst][src], localOut)
				signals[dst] += sigInc
			}
		}

		// Each rank waits on gin_wait_signal for (tp-1) peer signals, then reduces.
		wantSignal := uint64(tp-1) * art.Descriptor.GINWaitSpec.EffectiveSignalValue()
		for r := range tp {
			if signals[r] < wantSignal {
				t.Fatalf("rank %d signal=%d < want %d", r, signals[r], wantSignal)
			}
			reduced := make([]float32, M*N)
			for src := range tp {
				for i := range reduced {
					reduced[i] += windows[r][src][i]
				}
			}
			assertSliceClose(t, "gin_put_signal_rank", reduced, standaloneReduced, 1e-5)
		}
	})
}
