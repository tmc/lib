package ncclx_test

import (
	"context"
	"math"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/ir/graph"
	"github.com/tmc/lib/nvidia/x/isa/tileir"
	"github.com/tmc/lib/nvidia/x/isa/tileir/tilebuild"
	"github.com/tmc/lib/nvidia/x/tile/tcgen05"
)

func testMembership(t *testing.T, world int) ncclx.Membership {
	t.Helper()
	ranks := make([]ncclx.Rank, world)
	for i := range world {
		ranks[i] = ncclx.Rank{ID: i, HostID: "gb300-nvl72", DeviceID: i}
	}
	m, err := ncclx.NewMembership(ranks)
	if err != nil {
		t.Fatalf("NewMembership: %v", err)
	}
	return m
}

func TestPlanTPEPDispatch(t *testing.T) {
	m4 := testMembership(t, 4)

	for _, tc := range []struct {
		name     string
		cfg      ncclx.TPEPConfig
		wantPath ncclx.TPEPPath
		wantK    int
		wantExp  int
		wantMM   bool
	}{
		{
			name: "tp4_multimem_fp8",
			cfg: ncclx.TPEPConfig{
				Mode: ncclx.ModeTensorParallel, M: 128, N: 192, K: 512,
				KAlign: 128, NAlign: 64, MultimemSupported: true,
			},
			wantPath: ncclx.PathMultimemFused,
			wantK:    128,
			wantMM:   true,
		},
		{
			name: "tp4_gin_nvfp4",
			cfg: ncclx.TPEPConfig{
				Mode: ncclx.ModeTensorParallel, M: 128, N: 128, K: 1024,
				KAlign: 256, NAlign: 128, GINSupported: true, GINContexts: 2,
			},
			wantPath: ncclx.PathGINOneSided,
			wantK:    256,
		},
		{
			name: "tp4_device_allreduce_fallback",
			cfg: ncclx.TPEPConfig{
				Mode: ncclx.ModeTensorParallel, M: 64, N: 128, K: 512,
			},
			wantPath: ncclx.PathDeviceAllReduce,
			wantK:    128,
		},
		{
			name: "ep4_multimem_routed",
			cfg: ncclx.TPEPConfig{
				Mode: ncclx.ModeExpertParallel, NumExperts: 16, M: 128, N: 128, K: 256,
				KAlign: 256, NAlign: 128, MultimemSupported: true,
			},
			wantPath: ncclx.PathMultimemFused,
			wantK:    256,
			wantExp:  4,
			wantMM:   true,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			plan, err := ncclx.PlanTPEPDispatch(m4, tc.cfg)
			if err != nil {
				t.Fatalf("PlanTPEPDispatch: %v", err)
			}
			if plan.Path != tc.wantPath {
				t.Fatalf("Path = %v, want %v", plan.Path, tc.wantPath)
			}
			if plan.LocalK != tc.wantK {
				t.Fatalf("LocalK = %d, want %d", plan.LocalK, tc.wantK)
			}
			if plan.ExpertsPerRank != tc.wantExp {
				t.Fatalf("ExpertsPerRank = %d, want %d", plan.ExpertsPerRank, tc.wantExp)
			}
			if plan.Requirements.Multimem != tc.wantMM {
				t.Fatalf("Requirements.Multimem = %v, want %v", plan.Requirements.Multimem, tc.wantMM)
			}
			if plan.Path == ncclx.PathGINOneSided && plan.GINPlan == nil {
				t.Fatal("expected non-nil GINPlan for PathGINOneSided")
			}

			// Verify collective plan admission and execution on control-plane transport.
			tr := ncclx.NewDeterministicTestTransport(4)
			cl, err := ncclx.NewClique(m4)
			if err != nil {
				t.Fatalf("NewClique: %v", err)
			}
			comm, err := ncclx.NewCommunicator(ncclx.CommunicatorConfig{
				Rank:       0,
				Clique:     cl,
				Generation: 1,
				Transport:  tr,
			})
			if err != nil {
				t.Fatalf("NewCommunicator: %v", err)
			}
			defer comm.Close()

			send := driver.DevicePtr(0x100000)
			recv := driver.DevicePtr(0x400000)
			cp, err := plan.BuildCollectivePlan(comm, send, recv)
			if err != nil {
				t.Fatalf("BuildCollectivePlan: %v", err)
			}
			defer cp.Close()
			if err := cp.ExecuteSteps(context.Background()); err != nil {
				t.Fatalf("ExecuteSteps: %v", err)
			}
		})
	}
}

func TestPlanTPEPDispatchErrors(t *testing.T) {
	m2 := testMembership(t, 2)
	for _, tc := range []struct {
		name string
		cfg  ncclx.TPEPConfig
	}{
		{"bad_mode", ncclx.TPEPConfig{M: 128, N: 128, K: 256}},
		{"zero_m", ncclx.TPEPConfig{Mode: ncclx.ModeTensorParallel, M: 0, N: 128, K: 256}},
		{"n_misaligned", ncclx.TPEPConfig{Mode: ncclx.ModeTensorParallel, M: 128, N: 100, K: 256, NAlign: 64}},
		{"k_not_div_tp", ncclx.TPEPConfig{Mode: ncclx.ModeTensorParallel, M: 128, N: 128, K: 192, KAlign: 128}},
		{"tp_ep_product_mismatch", ncclx.TPEPConfig{Mode: ncclx.ModeTensorParallel, TPDegree: 2, EPDegree: 2, M: 128, N: 128, K: 256}},
		{"ep_zero_experts", ncclx.TPEPConfig{Mode: ncclx.ModeExpertParallel, NumExperts: 0, M: 128, N: 128, K: 256}},
		{"ep_indivisible_experts", ncclx.TPEPConfig{Mode: ncclx.ModeExpertParallel, NumExperts: 3, M: 128, N: 128, K: 256}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := ncclx.PlanTPEPDispatch(m2, tc.cfg); err == nil {
				t.Fatalf("expected error for %s", tc.name)
			}
		})
	}
}

// TestTPEPStackComposition verifies that tcgen05 multimem UMMA, tileir
// multimem epilogue, and ncclx TP/EP dispatch compose cleanly end-to-end.
func TestTPEPStackComposition(t *testing.T) {
	m2 := testMembership(t, 2)
	tpPlan, err := ncclx.PlanTPEPDispatch(m2, ncclx.TPEPConfig{
		Mode:              ncclx.ModeTensorParallel,
		M:                 128,
		N:                 128,
		K:                 512,
		KAlign:            256,
		NAlign:            128,
		DataType:          graph.Float32,
		MultimemSupported: true,
		Residual:          true,
	})
	if err != nil {
		t.Fatalf("PlanTPEPDispatch(TP): %v", err)
	}

	// 1. tcgen05 block-scaled NVFP4 UMMA kernel sized by tpPlan.LocalK.
	gemm := tcgen05.BlockNVFP4GEMM{
		Name:     "tp_nvfp4_multimem",
		N:        tpPlan.Config.N,
		K:        tpPlan.LocalK,
		UE8M0:    true,
		Multimem: tpPlan.Requirements.Multimem,
	}
	cudaSrc, err := gemm.CUDA()
	if err != nil {
		t.Fatalf("BlockNVFP4GEMM.CUDA: %v", err)
	}
	if !strings.Contains(cudaSrc, "multimem.red.relaxed.sys.global.add.f32") {
		t.Fatal("expected multimem reduction instruction in UMMA CUDA source")
	}

	// 2. tileir 13.5 multimem AllReduce + residual epilogue sized by tpPlan.OutputElements.
	// Verify the race-free unicast-output contract: read-only %mc via
	// multimem_load_reduce_view_tko, write to disjoint unicast %out via
	// store_view_tko (never in-place multimem_store_view_tko on %mc).
	mod, err := tilebuild.BuildMultimemEpilogue(tilebuild.MultimemEpilogueSpec{
		Name:        "tp_multimem_epilogue",
		Elements:    int64(tpPlan.OutputElements),
		TileSize:    128,
		ElementType: tileir.Float32,
		Residual:    tpPlan.Config.Residual,
		Mode:        tilebuild.MultimemEpilogueAllReduce,
	})
	if err != nil {
		t.Fatalf("BuildMultimemEpilogue: %v", err)
	}
	if gotParams := len(mod.Functions[0].Params); gotParams != 3 {
		t.Fatalf("tileir AllReduce+Residual params = %d, want 3 (%%mc, %%out, %%residual)", gotParams)
	}
	if mod.Functions[0].Params[0].Name != "%mc" || mod.Functions[0].Params[1].Name != "%out" || mod.Functions[0].Params[2].Name != "%residual" {
		t.Fatalf("unexpected param names: %q, %q, %q",
			mod.Functions[0].Params[0].Name, mod.Functions[0].Params[1].Name, mod.Functions[0].Params[2].Name)
	}
	modText := mod.String()
	for _, wantOp := range []string{"cuda_tile.multimem_load_reduce_view_tko", "cuda_tile.addf", "cuda_tile.store_view_tko"} {
		if !strings.Contains(modText, wantOp) {
			t.Fatalf("tileir module missing %s:\n%s", wantOp, modText)
		}
	}
	if strings.Contains(modText, "cuda_tile.multimem_store_view_tko") {
		t.Fatalf("tileir AllReduce must not emit in-place multimem_store_view_tko:\n%s", modText)
	}
	hazards, shapeErrs := mod.Verify()
	if len(shapeErrs) != 0 {
		t.Fatalf("tileir Verify: shapeErrs=%v", shapeErrs)
	}
	for _, h := range hazards {
		if h.Kind == tileir.HazardUnsynchronizedRead || h.Kind == tileir.HazardUnsynchronizedWrite {
			t.Fatalf("tileir Verify: sync hazard %v", h)
		}
	}

	// 3. ncclx host TP reduction and EP top-2 combine equivalence.
	gotTP, err := ncclx.ReduceTPPartialsF32(
		[][]float32{{1.5, -2.0, 3.25}, {0.5, 4.0, -1.25}},
		[]float32{10.0, 20.0, 30.0},
	)
	if err != nil {
		t.Fatalf("ReduceTPPartialsF32: %v", err)
	}
	wantTP := []float32{12.0, 22.0, 32.0}
	for i := range wantTP {
		if math.Float32bits(gotTP[i]) != math.Float32bits(wantTP[i]) {
			t.Fatalf("TP[%d] = %g, want %g", i, gotTP[i], wantTP[i])
		}
	}

	// EP top-2 combine across 2 ranks (4 experts total, 2 per rank).
	experts := [][]float32{
		{1, 2, 3, 4},   // expert 0 (rank 0): 2 tokens x 2 cols
		{5, 6, 7, 8},   // expert 1 (rank 0)
		{2, 4, 6, 8},   // expert 2 (rank 1)
		{10, 0, 0, 10}, // expert 3 (rank 1)
	}
	routes := []ncclx.EPRoute{
		{Token: 0, Expert: 0, Weight: 0.75},
		{Token: 0, Expert: 2, Weight: 0.25},
		{Token: 1, Expert: 1, Weight: 0.5},
		{Token: 1, Expert: 3, Weight: 0.5},
	}
	gotEP, err := ncclx.CombineEPPartialsF32(experts, routes, 2, 2)
	if err != nil {
		t.Fatalf("CombineEPPartialsF32: %v", err)
	}
	wantEP := []float32{
		0.75*1 + 0.25*2, 0.75*2 + 0.25*4,
		0.5*7 + 0.5*0, 0.5*8 + 0.5*10,
	}
	for i := range wantEP {
		if math.Float32bits(gotEP[i]) != math.Float32bits(wantEP[i]) {
			t.Fatalf("EP[%d] = %g, want %g", i, gotEP[i], wantEP[i])
		}
	}
}
