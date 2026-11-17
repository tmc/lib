package lower

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/ir/egraph"
)

func TestCompileWithCostSchedules(t *testing.T) {
	parallelTest(t)
	cfg := CostConfig{Device: "NVIDIA H200"}

	t.Run("skinny_gemm_prefetch_m4", func(t *testing.T) {
		parallelTest(t)
		b := NewBuilder()
		x := b.Input("x", BF16, 4, 2048)
		w := b.Input("w", BF16, 256, 2048)
		bias := b.Input("bias", F32, 256)
		mm := b.MatMul(x, w)
		root := b.Map(MustLambda("(silu (add $0 $1))"), mm, bias)

		// Extract unoptimized tree before Optimize (MatMul + Map = 2 kernels).
		unoptExpr, _, err := egraph.ExtractBest(b.G, root, egraph.AstSizeCost{})
		if err != nil {
			t.Fatal(err)
		}
		unoptPlan, err := Compile(unoptExpr, "skinny_unopt", BF16)
		if err != nil {
			t.Fatal(err)
		}

		optExpr, err := Optimize(b.G, root)
		if err != nil {
			t.Fatal(err)
		}
		optPlan, err := CompileWithCost(optExpr, "skinny_opt", BF16, cfg)
		if err != nil {
			t.Fatal(err)
		}
		if len(optPlan.Kernels) != 1 || optPlan.Kernels[0].GEMM == nil {
			t.Fatalf("plan kernels = %+v, want 1 SkinnyGEMM", optPlan.Kernels)
		}
		if optPlan.Kernels[0].GEMM.Prefetch < 2 {
			t.Errorf("SkinnyGEMM.Prefetch = %d, want >= 2 for M=4 on H200", optPlan.Kernels[0].GEMM.Prefetch)
		}
		if optNs, unoptNs := mustEstimateNs(t, optPlan, cfg), mustEstimateNs(t, unoptPlan, cfg); optNs >= unoptNs {
			t.Errorf("optimized EstimateNs %.1f >= unoptimized EstimateNs %.1f", optNs, unoptNs)
		}

		r := rand.New(rand.NewPCG(101, 102))
		env := randEnv(r,
			Tensor{"x", BF16, []int{4, 2048}},
			Tensor{"w", BF16, []int{256, 2048}},
			Tensor{"bias", F32, []int{256}})
		want, err := Eval(optExpr, env)
		if err != nil {
			t.Fatal(err)
		}
		got := runPlan(t, optPlan, env)
		agree(t, "skinny_opt", BF16, got, roundAll(BF16, want.Data))
	})

	t.Run("tile_gemm_wgmma_swizzle128b_groupm_m128", func(t *testing.T) {
		parallelTest(t)
		b := NewBuilder()
		x := b.Input("x", BF16, 128, 128)
		w := b.Input("w", BF16, 128, 128)
		resid := b.Input("resid", F32, 128, 128)
		mm := b.MatMul(x, w)
		root := b.Map(MustLambda("(add $0 $1)"), mm, resid)

		unoptExpr, _, err := egraph.ExtractBest(b.G, root, egraph.AstSizeCost{})
		if err != nil {
			t.Fatal(err)
		}
		unoptPlan, err := Compile(unoptExpr, "tile_unopt", F32)
		if err != nil {
			t.Fatal(err)
		}

		optExpr, err := Optimize(b.G, root)
		if err != nil {
			t.Fatal(err)
		}
		optPlan, err := CompileWithCost(optExpr, "tile_opt", F32, cfg)
		if err != nil {
			t.Fatal(err)
		}
		if len(optPlan.Kernels) != 1 || optPlan.Kernels[0].Tile == nil {
			t.Fatalf("plan kernels = %+v, want 1 TileGEMM", optPlan.Kernels)
		}
		tk := optPlan.Kernels[0].Tile
		if !tk.WGMMA || !tk.Swizzle128B || tk.GroupM != 8 {
			t.Errorf("TileGEMM schedule = {WGMMA:%t Swizzle128B:%t GroupM:%d}, want {true true 8}",
				tk.WGMMA, tk.Swizzle128B, tk.GroupM)
		}
		if optNs, unoptNs := mustEstimateNs(t, optPlan, cfg), mustEstimateNs(t, unoptPlan, cfg); optNs >= unoptNs {
			t.Errorf("optimized EstimateNs %.1f >= unoptimized EstimateNs %.1f", optNs, unoptNs)
		}

		r := rand.New(rand.NewPCG(103, 104))
		env := randEnv(r,
			Tensor{"x", BF16, []int{128, 128}},
			Tensor{"w", BF16, []int{128, 128}},
			Tensor{"resid", F32, []int{128, 128}})
		want, err := Eval(optExpr, env)
		if err != nil {
			t.Fatal(err)
		}
		got := runPlan(t, optPlan, env)
		agree(t, "tile_opt", F32, got, want.Data)
	})

	t.Run("row_kernel_cluster_cols4096", func(t *testing.T) {
		parallelTest(t)
		const rows, cols = 4, 4096
		b := NewBuilder()
		x := b.Input("x", BF16, rows, cols)
		w := b.Input("w", BF16, cols)
		ss := b.ReduceSum(b.Map(MustLambda("(mul $0 $0)"), x))
		norm := b.Map(MustLambda("(mul $0 (rsqrt (add (div $1 4096) 1e-5)))"), x, ss)
		root := b.Map(MustLambda("(mul $0 $1)"), norm, w)

		expr, err := Optimize(b.G, root)
		if err != nil {
			t.Fatal(err)
		}
		basePlan, err := Compile(expr, "row_base", BF16)
		if err != nil {
			t.Fatal(err)
		}
		optPlan, err := CompileWithCost(expr, "row_opt", BF16, cfg)
		if err != nil {
			t.Fatal(err)
		}
		if len(optPlan.Kernels) != 1 || optPlan.Kernels[0].Row == nil {
			t.Fatalf("plan kernels = %+v, want 1 RowKernel", optPlan.Kernels)
		}
		if !optPlan.Kernels[0].Row.Cluster {
			t.Errorf("RowKernel.Cluster = false, want true for Cols=%d", cols)
		}
		if optNs, baseNs := mustEstimateNs(t, optPlan, cfg), mustEstimateNs(t, basePlan, cfg); optNs >= baseNs {
			t.Errorf("clustered EstimateNs %.1f >= base EstimateNs %.1f", optNs, baseNs)
		}

		r := rand.New(rand.NewPCG(105, 106))
		env := randEnv(r,
			Tensor{"x", BF16, []int{rows, cols}},
			Tensor{"w", BF16, []int{cols}})
		want, err := Eval(expr, env)
		if err != nil {
			t.Fatal(err)
		}
		got := runPlan(t, optPlan, env)
		agree(t, "row_opt", BF16, got, roundAll(BF16, want.Data))
	})

	t.Run("paged_attention_swizzle_table_ahead", func(t *testing.T) {
		b := NewBuilder()
		q := b.Input("q", E4M3, 2, 16, HeadDim)
		kCache := b.Input("k_cache", U8, 64, 2, HeadDim)
		vCache := b.Input("v_cache", U8, 64, 2, HeadDim)
		pageTable := b.Input("page_table", I32, 2, 32)
		seqLens := b.Input("seqlens", I32, 2)
		kScale := b.Input("k_scale", F32, 1)
		vScale := b.Input("v_scale", F32, 1)
		gate := b.Input("gate", BF16, 2, 16, HeadDim)

		attn := b.PagedAttention(PagedAttention{
			Hq: 16, Hkv: 2, QLen: 1, Page: 16, Q: E4M3, Chunk: 64,
		}, q, kCache, vCache, pageTable, seqLens, kScale, vScale)
		root := b.RMSNormGate(attn, gate, 1e-5)

		unfusedExpr, _, err := egraph.ExtractBest(b.G, root, Cost{})
		if err != nil {
			t.Fatal(err)
		}
		unfusedPlan, err := Compile(unfusedExpr, "attn_unopt", BF16)
		if err != nil {
			t.Fatal(err)
		}

		fusedExpr, err := Optimize(b.G, root)
		if err != nil {
			t.Fatal(err)
		}
		// 32 pages * 16 = 512 maxKeys -> 512 / 64 = 8 splits (multiple of 8 -> ClusterCombine).
		optPlan, err := CompileWithCost(fusedExpr, "attn_opt", BF16, cfg)
		if err != nil {
			t.Fatal(err)
		}
		ak := optPlan.Kernels[0].Attention
		if ak == nil || !ak.Gate || !ak.Swizzle || ak.TableAhead != ak.Stages-1 || !ak.ClusterCombine || ak.WGMMA {
			t.Fatalf("PagedAttention schedule = %+v, want Gate, Swizzle, TableAhead=Stages-1, ClusterCombine, WGMMA=false", ak)
		}
		if optNs, unoptNs := mustEstimateNs(t, optPlan, cfg), mustEstimateNs(t, unfusedPlan, cfg); optNs >= unoptNs {
			t.Errorf("optimized EstimateNs %.1f >= unoptimized EstimateNs %.1f", optNs, unoptNs)
		}
	})

	t.Run("paged_attention_wgmma_qlen8", func(t *testing.T) {
		b := NewBuilder()
		q := b.Input("q", E4M3, 2, 16, 8, HeadDim)
		kCache := b.Input("k_cache", U8, 64, 2, HeadDim)
		vCache := b.Input("v_cache", U8, 64, 2, HeadDim)
		pageTable := b.Input("page_table", I32, 2, 32)
		seqLens := b.Input("seqlens", I32, 2)
		kScale := b.Input("k_scale", F32, 1)
		vScale := b.Input("v_scale", F32, 1)
		gate := b.Input("gate", BF16, 2, 16, 8, HeadDim)

		attn := b.PagedAttention(PagedAttention{
			Hq: 16, Hkv: 2, QLen: 8, Page: 16, Q: E4M3, Chunk: 64,
		}, q, kCache, vCache, pageTable, seqLens, kScale, vScale)
		root := b.RMSNormGate(attn, gate, 1e-5)

		unoptExpr, _, err := egraph.ExtractBest(b.G, root, Cost{})
		if err != nil {
			t.Fatal(err)
		}
		unoptPlan, err := Compile(unoptExpr, "attn_wg_unopt", BF16)
		if err != nil {
			t.Fatal(err)
		}

		fusedExpr, err := Optimize(b.G, root)
		if err != nil {
			t.Fatal(err)
		}
		optPlan, err := CompileWithCost(fusedExpr, "attn_wg_opt", BF16, cfg)
		if err != nil {
			t.Fatal(err)
		}
		ak := optPlan.Kernels[0].Attention
		if ak == nil || !ak.WGMMA || !ak.QKFP8 || !ak.Gate || !ak.Swizzle || ak.TableAhead != ak.Stages-1 || !ak.ClusterCombine {
			t.Fatalf("PagedAttention schedule = %+v, want WGMMA, QKFP8, Gate, Swizzle, TableAhead=Stages-1, ClusterCombine", ak)
		}
		if optNs, unoptNs := mustEstimateNs(t, optPlan, cfg), mustEstimateNs(t, unoptPlan, cfg); optNs >= unoptNs {
			t.Errorf("optimized EstimateNs %.1f >= unoptimized EstimateNs %.1f", optNs, unoptNs)
		}
	})

	t.Run("blackwell_gb10_nvfp4_tile_and_skinny", func(t *testing.T) {
		parallelTest(t)
		gb10Cfg := CostConfig{Device: "NVIDIA GB10"}
		r := rand.New(rand.NewPCG(201, 202))
		nvfp4Env := func(m, n, k int) map[string]Value {
			env := randEnv(r,
				Tensor{"x", BF16, []int{m, k}},
				Tensor{"bias", F32, []int{n}})
			w := randNVFP4(r, n, k)
			packed := make([]float64, len(w.Packed))
			for i, b := range w.Packed {
				packed[i] = float64(b)
			}
			scales := make([]float64, len(w.Scales))
			for i := range w.Scales {
				scales[i] = float64(cuda.E4M3bits(float32(0.25 + r.Float64()*2.0)))
			}
			env["wq"] = Value{Shape: []int{n, k / 2}, Data: packed}
			env["wsf"] = Value{Shape: []int{n, k / 16}, Data: scales}
			env["wgs"] = Value{Shape: []int{1}, Data: []float64{float64(w.GlobalScal)}}
			return env
		}

		// 1. TileGEMM (M = 128) on NVIDIA GB10 selects BlackwellFP4: true.
		b := NewBuilder()
		x := b.Input("x", BF16, 128, 128)
		wq := b.Input("wq", U8, 128, 64)
		wsf := b.Input("wsf", U8, 128, 8)
		wgs := b.Input("wgs", F32, 1)
		w := b.NVFP4(wq, wsf, wgs)
		bias := b.Input("bias", F32, 128)
		root := b.Map(MustLambda("(add $0 $1)"), b.MatMul(x, w), bias)

		expr, err := Optimize(b.G, root)
		if err != nil {
			t.Fatal(err)
		}
		plan, err := CompileWithCost(expr, "gb10_tile", F32, gb10Cfg)
		if err != nil {
			t.Fatal(err)
		}
		if len(plan.Kernels) != 1 || plan.Kernels[0].Tile == nil {
			t.Fatalf("gb10 tile plan kernels = %+v, want 1 TileGEMM", plan.Kernels)
		}
		tk := plan.Kernels[0].Tile
		if !tk.BlackwellFP4 || tk.WGMMA || tk.GroupM != 8 {
			t.Fatalf("gb10 TileGEMM schedule = {BlackwellFP4:%t WGMMA:%t GroupM:%d}, want {true false 8}",
				tk.BlackwellFP4, tk.WGMMA, tk.GroupM)
		}
		env := nvfp4Env(128, 128, 128)
		want, err := Eval(expr, env)
		if err != nil {
			t.Fatal(err)
		}
		got := runPlan(t, plan, env)
		agree(t, "gb10_tile", F32, got, want.Data)

		// 2. SkinnyGEMM (M = 4) on NVIDIA GB10 selects BlackwellFP4: true and Prefetch >= 2.
		b2 := NewBuilder()
		xs := b2.Input("x", BF16, 4, 2048)
		wqs := b2.Input("wq", U8, 16, 1024)
		wsfs := b2.Input("wsf", U8, 16, 128)
		wgss := b2.Input("wgs", F32, 1)
		ws := b2.NVFP4(wqs, wsfs, wgss)
		expr2, err := Optimize(b2.G, b2.MatMul(xs, ws))
		if err != nil {
			t.Fatal(err)
		}
		plan2, err := CompileWithCost(expr2, "gb10_skinny", F32, gb10Cfg)
		if err != nil {
			t.Fatal(err)
		}
		if len(plan2.Kernels) != 1 || plan2.Kernels[0].GEMM == nil {
			t.Fatalf("gb10 skinny plan kernels = %+v, want 1 SkinnyGEMM", plan2.Kernels)
		}
		sk := plan2.Kernels[0].GEMM
		if !sk.BlackwellFP4 || sk.Prefetch < 2 {
			t.Fatalf("gb10 SkinnyGEMM schedule = {BlackwellFP4:%t Prefetch:%d}, want {true >=2}",
				sk.BlackwellFP4, sk.Prefetch)
		}
		env2 := nvfp4Env(4, 16, 2048)
		want2, err := Eval(expr2, env2)
		if err != nil {
			t.Fatal(err)
		}
		got2 := runPlan(t, plan2, env2)
		agree(t, "gb10_skinny", F32, got2, want2.Data)
	})
}

func TestSelectSchedulesTileWGMMATargets(t *testing.T) {
	parallelTest(t)
	buildTileExpr := func(nvfp4 bool) *egraph.Expr {
		b := NewBuilder()
		x := b.Input("x", BF16, 16, 4096)
		var w egraph.Id
		if nvfp4 {
			wq := b.Input("wq", U8, 8, 8192, 2048)
			wsf := b.Input("wsf", U8, 8, 8192, 256)
			wgs := b.Input("wgs", F32, 8)
			w = b.NVFP4(wq, wsf, wgs)
		} else {
			w = b.Input("w", BF16, 8, 8192, 4096)
		}
		offsets := b.Input("offsets", I32, 9)
		rows := b.Input("rows", I32, 128)
		expr, err := Optimize(b.G, b.SwiGLU(b.GroupedMatMul(x, w, offsets, rows)))
		if err != nil {
			t.Fatal(err)
		}
		return expr
	}
	bf16Expr := buildTileExpr(false)
	nvfp4Expr := buildTileExpr(true)

	for _, target := range append([]string{"sm_90"}, targetGoldenTargets...) {
		wantWGMMA := target == "sm_90a"
		cfg := targetCostConfig(target)
		for _, tc := range []struct {
			label string
			expr  *egraph.Expr
		}{
			{"bf16", bf16Expr},
			{"nvfp4", nvfp4Expr},
		} {
			plan, err := CompileFor(tc.expr, "w13_"+tc.label, BF16, target)
			if err != nil {
				t.Fatalf("%s/%s CompileFor: %v", target, tc.label, err)
			}
			if err := plan.SelectSchedules(cfg); err != nil {
				t.Fatalf("%s/%s SelectSchedules: %v", target, tc.label, err)
			}
			if len(plan.Kernels) != 1 || plan.Kernels[0].Tile == nil {
				t.Fatalf("%s/%s kernels = %+v, want 1 TileGEMM", target, tc.label, plan.Kernels)
			}
			if got := plan.Kernels[0].Tile.WGMMA; got != wantWGMMA {
				t.Errorf("%s/%s TileGEMM.WGMMA = %t, want %t", target, tc.label, got, wantWGMMA)
			}
		}
	}
}

func TestIsBlackwellAndFP4Schedules(t *testing.T) {
	parallelTest(t)
	bTile := NewBuilder()
	xTile := bTile.Input("x", BF16, 16, 4096)
	wqTile := bTile.Input("wq", U8, 8, 8192, 2048)
	wsfTile := bTile.Input("wsf", U8, 8, 8192, 256)
	wgsTile := bTile.Input("wgs", F32, 8)
	offsets := bTile.Input("offsets", I32, 9)
	rows := bTile.Input("rows", I32, 128)
	tileExpr, err := Optimize(bTile.G, bTile.SwiGLU(bTile.GroupedMatMul(xTile, bTile.NVFP4(wqTile, wsfTile, wgsTile), offsets, rows)))
	if err != nil {
		t.Fatal(err)
	}

	bSkinny := NewBuilder()
	xSkinny := bSkinny.Input("x", BF16, 4, 2048)
	wqSkinny := bSkinny.Input("wq", U8, 16, 1024)
	wsfSkinny := bSkinny.Input("wsf", U8, 16, 128)
	wgsSkinny := bSkinny.Input("wgs", F32, 1)
	skinnyExpr, err := Optimize(bSkinny.G, bSkinny.MatMul(xSkinny, bSkinny.NVFP4(wqSkinny, wsfSkinny, wgsSkinny)))
	if err != nil {
		t.Fatal(err)
	}

	for _, target := range targetGoldenTargets {
		wantBlackwell := target == "sm_100a" || target == "sm_103a" || target == "sm_110a" || target == "sm_120" || target == "sm_121a"
		cfg := targetCostConfig(target)
		if got := cfg.isBlackwell(); got != wantBlackwell {
			t.Errorf("%s isBlackwell() = %t, want %t", target, got, wantBlackwell)
		}

		tilePlan, err := CompileFor(tileExpr, "w13_nvfp4", BF16, target)
		if err != nil {
			t.Fatalf("%s tile CompileFor: %v", target, err)
		}
		if err := tilePlan.SelectSchedules(cfg); err != nil {
			t.Fatalf("%s tile SelectSchedules: %v", target, err)
		}
		if got := tilePlan.Kernels[0].Tile.BlackwellFP4; got != wantBlackwell {
			t.Errorf("%s TileGEMM.BlackwellFP4 = %t, want %t", target, got, wantBlackwell)
		}

		// Use generic Compile so sm_100a/sm_103a also test SkinnyGEMM schedule selection.
		skinnyPlan, err := Compile(skinnyExpr, "skinny_nvfp4", F32)
		if err != nil {
			t.Fatalf("%s skinny Compile: %v", target, err)
		}
		if err := skinnyPlan.SelectSchedules(cfg); err != nil {
			t.Fatalf("%s skinny SelectSchedules: %v", target, err)
		}
		if got := skinnyPlan.Kernels[0].GEMM.BlackwellFP4; got != wantBlackwell {
			t.Errorf("%s SkinnyGEMM.BlackwellFP4 = %t, want %t", target, got, wantBlackwell)
		}
	}
	for _, dev := range []string{"GB300", "B300", "Thor"} {
		if !(CostConfig{Device: dev}).isBlackwell() {
			t.Errorf("Device %q isBlackwell() = false, want true", dev)
		}
	}
}

func TestSelectSchedulesRowClusterTargets(t *testing.T) {
	parallelTest(t)
	b := NewBuilder()
	x := b.Input("x", F32, 4, 4096)
	w := b.Input("w", F32, 4096)
	expr, err := Optimize(b.G, b.Cast(BF16, b.RMSNorm(x, w, 4096, 1e-5)))
	if err != nil {
		t.Fatal(err)
	}
	for _, target := range append([]string{"sm_86", "sm_87", "sm_90"}, targetGoldenTargets...) {
		wantCluster := target != "sm_80" && target != "sm_86" && target != "sm_87" && target != "sm_89"
		cfg := targetCostConfig(target)
		plan, err := CompileFor(expr, "rms_norm", BF16, target)
		if err != nil {
			t.Fatalf("%s CompileFor: %v", target, err)
		}
		if err := plan.SelectSchedules(cfg); err != nil {
			t.Fatalf("%s SelectSchedules: %v", target, err)
		}
		if len(plan.Kernels) != 1 || plan.Kernels[0].Row == nil {
			t.Fatalf("%s kernels = %+v, want 1 RowKernel", target, plan.Kernels)
		}
		if got := plan.Kernels[0].Row.Cluster; got != wantCluster {
			t.Errorf("%s RowKernel.Cluster = %t, want %t", target, got, wantCluster)
		}
	}
}

func ExampleCompileWithCost() {
	b := NewBuilder()
	x := b.Input("x", BF16, 128, 256)
	w := b.Input("w", BF16, 128, 256)
	bias := b.Input("bias", F32, 128)
	root := b.Map(MustLambda("(silu (add $0 $1))"), b.MatMul(x, w), bias)

	expr, _ := Optimize(b.G, root)
	plan, _ := CompileWithCost(expr, "proj", BF16, CostConfig{Device: "NVIDIA H200"})
	tk := plan.Kernels[0].Tile
	fmt.Println(tk.WGMMA, tk.Swizzle128B, tk.GroupM)
	// Output: true true 8
}

// mustEstimateNs returns p.EstimateNs(cfg), failing t if it is an error.
func mustEstimateNs(t *testing.T, p *Plan, cfg CostConfig) float64 {
	t.Helper()
	ns, err := p.EstimateNs(cfg)
	if err != nil {
		t.Fatal(err)
	}
	return ns
}
