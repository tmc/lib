package lower

import (
	"math"
	"strings"
	"testing"
)

// TestTVMFFIFlashInfer0618Geometry is a regression test verifying that the
// TVM-FFI wrapper launches RowOrderFlashInfer0618 kernels with grid((rows+3)/4),
// block(128) matching __launch_bounds__(128) and Grid(rows), instead of
// block(256) / (rows+7)/8.
func TestTVMFFIFlashInfer0618Geometry(t *testing.T) {
	b1 := NewBuilder()
	x1 := b1.Input("x", BF16, 8, 960)
	r1 := b1.Input("residual", BF16, 8, 960)
	w1 := b1.Input("weight", BF16, 960)
	root1 := b1.ResidualRMSNormOutputsWithPrecision(x1, r1, w1, 960, 1e-5, BF16, SumPrecisionBF16)
	expr1, err := Optimize(b1.G, root1)
	if err != nil {
		t.Fatal(err)
	}
	plan1, err := CompileWithOptions(expr1, "add_rmsnorm_fi0618", BF16, CompileOptions{
		Target:         "sm_103a",
		SumPrecision:   SumPrecisionBF16,
		ReductionOrder: RowOrderFlashInfer0618,
	})
	if err != nil {
		t.Fatal(err)
	}

	b2 := NewBuilder()
	sub := b2.Input("sub", BF16, 8, 1920)
	res := b2.Input("residual", BF16, 8, 1920)
	wp := b2.Input("w_post", BF16, 1920)
	wn := b2.Input("w_next", BF16, 1920)
	root2 := b2.DualResidualRMSNormOutputs(sub, res, wp, wn, 1920, 1e-5, 1e-5, BF16)
	expr2, err := Optimize(b2.G, root2)
	if err != nil {
		t.Fatal(err)
	}
	plan2, err := CompileWithOptions(expr2, "dual_rmsnorm_fi0618", BF16, CompileOptions{
		Target:         "sm_103a",
		SumPrecision:   SumPrecisionBF16,
		ReductionOrder: RowOrderFlashInfer0618,
	})
	if err != nil {
		t.Fatal(err)
	}

	for _, tc := range []struct {
		name string
		rk   RowKernel
	}{
		{"add_rmsnorm", *plan1.Kernels[0].Row},
		{"dual_rmsnorm", *plan2.Kernels[0].Row},
	} {
		t.Run(tc.name, func(t *testing.T) {
			src, err := SourceTVMFFI(tc.rk)
			if err != nil {
				t.Fatalf("SourceTVMFFI: %v", err)
			}
			wantLaunch := "const dim3 grid(((unsigned)rows + 3) / 4), block(128);"
			if !strings.Contains(src, wantLaunch) {
				t.Errorf("TVM-FFI wrapper missing %q:\n%s", wantLaunch, src)
			}
			if strings.Contains(src, "block(256)") || strings.Contains(src, "+ 7) / 8") {
				t.Errorf("TVM-FFI wrapper emitted wrong 256-thread / 8-row launch for FlashInfer0618:\n%s", src)
			}
		})
	}
}

// TestSkinnyGEMMTailD960Geometry is a regression test verifying that a D=960
// BF16 RMSNorm skinny-GEMM tail uses the post-inBlock 32-thread (8 rows/block)
// geometry instead of the standalone 128-thread geometry, and that a
// RowOrderFlashInfer0618 tail is rejected explicitly instead of being silently
// downgraded.
func TestSkinnyGEMMTailD960Geometry(t *testing.T) {
	tail := RowKernel{
		Name: "tail_rmsnorm_960",
		D:    960,
		Inputs: []RowTensor{
			{Name: "y_in", DType: BF16, Kind: RowData},
			{Name: "norm_w", DType: BF16, Kind: ColVector},
		},
		Values: []RowValue{
			{Name: "sq", Body: MustLambda("(mul $0 $0)"), Args: []string{"y_in"}},
			{Name: "ss", Reduce: "sum", Body: Identity, Args: []string{"sq"}},
			{Name: "y", Body: MustLambda("(mul (mul $0 (rsqrt (add (div $1 960) 1e-5))) $2)"), Args: []string{"y_in", "ss", "norm_w"}},
		},
		Outputs: []RowTensor{
			{Name: "norm_out", DType: BF16, Kind: RowData, Value: "y"},
		},
	}
	g := SkinnyGEMM{
		Name:   "proj_tail960",
		N:      960,
		K:      256,
		MaxM:   16,
		Weight: WeightBF16,
		Out:    BF16,
		Tail:   &tail,
		TailIn: "y_in",
	}
	src, err := g.CUDA()
	if err != nil {
		t.Fatalf("SkinnyGEMM.CUDA: %v", err)
	}
	// With TailThreads == 32 (post-inBlock), each block runs 8 rows so the tail
	// block count is (M + 7) / 8 rather than M.
	if !strings.Contains(src, "(M + 7) / 8") && !strings.Contains(src, "(M+7)/8") {
		t.Errorf("expected 8-rows-per-block tail loop for D=960 skinny-GEMM tail, got:\n%s", src)
	}

	// Nit 9: RowOrderFlashInfer0618 must be rejected explicitly as a tail.
	fiTail := tail
	fiTail.ReductionOrder = RowOrderFlashInfer0618
	gFI := g
	gFI.Tail = &fiTail
	if _, err := gFI.CUDA(); err == nil || !strings.Contains(err.Error(), "FlashInfer0618") {
		t.Errorf("expected explicit FlashInfer0618 tail error, got %v", err)
	}
}

// TestMultiOutputPlanDownstreamConsumers is a regression test verifying that
// multi-output plans preserve all outputs (including residual_out) across
// EmitPDL, Plan.Megakernel, PlanArena, and PlanL2PersistenceForPlan, and that
// single-output-only planners return an explicit error instead of silently
// dropping non-final outputs.
func TestMultiOutputPlanDownstreamConsumers(t *testing.T) {
	b := NewBuilder()
	x := b.Input("x", BF16, 4, 960)
	r := b.Input("residual", BF16, 4, 960)
	w := b.Input("weight", BF16, 960)
	root := b.ResidualRMSNormOutputs(x, r, w, 960, 1e-5, BF16)
	expr, err := Optimize(b.G, root)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := CompileFor(expr, "fused_res_norm", BF16, "sm_103a")
	if err != nil {
		t.Fatal(err)
	}
	if len(plan.AllOutputs()) != 2 {
		t.Fatalf("plan.AllOutputs() = %v, want 2 outputs", plan.AllOutputs())
	}

	// 1. EmitPDL must register residual_out with BF16 (uint16_t*) in stage
	// params, stage outputs, PDLPlanSource.Outputs, and host launcher params.
	pdl, err := plan.EmitPDL("fused_res_norm")
	if err != nil {
		t.Fatalf("EmitPDL: %v", err)
	}
	if len(pdl.Outputs) != 2 {
		t.Fatalf("pdl.Outputs = %v, want 2 outputs", pdl.Outputs)
	}
	if len(pdl.Stages[0].Outputs) != 2 {
		t.Fatalf("pdl.Stages[0].Outputs = %v, want 2 outputs", pdl.Stages[0].Outputs)
	}
	if !strings.Contains(pdl.Kernels, "uint16_t* __restrict__ residual_out") {
		t.Errorf("PDL stage kernel missing uint16_t* residual_out:\n%s", pdl.Kernels)
	}
	if strings.Contains(pdl.Kernels, "float* __restrict__ residual_out") {
		t.Errorf("PDL stage kernel typed residual_out as float*:\n%s", pdl.Kernels)
	}
	if !strings.Contains(pdl.Launcher, "uint16_t* residual_out") || !strings.Contains(pdl.Launcher, "uint16_t* norm_out") {
		t.Errorf("PDL launcher missing residual_out or norm_out:\n%s", pdl.Launcher)
	}

	// 2. Plan.Megakernel must preserve both outputs in Megakernel.Outputs and
	// megakernel CUDA parameter list.
	mega, err := plan.Megakernel("fused_res_norm_mega")
	if err != nil {
		t.Fatalf("Plan.Megakernel: %v", err)
	}
	if len(mega.Outputs) != 2 {
		t.Fatalf("mega.Outputs = %v, want 2 outputs", mega.Outputs)
	}
	megaCUDA, err := mega.CUDA()
	if err != nil {
		t.Fatalf("Megakernel.CUDA: %v", err)
	}
	if !strings.Contains(megaCUDA, "uint16_t* __restrict__ residual_out") || !strings.Contains(megaCUDA, "uint16_t* __restrict__ norm_out") {
		t.Errorf("Megakernel.CUDA missing residual_out or norm_out params:\n%s", megaCUDA)
	}

	// Nit 9: Plan.Megakernel must explicitly reject RowOrderFlashInfer0618.
	bFI := NewBuilder()
	xFI := bFI.Input("x", BF16, 4, 960)
	rFI := bFI.Input("residual", BF16, 4, 960)
	wFI := bFI.Input("weight", BF16, 960)
	rootFI := bFI.ResidualRMSNormOutputsWithPrecision(xFI, rFI, wFI, 960, 1e-5, BF16, SumPrecisionBF16)
	exprFI, err := Optimize(bFI.G, rootFI)
	if err != nil {
		t.Fatal(err)
	}
	planFI, err := CompileWithOptions(exprFI, "fi0618_plan", BF16, CompileOptions{
		Target:         "sm_103a",
		SumPrecision:   SumPrecisionBF16,
		ReductionOrder: RowOrderFlashInfer0618,
	})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := planFI.Megakernel("fi0618_mega"); err == nil || !strings.Contains(err.Error(), "FlashInfer0618") {
		t.Errorf("expected explicit FlashInfer0618 megakernel error, got %v", err)
	}

	// 3. PlanArena must keep any temp that matches a non-final entry in
	// Plan.Outputs live until the plan ends (no aliasing with later temps).
	arenaPlan := &Plan{
		Name: "multi_out_arena",
		Temps: []Tensor{
			{Name: "residual_out", DType: BF16, Shape: []int{4, 960}},
			{Name: "later_tmp", DType: BF16, Shape: []int{4, 960}},
		},
		Output: Tensor{Name: "norm_out", DType: BF16, Shape: []int{4, 960}},
		Outputs: []Tensor{
			{Name: "residual_out", DType: BF16, Shape: []int{4, 960}},
			{Name: "norm_out", DType: BF16, Shape: []int{4, 960}},
		},
		Kernels: []PlanKernel{
			{Args: []string{"x", "residual_out"}},
			{Args: []string{"x", "later_tmp", "norm_out"}},
		},
	}
	arena, err := PlanArena([]*Plan{arenaPlan}, 0, true)
	if err != nil {
		t.Fatalf("PlanArena: %v", err)
	}
	if arena.Offsets[0]["residual_out"] == arena.Offsets[0]["later_tmp"] {
		t.Errorf("PlanArena aliased multi-output tensor residual_out (off=%d) with later_tmp (off=%d)",
			arena.Offsets[0]["residual_out"], arena.Offsets[0]["later_tmp"])
	}

	// 4. PlanL2PersistenceForPlan must emit entries for both residual_out and norm_out.
	l2, err := PlanL2PersistenceForPlan(plan, 64<<20)
	if err != nil {
		t.Fatalf("PlanL2PersistenceForPlan: %v", err)
	}
	seenL2 := make(map[string]bool)
	for _, e := range l2.Entries {
		seenL2[e.Name] = true
	}
	if !seenL2["residual_out"] || !seenL2["norm_out"] {
		t.Errorf("PlanL2PersistenceForPlan entries missing residual_out or norm_out: %v", seenL2)
	}

	// 5. Single-output-only planners must explicitly reject multi-output plans.
	if _, err := FuseCrossLayerPlans(plan, plan, CrossLayerGlue{BridgeInput: "x"}); err == nil || !strings.Contains(err.Error(), "multi-output") {
		t.Errorf("FuseCrossLayerPlans: expected multi-output error, got %v", err)
	}
	if _, _, err := BuildFusedEAGLE3TargetDraftMegakernel(plan, 256, 2, 4); err == nil || !strings.Contains(err.Error(), "multi-output") {
		t.Errorf("BuildFusedEAGLE3TargetDraftMegakernel: expected multi-output error, got %v", err)
	}
	if err := fuseStore(plan, StoreReduceAdd); err == nil || !strings.Contains(err.Error(), "multi-output") {
		t.Errorf("fuseStore: expected multi-output error, got %v", err)
	}

	// 6. Plan.Output.Shape and Plan.Outputs[last].Shape must not alias, and
	// cloneHopperPlan / renameHopperPlanTensors must preserve and rename Outputs.
	cloned := cloneHopperPlan(plan)
	if len(cloned.Outputs) != 2 {
		t.Fatalf("cloneHopperPlan dropped Outputs: got %v", cloned.Outputs)
	}
	cloned.Output.Shape[0] = 99
	if cloned.Outputs[len(cloned.Outputs)-1].Shape[0] == 99 {
		t.Errorf("cloneHopperPlan aliased Output.Shape with Outputs[last].Shape")
	}
	if plan.Output.Shape[0] == 99 || plan.Outputs[len(plan.Outputs)-1].Shape[0] == 99 {
		t.Errorf("cloneHopperPlan aliased cloned Shape with original plan")
	}
	plan.Output.Shape[0] = 77
	if plan.Outputs[len(plan.Outputs)-1].Shape[0] == 77 {
		t.Errorf("emitOutputs aliased Plan.Output.Shape with Plan.Outputs[last].Shape")
	}
	plan.Output.Shape[0] = 4
	renameHopperPlanTensors(cloned, map[string]string{
		"residual_out": "tp_residual_out",
		"norm_out":     "tp_norm_out",
	})
	if cloned.Outputs[0].Name != "tp_residual_out" || cloned.Outputs[1].Name != "tp_norm_out" || cloned.Output.Name != "tp_norm_out" {
		t.Errorf("renameHopperPlanTensors did not rename Outputs: Output=%s Outputs=%v", cloned.Output.Name, cloned.Outputs)
	}
}

// TestMisplacedOutputOpReturnsError is a regression test verifying that
// OpOutput or OpOutputs placed outside the root returns a clean error instead
// of overflowing the stack.
func TestMisplacedOutputOpReturnsError(t *testing.T) {
	t.Run("root_OpOutput", func(t *testing.T) {
		b := NewBuilder()
		x := b.Input("x", BF16, 4, 64)
		out := b.Output("y", BF16, x)
		expr, err := Extract(b.G, out)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := Compile(expr, "bad_out", BF16); err == nil {
			t.Fatal("expected error for root OpOutput, got nil")
		}
	})

	t.Run("OpOutput_inside_Map", func(t *testing.T) {
		b := NewBuilder()
		x := b.Input("x", BF16, 4, 64)
		nested := b.Map(MustLambda("(add $0 $1)"), b.Output("y", BF16, x), x)
		expr, err := Extract(b.G, nested)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := Compile(expr, "bad_nested_out", BF16); err == nil {
			t.Fatal("expected error for OpOutput inside Map, got nil")
		}
	})

	t.Run("nested_OpOutputs", func(t *testing.T) {
		b := NewBuilder()
		x := b.Input("x", BF16, 4, 64)
		inner := b.Outputs(b.Output("a", BF16, x))
		outer := b.Outputs(b.Output("b", BF16, inner))
		expr, err := Extract(b.G, outer)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := Compile(expr, "bad_nested_outputs", BF16); err == nil {
			t.Fatal("expected error for nested OpOutputs, got nil")
		}
	})
}

// TestPDLTempColVectorLoadedAfterWait is a regression test verifying that under
// PDL, a ColVector backed by a Temp written by an earlier kernel in the same
// Plan is loaded strictly after eg_pdl_wait(), while static plan-input
// ColVectors are still prefetched before eg_pdl_wait().
func TestPDLTempColVectorLoadedAfterWait(t *testing.T) {
	// Stage 1: MatMul([1, 64], [64, 64]) -> temp [1, 64] (broadcast as ColVector).
	// Stage 2: RowKernel over [4, 64] reading both static ColVector weight w and
	//          dynamic ColVector temp from Stage 1.
	b := NewBuilder()
	a := b.Input("a", BF16, 1, 64)
	wm := b.Input("wm", BF16, 64, 64)
	x := b.Input("x", BF16, 4, 64)
	wStatic := b.Input("w_static", BF16, 64)
	dynVec := b.Cast(BF16, b.MatMul(a, wm)) // [1, 64] temp -> ColVector for [4, 64]
	// RMSNorm using dynamic weight, then add static weight so both appear as ColVectors.
	scaled := b.Map(MustLambda("(mul (mul $0 $1) $2)"), x, dynVec, wStatic)
	expr, err := Optimize(b.G, scaled)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := CompileWithOptions(expr, "pdl_dyn_colvec", BF16, CompileOptions{PDL: true})
	if err != nil {
		t.Fatalf("CompileWithOptions: %v", err)
	}
	if len(plan.Kernels) < 2 {
		t.Fatalf("expected >= 2 kernels (producer + consumer), got %d", len(plan.Kernels))
	}
	consumer := plan.Kernels[len(plan.Kernels)-1].Row
	if consumer == nil {
		t.Fatalf("final kernel is not a RowKernel")
	}

	var staticBuf, dynBuf string
	for _, in := range consumer.Inputs {
		if in.Kind != ColVector {
			continue
		}
		if in.buffer() == "w_static" {
			if in.Dynamic {
				t.Errorf("static plan input w_static marked Dynamic=true")
			}
			staticBuf = in.buffer()
		} else {
			if !in.Dynamic {
				t.Errorf("temp ColVector %q marked Dynamic=false", in.buffer())
			}
			dynBuf = in.buffer()
		}
	}
	if staticBuf == "" || dynBuf == "" {
		t.Fatalf("expected both static (%q) and dynamic (%q) ColVectors in %+v", staticBuf, dynBuf, consumer.Inputs)
	}

	src, err := consumer.CUDA()
	if err != nil {
		t.Fatalf("consumer.CUDA: %v", err)
	}
	bodyStart := strings.Index(src, "{\n")
	if bodyStart < 0 {
		t.Fatalf("missing kernel body in:\n%s", src)
	}
	body := src[bodyStart:]
	waitIdx := strings.Index(body, "eg_pdl_wait();")
	if waitIdx < 0 {
		t.Fatalf("missing eg_pdl_wait() in PDL kernel:\n%s", src)
	}
	beforeWait := body[:waitIdx]
	afterWait := body[waitIdx:]
	if !strings.Contains(beforeWait, staticBuf) {
		t.Errorf("static ColVector %s not prefetched before eg_pdl_wait():\n%s", staticBuf, body)
	}
	if strings.Contains(beforeWait, dynBuf) {
		t.Errorf("temp ColVector %s prefetched BEFORE eg_pdl_wait():\n%s", dynBuf, beforeWait)
	}
	if !strings.Contains(afterWait, dynBuf) {
		t.Errorf("temp ColVector %s not loaded after eg_pdl_wait():\n%s", dynBuf, afterWait)
	}

	// Also verify RowOrderFlashInfer0618 does not prefetch a Dynamic weight
	// (while still prefetching a static weight ahead of eg_pdl_wait()).
	bFI := NewBuilder()
	subFI := bFI.Input("sub", BF16, 4, 64)
	resFI := bFI.Input("residual", BF16, 4, 64)
	wpFI := bFI.Input("w_post", BF16, 64)
	wnFI := bFI.Input("w_next", BF16, 64)
	rootFI := bFI.DualResidualRMSNormOutputs(subFI, resFI, wpFI, wnFI, 64, 1e-5, 1e-5, BF16)
	exprFI, err := Optimize(bFI.G, rootFI)
	if err != nil {
		t.Fatal(err)
	}
	planFI, err := CompileWithOptions(exprFI, "pdl_fi0618_dynw", BF16, CompileOptions{
		PDL:            true,
		SumPrecision:   SumPrecisionBF16,
		ReductionOrder: RowOrderFlashInfer0618,
	})
	if err != nil {
		t.Fatalf("CompileWithOptions FI0618: %v", err)
	}
	for _, tc := range []struct {
		static  string
		dynamic string
	}{
		{static: "w_post", dynamic: "w_next"},
		{static: "w_next", dynamic: "w_post"},
	} {
		t.Run(tc.dynamic, func(t *testing.T) {
			rk := *planFI.Kernels[0].Row
			rk.Inputs = append([]RowTensor(nil), rk.Inputs...)
			for i, in := range rk.Inputs {
				if in.Kind == ColVector && in.buffer() == tc.dynamic {
					rk.Inputs[i].Dynamic = true
				}
			}
			body, err := rk.body()
			if err != nil {
				t.Fatal(err)
			}
			before, after, ok := strings.Cut(body, "eg_pdl_wait();")
			if !ok {
				t.Fatalf("missing eg_pdl_wait() in FI0618 kernel:\n%s", body)
			}
			if !strings.Contains(before, tc.static) {
				t.Errorf("want static weight %s prefetched before eg_pdl_wait:\n%s", tc.static, before)
			}
			if strings.Contains(before, tc.dynamic) || !strings.Contains(after, tc.dynamic) {
				t.Errorf("want dynamic weight %s loaded after eg_pdl_wait only:\n%s", tc.dynamic, body)
			}
		})
	}
}

// TestStridedViewD960FallbackGeometry is a regression test verifying that a
// D=960 BF16 RMSNorm over a strided [rows, 964] slice compiles by falling back
// from VEC=8 to an alignment-compatible vector width (vec=4 or vec=2) and
// matches the CPU reference, while contiguous D=960 keeps VEC=8.
func TestStridedViewD960FallbackGeometry(t *testing.T) {
	// Contiguous D=960 keeps VEC=8.
	bContig := NewBuilder()
	xc := bContig.Input("x", BF16, 4, 960)
	wc := bContig.Input("w", BF16, 960)
	exprC, err := Optimize(bContig.G, bContig.RMSNorm(xc, wc, 960, 1e-5))
	if err != nil {
		t.Fatal(err)
	}
	planC, err := Compile(exprC, "contig960", BF16)
	if err != nil {
		t.Fatal(err)
	}
	if _, _, vec := planC.Kernels[0].Row.geometry(); vec != 8 {
		t.Errorf("contiguous D=960 vec = %d, want 8", vec)
	}

	// Strided [4, 964] sliced to [4, 960] at offset 0 (mod 4) and offset 2 (mod 2).
	for _, tc := range []struct {
		name    string
		start   int
		wantVec int
	}{
		{"stride964_off0", 0, 4},
		{"stride964_off2", 2, 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			b := NewBuilder()
			full := b.Input("full", BF16, 4, 964)
			sliced := b.Slice(full, tc.start, 960)
			w := b.Input("w", BF16, 960)
			expr, err := Optimize(b.G, b.RMSNorm(sliced, w, 960, 1e-5))
			if err != nil {
				t.Fatal(err)
			}
			plan, err := Compile(expr, "strided960_"+tc.name, BF16)
			if err != nil {
				t.Fatalf("Compile strided D=960 failed: %v", err)
			}
			rk := *plan.Kernels[0].Row
			_, _, vec := rk.geometry()
			if vec != tc.wantVec {
				t.Errorf("strided D=960 (%s) vec = %d, want %d", tc.name, vec, tc.wantVec)
			}

			// Verify numerical parity via hostemu.
			rows := 4
			fullBuf := make([]float64, rows*964)
			for i := range fullBuf {
				fullBuf[i] = math.Sin(float64(i)*0.13) * 1.5
			}
			wBuf := make([]float64, 960)
			for i := range wBuf {
				wBuf[i] = 0.8 + 0.2*math.Cos(float64(i)*0.07)
			}
			outName := rk.Outputs[0].Name
			gotBufs, refBufs := runRowKernel(t, rk, rows, map[string]typed{
				"full":  {BF16, fullBuf},
				"w":     {BF16, wBuf},
				outName: {BF16, make([]float64, rows*960)},
			})
			var maxDiff float64
			for i := range refBufs[outName] {
				if d := math.Abs(gotBufs[outName][i] - refBufs[outName][i]); d > maxDiff {
					maxDiff = d
				}
			}
			if maxDiff > 2e-2 {
				t.Errorf("strided D=960 maxDiff = %g > 2e-2", maxDiff)
			}
		})
	}
}

// TestFlashInfer0618MixedPlanFallback is a regression test verifying that
// CompileOptions{ReductionOrder: RowOrderFlashInfer0618} applies FI0618 only to
// eligible RowKernels and falls back to RowOrderDefault for non-RMSNorm helper
// kernels (such as SwiGLU / elementwise transforms) in the same plan.
func TestFlashInfer0618MixedPlanFallback(t *testing.T) {
	b := NewBuilder()
	x := b.Input("x", BF16, 4, 960)
	g := b.Input("gate", BF16, 4, 960)
	wNorm := b.Input("w_norm", BF16, 960)
	// Non-RMSNorm row kernel: SiLU(g) * x materialized as a BF16 temp via Slice,
	// feeding an eligible D=960 BF16 RMSNorm row kernel in the same plan.
	act := b.Cast(BF16, b.Map(MustLambda("(mul (mul $0 (div 1 (add 1 (exp (neg $0))))) $1)"), g, x))
	norm := b.RMSNorm(b.Slice(act, 0, 960), wNorm, 960, 1e-5)

	expr, err := Optimize(b.G, norm)
	if err != nil {
		t.Fatal(err)
	}
	plan, err := CompileWithOptions(expr, "mixed_fi0618", BF16, CompileOptions{
		ReductionOrder: RowOrderFlashInfer0618,
	})
	if err != nil {
		t.Fatalf("mixed plan compile under RowOrderFlashInfer0618 failed: %v", err)
	}
	var sawDefaultRow, sawFI0618Row bool
	for _, pk := range plan.Kernels {
		if pk.Row == nil {
			continue
		}
		if pk.Row.ReductionOrder == RowOrderFlashInfer0618 {
			sawFI0618Row = true
		} else if pk.Row.ReductionOrder == RowOrderDefault {
			sawDefaultRow = true
		}
	}
	if !sawDefaultRow {
		t.Errorf("expected non-RMSNorm row kernel to fall back to RowOrderDefault")
	}
	if !sawFI0618Row {
		t.Errorf("expected eligible D=960 BF16 RMSNorm row kernel to use RowOrderFlashInfer0618")
	}
}

// TestSumPrecisionBF16Enforced is a regression test verifying that
// CompileOptions.SumPrecision == SumPrecisionBF16 rejects an FP32-sum
// ResidualRMSNormOutputs graph instead of silently ignoring the option.
func TestSumPrecisionBF16Enforced(t *testing.T) {
	b := NewBuilder()
	x := b.Input("x", BF16, 4, 960)
	r := b.Input("residual", BF16, 4, 960)
	w := b.Input("weight", BF16, 960)
	exprF32, err := Optimize(b.G, b.ResidualRMSNormOutputs(x, r, w, 960, 1e-5, BF16))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := CompileWithOptions(exprF32, "mismatch_prec", BF16, CompileOptions{
		SumPrecision: SumPrecisionBF16,
	}); err == nil || !strings.Contains(err.Error(), "SumPrecisionBF16") {
		t.Errorf("expected SumPrecisionBF16 mismatch error, got %v", err)
	}

	b2 := NewBuilder()
	x2 := b2.Input("x", BF16, 4, 960)
	r2 := b2.Input("residual", BF16, 4, 960)
	w2 := b2.Input("weight", BF16, 960)
	exprBF16, err := Optimize(b2.G, b2.ResidualRMSNormOutputsWithPrecision(x2, r2, w2, 960, 1e-5, BF16, SumPrecisionBF16))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := CompileWithOptions(exprBF16, "match_prec", BF16, CompileOptions{
		SumPrecision: SumPrecisionBF16,
	}); err != nil {
		t.Errorf("expected SumPrecisionBF16 to accept BF16-sum graph, got %v", err)
	}
}

func TestPDLFlashInfer0618TempWeightLoadedAfterWait(t *testing.T) {
	b := NewBuilder()
	x := b.Input("x", BF16, 4, 64)
	r := b.Input("residual", BF16, 4, 64)
	weight := b.Input("weight", BF16, 64)
	expr, err := Optimize(b.G, b.ResidualRMSNormOutputsWithPrecision(x, r, weight, 64, 1e-5, BF16, SumPrecisionBF16))
	if err != nil {
		t.Fatal(err)
	}
	plan, err := CompileWithOptions(expr, "fi0618_temp_weight", BF16, CompileOptions{
		PDL:            true,
		SumPrecision:   SumPrecisionBF16,
		ReductionOrder: RowOrderFlashInfer0618,
	})
	if err != nil {
		t.Fatal(err)
	}
	rk := plan.Kernels[0].Row
	for i, in := range rk.Inputs {
		if in.Kind == ColVector {
			rk.Inputs[i].Dynamic = true
		}
	}
	body, err := rk.body()
	if err != nil {
		t.Fatal(err)
	}
	before, after, ok := strings.Cut(body, "eg_pdl_wait();")
	if !ok || strings.Contains(before, "weight") || !strings.Contains(after, "weight") {
		t.Errorf("want weight loaded after eg_pdl_wait only:\n%s", body)
	}
}

func TestFlashInfer0618RejectsIneligibleRootRow(t *testing.T) {
	b := NewBuilder()
	x := b.Input("x", BF16, 4, 64)
	expr, err := Optimize(b.G, b.Map(MustLambda("(add $0 $0)"), x))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := CompileWithOptions(expr, "fi0618_bad_root", BF16, CompileOptions{
		ReductionOrder: RowOrderFlashInfer0618,
	}); err == nil {
		t.Fatal("ineligible root row kernel accepted FI0618")
	}
}
