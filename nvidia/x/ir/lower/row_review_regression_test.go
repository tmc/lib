package lower

import (
	"strings"
	"testing"
)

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
}
