package lower

import (
	"strings"
	"testing"
)

func TestReasoningMCTSFusedEAGLE3TargetDraftMegakernel(t *testing.T) {
	const (
		m            = 2
		targetHidden = 256
		draftHidden  = 256
		draftSteps   = 2
		topK         = 4
		eps          = 1e-5
	)

	// Construct a representative target verification post-attention plan ending in BF16 hidden state.
	bTarget := NewBuilder()
	xIn := bTarget.Input("x_in", BF16, m, targetHidden)
	wTarget := bTarget.Input("w_target", BF16, targetHidden, targetHidden)
	proj := bTarget.MatMul(xIn, wTarget)
	normW := bTarget.Input("target_norm", F32, targetHidden)
	targetOut := bTarget.Cast(BF16, bTarget.RMSNorm(proj, normW, targetHidden, eps))

	targetExpr, err := Optimize(bTarget.G, targetOut)
	if err != nil {
		t.Fatalf("Optimize target: %v", err)
	}
	targetPlan, err := Compile(targetExpr, "target_verify", BF16)
	if err != nil {
		t.Fatalf("Compile target: %v", err)
	}
	targetStageCount := len(targetPlan.Kernels)

	fusedPlan, mega, err := BuildFusedEAGLE3TargetDraftMegakernel(targetPlan, draftHidden, draftSteps, topK)
	if err != nil {
		t.Fatalf("BuildFusedEAGLE3TargetDraftMegakernel: %v", err)
	}
	if fusedPlan == nil || mega == nil {
		t.Fatal("expected non-nil fusedPlan and mega")
	}
	if len(mega.Stages) <= targetStageCount {
		t.Fatalf("len(mega.Stages) = %d, want > %d (target stages + EAGLE-3 draft stages)", len(mega.Stages), targetStageCount)
	}

	// Verify stage attribution spans both target_ and eagle3_ stages and emits valid CUDA.
	hasTargetStage := false
	hasEagleStage := false
	for _, st := range mega.Stages {
		if strings.HasPrefix(st.Name, "target_") {
			hasTargetStage = true
		}
		if strings.HasPrefix(st.Name, "eagle3_") {
			hasEagleStage = true
		}
	}
	if !hasTargetStage || !hasEagleStage {
		t.Fatalf("expected both target_ and eagle3_ stages in megakernel, got stages: %+v", mega.Stages)
	}

	src, err := mega.Source()
	if err != nil {
		t.Fatalf("mega.Source(): %v", err)
	}
	for _, sub := range []string{
		"target_verify_eagle3_fused",
		"eg_ready_wait",
		"eg_ready_signal",
	} {
		if !strings.Contains(src, sub) {
			t.Fatalf("fused EAGLE-3 megakernel source missing %q", sub)
		}
	}
}
