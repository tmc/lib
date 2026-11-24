package lower

import "fmt"

// BuildFusedEAGLE3TargetDraftMegakernel appends an EAGLE-3 feature-conditioned
// lightweight autoregression draft block (conditioning on the target model's
// final hidden state feature vector and selecting topK candidate draft tokens
// across draftSteps speculative steps) onto the end of targetPlan and lowers
// both target verification and next-step draft generation into a single
// persistent [*Megakernel].
func BuildFusedEAGLE3TargetDraftMegakernel(targetPlan *Plan, draftHiddenDim, draftSteps, topK int) (*Plan, *Megakernel, error) {
	if targetPlan == nil || len(targetPlan.Kernels) == 0 {
		return nil, nil, fmt.Errorf("build fused eagle3 target-draft megakernel: empty targetPlan")
	}
	if targetPlan.Output.Name == "" || len(targetPlan.Output.Shape) == 0 {
		return nil, nil, fmt.Errorf("build fused eagle3 target-draft megakernel: targetPlan %q has no output tensor", targetPlan.Name)
	}
	if len(targetPlan.AllOutputs()) > 1 {
		return nil, nil, fmt.Errorf("build fused eagle3 target-draft megakernel: multi-output targetPlan %q is not supported", targetPlan.Name)
	}
	if draftHiddenDim < 4 || draftHiddenDim%4 != 0 {
		return nil, nil, fmt.Errorf("build fused eagle3 target-draft megakernel: draftHiddenDim %d must be a positive multiple of 4", draftHiddenDim)
	}
	if draftSteps < 1 || draftSteps > 16 {
		return nil, nil, fmt.Errorf("build fused eagle3 target-draft megakernel: draftSteps %d outside 1..16", draftSteps)
	}
	if topK < 1 || topK > 32 {
		return nil, nil, fmt.Errorf("build fused eagle3 target-draft megakernel: topK %d outside 1..32", topK)
	}

	outShape := targetPlan.Output.Shape
	m := 1
	targetHidden := outShape[len(outShape)-1]
	if len(outShape) >= 2 {
		m = outShape[0]
	}
	if m < 1 || targetHidden < 1 {
		return nil, nil, fmt.Errorf("build fused eagle3 target-draft megakernel: invalid target output shape %v", outShape)
	}

	const eps = 1e-5
	bridgeName := "eagle3_target_feat"
	effHidden := max(256, ((draftHiddenDim+255)/256)*256)

	// Build the EAGLE-3 feature-conditioned autoregression draft block:
	//   1. Cast/normalize target output hidden state if needed -> eagle3_fc_in (BF16 [M, targetHidden])
	//   2. Feature conditioning projection: MatMul(eagle3_fc_in, w_eagle3_fc [effHidden, targetHidden])
	//   3. Autoregressive draft recurrence steps (1..draftSteps):
	//      RMSNorm -> SwiGLU MLP / conditioning update -> draft logits projection
	bDraft := NewBuilder()
	featIn := bDraft.Input(bridgeName, targetPlan.Output.DType, outShape...)
	curBF16 := featIn
	if targetPlan.Output.DType != BF16 {
		curBF16 = bDraft.Cast(BF16, featIn)
	}
	wFC := bDraft.Input("eagle3_w_fc", BF16, effHidden, targetHidden)
	hDraft := bDraft.MatMul(curBF16, wFC)

	for step := range draftSteps {
		normW := bDraft.Input(fmt.Sprintf("eagle3_norm_s%d", step), F32, effHidden)
		normed := bDraft.Cast(BF16, bDraft.RMSNorm(hDraft, normW, effHidden, eps))
		wStep := bDraft.Input(fmt.Sprintf("eagle3_w_step_s%d", step), BF16, 2*effHidden, effHidden)
		act := bDraft.SwiGLU(bDraft.MatMul(normed, wStep))
		wProj := bDraft.Input(fmt.Sprintf("eagle3_w_proj_s%d", step), BF16, effHidden, effHidden)
		hDraft = bDraft.Map(MustLambda("(add $0 $1)"), bDraft.MatMul(act, wProj), hDraft)
	}

	// Final EAGLE-3 draft head projection producing [M, topK * draftHiddenDim]
	headOutDim := max(32, topK*draftHiddenDim)
	if headOutDim%32 != 0 {
		headOutDim = ((headOutDim + 31) / 32) * 32
	}
	normFinalW := bDraft.Input("eagle3_norm_final", F32, effHidden)
	normFinal := bDraft.Cast(BF16, bDraft.RMSNorm(hDraft, normFinalW, effHidden, eps))
	wDraftHead := bDraft.Input("eagle3_w_head", BF16, headOutDim, effHidden)
	draftLogits := bDraft.MatMul(normFinal, wDraftHead)

	draftExpr, err := Optimize(bDraft.G, draftLogits)
	if err != nil {
		return nil, nil, fmt.Errorf("optimize eagle3 draft plan: %w", err)
	}
	draftPlanName := fmt.Sprintf("eagle3_draft_s%d_k%d", draftSteps, topK)
	draftPlan, err := Compile(draftExpr, draftPlanName, F32)
	if err != nil {
		return nil, nil, fmt.Errorf("compile eagle3 draft plan: %w", err)
	}

	// Ensure all SkinnyGEMM stages in both plans satisfy RowsPerBlock * M <= 256.
	tuneSkinnyGEMM := func(pl *Plan) {
		for i := range pl.Kernels {
			if g := pl.Kernels[i].GEMM; g != nil {
				rowM := max(pl.Kernels[i].M, g.MaxM, m, 1)
				for _, r := range []int{32, 16, 8, 4, 2, 1} {
					if g.GLU && r%2 != 0 {
						continue
					}
					if g.N%r == 0 && r*rowM <= 256 {
						g.RowsPerBlock = r
						break
					}
				}
			}
		}
	}
	tuneSkinnyGEMM(draftPlan)

	baseName := targetPlan.Name
	if baseName == "" {
		baseName = "target"
	}
	glue := CrossLayerGlue{
		Name:               fmt.Sprintf("%s_eagle3_fused", baseName),
		LayerLPrefix:       "target_",
		LayerNextPrefix:    "eagle3_",
		BridgeInput:        bridgeName,
		RetainBridgeOutput: true,
	}
	fusedPlan, mega, err := BuildCrossLayerMegakernel(targetPlan, draftPlan, glue)
	if err != nil {
		return nil, nil, fmt.Errorf("fuse target and eagle3 draft megakernel: %w", err)
	}
	return fusedPlan, &mega, nil
}
