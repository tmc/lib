package main

import (
	"bytes"
	"encoding/json"
	"math"
	"strings"
	"testing"
)

func TestAuthoritativeWorkloadContractValidation(t *testing.T) {
	w, err := NewSyntheticSearchWorkload(64, 128, 0xCA7F00D)
	if err != nil {
		t.Fatalf("NewSyntheticSearchWorkload: %v", err)
	}
	if w.AuthoritativeContract == nil {
		t.Fatal("expected NewSyntheticSearchWorkload to populate AuthoritativeContract")
	}

	defContract := DefaultAuthoritativeWorkloadContract(w)
	if err := defContract.Validate(); err != nil {
		t.Fatalf("DefaultAuthoritativeWorkloadContract.Validate() failed: %v", err)
	}

	strictContract := StrictCotemporalAuthoritativeContract(w)
	if err := strictContract.Validate(); err != nil {
		t.Fatalf("StrictCotemporalAuthoritativeContract.Validate() failed: %v", err)
	}

	sandbox := NewWorkloadStateSandbox(w)
	if err := defContract.ValidateSandboxBuffers(sandbox); err != nil {
		t.Fatalf("ValidateSandboxBuffers failed on valid sandbox: %v", err)
	}

	invalidCases := []struct {
		name   string
		mutate func(*AuthoritativeWorkloadContract)
	}{
		{
			name: "invalid_rounding",
			mutate: func(c *AuthoritativeWorkloadContract) {
				c.Rounding = RoundingPolicy("round_random")
			},
		},
		{
			name: "invalid_intermediate_materialization",
			mutate: func(c *AuthoritativeWorkloadContract) {
				c.IntermediateMaterialization = IntermediateMaterializationPolicy("undefined_drift")
			},
		},
		{
			name: "invalid_allowed_quant_variance",
			mutate: func(c *AuthoritativeWorkloadContract) {
				c.AllowedQuantVariance = AllowedQuantVariancePolicy("arbitrary_int2")
			},
		},
		{
			name: "invalid_tie_breaking",
			mutate: func(c *AuthoritativeWorkloadContract) {
				c.TieBreaking = TieBreakingPolicy("highest_id")
			},
		},
		{
			name: "invalid_fault_behavior",
			mutate: func(c *AuthoritativeWorkloadContract) {
				c.FaultBehavior = FaultBehaviorPolicy("ignore_fault")
			},
		},
		{
			name: "act_q_without_release_before_return",
			mutate: func(c *AuthoritativeWorkloadContract) {
				for i := range c.BufferLifetimes {
					if c.BufferLifetimes[i].BufferName == "act_q" {
						c.BufferLifetimes[i].MustReleaseBeforeReturn = false
					}
				}
			},
		},
		{
			name: "missing_required_buffer",
			mutate: func(c *AuthoritativeWorkloadContract) {
				c.BufferLifetimes = c.BufferLifetimes[:len(c.BufferLifetimes)-1]
			},
		},
	}

	for _, tc := range invalidCases {
		t.Run(tc.name, func(t *testing.T) {
			bad := DefaultAuthoritativeWorkloadContract(w)
			tc.mutate(&bad)
			if err := bad.Validate(); err == nil {
				t.Fatalf("expected Validate() error for %s, got nil", tc.name)
			}

			_, err := RunEndToEndSearch(SearchPipelineConfig{
				HiddenSize:            64,
				InterSize:             128,
				Seed:                  42,
				NumericalContract:     bad.Numerical,
				AuthoritativeContract: &bad,
			})
			if err == nil {
				t.Fatalf("expected RunEndToEndSearch to fail pre-search validation for %s", tc.name)
			}
		})
	}
}

func TestStrictCotemporalContractRejectsFusedIntermediateElision(t *testing.T) {
	w, err := NewSyntheticSearchWorkload(64, 128, 0x51A1C7)
	if err != nil {
		t.Fatalf("NewSyntheticSearchWorkload: %v", err)
	}
	strictContract := StrictCotemporalAuthoritativeContract(w)
	sandbox := NewWorkloadStateSandbox(w)

	unfusedCand := &SearchCandidate{
		ID:     "cand_unfused_strict",
		Fusion: SearchFusionUnfused,
		Tiling: SearchTileScalar1Row,
		Launch: LaunchDimension{BlockThreads: 128},
		Mutant: MutantNone,
	}
	evalUnfused, err := EvaluateCandidateUnderAuthoritativeContract(
		unfusedCand, w, sandbox, strictContract, HostCandidateRunner{}, 10.0,
	)
	if err != nil {
		t.Fatalf("EvaluateCandidateUnderAuthoritativeContract(unfused): %v", err)
	}
	if !evalUnfused.Passed {
		t.Fatalf("expected SearchFusionUnfused to pass StrictCotemporalAuthoritativeContract, got rejections: %v",
			evalUnfused.RejectionReasons)
	}
	if evalUnfused.SwiGLUNumerical.MaxULPDiff != 0 || evalUnfused.FinalYNumerical.MaxULPDiff != 0 {
		t.Fatalf("expected SearchFusionUnfused MaxULPDiff == 0 under strict cotemporal contract, got swiglu=%d finalY=%d",
			evalUnfused.SwiGLUNumerical.MaxULPDiff, evalUnfused.FinalYNumerical.MaxULPDiff)
	}

	for _, fusionMode := range []FusionDimension{SearchFusionGateUpSwiGLU, SearchFusionRMSNormGateUpSwiGLU} {
		fusedCand := &SearchCandidate{
			ID:     "cand_fused_" + string(fusionMode),
			Fusion: fusionMode,
			Tiling: SearchTileVec8BF16_2Row,
			Launch: LaunchDimension{BlockThreads: 128},
			Mutant: MutantNone,
		}
		_, _, violation := ResolveCandidateReferenceUnderContract(fusedCand, w, strictContract)
		if violation == "" {
			t.Fatalf("expected non-empty semanticViolation for fusion=%s under StrictCotemporalAuthoritativeContract", fusionMode)
		}
		if !strings.Contains(violation, string(IntermediateStrictBF16Cotemporal)) {
			t.Fatalf("expected semanticViolation to mention %s, got %q", IntermediateStrictBF16Cotemporal, violation)
		}

		evalFused, err := EvaluateCandidateUnderAuthoritativeContract(
			fusedCand, w, sandbox, strictContract, HostCandidateRunner{}, 8.0,
		)
		if err != nil {
			t.Fatalf("EvaluateCandidateUnderAuthoritativeContract(%s): %v", fusionMode, err)
		}
		if evalFused.Passed {
			t.Fatalf("expected fused candidate %s to be rejected under StrictCotemporalAuthoritativeContract", fusionMode)
		}
		if !strings.Contains(evalFused.SemanticViolation, "strict_bf16_cotemporal") {
			t.Fatalf("expected SemanticViolation to cite strict_bf16_cotemporal violation, got %q",
				evalFused.SemanticViolation)
		}
		if !evalFused.SandboxRestored || !evalFused.SandboxRestoredClean {
			t.Fatalf("expected sandbox to be restored cleanly after rejecting %s: restored=%v clean=%v",
				fusionMode, evalFused.SandboxRestored, evalFused.SandboxRestoredClean)
		}
	}
}

func TestDefaultAuthoritativeContractPermitsFusedIntermediateElision(t *testing.T) {
	w, err := NewSyntheticSearchWorkload(64, 128, 0xBEEF42)
	if err != nil {
		t.Fatalf("NewSyntheticSearchWorkload: %v", err)
	}
	defContract := DefaultAuthoritativeWorkloadContract(w)
	if defContract.IntermediateMaterialization != IntermediateAllowFP32Unrounded {
		t.Fatalf("expected DefaultAuthoritativeWorkloadContract to use %s, got %s",
			IntermediateAllowFP32Unrounded, defContract.IntermediateMaterialization)
	}
	sandbox := NewWorkloadStateSandbox(w)

	modes := []FusionDimension{
		SearchFusionUnfused,
		SearchFusionGateUpSwiGLU,
		SearchFusionRMSNormGateUpSwiGLU,
	}
	for _, mode := range modes {
		cand := &SearchCandidate{
			ID:     "cand_default_" + string(mode),
			Fusion: mode,
			Tiling: SearchTileVec8BF16_2Row,
			Launch: LaunchDimension{BlockThreads: 128},
			Mutant: MutantNone,
		}
		_, _, violation := ResolveCandidateReferenceUnderContract(cand, w, defContract)
		if violation != "" {
			t.Fatalf("unexpected semanticViolation for mode=%s under DefaultAuthoritativeWorkloadContract: %s", mode, violation)
		}
		eval, err := EvaluateCandidateUnderAuthoritativeContract(
			cand, w, sandbox, defContract, HostCandidateRunner{}, 8.0,
		)
		if err != nil {
			t.Fatalf("EvaluateCandidateUnderAuthoritativeContract(%s): %v", mode, err)
		}
		if !eval.Passed {
			t.Fatalf("expected mode=%s to pass under DefaultAuthoritativeWorkloadContract, got rejections=%v",
				mode, eval.RejectionReasons)
		}
	}
}

func TestPipelineSpecAllowedQuantVarianceEnforcement(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}

	// Synthesize candidates for batch bucket B=8 (which includes tcgen05_mxfp8 and BF16 tiles).
	var irBuf, candBuf, costBuf bytes.Buffer
	if err := FilterEmitIR(topo, []int{8}, &irBuf); err != nil {
		t.Fatalf("FilterEmitIR: %v", err)
	}
	if err := FilterExpandRewrites(&irBuf, &candBuf, false); err != nil {
		t.Fatalf("FilterExpandRewrites: %v", err)
	}
	if err := FilterScoreAndPruneCost(&candBuf, &costBuf, "NVIDIA H200", "sm_90a", 10); err != nil {
		t.Fatalf("FilterScoreAndPruneCost: %v", err)
	}

	var candidates []CostedCandidateRecord
	for _, line := range strings.Split(strings.TrimSpace(costBuf.String()), "\n") {
		if strings.TrimSpace(line) == "" {
			continue
		}
		var rec CostedCandidateRecord
		if err := json.Unmarshal([]byte(line), &rec); err != nil {
			t.Fatalf("unmarshal CostedCandidateRecord: %v", err)
		}
		candidates = append(candidates, rec)
	}
	if len(candidates) == 0 {
		t.Fatal("expected non-empty costed candidate slice")
	}

	// 1. Under DTypeBF16 -> AllowedQuantVariance == QuantVarianceNone:
	// tcgen05_mxfp8 must be rejected for introducing unpermitted quantization variance.
	bf16Spec := NewPipelineSpec(topo, []int{8}, DTypeBF16)
	if bf16Spec.AuthoritativeContract.AllowedQuantVariance != QuantVarianceNone {
		t.Fatalf("expected QuantVarianceNone for DTypeBF16, got %s", bf16Spec.AuthoritativeContract.AllowedQuantVariance)
	}
	bf16Results, err := VerifyPipelineCandidates(bf16Spec, candidates, BenchVerifyOptions{})
	if err != nil {
		t.Fatalf("VerifyPipelineCandidates(bf16Spec): %v", err)
	}
	sawRejectedMXFP8 := false
	sawPassingBF16 := false
	for _, res := range bf16Results {
		if res.Tiling == "tcgen05_mxfp8" {
			if res.ContractPassed {
				t.Fatalf("expected tcgen05_mxfp8 candidate %s to be rejected under QuantVarianceNone", res.CandidateID)
			}
			if !strings.Contains(res.RejectReason, string(QuantVarianceNone)) {
				t.Fatalf("expected RejectReason to mention %s, got %q", QuantVarianceNone, res.RejectReason)
			}
			sawRejectedMXFP8 = true
		} else if res.Mutant == "none" {
			if !res.ContractPassed {
				t.Fatalf("expected clean BF16 candidate %s to pass under QuantVarianceNone, got %s", res.CandidateID, res.RejectReason)
			}
			sawPassingBF16 = true
		}
	}
	if !sawRejectedMXFP8 || !sawPassingBF16 {
		t.Fatalf("expected both rejected tcgen05_mxfp8 (%v) and passing BF16 (%v) candidates", sawRejectedMXFP8, sawPassingBF16)
	}

	// 2. Under DTypeMXFP8 -> AllowedQuantVariance == QuantVarianceBlock32MXFP8:
	// tcgen05_mxfp8 quantization drift is explicitly permitted by the contract.
	mxfp8Spec := NewPipelineSpec(topo, []int{8}, DTypeMXFP8)
	if mxfp8Spec.AuthoritativeContract.AllowedQuantVariance != QuantVarianceBlock32MXFP8 {
		t.Fatalf("expected QuantVarianceBlock32MXFP8 for DTypeMXFP8, got %s", mxfp8Spec.AuthoritativeContract.AllowedQuantVariance)
	}
	mxfp8Results, err := VerifyPipelineCandidates(mxfp8Spec, candidates, BenchVerifyOptions{})
	if err != nil {
		t.Fatalf("VerifyPipelineCandidates(mxfp8Spec): %v", err)
	}
	sawPassingMXFP8 := false
	for _, res := range mxfp8Results {
		if res.Tiling == "tcgen05_mxfp8" && res.Mutant == "none" {
			if !res.ContractPassed {
				t.Fatalf("expected clean tcgen05_mxfp8 candidate %s to pass under QuantVarianceBlock32MXFP8, got %s",
					res.CandidateID, res.RejectReason)
			}
			sawPassingMXFP8 = true
		}
	}
	if !sawPassingMXFP8 {
		t.Fatal("expected at least one passing tcgen05_mxfp8 candidate under QuantVarianceBlock32MXFP8")
	}
}

func TestDeterministicTieBreakingAndBufferedLifetimes(t *testing.T) {
	// Exact tie between indices 1, 3, and 5 at score 4.5, and tie between 0 and 4 at 2.0.
	scores := []float32{2.0, 4.5, 1.0, 4.5, 2.0, 4.5}
	topIDs, err := DeterministicTopKTieBreak(scores, 4, TieBreakLowestID)
	if err != nil {
		t.Fatalf("DeterministicTopKTieBreak: %v", err)
	}
	want := []int32{1, 3, 5, 0}
	for i := range want {
		if topIDs[i] != want[i] {
			t.Fatalf("DeterministicTopKTieBreak[%d] = %d, want %d (full=%v)", i, topIDs[i], want[i], topIDs)
		}
	}

	if err := VerifyDeterministicTieBreaking(scores, 4, want, TieBreakLowestID); err != nil {
		t.Fatalf("VerifyDeterministicTieBreaking failed on canonical lowest-ID order: %v", err)
	}

	// Swapping tied IDs 1 and 3 must be rejected.
	wrongTieOrder := []int32{3, 1, 5, 0}
	if err := VerifyDeterministicTieBreaking(scores, 4, wrongTieOrder, TieBreakLowestID); err == nil {
		t.Fatal("expected VerifyDeterministicTieBreaking to reject non-lowest-ID tie-breaking order")
	}

	// Non-finite score must be rejected.
	nanScores := []float32{1.0, float32(math.NaN()), 2.0}
	if _, err := DeterministicTopKTieBreak(nanScores, 2, TieBreakLowestID); err == nil {
		t.Fatal("expected DeterministicTopKTieBreak to reject NaN score")
	}

	// Verify BufferedLifetimeContract on act_q and explicit OwnedQuantizedActivation release.
	w, err := NewSyntheticSearchWorkload(64, 128, 0x1234)
	if err != nil {
		t.Fatalf("NewSyntheticSearchWorkload: %v", err)
	}
	contract := DefaultAuthoritativeWorkloadContract(w)
	foundActQ := false
	for _, bl := range contract.BufferLifetimes {
		if bl.BufferName == "act_q" {
			foundActQ = true
			if !bl.MustReleaseBeforeReturn || bl.Scope != "ephemeral_step" {
				t.Fatalf("unexpected act_q lifetime contract: %+v", bl)
			}
		}
	}
	if !foundActQ {
		t.Fatal("missing act_q in DefaultAuthoritativeWorkloadContract.BufferLifetimes")
	}

	layout := DefaultMXFP8ActivationLayout(2, 32, QuantRoundNearestEven)
	srcBF16 := make([]uint16, 64)
	for i := range srcBF16 {
		srcBF16[i] = EncodeBF16(float32(i+1) * 0.125)
	}
	owned, err := QuantizeActivationOwned(srcBF16, layout)
	if err != nil {
		t.Fatalf("QuantizeActivationOwned: %v", err)
	}
	if err := owned.VerifyLive(); err != nil {
		t.Fatalf("VerifyLive before Release: %v", err)
	}
	if err := owned.Release(); err != nil {
		t.Fatalf("Release: %v", err)
	}
	if err := owned.VerifyLive(); err == nil {
		t.Fatal("expected VerifyLive to fail after Release")
	}
	if !owned.Released() {
		t.Fatal("expected owned.Released() == true after Release")
	}
}
