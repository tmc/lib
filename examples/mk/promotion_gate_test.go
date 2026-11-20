package main

import (
	"context"
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestPromotionGatesAndMutants(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Minute)
	defer cancel()

	var engCfg BatchEngineConfig
	if os.Getenv("MK_NATIVE_TEST") == "1" {
		if err := requireMKNativeLock(os.Getenv, "MK_NATIVE_TEST"); err != nil {
			t.Fatalf("native gate enabled but %v: run under gpu-lock", err)
		}
		logNVCCVersion(t)
		ckptDir := resolveParityCheckpointDir(t)
		engCfg = DefaultBatchEngineConfig(nil)
		engCfg.CheckpointDir = ckptDir
		engCfg.MaxBatchSize = 8
		engCfg.MaxSeqLen = 2048
		engCfg.ExecutionMode = ModeNative
		engCfg.RequireNative = true
		engCfg.DefaultSpecDraftK = 0
		engCfg.CoalesceWindow = 3 * time.Millisecond
		engCfg.StepDelay = 0
	} else {
		topo, err := PresetTopology("small")
		if err != nil {
			t.Fatalf("PresetTopology: %v", err)
		}
		engCfg = DefaultBatchEngineConfig(topo)
		engCfg.MaxBatchSize = 8
		engCfg.PrefillChunkSize = 16
		engCfg.CoalesceWindow = 2 * time.Millisecond
		engCfg.StepDelay = 0
	}

	engine, err := NewBatchEngine(engCfg)
	if err != nil {
		t.Fatalf("NewBatchEngine: %v", err)
	}
	defer func() {
		if closeErr := engine.Close(); closeErr != nil {
			t.Errorf("engine.Close: %v", closeErr)
		}
	}()

	driver := NewEngineCandidateDriver(engine)

	gateCfg := DefaultPromotionGateConfig()
	gateCfg.ParityReferencePath = filepath.Join("testdata", "serve_parity_ref_1b.json")
	gateCfg.ParityPromptLimit = 3
	gateCfg.ParityTokenLimit = 16
	gateCfg.Gate2Tokens = 10
	gateCfg.Gate2RandomNeighbors = 3
	gateCfg.ABBARounds = 6
	gateCfg.ABBAWarmup = 1
	gateCfg.ABBAItersPerTrial = 6
	gateCfg.CanaryRequests = 4
	gateCfg.CanaryTokens = 2

	pipeline := NewPromotionPipeline(driver, gateCfg)

	// Record baseline prompt token digest before any candidate or mutant evaluation.
	ref, err := LoadParityReferenceFile(gateCfg.ParityReferencePath)
	if err != nil {
		t.Fatalf("LoadParityReferenceFile: %v", err)
	}
	baseG1, err := RunGate1GreedyParity(ctx, engine, gateCfg)
	if err != nil {
		t.Fatalf("baseline RunGate1GreedyParity: %v", err)
	}
	if !baseG1.Passed {
		t.Fatalf("baseline failed Gate 1: %+v", baseG1)
	}

	probePrompt := append([]int32(nil), ref.Prompts[0].IDs...)
	baseProbeResp, err := engine.Submit(ctx, GenerateRequest{
		RequestID:    "baseline-digest-probe",
		PromptTokens: probePrompt,
		MaxNewTokens: 16,
		MinTokens:    16,
		IgnoreEOS:    true,
	})
	if err != nil {
		t.Fatalf("baseline digest probe: %v", err)
	}
	baselineDigest := GreedyTokenDigest(baseProbeResp.GeneratedTokens)

	// -------------------------------------------------------------------------
	// Mutant 1: Corrupted kernel weight/scale -> MUST FAIL Gate 1 & Rollback
	// -------------------------------------------------------------------------
	t.Run("Mutant1_CorruptedWeightScale_FailsGate1", func(t *testing.T) {
		champGenBefore, champLabelBefore := engine.CandidateStamp()
		mutant1Plan := DefaultStepPlanCandidate()
		mutant1Plan.Label = "mutant1-corrupted-weight-scale"
		mutant1Spec := CandidateSpec{
			Label: mutant1Plan.Label,
			Plan:  &mutant1Plan,
		}
		if err := engine.CorruptWeightsForTest(true); err != nil {
			t.Fatalf("CorruptWeightsForTest(true): %v", err)
		}
		rep, err := pipeline.EvaluateAndPromote(ctx, mutant1Spec)
		if err != nil {
			t.Fatalf("EvaluateAndPromote(Mutant1) unexpected error: %v", err)
		}
		if rep.Promoted {
			t.Fatalf("Mutant 1 (corrupted weight/scale) was promoted; want Gate 1 failure")
		}
		if rep.FailedGate != Gate1GreedyParity {
			t.Fatalf("Mutant 1 FailedGate = %q, want %q (rep=%+v)", rep.FailedGate, Gate1GreedyParity, rep)
		}
		if !rep.RolledBack {
			t.Fatalf("Mutant 1 did not trigger rollback")
		}
		if rep.RollbackDurationMs >= 1000.0 {
			t.Fatalf("Mutant 1 rollback took %.3fms >= 1000ms", rep.RollbackDurationMs)
		}
		genAfter, labelAfter := engine.CandidateStamp()
		if genAfter != champGenBefore || labelAfter != champLabelBefore {
			t.Fatalf("post-rollback stamp = (%d, %q), want (%d, %q)", genAfter, labelAfter, champGenBefore, champLabelBefore)
		}
		t.Logf("Mutant 1 failed Gate 1 as required: %s (rollback=%.3fms)", rep.FailureReason, rep.RollbackDurationMs)
	})

	// -------------------------------------------------------------------------
	// Mutant 2: Cross-sequence KV slot alias -> MUST FAIL Gate 2 & Rollback
	// -------------------------------------------------------------------------
	t.Run("Mutant2_CrossSequenceKVSlotAlias_FailsGate2", func(t *testing.T) {
		champGenBefore, champLabelBefore := engine.CandidateStamp()
		mutant2Plan := DefaultStepPlanCandidate()
		mutant2Plan.Label = "mutant2-kv-slot-alias"
		mutant2Spec := CandidateSpec{
			Label: mutant2Plan.Label,
			Plan:  &mutant2Plan,
		}
		engine.SetSlotAliasMutantForTest(true)
		rep, err := pipeline.EvaluateAndPromote(ctx, mutant2Spec)
		if err != nil {
			t.Fatalf("EvaluateAndPromote(Mutant2) unexpected error: %v", err)
		}
		if rep.Promoted {
			t.Fatalf("Mutant 2 (cross-sequence KV slot alias) was promoted; want Gate 2 failure")
		}
		if !rep.Gate1.Passed {
			t.Fatalf("Mutant 2 failed Gate 1 unexpectedly: %s", rep.Gate1.FailureReason)
		}
		if rep.FailedGate != Gate2KVContamination {
			t.Fatalf("Mutant 2 FailedGate = %q, want %q (rep=%+v)", rep.FailedGate, Gate2KVContamination, rep)
		}
		if !rep.RolledBack {
			t.Fatalf("Mutant 2 did not trigger rollback")
		}
		if rep.RollbackDurationMs >= 1000.0 {
			t.Fatalf("Mutant 2 rollback took %.3fms >= 1000ms", rep.RollbackDurationMs)
		}
		genAfter, labelAfter := engine.CandidateStamp()
		if genAfter != champGenBefore || labelAfter != champLabelBefore {
			t.Fatalf("post-rollback stamp = (%d, %q), want (%d, %q)", genAfter, labelAfter, champGenBefore, champLabelBefore)
		}
		t.Logf("Mutant 2 failed Gate 2 as required: %s (rollback=%.3fms)", rep.FailureReason, rep.RollbackDurationMs)
	})

	// -------------------------------------------------------------------------
	// Mutant 3: No-op candidate within A/A noise floor -> MUST FAIL Gate 5 & Rollback
	// -------------------------------------------------------------------------
	t.Run("Mutant3_NoOpWithinAANoiseFloor_FailsGate5", func(t *testing.T) {
		champGenBefore, champLabelBefore := engine.CandidateStamp()
		mutant3Plan := DefaultStepPlanCandidate()
		mutant3Plan.Label = "mutant3-noop-within-aa-noise"
		mutant3Spec := CandidateSpec{
			Label:           mutant3Plan.Label,
			Plan:            &mutant3Plan,
			RecaptureGraphs: false,
		}
		rep, err := pipeline.EvaluateAndPromote(ctx, mutant3Spec)
		if err != nil {
			t.Fatalf("EvaluateAndPromote(Mutant3) unexpected error: %v", err)
		}
		if rep.Promoted {
			t.Fatalf("Mutant 3 (no-op candidate within A/A noise) was promoted; want Gate 5 failure")
		}
		if !rep.Gate1.Passed || !rep.Gate2.Passed {
			t.Fatalf("Mutant 3 failed before Gate 5: G1=%+v G2=%+v", rep.Gate1, rep.Gate2)
		}
		if rep.FailedGate != Gate5ABBAWinBeyondNoise {
			t.Fatalf("Mutant 3 FailedGate = %q, want %q (rep=%+v)", rep.FailedGate, Gate5ABBAWinBeyondNoise, rep)
		}
		if !rep.RolledBack {
			t.Fatalf("Mutant 3 did not trigger rollback")
		}
		if rep.RollbackDurationMs >= 1000.0 {
			t.Fatalf("Mutant 3 rollback took %.3fms >= 1000ms", rep.RollbackDurationMs)
		}
		genAfter, labelAfter := engine.CandidateStamp()
		if genAfter != champGenBefore || labelAfter != champLabelBefore {
			t.Fatalf("post-rollback stamp = (%d, %q), want (%d, %q)", genAfter, labelAfter, champGenBefore, champLabelBefore)
		}
		t.Logf("Mutant 3 failed Gate 5 as required: %s (rollback=%.3fms)", rep.FailureReason, rep.RollbackDurationMs)
	})

	// -------------------------------------------------------------------------
	// Mutant 4: Canary latency spike -> MUST FAIL Gate 6 & Auto-Rollback in <1s
	// -------------------------------------------------------------------------
	t.Run("Mutant4_CanaryLatencySpike_FailsGate6AndRollsBackUnder1s", func(t *testing.T) {
		champGenBefore, champLabelBefore := engine.CandidateStamp()
		mutant4Plan := StepPlanCandidate{
			Label:                 "mutant4-canary-latency-spike",
			GEMMTileID:            2,
			MatmulAlgID:           1,
			PrefillChunkSize:      64,
			GraphWidthBuckets:     []int{1, 2, 4},
			SplitKVFactor:         2,
			L2PrefetchWindowBytes: 256 * 1024,
			AttnThreads:           128,
			CanaryAddedDelay:      5 * time.Millisecond,
		}
		mutant4Spec := CandidateSpec{
			Label:             mutant4Plan.Label,
			Plan:              &mutant4Plan,
			RecaptureGraphs:   true,
			GraphWidthBuckets: []int{1, 2, 4},
		}
		rep, err := pipeline.EvaluateAndPromote(ctx, mutant4Spec)
		if err != nil {
			t.Fatalf("EvaluateAndPromote(Mutant4) unexpected error: %v", err)
		}
		if rep.Promoted {
			t.Fatalf("Mutant 4 (canary latency spike) was promoted; want Gate 6 failure")
		}
		if !rep.Gate1.Passed || !rep.Gate2.Passed || !rep.Gate5.Passed {
			t.Fatalf("Mutant 4 failed before Gate 6: G1=%+v G2=%+v G5=%+v", rep.Gate1, rep.Gate2, rep.Gate5)
		}
		if rep.FailedGate != Gate6CanaryAutoRollback {
			t.Fatalf("Mutant 4 FailedGate = %q, want %q (rep=%+v)", rep.FailedGate, Gate6CanaryAutoRollback, rep)
		}
		if !rep.RolledBack || !rep.Gate6.TriggeredRollback {
			t.Fatalf("Mutant 4 did not trigger automatic rollback in Gate 6: %+v", rep.Gate6)
		}
		if rep.RollbackDurationMs >= 1000.0 {
			t.Fatalf("Mutant 4 automatic rollback took %.3fms >= 1000ms", rep.RollbackDurationMs)
		}
		genAfter, labelAfter := engine.CandidateStamp()
		if genAfter != champGenBefore || labelAfter != champLabelBefore {
			t.Fatalf("post-rollback stamp = (%d, %q), want (%d, %q)", genAfter, labelAfter, champGenBefore, champLabelBefore)
		}
		t.Logf("Mutant 4 failed Gate 6 and rolled back in %.3fms (<1000ms): %s", rep.RollbackDurationMs, rep.FailureReason)
	})

	// Verify baseline greedy-token digest is intact after all 4 failed mutants & rollbacks.
	postMutantsResp, err := engine.Submit(ctx, GenerateRequest{
		RequestID:    "post-mutants-digest-probe",
		PromptTokens: probePrompt,
		MaxNewTokens: 16,
		MinTokens:    16,
		IgnoreEOS:    true,
	})
	if err != nil {
		t.Fatalf("post-mutants digest probe: %v", err)
	}
	if gotDigest := GreedyTokenDigest(postMutantsResp.GeneratedTokens); gotDigest != baselineDigest {
		t.Fatalf("post-mutants digest = %s, want baseline %s", gotDigest, baselineDigest)
	}

	// -------------------------------------------------------------------------
	// Valid Candidate: Passes Gates 1, 2, 5, and 6 and is promoted to champion!
	// -------------------------------------------------------------------------
	t.Run("ValidCandidate_PassesGates1_2_5_6_AndPromotes", func(t *testing.T) {
		validPlan := StepPlanCandidate{
			Label:                 "valid-c6-graph-l2prefetch-splitkv2",
			GEMMTileID:            2,
			MatmulAlgID:           1,
			PrefillChunkSize:      64,
			GraphWidthBuckets:     []int{1, 2, 4, 8},
			SplitKVFactor:         2,
			L2PrefetchWindowBytes: 256 * 1024,
			AttnThreads:           128,
		}
		validSpec := CandidateSpec{
			Label:             validPlan.Label,
			Plan:              &validPlan,
			RecaptureGraphs:   true,
			GraphWidthBuckets: []int{1, 2, 4, 8},
		}
		rep, err := pipeline.EvaluateAndPromote(ctx, validSpec)
		if err != nil {
			t.Fatalf("EvaluateAndPromote(ValidCandidate) error: %v", err)
		}
		if !rep.Promoted || rep.RolledBack {
			t.Fatalf("ValidCandidate failed promotion (failed_gate=%q reason=%q): %+v", rep.FailedGate, rep.FailureReason, rep)
		}
		if !rep.Gate1.Passed || !rep.Gate2.Passed || !rep.Gate5.Passed || !rep.Gate6.Passed {
			t.Fatalf("ValidCandidate did not pass all 4 gates: %+v", rep)
		}
		_, champLabel := engine.CandidateStamp()
		if champLabel != validPlan.Label {
			t.Fatalf("promoted champion label = %q, want %q", champLabel, validPlan.Label)
		}
		t.Logf("ValidCandidate promoted! Gate5: wins=%d/%d p=%.4f base=%.2fus cand=%.2fus speedup=%.2f%% (noise_floor=%.2f%%) Gate6: ratio=%.3fx",
			rep.Gate5.CandidateWins, rep.Gate5.Rounds, rep.Gate5.SignTestP,
			rep.Gate5.BaselineMedianUs, rep.Gate5.CandidateMedianUs,
			rep.Gate5.RelativeSpeedup*100.0, rep.Gate5.EffectiveNoiseFloor*100.0,
			rep.Gate6.RegressionRatio)
	})
}
