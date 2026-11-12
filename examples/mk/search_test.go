package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"strings"
	"testing"
)

func TestEndToEndSyntheticSearchMilestone(t *testing.T) {
	cfg := DefaultSearchPipelineConfig()
	cfg.TargetArch = "sm_121a"
	cfg.HiddenSize = 256
	cfg.InterSize = 512
	cfg.KeepTopAnalytical = 8
	cfg.IncludeMutantsForGateTest = true
	cfg.ReplaySteps = 4

	rep, err := RunEndToEndSearch(cfg)
	if err != nil {
		t.Fatalf("RunEndToEndSearch failed: %v", err)
	}

	// 1. Verify search space enumeration covers all fusion modes, tiling layouts, and CTA sizes.
	if rep.TotalEnumerated != 15 {
		t.Fatalf("TotalEnumerated = %d, want 15", rep.TotalEnumerated)
	}

	seenFusion := make(map[FusionDimension]int)
	seenTiling := make(map[TilingDimension]int)
	seenThreads := make(map[int]int)
	seenMutants := make(map[CandidateMutantKind]int)

	for _, sc := range rep.AnalyticalScores {
		seenFusion[sc.Fusion]++
		seenTiling[sc.Tiling]++
		seenThreads[sc.BlockThreads]++
		seenMutants[sc.Mutant]++
	}

	for _, f := range []FusionDimension{
		SearchFusionUnfused,
		SearchFusionGateUpSwiGLU,
		SearchFusionRMSNormGateUpSwiGLU,
	} {
		if seenFusion[f] == 0 {
			t.Errorf("search space missing fusion dimension %q", f)
		}
	}

	for _, tl := range []TilingDimension{
		SearchTileScalar1Row,
		SearchTileVec4BF16_1Row,
		SearchTileVec8BF16_1Row,
		SearchTileVec8BF16_2Row,
		SearchTileVec8BF16_4Row,
	} {
		if seenTiling[tl] == 0 {
			t.Errorf("search space missing tiling dimension %q", tl)
		}
	}

	for _, th := range []int{64, 128, 256} {
		if seenThreads[th] == 0 {
			t.Errorf("search space missing CTA thread count %d", th)
		}
	}

	// 2. Verify every candidate has a unique SourceSHA256 and PTXSHA256 and observable PTX/geometry differences.
	div := rep.BinaryDiversity
	if div.UniqueSourceSHA256 != rep.TotalEnumerated {
		t.Errorf("UniqueSourceSHA256 = %d, want %d", div.UniqueSourceSHA256, rep.TotalEnumerated)
	}
	if div.UniquePTXSHA256 != rep.TotalEnumerated {
		t.Errorf("UniquePTXSHA256 = %d, want %d", div.UniquePTXSHA256, rep.TotalEnumerated)
	}
	if !div.ObservedScalarU16Load {
		t.Error("expected PTX to contain scalar u16 global loads (ld.global.u16) for scalar tiling")
	}
	if !div.ObservedVec2U32Load {
		t.Error("expected PTX to contain 64-bit vector global loads (ld.global.v2.u32) for vec4 tiling")
	}
	if !div.ObservedVec4U32Load {
		t.Error("expected PTX to contain 128-bit vector global loads (ld.global.v4.u32) for vec8 tiling")
	}
	if !div.ObservedSharedXStaging {
		t.Error("expected PTX to contain shared memory staging declaration (.shared ... smem_x)")
	}
	if len(div.DistinctGridXValues) < 3 {
		t.Errorf("DistinctGridXValues = %v, want at least 3 distinct grid dimensions (for 1, 2, 4 rows/CTA)", div.DistinctGridXValues)
	}
	if len(div.DistinctBlockXValues) != 3 {
		t.Errorf("DistinctBlockXValues = %v, want [64, 128, 256]", div.DistinctBlockXValues)
	}
	if len(div.DistinctLaunchCounts) != 2 {
		t.Errorf("DistinctLaunchCounts = %v, want [1, 3]", div.DistinctLaunchCounts)
	}

	// 3. Verify analytical cost model & pruning.
	if rep.PrunedCount == 0 {
		t.Fatal("expected analytical cost model to prune slow scalar/unfused candidates")
	}
	costByID := make(map[string]AnalyticalCandidateCost, len(rep.AnalyticalScores))
	for _, sc := range rep.AnalyticalScores {
		costByID[sc.CandidateID] = sc
		if sc.GlobalBytesRead+sc.GlobalBytesWritten != sc.TotalGlobalBytes {
			t.Errorf("%s: GlobalBytesRead (%d) + GlobalBytesWritten (%d) != TotalGlobalBytes (%d)",
				sc.CandidateID, sc.GlobalBytesRead, sc.GlobalBytesWritten, sc.TotalGlobalBytes)
		}
	}

	unfusedScalar := costByID["cand_01_unfused_scalar_1row_t64"]
	fusedScalar := costByID["cand_05_fused_gu_scalar_1row_t64"]
	fusedVec8_1Row := costByID["cand_07_fused_gu_vec8_1row_t128"]
	fusedVec8_2Row := costByID["cand_08_fused_gu_vec8_2row_t128"]
	fusedVec8_4Row := costByID["cand_12_fused_norm_gu_vec8_4row_t128"]

	if !unfusedScalar.Pruned {
		t.Error("expected cand_01_unfused_scalar_1row_t64 to be pruned by analytical cost model")
	}
	if !fusedScalar.Pruned {
		t.Error("expected cand_05_fused_gu_scalar_1row_t64 to be pruned by analytical cost model")
	}
	if unfusedScalar.LaunchCount != 3 || fusedVec8_1Row.LaunchCount != 1 {
		t.Errorf("launch counts: unfused=%d, fused=%d; want 3 and 1",
			unfusedScalar.LaunchCount, fusedVec8_1Row.LaunchCount)
	}
	if unfusedScalar.TotalGlobalBytes <= fusedVec8_1Row.TotalGlobalBytes {
		t.Errorf("expected unfused total global bytes (%d) > fused vec8_1row total global bytes (%d)",
			unfusedScalar.TotalGlobalBytes, fusedVec8_1Row.TotalGlobalBytes)
	}
	if fusedVec8_2Row.GlobalBytesRead >= fusedVec8_1Row.GlobalBytesRead {
		t.Errorf("expected 2-row CTA global bytes read (%d) < 1-row CTA global bytes read (%d)",
			fusedVec8_2Row.GlobalBytesRead, fusedVec8_1Row.GlobalBytesRead)
	}
	if fusedVec8_4Row.GlobalBytesRead >= fusedVec8_2Row.GlobalBytesRead {
		t.Errorf("expected 4-row CTA global bytes read (%d) < 2-row CTA global bytes read (%d)",
			fusedVec8_4Row.GlobalBytesRead, fusedVec8_2Row.GlobalBytesRead)
	}
	if unfusedScalar.CoalescingEfficiency != 0.25 || fusedVec8_4Row.CoalescingEfficiency != 0.95 {
		t.Errorf("unexpected coalescing efficiencies: scalar=%.2f, vec8=%.2f",
			unfusedScalar.CoalescingEfficiency, fusedVec8_4Row.CoalescingEfficiency)
	}

	// 4. Verify all 3 injected mutants are REJECTED and MutableStateSandbox restores all buffers cleanly.
	if len(rep.RejectedCandidates) != 3 {
		t.Fatalf("RejectedCandidates len = %d, want 3", len(rep.RejectedCandidates))
	}
	rejectedMutants := make(map[CandidateMutantKind]CandidateSandboxEvaluation)
	for _, rej := range rep.RejectedCandidates {
		if rej.Passed {
			t.Errorf("mutant candidate %s marked Passed=true, want false", rej.CandidateID)
		}
		if rej.QualificationState != QualStateRejected {
			t.Errorf("mutant candidate %s QualificationState = %s, want %s",
				rej.CandidateID, rej.QualificationState, QualStateRejected)
		}
		if !rej.SandboxRestored || !rej.SandboxRestoredClean {
			t.Errorf("mutant candidate %s did not restore sandbox cleanly (restored=%v, clean=%v)",
				rej.CandidateID, rej.SandboxRestored, rej.SandboxRestoredClean)
		}
		if rej.PreRunXSHA256 == "" || rej.PreRunXSHA256 != rej.PostEvalXSHA256 {
			t.Errorf("mutant candidate %s corrupted read-only x after rollback: pre=%s post=%s",
				rej.CandidateID, rej.PreRunXSHA256, rej.PostEvalXSHA256)
		}
		if rej.PreRunPos != rej.PostEvalPos {
			t.Errorf("mutant candidate %s left d_pos mutated after rollback: pre=%d post=%d",
				rej.CandidateID, rej.PreRunPos, rej.PostEvalPos)
		}
		if len(rej.RejectionReasons) == 0 {
			t.Errorf("mutant candidate %s has empty RejectionReasons", rej.CandidateID)
		}
		rejectedMutants[rej.Mutant] = rej
	}

	for _, wantMut := range []CandidateMutantKind{
		MutantWrongColumnStride,
		MutantDropWarpReduction,
		MutantCorruptReadOnlyInput,
	} {
		eval, ok := rejectedMutants[wantMut]
		if !ok {
			t.Errorf("mutant %q was not evaluated and rejected", wantMut)
			continue
		}
		if wantMut == MutantCorruptReadOnlyInput {
			if eval.StateViolation == "" || !strings.Contains(eval.StateViolation, "read-only buffer \"x\" corrupted") {
				t.Errorf("MutantCorruptReadOnlyInput expected read-only buffer x state violation, got %q", eval.StateViolation)
			}
			if eval.FinalYNumerical.FaultWord == 0 {
				t.Errorf("MutantCorruptReadOnlyInput expected non-zero device fault word, got 0")
			}
		}
	}

	// 5. Verify all valid survivors pass NumericalContract (MaxAbsErr < 1e-2, Cosine > 0.9999),
	// fused Vec8 candidate wins, is promoted, replayed across 4 steps, and survives faulty canary rollback.
	if len(rep.SurvivingCandidates) != cfg.KeepTopAnalytical {
		t.Fatalf("SurvivingCandidates len = %d, want %d", len(rep.SurvivingCandidates), cfg.KeepTopAnalytical)
	}
	for _, surv := range rep.SurvivingCandidates {
		if !surv.Passed {
			t.Errorf("survivor %s has Passed=false", surv.CandidateID)
		}
		if surv.Mutant != MutantNone {
			t.Errorf("mutant %s survived verification!", surv.CandidateID)
		}
		if surv.FinalYNumerical.MaxAbsDiff >= 1e-2 {
			t.Errorf("survivor %s MaxAbsDiff = %g, want < 1e-2", surv.CandidateID, surv.FinalYNumerical.MaxAbsDiff)
		}
		if surv.FinalYNumerical.CosineSim <= 0.9999 {
			t.Errorf("survivor %s CosineSim = %f, want > 0.9999", surv.CandidateID, surv.FinalYNumerical.CosineSim)
		}
		if surv.FinalYNumerical.FaultWord != 0 {
			t.Errorf("survivor %s FaultWord = %d, want 0", surv.CandidateID, surv.FinalYNumerical.FaultWord)
		}
	}

	if rep.Winner == nil {
		t.Fatal("expected non-nil Winner")
	}
	if rep.Winner.CandidateID != "cand_12_fused_norm_gu_vec8_4row_t128" {
		t.Errorf("Winner.CandidateID = %q, want %q", rep.Winner.CandidateID, "cand_12_fused_norm_gu_vec8_4row_t128")
	}
	if rep.Winner.Fusion != SearchFusionRMSNormGateUpSwiGLU {
		t.Errorf("Winner.Fusion = %q, want %q", rep.Winner.Fusion, SearchFusionRMSNormGateUpSwiGLU)
	}
	if rep.Winner.Tiling.VectorWidthElements() != 8 {
		t.Errorf("Winner vector width = %d, want 8", rep.Winner.Tiling.VectorWidthElements())
	}
	if rep.AnalyticalSpeedup <= 4.0 {
		t.Errorf("AnalyticalSpeedup = %.2f, want > 4.0x over unfused scalar baseline", rep.AnalyticalSpeedup)
	}

	if len(rep.InitialReplaySteps) != 4 {
		t.Fatalf("InitialReplaySteps len = %d, want 4", len(rep.InitialReplaySteps))
	}
	for i, step := range rep.InitialReplaySteps {
		if !step.Passed {
			t.Errorf("replay step %d failed", i)
		}
		if step.PTXSHA256 != rep.Winner.Provenance.PTXSHA256 {
			t.Errorf("replay step %d PTXSHA256 = %s, want %s", i, step.PTXSHA256, rep.Winner.Provenance.PTXSHA256)
		}
		if step.PosAfter != step.PosBefore+1 {
			t.Errorf("replay step %d position did not advance by 1: before=%d after=%d", i, step.PosBefore, step.PosAfter)
		}
	}

	if rep.FaultyPromotionCanary == nil {
		t.Fatal("expected non-nil FaultyPromotionCanary")
	}
	if rep.FaultyPromotionCanary.Promoted {
		t.Error("expected staged faulty candidate to be rejected by promotion canary, but Promoted=true")
	}
	if !rep.FaultyPromotionCanary.RolledBackToWinner {
		t.Error("expected RolledBackToWinner=true after faulty promotion canary")
	}
	if !rep.FaultyPromotionCanary.SandboxRestoredClean {
		t.Error("expected SandboxRestoredClean=true after faulty promotion canary")
	}
	if rep.FaultyPromotionCanary.ActivePTXSHA256 != rep.Winner.Provenance.PTXSHA256 {
		t.Errorf("after rollback ActivePTXSHA256 = %s, want winner %s",
			rep.FaultyPromotionCanary.ActivePTXSHA256, rep.Winner.Provenance.PTXSHA256)
	}
	if rep.ActivePTXSHA256 != rep.Winner.Provenance.PTXSHA256 {
		t.Errorf("final ActivePTXSHA256 = %s, want winner %s",
			rep.ActivePTXSHA256, rep.Winner.Provenance.PTXSHA256)
	}
	if len(rep.PostRollbackReplay) != 2 {
		t.Fatalf("PostRollbackReplay len = %d, want 2", len(rep.PostRollbackReplay))
	}
	for i, step := range rep.PostRollbackReplay {
		if !step.Passed || step.PTXSHA256 != rep.Winner.Provenance.PTXSHA256 {
			t.Errorf("post-rollback replay step %d failed or used wrong PTX: %+v", i, step)
		}
	}

	// 6. Verify honest hardware-pending reporting when run on host without GPU.
	if rep.NativeTimingMeasured {
		t.Error("expected NativeTimingMeasured=false on host simulator run")
	}
	if rep.TimingQualification != QualStateHardwarePending {
		t.Errorf("TimingQualification = %s, want %s", rep.TimingQualification, QualStateHardwarePending)
	}
	if !errors.Is(rep.TimingQualification.NativeStatusError(), ErrHardwarePending) {
		t.Errorf("expected NativeStatusError() to wrap ErrHardwarePending, got %v", rep.TimingQualification.NativeStatusError())
	}
	if len(rep.CapabilityGaps.Entries) != 8 {
		t.Fatalf("CapabilityGaps.Entries len = %d, want 8", len(rep.CapabilityGaps.Entries))
	}
	if rep.CapabilityGaps.HostVerifiedCount != 5 || rep.CapabilityGaps.HardwarePendingCount != 3 {
		t.Errorf("CapabilityGaps counts: host_verified=%d hardware_pending=%d, want 5 and 3",
			rep.CapabilityGaps.HostVerifiedCount, rep.CapabilityGaps.HardwarePendingCount)
	}
}

func TestSearchCLISubcommand(t *testing.T) {
	// 1. Verify human-readable table output.
	var stdout, stderr bytes.Buffer
	err := runSearchCmd([]string{
		"-arch", "sm_121a",
		"-dim-h", "256",
		"-dim-inter", "512",
		"-keep-top", "8",
	}, &stdout, &stderr)
	if err != nil {
		t.Fatalf("runSearchCmd text failed: %v (stderr=%s)", err, stderr.String())
	}

	out := stdout.String()
	requiredSections := []string{
		"=== Megakernel Search & Verification Pipeline (H=256, Inter=512, Arch=sm_121a) ===",
		"--- Stage 1: Analytical Cost Model & Pruning ---",
		"--- Stage 3: Rejected Candidates & Transactional Sandbox Rollback ---",
		"--- Stage 4: Verified Survivor Leaderboard ---",
		"--- Stage 5: Winner Promotion, Multi-Step Replay & Safe Canary Rollback ---",
		"--- Capability Gap & Qualification Report ---",
		"cand_12_fused_norm_gu_vec8_4row_t128",
		"cand_13_mutant_wrong_col_stride",
		"cand_14_mutant_drop_warp_reduction",
		"cand_15_mutant_corrupt_readonly_x",
		"RolledBackToWinner=true",
		"NativeGPUExecution_sm121a",
	}
	for _, sec := range requiredSections {
		if !strings.Contains(out, sec) {
			t.Errorf("mk search text output missing %q:\n%s", sec, out)
		}
	}

	// 2. Verify structured JSON output.
	stdout.Reset()
	stderr.Reset()
	err = runSearchCmd([]string{
		"-arch", "sm_121a",
		"-dim-h", "256",
		"-dim-inter", "512",
		"-keep-top", "8",
		"-json",
	}, &stdout, &stderr)
	if err != nil {
		t.Fatalf("runSearchCmd -json failed: %v (stderr=%s)", err, stderr.String())
	}

	var parsed SearchPipelineReport
	if err := json.Unmarshal(stdout.Bytes(), &parsed); err != nil {
		t.Fatalf("unmarshal mk search -json output: %v", err)
	}
	if parsed.Winner == nil || parsed.Winner.CandidateID != "cand_12_fused_norm_gu_vec8_4row_t128" {
		t.Errorf("JSON winner = %+v, want cand_12_fused_norm_gu_vec8_4row_t128", parsed.Winner)
	}
	if len(parsed.RejectedCandidates) != 3 {
		t.Errorf("JSON RejectedCandidates = %d, want 3", len(parsed.RejectedCandidates))
	}
	if parsed.FaultyPromotionCanary == nil || !parsed.FaultyPromotionCanary.RolledBackToWinner {
		t.Errorf("JSON FaultyPromotionCanary = %+v, want RolledBackToWinner=true", parsed.FaultyPromotionCanary)
	}
}
