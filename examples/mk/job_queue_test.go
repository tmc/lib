package main

import (
	"testing"
	"time"
)

func healthyHeldOutTokens() []HeldOutTokenEval {
	tokens := make([]HeldOutTokenEval, 16)
	for i := range tokens {
		tokens[i] = HeldOutTokenEval{
			TokenPos:           i,
			TargetTokenID:      100 + i,
			BaselineTop1ID:     100 + i,
			CandidateTop1ID:    100 + i,
			BaselineTop2Margin: 0.42,
			BaselineLogProb:    -1.65,
			CandidateLogProb:   -1.648, // slight improvement / within noise
			MaxAbsLogitDiffF32: 0.015,
		}
	}
	return tokens
}

func healthySoakSamples() []SoakStepSample {
	const postWarmupPoolBytes = 256 * 1024 * 1024 // 256 MiB fixed post-warmup arena
	samples := make([]SoakStepSample, 12)
	for i := range samples {
		samples[i] = SoakStepSample{
			StepIndex:         i,
			AllocatedBytes:    postWarmupPoolBytes,
			ReservedPoolBytes: postWarmupPoolBytes,
			StepLatencyMS:     5.20 + float64(i%3)*0.05,
		}
	}
	return samples
}

func TestCandidateJobQueue(t *testing.T) {
	probes := DefaultTierCalibrationCandidates()
	// Start with probes[3] (cand_4_gateup_vec4_r1_t128) as initial champion so
	// slower schedules (probes[5]) are rejected at Gate 1 and faster schedules
	// (probes[0], probes[1]) pass Gates 1 & 2.
	baseline := probes[3]
	q, err := NewCandidateJobQueue(baseline)
	if err != nil {
		t.Fatalf("NewCandidateJobQueue: %v", err)
	}

	// 1. Submit a slow schedule candidate from agent-kernel -> must be screened out at Gate 1.
	if err := q.Submit(CandidateJob{
		CandidateID:       "job_gate1_slow_schedule",
		AgentID:           "agent-kernel-search",
		Kind:              CandidateKindKernelCUBIN,
		Priority:          50,
		WarmStartDuration: 850 * time.Millisecond,
		Schedule:          probes[5], // cand_6_unfused_scalar_r1_t64 (much slower than probes[3])
		HeldOutTokens:     healthyHeldOutTokens(),
		SoakSamples:       healthySoakSamples(),
	}); err != nil {
		t.Fatalf("Submit gate1 slow: %v", err)
	}

	// 2. Submit a rebuilt-process candidate whose warm start exceeds the 15s M3 ceiling -> Gate 1 reject.
	if err := q.Submit(CandidateJob{
		CandidateID:       "job_gate1_warmstart_exceeded",
		AgentID:           "agent-host-scheduler",
		Kind:              CandidateKindRebuiltProcess,
		Priority:          45,
		WarmStartDuration: 18500 * time.Millisecond, // > 15s M3 ceiling
		Schedule:          probes[1],
		HeldOutTokens:     healthyHeldOutTokens(),
		SoakSamples:       healthySoakSamples(),
	}); err != nil {
		t.Fatalf("Submit gate1 warmstart: %v", err)
	}

	// 3. Mutation control for Gate 3 (degraded held-out perplexity):
	// Fast schedule (probes[1]) passes Gates 1 & 2, but degrades held-out log-probs -> must fail Gate 3.
	degradedPPLTokens := healthyHeldOutTokens()
	for i := range degradedPPLTokens {
		degradedPPLTokens[i].CandidateLogProb = degradedPPLTokens[i].BaselineLogProb - 0.08 // ~+0.43 PPL degradation
	}
	if err := q.Submit(CandidateJob{
		CandidateID:       "job_gate3_degraded_perplexity_control",
		AgentID:           "agent-quant-fusion",
		Kind:              CandidateKindKernelCUBIN,
		Priority:          40,
		WarmStartDuration: 1200 * time.Millisecond,
		Schedule:          probes[1],
		HeldOutTokens:     degradedPPLTokens,
		SoakSamples:       healthySoakSamples(),
	}); err != nil {
		t.Fatalf("Submit gate3 degraded perplexity: %v", err)
	}

	// 4. Second mutation control for Gate 3 (top-1 token flip on protected >= 0.10 float32 margin).
	flippedTop1Tokens := healthyHeldOutTokens()
	flippedTop1Tokens[3].BaselineTop2Margin = 0.18 // >= 0.10 protected threshold
	flippedTop1Tokens[3].CandidateTop1ID = flippedTop1Tokens[3].BaselineTop1ID + 1
	if err := q.Submit(CandidateJob{
		CandidateID:       "job_gate3_protected_margin_flip_control",
		AgentID:           "agent-epilogue-reorder",
		Kind:              CandidateKindKernelCUBIN,
		Priority:          35,
		WarmStartDuration: 1100 * time.Millisecond,
		Schedule:          probes[1],
		HeldOutTokens:     flippedTop1Tokens,
		SoakSamples:       healthySoakSamples(),
	}); err != nil {
		t.Fatalf("Submit gate3 margin flip: %v", err)
	}

	// 5. Mutation control for Gate 4 (simulated post-warmup device-memory leak):
	// Fast schedule (probes[1]) passes Gates 1, 2, and 3, but leaks 4 MiB per soak step -> must fail Gate 4.
	leakingSoak := healthySoakSamples()
	for i := range leakingSoak {
		leakingSoak[i].AllocatedBytes += int64(i) * 4 * 1024 * 1024
	}
	if err := q.Submit(CandidateJob{
		CandidateID:       "job_gate4_memory_leak_control",
		AgentID:           "agent-host-scheduler",
		Kind:              CandidateKindRebuiltProcess,
		Priority:          30,
		WarmStartDuration: 6400 * time.Millisecond, // 6.4s L4 warm start (< 15s M3 budget)
		Schedule:          probes[1],
		HeldOutTokens:     healthyHeldOutTokens(),
		SoakSamples:       leakingSoak,
	}); err != nil {
		t.Fatalf("Submit gate4 leak: %v", err)
	}

	// 6. Valid rebuilt-process candidate (3.2s GB10 warm start, probes[0] best schedule) -> passes Gates 1-4 and promotes!
	if err := q.Submit(CandidateJob{
		CandidateID:       "job_promote_rebuilt_process_gb10",
		AgentID:           "agent-host-scheduler",
		Kind:              CandidateKindRebuiltProcess,
		Priority:          20,
		WarmStartDuration: 3200 * time.Millisecond, // 3.2s GB10 warm start (< 15s M3 budget)
		Schedule:          probes[0],               // cand_1_fused_vec8_r4_t128
		HeldOutTokens:     healthyHeldOutTokens(),
		SoakSamples:       healthySoakSamples(),
	}); err != nil {
		t.Fatalf("Submit valid candidate: %v", err)
	}

	records, err := q.ProcessAll()
	if err != nil {
		t.Fatalf("ProcessAll: %v", err)
	}
	if len(records) != 6 {
		t.Fatalf("processed %d records, want 6", len(records))
	}

	for _, r := range records {
		t.Logf("candidate=%s kind=%s warm_ms=%.0f promoted=%v failed_gate=%s reason=%q rollback=%s",
			r.CandidateID, r.Kind, r.WarmStartDurationMS, r.Promoted, r.FailedGate, r.FailureReason, r.RolledBackToChampion)
	}

	// Verify Gate 1 rejections.
	if records[0].Promoted || records[0].FailedGate != Gate1FastTier {
		t.Errorf("job 0 (%s): got promoted=%v failedGate=%s, want Gate 1 rejection",
			records[0].CandidateID, records[0].Promoted, records[0].FailedGate)
	}
	if records[1].Promoted || records[1].FailedGate != Gate1FastTier {
		t.Errorf("job 1 (%s): got promoted=%v failedGate=%s, want Gate 1 M3 warm-start rejection",
			records[1].CandidateID, records[1].Promoted, records[1].FailedGate)
	}

	// Verify Gate 3 mutation controls (degraded perplexity & protected margin flip).
	if records[2].Promoted || records[2].FailedGate != Gate3QualityPPL || records[2].RolledBackToChampion != baseline.ID {
		t.Errorf("job 2 (%s): got promoted=%v failedGate=%s rollback=%s, want Gate 3 perplexity rejection and rollback to %s",
			records[2].CandidateID, records[2].Promoted, records[2].FailedGate, records[2].RolledBackToChampion, baseline.ID)
	}
	if records[3].Promoted || records[3].FailedGate != Gate3QualityPPL || records[3].Gate3.ProtectedFlips != 1 {
		t.Errorf("job 3 (%s): got promoted=%v failedGate=%s flips=%d, want Gate 3 protected margin flip rejection",
			records[3].CandidateID, records[3].Promoted, records[3].FailedGate, records[3].Gate3.ProtectedFlips)
	}

	// Verify Gate 4 mutation control (device-memory leak fails and rolls back).
	if records[4].Promoted || records[4].FailedGate != Gate4SoakZeroMemory || records[4].RolledBackToChampion != baseline.ID {
		t.Errorf("job 4 (%s): got promoted=%v failedGate=%s rollback=%s, want Gate 4 memory-leak rejection and rollback to %s",
			records[4].CandidateID, records[4].Promoted, records[4].FailedGate, records[4].RolledBackToChampion, baseline.ID)
	}
	if records[4].Gate4.NetMemoryGrowthBytes <= 0 {
		t.Errorf("job 4 net memory growth = %d, want > 0", records[4].Gate4.NetMemoryGrowthBytes)
	}

	// Verify valid candidate promotion.
	if !records[5].Promoted || records[5].FailedGate != "" {
		t.Errorf("job 5 (%s): expected promotion across Gates 1-4, got promoted=%v failedGate=%s (%s)",
			records[5].CandidateID, records[5].Promoted, records[5].FailedGate, records[5].FailureReason)
	}

	status := q.Status()
	if status.ChampionCandidateID != "job_promote_rebuilt_process_gb10" {
		t.Errorf("active champion = %q, want job_promote_rebuilt_process_gb10", status.ChampionCandidateID)
	}
	if status.PromotedCount != 1 || status.RollbackCount != 5 {
		t.Errorf("status promoted=%d rollbacks=%d, want promoted=1 rollbacks=5",
			status.PromotedCount, status.RollbackCount)
	}
}
