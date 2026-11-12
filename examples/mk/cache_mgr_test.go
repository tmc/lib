package main

import (
	"bytes"
	"encoding/json"
	"errors"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

func TestExecutableCacheBatchBucketLookupAndRollback(t *testing.T) {
	store := NewExecutableCacheStore()

	// Verify PutWinner rejects empty PTXSHA256.
	err := store.PutWinner(CachedExecutableEntry{
		OpSignature: "fused_decode_step",
		Arch:        "sm_103a",
		DType:       DTypeMXFP8,
		BatchBucket: BatchBucketB1,
		CandidateID: "bad_no_ptx",
		EntrySymbol: "mk_gemv_mxfp8_vec16",
		PTXSHA256:   "",
	})
	if err == nil {
		t.Fatal("expected PutWinner with empty PTXSHA256 to return an error")
	}

	// Populate baseline + promoted winners for buckets B1, B2_4, B5_8, B9_16, B17_PLUS.
	if err := store.PopulateDefaultBatchWinners("fused_decode_step", "sm_103a", DTypeMXFP8); err != nil {
		t.Fatalf("PopulateDefaultBatchWinners: %v", err)
	}

	lookupCases := []struct {
		batch      int
		wantBucket string
		wantCand   string
		wantSym    string
	}{
		{batch: 1, wantBucket: BatchBucketB1, wantCand: "cand_b1_fused_mxfp8_vec16", wantSym: "mk_gemv_mxfp8_vec16"},
		{batch: 3, wantBucket: BatchBucketB2_4, wantCand: "cand_b2_4_paged_verify_mqa_fp8", wantSym: "mk_paged_verify_mqa_fp8"},
		{batch: 6, wantBucket: BatchBucketB5_8, wantCand: "cand_b5_8_dualstream_grouped_moe", wantSym: "mk_grouped_moe_gemm"},
		{batch: 12, wantBucket: BatchBucketB9_16, wantCand: "cand_b9_16_tcgen05_mxfp8", wantSym: "mk_tcgen05_mxfp8_gemm"},
		{batch: 24, wantBucket: BatchBucketB17Plus, wantCand: "cand_b17_plus_tcgen05_persistent", wantSym: "mk_tcgen05_mxfp8_gemm"},
	}

	for _, tc := range lookupCases {
		gotBucket := ClassifyBatchBucket(tc.batch)
		if gotBucket != tc.wantBucket {
			t.Fatalf("ClassifyBatchBucket(%d) = %q, want %q", tc.batch, gotBucket, tc.wantBucket)
		}
		entry, ok := store.LookupForBatchSize("fused_decode_step", "sm_103a", DTypeMXFP8, tc.batch)
		if !ok {
			t.Fatalf("LookupForBatchSize(B=%d) missed", tc.batch)
		}
		if entry.BatchBucket != tc.wantBucket {
			t.Errorf("LookupForBatchSize(B=%d) bucket = %q, want %q", tc.batch, entry.BatchBucket, tc.wantBucket)
		}
		if entry.CandidateID != tc.wantCand {
			t.Errorf("LookupForBatchSize(B=%d) candidate = %q, want %q", tc.batch, entry.CandidateID, tc.wantCand)
		}
		if entry.EntrySymbol != tc.wantSym {
			t.Errorf("LookupForBatchSize(B=%d) symbol = %q, want %q", tc.batch, entry.EntrySymbol, tc.wantSym)
		}
		if entry.FallbackEntry == nil {
			t.Fatalf("LookupForBatchSize(B=%d) expected non-nil FallbackEntry", tc.batch)
		}
	}

	// Verify disk persistence and SHA-256 tamper rejection.
	tmpDir := t.TempDir()
	cachePath := filepath.Join(tmpDir, "exec_cache.json")
	if err := store.SaveToFile(cachePath); err != nil {
		t.Fatalf("SaveToFile: %v", err)
	}

	reloaded, err := ReadExecutableCacheFile(cachePath)
	if err != nil {
		t.Fatalf("ReadExecutableCacheFile: %v", err)
	}
	if len(reloaded.Entries()) != len(store.Entries()) {
		t.Fatalf("reloaded entries = %d, want %d", len(reloaded.Entries()), len(store.Entries()))
	}

	// Tamper with a measured latency value on disk without updating manifest_sha256.
	rawBytes, err := os.ReadFile(cachePath)
	if err != nil {
		t.Fatalf("ReadFile: %v", err)
	}
	tampered := bytes.Replace(rawBytes, []byte("cand_b2_4_paged_verify_mqa_fp8"), []byte("cand_b2_4_tampered_kernel_0000"), 1)
	tamperedPath := filepath.Join(tmpDir, "exec_cache_tampered.json")
	if err := os.WriteFile(tamperedPath, tampered, 0o644); err != nil {
		t.Fatalf("WriteFile tampered: %v", err)
	}
	if _, err := ReadExecutableCacheFile(tamperedPath); !errors.Is(err, ErrExecutableCacheDigestMismatch) {
		t.Fatalf("expected ErrExecutableCacheDigestMismatch on tampered file, got %v", err)
	}

	// Verify atomic RollbackBucket restores the prior verified fallback kernel.
	restored, err := reloaded.RollbackBucket("fused_decode_step", "sm_103a", DTypeMXFP8, BatchBucketB2_4, "sticky_fault_word_0x01")
	if err != nil {
		t.Fatalf("RollbackBucket: %v", err)
	}
	if restored.CandidateID != "cand_b2_4_baseline_mma" {
		t.Fatalf("restored candidate = %q, want cand_b2_4_baseline_mma", restored.CandidateID)
	}
	if restored.RollbackCount != 1 || restored.RollbackReason != "sticky_fault_word_0x01" {
		t.Errorf("unexpected rollback metadata: count=%d reason=%q", restored.RollbackCount, restored.RollbackReason)
	}

	afterRoll, ok := reloaded.LookupForBatchSize("fused_decode_step", "sm_103a", DTypeMXFP8, 3)
	if !ok || afterRoll.CandidateID != "cand_b2_4_baseline_mma" {
		t.Fatalf("LookupForBatchSize(B=3) after rollback = %q, want cand_b2_4_baseline_mma", afterRoll.CandidateID)
	}

	// Second rollback on the same bucket should fail cleanly when no deeper fallback exists.
	if _, err := reloaded.RollbackBucket("fused_decode_step", "sm_103a", DTypeMXFP8, BatchBucketB2_4, "second_fault"); err == nil {
		t.Fatal("expected second RollbackBucket without remaining fallback to return an error")
	}

	// Verify LRU PruneUnpinned preserves pinned buckets (B1, B2_4) and prunes unpinned ones.
	pruned := reloaded.PruneUnpinned(2)
	if pruned != 3 {
		t.Fatalf("PruneUnpinned(2) pruned = %d, want 3", pruned)
	}
	if len(reloaded.Entries()) != 2 {
		t.Fatalf("remaining entries after PruneUnpinned(2) = %d, want 2", len(reloaded.Entries()))
	}
}

func TestUnifiedKVCacheManagerZeroCopyPrefixAndEviction(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology: %v", err)
	}

	mgr, err := NewUnifiedKVCacheManager(topo, 32, DefaultPagedKVPageSize)
	if err != nil {
		t.Fatalf("NewUnifiedKVCacheManager: %v", err)
	}

	// Build a 32-token system prompt (2 full 16-token FP8 pages).
	systemPrompt := make([]int32, 32)
	for i := range systemPrompt {
		systemPrompt[i] = int32(500 + i)
	}

	seqs := make([]*ManagedSequenceKV, 4)
	for i := 0; i < 4; i++ {
		prompt := make([]int32, 32)
		copy(prompt, systemPrompt)
		seq, hit, err := mgr.AcquireOrForkPrefix("req-"+string(rune('A'+i)), prompt)
		if err != nil {
			t.Fatalf("AcquireOrForkPrefix(%d): %v", i, err)
		}
		if i == 0 && hit {
			t.Errorf("request 0 expected cache miss, got hit")
		}
		if i > 0 && !hit {
			t.Errorf("request %d expected radix prefix cache hit, got miss", i)
		}
		if i > 0 && seq.CachedPrefixTokens != 32 {
			t.Errorf("request %d CachedPrefixTokens = %d, want 32", i, seq.CachedPrefixTokens)
		}
		seqs[i] = seq
	}

	st := mgr.Stats()
	if st.ZeroCopyForks != 3 {
		t.Fatalf("ZeroCopyForks = %d, want 3", st.ZeroCopyForks)
	}
	if st.UsedPhysicalPages != 2 {
		t.Fatalf("UsedPhysicalPages for 4 shared 32-token prompts = %d, want 2", st.UsedPhysicalPages)
	}
	if st.CoWSharedPages != 2 {
		t.Fatalf("CoWSharedPages = %d, want 2", st.CoWSharedPages)
	}
	if st.BytesCopiedOnWrite != 0 {
		t.Fatalf("BytesCopiedOnWrite before divergence = %d, want 0", st.BytesCopiedOnWrite)
	}

	// Verify all 4 sequences initially point to identical physical pages [0, 1].
	for i := 1; i < 4; i++ {
		if seqs[i].PageTable.BlockTable[0] != seqs[0].PageTable.BlockTable[0] ||
			seqs[i].PageTable.BlockTable[1] != seqs[0].PageTable.BlockTable[1] {
			t.Fatalf("seq[%d] block table %v != seq[0] block table %v",
				i, seqs[i].PageTable.BlockTable, seqs[0].PageTable.BlockTable)
		}
	}

	// Verify Copy-on-Write tail isolation when seqs[0] mutates token 31 in shared page 1.
	origK, _, err := seqs[1].PageTable.ReadToken(31)
	if err != nil {
		t.Fatalf("ReadToken(31) before CoW: %v", err)
	}
	stride := mgr.NumKVHeads * mgr.HeadDim
	customK := make([]float32, stride)
	customV := make([]float32, stride)
	for j := range customK {
		customK[j] = 1.75
		customV[j] = -1.25
	}
	if err := seqs[0].PageTable.WriteTokenAt(31, customK, customV); err != nil {
		t.Fatalf("WriteTokenAt(31) on seqs[0]: %v", err)
	}

	if seqs[0].PageTable.BlockTable[1] == seqs[1].PageTable.BlockTable[1] {
		t.Fatal("expected CoW page split on page 1 for seqs[0], but physical page ID remained identical")
	}
	if seqs[0].PageTable.BlockTable[0] != seqs[1].PageTable.BlockTable[0] {
		t.Fatal("expected page 0 to remain shared after CoW split on page 1")
	}

	// Verify sibling seqs[1] token 31 was completely isolated from seqs[0]'s mutation.
	afterSibK, _, err := seqs[1].PageTable.ReadToken(31)
	if err != nil {
		t.Fatalf("ReadToken(31) on seqs[1]: %v", err)
	}
	for j := range origK {
		if math.Abs(float64(afterSibK[j]-origK[j])) > 1e-6 {
			t.Fatalf("sibling seqs[1] token 31 corrupted at %d: got %f, want %f", j, afterSibK[j], origK[j])
		}
	}

	// Step all 4 sequences across 5 speculative-verify iterations (specDraftK=3) so each sequence
	// diverges, exercises speculative rollback (accepted < 3), and completes a new 16-token page
	// that gets committed back into the radix prefix cache.
	for step := 0; step < 5; step++ {
		if err := mgr.StepBatchAndCommitKV(seqs, 3, []int{3, 2, 3, 2}); err != nil {
			t.Fatalf("StepBatchAndCommitKV step %d: %v", step, err)
		}
	}

	stAfterSteps := mgr.Stats()
	if stAfterSteps.RadixUsedPages <= 2 {
		t.Fatalf("expected newly completed 16-token pages to be inserted into radix tree; got RadixUsedPages=%d", stAfterSteps.RadixUsedPages)
	}
	if stAfterSteps.MemorySavingsPct <= 0 || stAfterSteps.BytesSavedVsBF16 <= 0 {
		t.Errorf("expected positive KV memory savings vs naive BF16, got saved=%d bytes (%.2f%%)",
			stAfterSteps.BytesSavedVsBF16, stAfterSteps.MemorySavingsPct)
	}

	// Release active sequence handles and evict unpinned radix prefixes under memory pressure.
	for _, seq := range seqs {
		if err := mgr.ReleaseSequence(seq); err != nil {
			t.Fatalf("ReleaseSequence(%s): %v", seq.RequestID, err)
		}
	}

	freeBeforeEvict := mgr.Pool.FreePages()
	targetFree := freeBeforeEvict + 3
	evictedPrefixes, freedPages := mgr.EvictUnderPressure(targetFree)
	if evictedPrefixes < 3 || freedPages < 3 {
		t.Fatalf("EvictUnderPressure(%d): evictedPrefixes=%d, freedPages=%d (want >=3)", targetFree, evictedPrefixes, freedPages)
	}
	if mgr.Pool.FreePages() < targetFree {
		t.Fatalf("FreePages after eviction = %d, want >= %d", mgr.Pool.FreePages(), targetFree)
	}
}

func TestBatchBucketedServeRunnerAndCacheCLI(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology: %v", err)
	}
	store := NewExecutableCacheStore()
	if err := store.PopulateDefaultBatchWinners(DefaultMegakernelOpSignature, "sm_103a", DTypeMXFP8); err != nil {
		t.Fatalf("PopulateDefaultBatchWinners: %v", err)
	}
	kvMgr, err := NewUnifiedKVCacheManager(topo, 64, DefaultPagedKVPageSize)
	if err != nil {
		t.Fatalf("NewUnifiedKVCacheManager: %v", err)
	}
	runner, err := NewBatchBucketedServeRunner(topo, DefaultMegakernelOpSignature, "sm_103a", DTypeMXFP8, store, kvMgr)
	if err != nil {
		t.Fatalf("NewBatchBucketedServeRunner: %v", err)
	}

	sharedPrompt := make([]int32, 32)
	for i := range sharedPrompt {
		sharedPrompt[i] = int32(300 + i)
	}

	var seqs []*ManagedSequenceKV
	for i := 0; i < 4; i++ {
		s, _, err := runner.AdmitRequest("srv-"+string(rune('1'+i)), sharedPrompt)
		if err != nil {
			t.Fatalf("AdmitRequest(%d): %v", i, err)
		}
		seqs = append(seqs, s)
	}

	// 1. Single active sequence decode (B=1 -> B1 winner).
	rec1, err := runner.StepActiveBatch(seqs[:1], 0, nil)
	if err != nil {
		t.Fatalf("StepActiveBatch(B=1): %v", err)
	}
	if rec1.BatchBucket != BatchBucketB1 || rec1.SelectedCandidateID != "cand_b1_fused_mxfp8_vec16" {
		t.Fatalf("B=1 step selected (%s, %s), want (B1, cand_b1_fused_mxfp8_vec16)", rec1.BatchBucket, rec1.SelectedCandidateID)
	}

	// 2. 4 concurrent sequences decode (B=4 -> B2_4 winner).
	rec2, err := runner.StepActiveBatch(seqs, 0, nil)
	if err != nil {
		t.Fatalf("StepActiveBatch(B=4): %v", err)
	}
	if rec2.BatchBucket != BatchBucketB2_4 || rec2.SelectedCandidateID != "cand_b2_4_paged_verify_mqa_fp8" {
		t.Fatalf("B=4 step selected (%s, %s), want (B2_4, cand_b2_4_paged_verify_mqa_fp8)", rec2.BatchBucket, rec2.SelectedCandidateID)
	}

	// 3. 4 concurrent sequences with specDraftK=3 (effective M = 4 * 4 = 16 -> B9_16 winner).
	rec3, err := runner.StepActiveBatch(seqs, 3, []int{3, 3, 2, 3})
	if err != nil {
		t.Fatalf("StepActiveBatch(B=4, K=3): %v", err)
	}
	if rec3.BatchBucket != BatchBucketB9_16 || rec3.SelectedCandidateID != "cand_b9_16_tcgen05_mxfp8" {
		t.Fatalf("M=16 step selected (%s, %s), want (B9_16, cand_b9_16_tcgen05_mxfp8)", rec3.BatchBucket, rec3.SelectedCandidateID)
	}

	rep := runner.Report(4)
	if rep.DynamicBucketSwitches != 2 {
		t.Errorf("DynamicBucketSwitches = %d, want 2", rep.DynamicBucketSwitches)
	}
	if rep.ZeroCopyPrefixHits != 3 {
		t.Errorf("ZeroCopyPrefixHits = %d, want 3", rep.ZeroCopyPrefixHits)
	}

	// Test `mk cache` CLI in both text and JSON modes.
	tmpStore := filepath.Join(t.TempDir(), "cli_cache_store.json")
	var textOut, errOut bytes.Buffer
	code := run([]string{"cache", "-mode", "demo", "-arch", "sm_103a", "-store", tmpStore, "-batch-concurrency", "4"}, &textOut, &errOut)
	if code != 0 {
		t.Fatalf("mk cache -mode demo failed (code=%d): %s", code, errOut.String())
	}
	outStr := textOut.String()
	for _, wantSub := range []string{
		"Tier 1: Batch-Bucketed Executable Cache",
		"Tier 2: Unified Paged-FP8 + Radix-Prefix + Sliding-Ring KV Cache",
		"Batch-Bucketed Continuous Serving Dispatcher",
		"cand_b1_fused_mxfp8_vec16",
	} {
		if !strings.Contains(outStr, wantSub) {
			t.Errorf("mk cache text output missing %q:\n%s", wantSub, outStr)
		}
	}

	var jsonBuf, jsonErr bytes.Buffer
	code = run([]string{"cache", "-mode", "demo", "-arch", "sm_103a", "-store", tmpStore, "-batch-concurrency", "4", "-json"}, &jsonBuf, &jsonErr)
	if code != 0 {
		t.Fatalf("mk cache -json failed (code=%d): %s", code, jsonErr.String())
	}
	var parsed CacheCommandOutput
	if err := json.Unmarshal(jsonBuf.Bytes(), &parsed); err != nil {
		t.Fatalf("unmarshal mk cache -json output: %v", err)
	}
	if len(parsed.Entries) < 4 {
		t.Errorf("parsed.Entries = %d, want >= 4", len(parsed.Entries))
	}
	if parsed.KVCacheStats == nil || parsed.KVCacheStats.ZeroCopyForks < 3 {
		t.Errorf("expected ZeroCopyForks >= 3 in JSON output, got %+v", parsed.KVCacheStats)
	}
	if parsed.ServingReport == nil || parsed.ServingReport.DynamicBucketSwitches < 2 {
		t.Errorf("expected DynamicBucketSwitches >= 2 in JSON output, got %+v", parsed.ServingReport)
	}
}
