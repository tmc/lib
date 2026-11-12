package main

import (
	"errors"
	"testing"
)

func TestLayer1ConditionalTypedEGraphRewrites(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}

	lowOpts := DefaultLoweringOptions(2, 4)
	legAll, err := LowerTopologyToEGraph(topo, lowOpts)
	if err != nil {
		t.Fatalf("LowerTopologyToEGraph: %v", err)
	}

	// Verify typed e-class annotations across lowered layers.
	if len(legAll.Layers) == 0 {
		t.Fatalf("expected lowered layers")
	}
	firstLayer := legAll.Layers[0]
	inType, ok := legAll.Graph.ClassType(firstLayer.InputClass)
	if !ok {
		t.Fatalf("missing EClassType on InputClass %d", firstLayer.InputClass)
	}
	if inType.Rows != lowOpts.BatchSize || inType.Cols != topo.HiddenSize {
		t.Fatalf("InputClass shape = [%d, %d], want [%d, %d]",
			inType.Rows, inType.Cols, lowOpts.BatchSize, topo.HiddenSize)
	}
	if inType.LifetimeScope != LifetimeEphemeralStep {
		t.Fatalf("InputClass LifetimeScope = %q, want %q", inType.LifetimeScope, LifetimeEphemeralStep)
	}

	// Verify persistent session KV cache e-classes and immutable weight e-classes exist.
	var sawImmutableWeight, sawPersistentKV, sawEphemeralStep bool
	for _, cls := range legAll.Graph.Classes() {
		ct, hasType := legAll.Graph.ClassType(cls.ID)
		if !hasType {
			continue
		}
		switch ct.LifetimeScope {
		case LifetimeImmutableModel:
			if ct.Mutability == RoleReadOnly {
				sawImmutableWeight = true
			}
		case LifetimePersistentSession:
			if ct.Mutability == RoleReadWriteTransactional {
				sawPersistentKV = true
			}
		case LifetimeEphemeralStep:
			sawEphemeralStep = true
		}
	}
	if !sawImmutableWeight || !sawPersistentKV || !sawEphemeralStep {
		t.Fatalf("typed e-class coverage incomplete: immutable=%v persistent=%v ephemeral=%v",
			sawImmutableWeight, sawPersistentKV, sawEphemeralStep)
	}

	// Case 1: DefaultEquivalenceCondition enables all rewrites.
	repAll, err := ApplyConditionalMegakernelRewrites(legAll, DefaultEquivalenceCondition())
	if err != nil {
		t.Fatalf("ApplyConditionalMegakernelRewrites(default): %v", err)
	}
	if !legAll.HasOperator(OpFusedRMSNormQKV) || !legAll.HasOperator(OpFusedGateUpSwiGLU) {
		t.Fatalf("expected FP32 unrounded fusions under default condition, got %v", repAll.FusedOperators)
	}
	if !legAll.HasOperator(OpLinkCompressedMXFP8Dispatch) {
		t.Fatalf("expected MXFP8 link compression under default condition, got %v", repAll.FusedOperators)
	}
	if !legAll.HasOperator(OpDualStreamOverlapMoEDispatch) {
		t.Fatalf("expected dual-stream MoE overlap under default condition, got %v", repAll.FusedOperators)
	}
	if !legAll.HasOperator(OpSlidingRingTiledAttention) {
		t.Fatalf("expected sliding-ring tiled attention under default condition, got %v", repAll.FusedOperators)
	}

	// Case 2: Disable AllowFP32UnroundedIntermediate -> blocks FusedRMSNormQKV and FusedGateUpSwiGLU.
	legNoFP32, err := LowerTopologyToEGraph(topo, lowOpts)
	if err != nil {
		t.Fatalf("LowerTopologyToEGraph(no fp32): %v", err)
	}
	condNoFP32 := DefaultEquivalenceCondition()
	condNoFP32.AllowFP32UnroundedIntermediate = false
	if _, err := ApplyConditionalMegakernelRewrites(legNoFP32, condNoFP32); err != nil {
		t.Fatalf("ApplyConditionalMegakernelRewrites(no fp32): %v", err)
	}
	if legNoFP32.HasOperator(OpFusedRMSNormQKV) || legNoFP32.HasOperator(OpFusedGateUpSwiGLU) {
		t.Fatalf("unexpected FP32 unrounded fusion when AllowFP32UnroundedIntermediate=false")
	}
	if !legNoFP32.HasOperator(OpLinkCompressedMXFP8Dispatch) {
		t.Fatalf("expected MXFP8 dispatch to remain enabled when only AllowFP32UnroundedIntermediate=false")
	}

	// Case 3: Disable AllowMXFP8Quantization -> blocks LinkCompressedMXFP8Dispatch.
	legNoMXFP8, err := LowerTopologyToEGraph(topo, lowOpts)
	if err != nil {
		t.Fatalf("LowerTopologyToEGraph(no mxfp8): %v", err)
	}
	condNoMXFP8 := DefaultEquivalenceCondition()
	condNoMXFP8.AllowMXFP8Quantization = false
	if _, err := ApplyConditionalMegakernelRewrites(legNoMXFP8, condNoMXFP8); err != nil {
		t.Fatalf("ApplyConditionalMegakernelRewrites(no mxfp8): %v", err)
	}
	if legNoMXFP8.HasOperator(OpLinkCompressedMXFP8Dispatch) {
		t.Fatalf("unexpected OpLinkCompressedMXFP8Dispatch when AllowMXFP8Quantization=false")
	}
	if !legNoMXFP8.HasOperator(OpFusedRMSNormQKV) {
		t.Fatalf("expected OpFusedRMSNormQKV to remain enabled when only AllowMXFP8Quantization=false")
	}

	// Case 4: Disable AllowDualStreamOverlap and AllowSlidingWindowRing.
	legNoOverlapRing, err := LowerTopologyToEGraph(topo, lowOpts)
	if err != nil {
		t.Fatalf("LowerTopologyToEGraph(no overlap/ring): %v", err)
	}
	condNoOverlapRing := DefaultEquivalenceCondition()
	condNoOverlapRing.AllowDualStreamOverlap = false
	condNoOverlapRing.AllowSlidingWindowRing = false
	if _, err := ApplyConditionalMegakernelRewrites(legNoOverlapRing, condNoOverlapRing); err != nil {
		t.Fatalf("ApplyConditionalMegakernelRewrites(no overlap/ring): %v", err)
	}
	if legNoOverlapRing.HasOperator(OpDualStreamOverlapMoEDispatch) {
		t.Fatalf("unexpected OpDualStreamOverlapMoEDispatch when AllowDualStreamOverlap=false")
	}
	if legNoOverlapRing.HasOperator(OpSlidingRingTiledAttention) {
		t.Fatalf("unexpected OpSlidingRingTiledAttention when AllowSlidingWindowRing=false")
	}
}

func TestLayer2OuterPolicySearchResourceBudgets(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}
	cond := DefaultEquivalenceCondition()
	contract := DefaultNumericalContract()

	layer1, err := NewImplementationSearchLayer(topo, "sm_90a", "NVIDIA H200", 1, cond, contract)
	if err != nil {
		t.Fatalf("NewImplementationSearchLayer: %v", err)
	}
	winners, _, err := layer1.SearchBucketWinners(AllBatchBuckets())
	if err != nil {
		t.Fatalf("SearchBucketWinners: %v", err)
	}
	if len(winners) == 0 {
		t.Fatalf("expected non-empty implementation winners from Layer 1")
	}

	maxSeqLen := 1024
	bf16MinKV := EstimatePolicyKVCacheBytes(topo, maxSeqLen, 1, 16, DTypeBF16, true, topo.SlidingWindow)
	fp8MaxKV := EstimatePolicyKVCacheBytes(topo, maxSeqLen, 16, 32, DTypeFP8E4M3, false, topo.SlidingWindow)
	if fp8MaxKV >= bf16MinKV {
		t.Fatalf("expected FP8 KV bytes (%d) < BF16 KV bytes (%d)", fp8MaxKV, bf16MinKV)
	}

	// 1. Tight MaxKVCacheBytes budget that prunes BF16 KV policies and selects FP8 KV paging.
	tightKVBudget := DefaultResourceBudget()
	tightKVBudget.MaxKVCacheBytes = bf16MinKV - 1
	tightKVBudget.AllowFP8KVCache = true

	selFP8, candidatesFP8, err := SearchBatchAndCachePolicies(winners, topo, maxSeqLen, tightKVBudget, cond, contract)
	if err != nil {
		t.Fatalf("SearchBatchAndCachePolicies(tight KV with FP8 allowed): %v", err)
	}
	if selFP8.Policy.KVDType != DTypeFP8E4M3 {
		t.Fatalf("selected KVDType = %q, want %q under tight KV budget", selFP8.Policy.KVDType, DTypeFP8E4M3)
	}
	for _, cand := range candidatesFP8 {
		if cand.KVDType != DTypeFP8E4M3 {
			t.Fatalf("expected BF16 policy %s (%d bytes) to be pruned by MaxKVCacheBytes=%d",
				cand.PolicyID, cand.EstimatedKVBytes, tightKVBudget.MaxKVCacheBytes)
		}
		if cand.EstimatedKVBytes > tightKVBudget.MaxKVCacheBytes {
			t.Fatalf("candidate %s KV bytes %d exceeds budget %d",
				cand.PolicyID, cand.EstimatedKVBytes, tightKVBudget.MaxKVCacheBytes)
		}
	}

	// Disallowing FP8 under the same tight KV budget must fail with ErrNoValidExecutionPolicy.
	noFP8Budget := tightKVBudget
	noFP8Budget.AllowFP8KVCache = false
	if _, _, err := SearchBatchAndCachePolicies(winners, topo, maxSeqLen, noFP8Budget, cond, contract); !errors.Is(err, ErrNoValidExecutionPolicy) {
		t.Fatalf("expected ErrNoValidExecutionPolicy when FP8 KV is disallowed under tight KV budget, got %v", err)
	}

	// 2. Tight MaxSharedMemBytes budget prunes 96 KiB executables and selects 32 KiB executables.
	tightSMEMBudget := DefaultResourceBudget()
	tightSMEMBudget.MaxSharedMemBytes = 48 * 1024
	selCompact, _, err := SearchBatchAndCachePolicies(winners, topo, maxSeqLen, tightSMEMBudget, cond, contract)
	if err != nil {
		t.Fatalf("SearchBatchAndCachePolicies(tight SMEM): %v", err)
	}
	for bucket, execEntry := range selCompact.Policy.BucketExecutables {
		if execEntry.SharedMemBytes > tightSMEMBudget.MaxSharedMemBytes {
			t.Fatalf("bucket %s executable SMEM %d exceeds budget %d",
				bucket, execEntry.SharedMemBytes, tightSMEMBudget.MaxSharedMemBytes)
		}
	}

	// Impossible SMEM budget (4 KiB) must return an error.
	impossibleSMEM := DefaultResourceBudget()
	impossibleSMEM.MaxSharedMemBytes = 4 * 1024
	if _, _, err := SearchBatchAndCachePolicies(winners, topo, maxSeqLen, impossibleSMEM, cond, contract); !errors.Is(err, ErrNoValidExecutionPolicy) {
		t.Fatalf("expected ErrNoValidExecutionPolicy under impossible SMEM budget, got %v", err)
	}

	// Impossible LatencySLOMicros budget must return an error.
	impossibleSLO := DefaultResourceBudget()
	impossibleSLO.LatencySLOMicros = 0.001
	if _, _, err := SearchBatchAndCachePolicies(winners, topo, maxSeqLen, impossibleSLO, cond, contract); !errors.Is(err, ErrNoValidExecutionPolicy) {
		t.Fatalf("expected ErrNoValidExecutionPolicy under impossible latency SLO, got %v", err)
	}
}

func TestLayer3LivePolicyRuntimeDispatchAndRollback(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}
	cond := DefaultEquivalenceCondition()
	contract := DefaultNumericalContract()

	layer1, err := NewImplementationSearchLayer(topo, "sm_90a", "NVIDIA H200", 1, cond, contract)
	if err != nil {
		t.Fatalf("NewImplementationSearchLayer: %v", err)
	}
	winners, _, err := layer1.SearchBucketWinners(AllBatchBuckets())
	if err != nil {
		t.Fatalf("SearchBucketWinners: %v", err)
	}

	outer := NewOuterPolicySearchEngine(topo, 1024, DefaultResourceBudget(), cond, contract)
	selectedPolicy, _, err := outer.Search(winners)
	if err != nil {
		t.Fatalf("OuterPolicySearchEngine.Search: %v", err)
	}

	rt, err := NewLivePolicyRuntime(selectedPolicy, topo)
	if err != nil {
		t.Fatalf("NewLivePolicyRuntime: %v", err)
	}

	// Step 0: B1 batch (1 token).
	resB1, err := rt.ExecuteLiveBatchStep("seq-alpha", []int32{101}, false)
	if err != nil {
		t.Fatalf("ExecuteLiveBatchStep(B1): %v", err)
	}
	wantB1 := selectedPolicy.Policy.BucketExecutables[BatchBucketB1]
	if resB1.BatchBucket != BatchBucketB1 || resB1.SelectedPTXSHA256 != wantB1.PTXSHA256 {
		t.Fatalf("B1 step dispatched (%s, %s), want (%s, %s)",
			resB1.BatchBucket, resB1.SelectedPTXSHA256, BatchBucketB1, wantB1.PTXSHA256)
	}
	if !resB1.QuantScratchReleased || !resB1.StateCommitted || resB1.RolledBack || !resB1.ExecutableVerified || resB1.EmittedTokenID <= 0 {
		t.Fatalf("unexpected B1 step state flags: %+v", resB1)
	}

	// Step 1: B2_4 batch (4 tokens).
	resB24, err := rt.ExecuteLiveBatchStep("seq-alpha", []int32{102, 103, 104, 105}, false)
	if err != nil {
		t.Fatalf("ExecuteLiveBatchStep(B2_4): %v", err)
	}
	wantB24 := selectedPolicy.Policy.BucketExecutables[BatchBucketB2_4]
	if resB24.BatchBucket != BatchBucketB2_4 || resB24.SelectedPTXSHA256 != wantB24.PTXSHA256 {
		t.Fatalf("B2_4 step dispatched (%s, %s), want (%s, %s)",
			resB24.BatchBucket, resB24.SelectedPTXSHA256, BatchBucketB2_4, wantB24.PTXSHA256)
	}

	// Step 2: B5_8 batch (6 tokens).
	resB58, err := rt.ExecuteLiveBatchStep("seq-alpha", []int32{106, 107, 108, 109, 110, 111}, false)
	if err != nil {
		t.Fatalf("ExecuteLiveBatchStep(B5_8): %v", err)
	}
	wantB58 := selectedPolicy.Policy.BucketExecutables[BatchBucketB5_8]
	if resB58.BatchBucket != BatchBucketB5_8 || resB58.SelectedPTXSHA256 != wantB58.PTXSHA256 {
		t.Fatalf("B5_8 step dispatched (%s, %s), want (%s, %s)",
			resB58.BatchBucket, resB58.SelectedPTXSHA256, BatchBucketB5_8, wantB58.PTXSHA256)
	}

	// Record committed state before injecting a fault on Step 3.
	tokensBeforeFault := rt.PagedKV.SequenceTokens("seq-alpha")
	pagesBeforeFault := rt.PagedKV.SequencePages("seq-alpha")
	freePagesBeforeFault := rt.PagedKV.Pool.FreePages()
	posBeforeFault := rt.SandboxCommittedPos()
	ringPosBeforeFault := rt.RingKV.Ring.CommittedPos
	ssmPosBeforeFault := rt.LinearState.Recurrent.CommittedPos

	// Step 3: Inject fault with 20 tokens (crosses page boundary) and verify atomic rollback.
	faultTokens := make([]int32, 20)
	for i := range faultTokens {
		faultTokens[i] = int32(200 + i)
	}
	resFault, err := rt.ExecuteLiveBatchStep("seq-alpha", faultTokens, true)
	if !errors.Is(err, ErrLiveStepFaultInjected) {
		t.Fatalf("expected ErrLiveStepFaultInjected on faulted step, got %v", err)
	}
	if !resFault.RolledBack || resFault.StateCommitted || !resFault.QuantScratchReleased {
		t.Fatalf("expected RolledBack=true, StateCommitted=false, QuantScratchReleased=true, got %+v", resFault)
	}
	if rt.ActiveQuantAllocs != 0 {
		t.Fatalf("ActiveQuantAllocs = %d after faulted step, want 0", rt.ActiveQuantAllocs)
	}

	// Verify PagedKVCache, MutableStateSandbox, RingKVCache, and LinearAttnState rolled back.
	if got := rt.PagedKV.SequenceTokens("seq-alpha"); got != tokensBeforeFault {
		t.Fatalf("sequence tokens after rollback = %d, want %d", got, tokensBeforeFault)
	}
	if got := rt.PagedKV.SequencePages("seq-alpha"); got != pagesBeforeFault {
		t.Fatalf("sequence pages after rollback = %d, want %d", got, pagesBeforeFault)
	}
	if got := rt.PagedKV.Pool.FreePages(); got != freePagesBeforeFault {
		t.Fatalf("pool free pages after rollback = %d, want %d (leaked pages)", got, freePagesBeforeFault)
	}
	if got := rt.SandboxCommittedPos(); got != posBeforeFault {
		t.Fatalf("sandbox kv_committed_pos after rollback = %d, want %d", got, posBeforeFault)
	}
	if got := rt.RingKV.Ring.CommittedPos; got != ringPosBeforeFault {
		t.Fatalf("ring KV CommittedPos after rollback = %d, want %d", got, ringPosBeforeFault)
	}
	if got := rt.LinearState.Recurrent.CommittedPos; got != ssmPosBeforeFault {
		t.Fatalf("linear attention CommittedPos after rollback = %d, want %d", got, ssmPosBeforeFault)
	}

	// Verify ContinuousBatchScheduler.BindExecutionPolicy attaches the policy runtime cleanly.
	sched, err := NewBatchEngine(DefaultBatchEngineConfig(topo))
	if err != nil {
		t.Fatalf("NewBatchEngine: %v", err)
	}
	defer func() {
		if closeErr := sched.Close(); closeErr != nil {
			t.Errorf("sched.Close: %v", closeErr)
		}
	}()
	sched.BindExecutionPolicy(selectedPolicy)
	if sched.PolicyRuntime == nil || sched.PolicyRuntime.Policy.PolicySHA256 != selectedPolicy.PolicySHA256 {
		t.Fatalf("BindExecutionPolicy did not attach expected LivePolicyRuntime")
	}
}

func TestPolicyMultiSequenceIsolationAndCloseCleanup(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}
	cond := DefaultEquivalenceCondition()
	contract := DefaultNumericalContract()

	layer1, err := NewImplementationSearchLayer(topo, "sm_90a", "NVIDIA H200", 1, cond, contract)
	if err != nil {
		t.Fatalf("NewImplementationSearchLayer: %v", err)
	}
	winners, _, err := layer1.SearchBucketWinners(AllBatchBuckets())
	if err != nil {
		t.Fatalf("SearchBucketWinners: %v", err)
	}

	outer := NewOuterPolicySearchEngine(topo, 1024, DefaultResourceBudget(), cond, contract)
	selectedPolicy, _, err := outer.Search(winners)
	if err != nil {
		t.Fatalf("OuterPolicySearchEngine.Search: %v", err)
	}

	// Reference runtime without seq-bad to verify zero cross-sequence interference.
	refRT, err := NewLivePolicyRuntime(selectedPolicy, topo)
	if err != nil {
		t.Fatalf("NewLivePolicyRuntime(ref): %v", err)
	}
	if _, err := refRT.ExecuteMultiSequenceBatchStep(map[string][]int32{
		"seq-good-1": {11, 12},
		"seq-good-2": {21, 22, 23},
	}, nil); err != nil {
		t.Fatalf("refRT step 0: %v", err)
	}
	refStep1, err := refRT.ExecuteMultiSequenceBatchStep(map[string][]int32{
		"seq-good-1": {13, 14},
		"seq-good-2": {24},
	}, nil)
	if err != nil {
		t.Fatalf("refRT step 1: %v", err)
	}

	// Test runtime with seq-good-1, seq-good-2, and seq-bad.
	rt, err := NewLivePolicyRuntime(selectedPolicy, topo)
	if err != nil {
		t.Fatalf("NewLivePolicyRuntime(test): %v", err)
	}

	// Step 0: All three sequences commit initial tokens cleanly.
	step0Res, err := rt.ExecuteMultiSequenceBatchStep(map[string][]int32{
		"seq-good-1": {11, 12},
		"seq-good-2": {21, 22, 23},
		"seq-bad":    {91, 92},
	}, nil)
	if err != nil {
		t.Fatalf("ExecuteMultiSequenceBatchStep(step 0): %v", err)
	}
	for _, id := range []string{"seq-good-1", "seq-good-2", "seq-bad"} {
		r := step0Res[id]
		if !r.StateCommitted || r.RolledBack || !r.ExecutableVerified || !r.QuantScratchReleased || r.EmittedTokenID <= 0 {
			t.Fatalf("step 0 seq %s unexpected result: %+v", id, r)
		}
	}

	badStateBefore, err := rt.EnsureSequenceState("seq-bad")
	if err != nil {
		t.Fatalf("EnsureSequenceState(seq-bad): %v", err)
	}
	badTokensBefore := rt.PagedKV.SequenceTokens("seq-bad")
	badPagesBefore := rt.PagedKV.SequencePages("seq-bad")
	badRingBefore := badStateBefore.RingKV.Ring.CommittedPos
	badLinBefore := badStateBefore.LinearState.Recurrent.CommittedPos
	badSandboxPosBefore := badStateBefore.SandboxCommittedPos()
	badLastTokBefore := badStateBefore.LastTokenID

	// Step 1: Inject fault ONLY on seq-bad (with 20 tokens crossing page boundary)
	// while seq-good-1 and seq-good-2 advance in the same batch step.
	badFaultToks := make([]int32, 20)
	for i := range badFaultToks {
		badFaultToks[i] = int32(300 + i)
	}
	step1Res, err := rt.ExecuteMultiSequenceBatchStep(map[string][]int32{
		"seq-good-1": {13, 14},
		"seq-good-2": {24},
		"seq-bad":    badFaultToks,
	}, map[string]bool{
		"seq-bad": true,
	})
	if !errors.Is(err, ErrLiveStepFaultInjected) {
		t.Fatalf("expected ErrLiveStepFaultInjected from faulted multi-sequence step, got %v", err)
	}

	// Verify seq-bad rolled back completely.
	resBad := step1Res["seq-bad"]
	if !resBad.RolledBack || resBad.StateCommitted || !resBad.QuantScratchReleased {
		t.Fatalf("expected seq-bad RolledBack=true StateCommitted=false, got %+v", resBad)
	}
	if got := rt.PagedKV.SequenceTokens("seq-bad"); got != badTokensBefore {
		t.Fatalf("seq-bad PagedKV tokens after rollback = %d, want %d", got, badTokensBefore)
	}
	if got := rt.PagedKV.SequencePages("seq-bad"); got != badPagesBefore {
		t.Fatalf("seq-bad PagedKV pages after rollback = %d, want %d", got, badPagesBefore)
	}
	if got := badStateBefore.RingKV.Ring.CommittedPos; got != badRingBefore {
		t.Fatalf("seq-bad RingKV CommittedPos after rollback = %d, want %d", got, badRingBefore)
	}
	if got := badStateBefore.LinearState.Recurrent.CommittedPos; got != badLinBefore {
		t.Fatalf("seq-bad LinearState CommittedPos after rollback = %d, want %d", got, badLinBefore)
	}
	if got := badStateBefore.SandboxCommittedPos(); got != badSandboxPosBefore {
		t.Fatalf("seq-bad SandboxCommittedPos after rollback = %d, want %d", got, badSandboxPosBefore)
	}
	if got := badStateBefore.LastTokenID; got != badLastTokBefore {
		t.Fatalf("seq-bad LastTokenID after rollback = %d, want %d", got, badLastTokBefore)
	}

	// Verify seq-good-1 and seq-good-2 committed cleanly and match the fault-free reference runtime bit-for-bit.
	for _, goodID := range []string{"seq-good-1", "seq-good-2"} {
		gotRes := step1Res[goodID]
		wantRes := refStep1[goodID]
		if !gotRes.StateCommitted || gotRes.RolledBack || !gotRes.ExecutableVerified {
			t.Fatalf("%s did not commit cleanly: %+v", goodID, gotRes)
		}
		if gotRes.EmittedTokenID != wantRes.EmittedTokenID {
			t.Fatalf("%s EmittedTokenID = %d, want %d (cross-sequence interference)",
				goodID, gotRes.EmittedTokenID, wantRes.EmittedTokenID)
		}
		if gotToks, wantToks := rt.PagedKV.SequenceTokens(goodID), refRT.PagedKV.SequenceTokens(goodID); gotToks != wantToks {
			t.Fatalf("%s committed tokens = %d, want %d", goodID, gotToks, wantToks)
		}
	}

	// Verify ActiveSequenceCount and CloseSequence ownership cleanup.
	if got := rt.ActiveSequenceCount(); got != 3 {
		t.Fatalf("ActiveSequenceCount = %d, want 3", got)
	}
	for _, seqID := range []string{"seq-bad", "seq-good-1", "seq-good-2"} {
		stRef, err := rt.EnsureSequenceState(seqID)
		if err != nil {
			t.Fatalf("EnsureSequenceState(%s): %v", seqID, err)
		}
		if err := rt.CloseSequence(seqID); err != nil {
			t.Fatalf("CloseSequence(%s): %v", seqID, err)
		}
		if !stRef.Closed || stRef.CommittedTokens != 0 || stRef.LastTokenID != 0 {
			t.Fatalf("sequence state %s not marked closed/reset after CloseSequence: %+v", seqID, stRef)
		}
	}
	if got := rt.ActiveSequenceCount(); got != 0 {
		t.Fatalf("ActiveSequenceCount after closing all sequences = %d, want 0", got)
	}
	if got := rt.PagedKV.Pool.UsedPages(); got != 0 {
		t.Fatalf("PagedKV.Pool.UsedPages after closing all sequences = %d, want 0", got)
	}
	if got := len(rt.PagedKV.Sequences); got != 0 {
		t.Fatalf("len(PagedKV.Sequences) after closing all sequences = %d, want 0", got)
	}
}

func TestLivePolicyRuntimeNativeModeFailsWithoutGPU(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}
	cond := DefaultEquivalenceCondition()
	contract := DefaultNumericalContract()

	layer1, err := NewImplementationSearchLayer(topo, "sm_90a", "NVIDIA H200", 1, cond, contract)
	if err != nil {
		t.Fatalf("NewImplementationSearchLayer: %v", err)
	}
	winners, _, err := layer1.SearchBucketWinners(AllBatchBuckets())
	if err != nil {
		t.Fatalf("SearchBucketWinners: %v", err)
	}
	outer := NewOuterPolicySearchEngine(topo, 1024, DefaultResourceBudget(), cond, contract)
	selectedPolicy, _, err := outer.Search(winners)
	if err != nil {
		t.Fatalf("OuterPolicySearchEngine.Search: %v", err)
	}

	rt, err := NewLivePolicyRuntime(selectedPolicy, topo)
	if err != nil {
		t.Fatalf("NewLivePolicyRuntime: %v", err)
	}

	// 1. Default ModeSimulate must stamp ExecutionMode="simulate" and Qualification="SIMULATED".
	simRes, err := rt.ExecuteLiveBatchStep("seq-sim", []int32{11, 12}, false)
	if err != nil {
		t.Fatalf("ExecuteLiveBatchStep(ModeSimulate): %v", err)
	}
	if simRes.ExecutionMode != string(ModeSimulate) || simRes.Qualification != QualSimulated {
		t.Fatalf("ModeSimulate step = (mode=%q, qual=%q), want (%q, %q)",
			simRes.ExecutionMode, simRes.Qualification, ModeSimulate, QualSimulated)
	}

	// 2. ModeNative + RequireNative on a synthetic-weights runtime must stamp QualSyntheticKernel
	// (never QualNativeVerified) if a GPU is present, or fail with ErrNativeUnavailable without a GPU.
	rt.SetExecutionMode(ModeNative, true)
	_, probeErr := ProbeNativeEnvironment()
	nativeRes, nativeErr := rt.ExecuteLiveBatchStep("seq-native", []int32{21, 22}, false)
	if probeErr != nil {
		if !errors.Is(nativeErr, ErrNativeUnavailable) {
			t.Fatalf("expected ErrNativeUnavailable when no GPU is present, got %v (res=%+v)", nativeErr, nativeRes)
		}
		if rt.ActiveQuantAllocs != 0 {
			t.Fatalf("ActiveQuantAllocs after native failure = %d, want 0", rt.ActiveQuantAllocs)
		}
		_, multiErr := rt.ExecuteMultiSequenceBatchStep(map[string][]int32{
			"seq-native-multi": {31, 32},
		}, nil)
		if !errors.Is(multiErr, ErrNativeUnavailable) {
			t.Fatalf("expected ErrNativeUnavailable from ExecuteMultiSequenceBatchStep without GPU, got %v", multiErr)
		}
	} else {
		if nativeErr != nil {
			t.Fatalf("ExecuteLiveBatchStep(ModeNative) with GPU available failed: %v", nativeErr)
		}
		if nativeRes.ExecutionMode != string(ModeNative) || nativeRes.Qualification != QualSyntheticKernel {
			t.Fatalf("ModeNative synthetic step = (mode=%q, qual=%q), want (%q, %q)",
				nativeRes.ExecutionMode, nativeRes.Qualification, ModeNative, QualSyntheticKernel)
		}
		if nativeRes.Qualification == QualNativeVerified {
			t.Fatalf("synthetic-weights runtime must never stamp %s", QualNativeVerified)
		}
	}

	// 3. Mutation test: a synthetic-weights runtime asking for QualNativeVerified must fail.
	rt.SetRequireNativeVerified(true)
	verRes, verErr := rt.ExecuteLiveBatchStep("seq-verified-fail", []int32{41, 42}, false)
	if !errors.Is(verErr, ErrSyntheticWeightsDisallowed) {
		t.Fatalf("synthetic-weights runtime asking for QualNativeVerified: got err=%v (res=%+v), want %v",
			verErr, verRes, ErrSyntheticWeightsDisallowed)
	}
	if verRes.Qualification == QualNativeVerified {
		t.Fatalf("synthetic-weights runtime asking for QualNativeVerified stamped %q", verRes.Qualification)
	}
	_, multiVerErr := rt.ExecuteMultiSequenceBatchStep(map[string][]int32{
		"seq-verified-multi-fail": {51, 52},
	}, nil)
	if !errors.Is(multiVerErr, ErrSyntheticWeightsDisallowed) {
		t.Fatalf("synthetic-weights multi-sequence step asking for QualNativeVerified: got err=%v, want %v",
			multiVerErr, ErrSyntheticWeightsDisallowed)
	}
}

func TestLivePolicyRuntimeBucketGraphPoolCaptureAndReplay(t *testing.T) {
	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatalf("PresetTopology(small): %v", err)
	}
	cond := DefaultEquivalenceCondition()
	contract := DefaultNumericalContract()

	layer1, err := NewImplementationSearchLayer(topo, "sm_90a", "NVIDIA H200", 1, cond, contract)
	if err != nil {
		t.Fatalf("NewImplementationSearchLayer: %v", err)
	}
	winners, _, err := layer1.SearchBucketWinners(AllBatchBuckets())
	if err != nil {
		t.Fatalf("SearchBucketWinners: %v", err)
	}
	outer := NewOuterPolicySearchEngine(topo, 1024, DefaultResourceBudget(), cond, contract)
	selectedPolicy, _, err := outer.Search(winners)
	if err != nil {
		t.Fatalf("OuterPolicySearchEngine.Search: %v", err)
	}

	rt, err := NewLivePolicyRuntime(selectedPolicy, topo)
	if err != nil {
		t.Fatalf("NewLivePolicyRuntime: %v", err)
	}
	if rt.GraphPool == nil {
		t.Fatalf("expected non-nil rt.GraphPool")
	}

	// First step in B1 captures the bucket graph.
	res0, err := rt.ExecuteLiveBatchStep("seq-graph", []int32{101}, false)
	if err != nil {
		t.Fatalf("ExecuteLiveBatchStep(B1 capture): %v", err)
	}
	if res0.GraphReplayed || res0.BucketGraphCaptures != 1 || res0.BucketGraphReplays != 0 {
		t.Fatalf("first B1 step = (replayed=%v, captures=%d, replays=%d), want (false, 1, 0)",
			res0.GraphReplayed, res0.BucketGraphCaptures, res0.BucketGraphReplays)
	}

	// Second step in B1 replays the captured bucket graph.
	res1, err := rt.ExecuteLiveBatchStep("seq-graph", []int32{102}, false)
	if err != nil {
		t.Fatalf("ExecuteLiveBatchStep(B1 replay): %v", err)
	}
	if !res1.GraphReplayed || res1.BucketGraphCaptures != 1 || res1.BucketGraphReplays < 1 {
		t.Fatalf("second B1 step = (replayed=%v, captures=%d, replays=%d), want (true, 1, >=1)",
			res1.GraphReplayed, res1.BucketGraphCaptures, res1.BucketGraphReplays)
	}

	// Faulted step in B2_4 must not cache a graph in B2_4.
	_, faultErr := rt.ExecuteLiveBatchStep("seq-graph", []int32{201, 202}, true)
	if !errors.Is(faultErr, ErrLiveStepFaultInjected) {
		t.Fatalf("expected ErrLiveStepFaultInjected, got %v", faultErr)
	}
	if st, ok := rt.GraphPool.Stats(BatchBucketB2_4); ok && st.Captures != 0 {
		t.Fatalf("faulted step cached graph in B2_4: %+v", st)
	}

	// Healthy steps in B2_4 capture on first step and replay on second step.
	resB24Capture, err := rt.ExecuteLiveBatchStep("seq-graph", []int32{203, 204}, false)
	if err != nil {
		t.Fatalf("ExecuteLiveBatchStep(B2_4 capture): %v", err)
	}
	if resB24Capture.GraphReplayed || resB24Capture.BucketGraphCaptures != 1 {
		t.Fatalf("first healthy B2_4 step = (replayed=%v, captures=%d), want (false, 1)",
			resB24Capture.GraphReplayed, resB24Capture.BucketGraphCaptures)
	}
	resB24Replay, err := rt.ExecuteLiveBatchStep("seq-graph", []int32{205, 206}, false)
	if err != nil {
		t.Fatalf("ExecuteLiveBatchStep(B2_4 replay): %v", err)
	}
	if !resB24Replay.GraphReplayed || resB24Replay.BucketGraphReplays < 1 {
		t.Fatalf("second healthy B2_4 step = (replayed=%v, replays=%d), want (true, >=1)",
			resB24Replay.GraphReplayed, resB24Replay.BucketGraphReplays)
	}

	tot := rt.GraphPool.TotalStats()
	if tot.Captures < 2 || tot.Replays < 2 {
		t.Fatalf("GraphPool.TotalStats() = %+v, want Captures>=2 and Replays>=2", tot)
	}
}
