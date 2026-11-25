package afmoe

import (
	"slices"
	"testing"
)

func newTestAfmoePipelineConfig(slidingWindow int) *afmoeConfig {
	numLayers := 8
	globalEvery := 4
	layerTypes := make([]string, numLayers)
	for i := range numLayers {
		if (i+1)%globalEvery == 0 {
			layerTypes[i] = "full_attention"
		} else {
			layerTypes[i] = "sliding_attention"
		}
	}
	return &afmoeConfig{
		ModelConfig: ModelConfig{
			ModelType:         "afmoe",
			VocabSize:         16,
			HiddenSize:        16,
			IntermediateSize:  32,
			NumHiddenLayers:   numLayers,
			NumAttentionHeads: 4,
			NumKeyValueHeads:  2,
			ExplicitHeadDim:   8,
			RmsNormEps:        1e-5,
			RopeTheta:         10000,
			MaxSeqLen:         256,
		},
		DType:                  "bfloat16",
		LayerTypes:             layerTypes,
		SlidingWindow:          slidingWindow,
		GlobalAttnEveryNLayers: globalEvery,
		NumDenseLayers:         2,
		MoEIntermediateSize:    16,
		NumExperts:             8,
		NumExpertsPerTok:       2,
		NumSharedExperts:       1,
		NumExpertGroups:        1,
		NumLimitedGroups:       1,
		NGroup:                 1,
		TopKGroup:              1,
		MupEnabled:             true,
		RouteNorm:              true,
		RouteScale:             2.826,
		ScoreFunc:              "sigmoid",
		HiddenAct:              "silu",
	}
}

func makeCalibratedSpecWeights(t *testing.T, cfg *afmoeConfig, seed uint64) *AfmoePipelineWeights {
	t.Helper()
	w, err := NewSyntheticAfmoePipelineWeights(cfg, seed)
	if err != nil {
		t.Fatalf("NewSyntheticAfmoePipelineWeights: %v", err)
	}
	h := cfg.HiddenSize
	vocab := cfg.VocabSize

	scaleSlice := func(s []float32, factor float32) {
		for i := range s {
			s[i] = afmoeBF16(s[i] * factor)
		}
	}
	for l := range w.Layers {
		scaleSlice(w.Layers[l].PostAttnNorm, 0.03125)
		scaleSlice(w.Layers[l].PostMLPNorm, 0.03125)
	}

	for tok := range vocab {
		row := w.EmbedTokens[tok*h : (tok+1)*h]
		for d := range h {
			row[d] = afmoeBF16(row[d] * 0.0625)
		}
		row[tok%h] = afmoeBF16(1.0)
	}

	for nextTok := range vocab {
		prevTok := (nextTok + vocab - 1) % vocab
		row := w.LMHead[nextTok*h : (nextTok+1)*h]
		for d := range h {
			row[d] = afmoeBF16(row[d] * 0.03125)
		}
		row[prevTok%h] = afmoeBF16(2.0)
	}

	if w.DSpark != nil {
		copy(w.DSpark.EmbedTokens, w.EmbedTokens)
		scaleSlice(w.DSpark.FuseWeight, 0.015625)
		scaleSlice(w.DSpark.PostAttnNorm, 0.03125)
		scaleSlice(w.DSpark.PostMLPNorm, 0.03125)

		copy(w.DSpark.LMHead, w.LMHead)
		for prevTok := range vocab {
			if (prevTok+1)%4 == 0 {
				trueNext := (prevTok + 1) % vocab
				altNext := (prevTok + 2) % vocab
				w.DSpark.LMHead[trueNext*h+(prevTok%h)] = afmoeBF16(-1.0)
				w.DSpark.LMHead[altNext*h+(prevTok%h)] = afmoeBF16(3.0)
			}
		}
	}
	return w
}

func TestAfmoeProductionPipelinePrefillAndDecodeEquivalence(t *testing.T) {
	cfg := newTestAfmoePipelineConfig(32)
	weights, err := NewSyntheticAfmoePipelineWeights(cfg, 42)
	if err != nil {
		t.Fatalf("NewSyntheticAfmoePipelineWeights: %v", err)
	}
	opts := AfmoePipelineOptions{
		MaxSeqLen: 128,
		DraftLen:  AfmoeDSparkDefaultDraftLen,
	}

	batchedPipe, err := NewAfmoeProductionPipeline(cfg, weights, opts)
	if err != nil {
		t.Fatalf("NewAfmoeProductionPipeline batched: %v", err)
	}
	seqPipe, err := NewAfmoeProductionPipeline(cfg, weights, opts)
	if err != nil {
		t.Fatalf("NewAfmoeProductionPipeline seq: %v", err)
	}

	prompt := []int{2, 5, 7, 11, 3, 9}
	firstTokBatch, lastHiddenBatch, prefillMetrics, err := batchedPipe.Prefill(prompt)
	if err != nil {
		t.Fatalf("Prefill batched: %v", err)
	}
	if prefillMetrics.Mode != "prefill_batch" {
		t.Fatalf("prefill mode = %q, want prefill_batch", prefillMetrics.Mode)
	}
	if prefillMetrics.ActiveKernelPath != "afmoe_mma_linear_tokens_bf16" {
		t.Fatalf("prefill kernel = %q, want afmoe_mma_linear_tokens_bf16", prefillMetrics.ActiveKernelPath)
	}
	if prefillMetrics.LinearMMACalls == 0 || prefillMetrics.LinearGEMVCalls != 0 {
		t.Fatalf("prefill MMA/GEMV calls = %d/%d, want >0/0", prefillMetrics.LinearMMACalls, prefillMetrics.LinearGEMVCalls)
	}
	if prefillMetrics.GroupedMoECTACount == 0 || prefillMetrics.ActiveMoEExperts == 0 {
		t.Fatalf("prefill MoE CTAs=%d experts=%d, want >0", prefillMetrics.GroupedMoECTACount, prefillMetrics.ActiveMoEExperts)
	}
	if prefillMetrics.SlidingRingLayers != 6 || prefillMetrics.FullAttentionLayers != 2 {
		t.Fatalf("layer split sliding=%d full=%d, want 6/2", prefillMetrics.SlidingRingLayers, prefillMetrics.FullAttentionLayers)
	}
	if prefillMetrics.HybridKVCacheBytes >= prefillMetrics.FullKVCacheBytes || prefillMetrics.KVCacheMemorySavings <= 0 {
		t.Fatalf("expected hybrid KV savings > 0, got hybrid=%d full=%d savings=%f",
			prefillMetrics.HybridKVCacheBytes, prefillMetrics.FullKVCacheBytes, prefillMetrics.KVCacheMemorySavings)
	}

	if err := seqPipe.Reset(); err != nil {
		t.Fatalf("seqPipe.Reset: %v", err)
	}
	var firstTokSeq int
	var lastHiddenSeq []float32
	for i, tok := range prompt {
		var m AfmoePipelineStepMetrics
		firstTokSeq, lastHiddenSeq, m, err = seqPipe.DecodeStepM1(tok)
		if err != nil {
			t.Fatalf("seqPipe.DecodeStepM1(%d): %v", i, err)
		}
		if m.ActiveKernelPath != "afmoe_linear_vec8_bf16" || m.LinearGEMVCalls == 0 || m.LinearMMACalls != 0 {
			t.Fatalf("step %d M=1 kernel=%q gemv=%d mma=%d", i, m.ActiveKernelPath, m.LinearGEMVCalls, m.LinearMMACalls)
		}
	}

	if firstTokBatch != firstTokSeq {
		t.Fatalf("first token after prefill mismatch: batched=%d seq=%d", firstTokBatch, firstTokSeq)
	}
	if !slices.Equal(lastHiddenBatch, lastHiddenSeq) {
		t.Fatalf("final hidden state after prefill mismatch:\nbatched=%v\nseq    =%v", lastHiddenBatch, lastHiddenSeq)
	}
	if !slices.Equal(batchedPipe.LastAcceptedTaps, seqPipe.LastAcceptedTaps) {
		t.Fatalf("pre-norm tap rows mismatch after prefill")
	}

	curBatch := firstTokBatch
	curSeq := firstTokSeq
	for step := range 4 {
		nextBatch, hidBatch, mBatch, err := batchedPipe.DecodeStepM1(curBatch)
		if err != nil {
			t.Fatalf("batched DecodeStepM1 step %d: %v", step, err)
		}
		nextSeq, hidSeq, _, err := seqPipe.DecodeStepM1(curSeq)
		if err != nil {
			t.Fatalf("seq DecodeStepM1 step %d: %v", step, err)
		}
		if mBatch.ActiveKernelPath != "afmoe_linear_vec8_bf16" {
			t.Fatalf("decode step %d kernel = %q, want afmoe_linear_vec8_bf16", step, mBatch.ActiveKernelPath)
		}
		if nextBatch != nextSeq {
			t.Fatalf("decode step %d token mismatch: batched=%d seq=%d", step, nextBatch, nextSeq)
		}
		if !slices.Equal(hidBatch, hidSeq) {
			t.Fatalf("decode step %d hidden state mismatch", step)
		}
		curBatch = nextBatch
		curSeq = nextSeq
	}

	for l := range cfg.NumHiddenLayers {
		if batchedPipe.IsFullAttentionLayer(l) {
			kB, vB := batchedPipe.ActiveFullKVSlice(l)
			kS, vS := seqPipe.ActiveFullKVSlice(l)
			if !slices.Equal(kB, kS) || !slices.Equal(vB, vS) {
				t.Fatalf("layer %d full KV cache mismatch between batched prefill and sequential decode", l)
			}
		} else {
			rB := batchedPipe.SlidingKVs[l]
			rS := seqPipe.SlidingKVs[l]
			if !slices.Equal(rB.Keys, rS.Keys) || !slices.Equal(rB.Values, rS.Values) {
				t.Fatalf("layer %d sliding ring KV mismatch between batched prefill and sequential decode", l)
			}
		}
	}
}

func TestAfmoeProductionPipelineSpeculativeVerifyAndRollback(t *testing.T) {
	cfg := newTestAfmoePipelineConfig(32)
	weights := makeCalibratedSpecWeights(t, cfg, 99)
	opts := AfmoePipelineOptions{
		MaxSeqLen: 128,
		DraftLen:  AfmoeDSparkDefaultDraftLen,
	}

	specPipe, err := NewAfmoeProductionPipeline(cfg, weights, opts)
	if err != nil {
		t.Fatalf("NewAfmoeProductionPipeline spec: %v", err)
	}
	greedyPipe, err := NewAfmoeProductionPipeline(cfg, weights, opts)
	if err != nil {
		t.Fatalf("NewAfmoeProductionPipeline greedy: %v", err)
	}

	prompt := []int{1, 4, 7, 10, 13, 0}
	firstSpec, _, _, err := specPipe.Prefill(prompt)
	if err != nil {
		t.Fatalf("specPipe.Prefill: %v", err)
	}
	firstGreedy, _, _, err := greedyPipe.Prefill(prompt)
	if err != nil {
		t.Fatalf("greedyPipe.Prefill: %v", err)
	}
	if firstSpec != firstGreedy {
		t.Fatalf("initial prefill token mismatch: spec=%d greedy=%d", firstSpec, firstGreedy)
	}

	specStream := []int{firstSpec}
	partialSteps := 0
	for step := range 4 {
		emitted, metrics, err := specPipe.SpeculativeStep()
		if err != nil {
			t.Fatalf("SpeculativeStep %d: %v", step, err)
		}
		if metrics.Mode != "speculative_verify" {
			t.Fatalf("step %d mode = %q, want speculative_verify", step, metrics.Mode)
		}
		if metrics.DraftProposed != AfmoeDSparkDefaultDraftLen {
			t.Fatalf("step %d draft proposed = %d, want %d", step, metrics.DraftProposed, AfmoeDSparkDefaultDraftLen)
		}
		if metrics.AcceptedDrafts <= 0 || metrics.AcceptedDrafts >= AfmoeDSparkDefaultDraftLen {
			t.Fatalf("step %d expected partial acceptance 0 < accepted < %d, got %d",
				step, AfmoeDSparkDefaultDraftLen, metrics.AcceptedDrafts)
		}
		partialSteps++
		if metrics.EmittedTokens != 1+metrics.AcceptedDrafts {
			t.Fatalf("step %d emitted count = %d, want %d", step, metrics.EmittedTokens, 1+metrics.AcceptedDrafts)
		}
		if metrics.SpeculativeSpeedupFactor <= 1.0 {
			t.Fatalf("step %d expected speedup > 1.0, got %f", step, metrics.SpeculativeSpeedupFactor)
		}
		for l := range cfg.NumHiddenLayers {
			if !specPipe.IsFullAttentionLayer(l) && specPipe.SlidingKVs[l].UndoCount != 0 {
				t.Fatalf("step %d layer %d sliding ring UndoCount = %d after commit, want 0",
					step, l, specPipe.SlidingKVs[l].UndoCount)
			}
		}
		specStream = append(specStream, emitted...)
	}
	if partialSteps < 4 {
		t.Fatalf("expected 4 partial acceptance steps, got %d", partialSteps)
	}

	greedyStream := []int{firstGreedy}
	curTok := firstGreedy
	for len(greedyStream) < len(specStream) {
		nextTok, _, _, err := greedyPipe.DecodeStepM1(curTok)
		if err != nil {
			t.Fatalf("greedyPipe.DecodeStepM1: %v", err)
		}
		greedyStream = append(greedyStream, nextTok)
		curTok = nextTok
	}

	if !slices.Equal(specStream, greedyStream) {
		t.Fatalf("speculative token stream mismatch vs greedy M=1:\nspec  =%v\ngreedy=%v", specStream, greedyStream)
	}
	if specPipe.CommittedPos != greedyPipe.CommittedPos {
		t.Fatalf("CommittedPos mismatch: spec=%d greedy=%d", specPipe.CommittedPos, greedyPipe.CommittedPos)
	}

	for l := range cfg.NumHiddenLayers {
		if specPipe.IsFullAttentionLayer(l) {
			kSpec, vSpec := specPipe.ActiveFullKVSlice(l)
			kGrd, vGrd := greedyPipe.ActiveFullKVSlice(l)
			if !slices.Equal(kSpec, kGrd) || !slices.Equal(vSpec, vGrd) {
				t.Fatalf("layer %d full KV cache mismatch after speculative rollback", l)
			}
		} else {
			rSpec := specPipe.SlidingKVs[l]
			rGrd := greedyPipe.SlidingKVs[l]
			if !slices.Equal(rSpec.Keys, rGrd.Keys) || !slices.Equal(rSpec.Values, rGrd.Values) {
				t.Fatalf("layer %d sliding ring KV cache mismatch after speculative rollback", l)
			}
		}
	}
	if !slices.Equal(specPipe.LastAcceptedTaps, greedyPipe.LastAcceptedTaps) {
		t.Fatalf("pre-norm tap rows mismatch after speculative verify loop")
	}

	posBeforeFault := specPipe.CommittedPos
	if err := specPipe.InjectLayerFault(2, 0x4); err != nil {
		t.Fatalf("InjectLayerFault: %v", err)
	}
	if _, _, err := specPipe.SpeculativeStep(); err == nil {
		t.Fatalf("expected error from SpeculativeStep when MoE fault latch is triggered")
	}
	if specPipe.FaultLatch == 0 {
		t.Fatalf("expected non-zero sticky FaultLatch after injected MoE fault")
	}
	if specPipe.CommittedPos != posBeforeFault {
		t.Fatalf("CommittedPos advanced on faulted step: got %d, want %d", specPipe.CommittedPos, posBeforeFault)
	}
}

func TestAfmoeProductionPipelineRingWrapAndEP4Equivalence(t *testing.T) {
	cfg := newTestAfmoePipelineConfig(16)
	weights := makeCalibratedSpecWeights(t, cfg, 2026)

	ep1Spec, err := NewAfmoeProductionPipeline(cfg, weights, AfmoePipelineOptions{
		MaxSeqLen: 128,
		DraftLen:  AfmoeDSparkDefaultDraftLen,
		UseEP4:    false,
	})
	if err != nil {
		t.Fatalf("NewAfmoeProductionPipeline ep1: %v", err)
	}
	ep4Spec, err := NewAfmoeProductionPipeline(cfg, weights, AfmoePipelineOptions{
		MaxSeqLen: 128,
		DraftLen:  AfmoeDSparkDefaultDraftLen,
		UseEP4:    true,
	})
	if err != nil {
		t.Fatalf("NewAfmoeProductionPipeline ep4: %v", err)
	}
	greedyRef, err := NewAfmoeProductionPipeline(cfg, weights, AfmoePipelineOptions{
		MaxSeqLen: 128,
		DraftLen:  AfmoeDSparkDefaultDraftLen,
		UseEP4:    false,
	})
	if err != nil {
		t.Fatalf("NewAfmoeProductionPipeline greedyRef: %v", err)
	}

	prompt := []int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}
	firstEP1, hidEP1, mEP1, err := ep1Spec.Prefill(prompt)
	if err != nil {
		t.Fatalf("ep1Spec.Prefill: %v", err)
	}
	firstEP4, hidEP4, mEP4, err := ep4Spec.Prefill(prompt)
	if err != nil {
		t.Fatalf("ep4Spec.Prefill: %v", err)
	}
	firstRef, _, _, err := greedyRef.Prefill(prompt)
	if err != nil {
		t.Fatalf("greedyRef.Prefill: %v", err)
	}
	if firstEP1 != firstEP4 || firstEP1 != firstRef {
		t.Fatalf("prefill first token mismatch: ep1=%d ep4=%d ref=%d", firstEP1, firstEP4, firstRef)
	}
	if !slices.Equal(hidEP1, hidEP4) {
		t.Fatalf("EP1 vs EP4 prefill hidden state mismatch")
	}
	if mEP4.EP4CrossRankDispatches == 0 || mEP1.EP4CrossRankDispatches != 0 {
		t.Fatalf("EP4 cross-rank dispatches ep4=%d ep1=%d, want >0 and 0",
			mEP4.EP4CrossRankDispatches, mEP1.EP4CrossRankDispatches)
	}

	ep1Tokens := []int{firstEP1}
	ep4Tokens := []int{firstEP4}
	for step := range 5 {
		emit1, _, err := ep1Spec.SpeculativeStep()
		if err != nil {
			t.Fatalf("ep1Spec.SpeculativeStep %d: %v", step, err)
		}
		emit4, sm4, err := ep4Spec.SpeculativeStep()
		if err != nil {
			t.Fatalf("ep4Spec.SpeculativeStep %d: %v", step, err)
		}
		if !slices.Equal(emit1, emit4) {
			t.Fatalf("step %d EP1 vs EP4 speculative emitted mismatch: %v vs %v", step, emit1, emit4)
		}
		if sm4.EP4CrossRankDispatches == 0 {
			t.Fatalf("step %d expected EP4CrossRankDispatches > 0", step)
		}
		ep1Tokens = append(ep1Tokens, emit1...)
		ep4Tokens = append(ep4Tokens, emit4...)
	}

	if ep1Spec.CommittedPos <= cfg.SlidingWindow+8 {
		t.Fatalf("expected CommittedPos > %d to exercise ring wrap-around, got %d",
			cfg.SlidingWindow+8, ep1Spec.CommittedPos)
	}

	refTokens := []int{firstRef}
	cur := firstRef
	for len(refTokens) < len(ep1Tokens) {
		next, _, _, err := greedyRef.DecodeStepM1(cur)
		if err != nil {
			t.Fatalf("greedyRef.DecodeStepM1: %v", err)
		}
		refTokens = append(refTokens, next)
		cur = next
	}

	if !slices.Equal(ep1Tokens, refTokens) || !slices.Equal(ep4Tokens, refTokens) {
		t.Fatalf("ring-wrapped speculative tokens mismatch greedy reference:\nep1=%v\nep4=%v\nref=%v",
			ep1Tokens, ep4Tokens, refTokens)
	}

	for l := range cfg.NumHiddenLayers {
		if ep1Spec.IsFullAttentionLayer(l) {
			k1, v1 := ep1Spec.ActiveFullKVSlice(l)
			k4, v4 := ep4Spec.ActiveFullKVSlice(l)
			kR, vR := greedyRef.ActiveFullKVSlice(l)
			if !slices.Equal(k1, k4) || !slices.Equal(k1, kR) || !slices.Equal(v1, v4) || !slices.Equal(v1, vR) {
				t.Fatalf("layer %d full KV mismatch after ring-wrap + EP4 verification", l)
			}
		} else {
			r1 := ep1Spec.SlidingKVs[l]
			r4 := ep4Spec.SlidingKVs[l]
			rR := greedyRef.SlidingKVs[l]
			if !slices.Equal(r1.Keys, r4.Keys) || !slices.Equal(r1.Keys, rR.Keys) ||
				!slices.Equal(r1.Values, r4.Values) || !slices.Equal(r1.Values, rR.Values) {
				t.Fatalf("layer %d wrapped sliding ring KV mismatch after rollback", l)
			}
		}
	}

	qW, scales := QuantizeF32ToMXFP8(weights.Layers[0].WQ)
	xBatch := make([]float32, 2*32)
	for i := range xBatch {
		xBatch[i] = afmoeBF16(float32(i+1) * 0.0625)
	}
	mxfp8Out, err := afmoeLinearMXFP8TokensHost(xBatch, qW, scales, 16, 32)
	if err != nil || len(mxfp8Out) != 2*16 {
		t.Fatalf("afmoeLinearMXFP8TokensHost: len=%d err=%v", len(mxfp8Out), err)
	}
	qA, sA := QuantizeF32ToMXFP8(xBatch)
	hostOut, err := afmoeLinearMXFP8Host(qA, sA, qW, scales, 2, 16, 32, true)
	if err != nil || len(hostOut) != 2*16 {
		t.Fatalf("afmoeLinearMXFP8Host: len=%d err=%v", len(hostOut), err)
	}
}
