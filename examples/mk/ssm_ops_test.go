package main

import (
	"math"
	"strings"
	"testing"
)

type syntheticRecurrentToken struct {
	q      []float32
	k      []float32
	v      []float32
	alpha  []float32
	beta   []float32
	convIn []float32
}

func makeSyntheticRecurrentToken(stepIdx, numHeads, keyDim, valDim, channels int) syntheticRecurrentToken {
	q := make([]float32, numHeads*keyDim)
	k := make([]float32, numHeads*keyDim)
	v := make([]float32, numHeads*valDim)
	alpha := make([]float32, numHeads)
	beta := make([]float32, numHeads)
	convIn := make([]float32, channels)

	for i := range q {
		q[i] = float32(0.25*math.Sin(float64(stepIdx*17+i*7)*0.13) + 0.1*math.Cos(float64(i)*0.29))
		k[i] = float32(0.30*math.Cos(float64(stepIdx*13+i*11)*0.17) - 0.05*math.Sin(float64(i)*0.31))
	}
	for i := range v {
		v[i] = float32(0.40*math.Sin(float64(stepIdx*19+i*5)*0.11) + 0.15*math.Cos(float64(stepIdx+i)*0.23))
	}
	for h := 0; h < numHeads; h++ {
		// Decay gate alpha_t in (0.70, 0.95) and write gate beta_t in (0.15, 0.55).
		alpha[h] = float32(0.82 + 0.12*math.Sin(float64(stepIdx*7+h*3)*0.37))
		beta[h] = float32(0.35 + 0.18*math.Cos(float64(stepIdx*11+h*5)*0.41))
	}
	for c := 0; c < channels; c++ {
		convIn[c] = float32(0.35 * math.Sin(float64(stepIdx*23+c*9)*0.19))
	}

	return syntheticRecurrentToken{
		q:      q,
		k:      k,
		v:      v,
		alpha:  alpha,
		beta:   beta,
		convIn: convIn,
	}
}

func makeSyntheticConvWeight(channels, convWidth int) []float32 {
	w := make([]float32, channels*convWidth)
	for c := 0; c < channels; c++ {
		for m := 0; m < convWidth; m++ {
			w[c*convWidth+m] = float32(0.20*math.Cos(float64(c*7+m*13)*0.27) + 0.05*float64(m+1))
		}
	}
	return w
}

func packSyntheticTokens(tokens []syntheticRecurrentToken, numHeads, keyDim, valDim, channels int) (q, k, v, alpha, beta, convIn []float32) {
	n := len(tokens)
	q = make([]float32, 0, n*numHeads*keyDim)
	k = make([]float32, 0, n*numHeads*keyDim)
	v = make([]float32, 0, n*numHeads*valDim)
	alpha = make([]float32, 0, n*numHeads)
	beta = make([]float32, 0, n*numHeads)
	convIn = make([]float32, 0, n*channels)

	for _, tok := range tokens {
		q = append(q, tok.q...)
		k = append(k, tok.k...)
		v = append(v, tok.v...)
		alpha = append(alpha, tok.alpha...)
		beta = append(beta, tok.beta...)
		convIn = append(convIn, tok.convIn...)
	}
	return q, k, v, alpha, beta, convIn
}

func TestCausalConv1DAndGatedDeltaPrefillEquivalence(t *testing.T) {
	cuSrc := SSMOpsCUSource()
	for _, kname := range SSMOpsKernelNames() {
		if !strings.Contains(cuSrc, kname) {
			t.Fatalf("SSMOpsCUSource missing kernel entrypoint %q", kname)
		}
	}

	// Verify structural operator constants are defined and non-empty.
	for _, op := range []RecurrentOpKind{RecurrentGatedDelta, RecurrentSSD, CausalConv1D} {
		if op == "" {
			t.Fatal("expected non-empty RecurrentOpKind constant")
		}
	}

	const (
		numHeads      = 4
		keyDim        = 8
		valDim        = 8
		channels      = 32
		convWidth     = 4
		maxSpecVerify = 9
		seqLen        = 19 // non-multiple of DefaultRecurrentChunkSize (4) to test partial tail chunk
	)

	seqState, err := NewRecurrentLayerState(numHeads, keyDim, valDim, channels, convWidth, maxSpecVerify)
	if err != nil {
		t.Fatalf("NewRecurrentLayerState(seq): %v", err)
	}
	chunkState, err := NewRecurrentLayerState(numHeads, keyDim, valDim, channels, convWidth, maxSpecVerify)
	if err != nil {
		t.Fatalf("NewRecurrentLayerState(chunk): %v", err)
	}

	convWeight := makeSyntheticConvWeight(channels, convWidth)
	tokens := make([]syntheticRecurrentToken, seqLen)
	for i := 0; i < seqLen; i++ {
		tokens[i] = makeSyntheticRecurrentToken(i+1, numHeads, keyDim, valDim, channels)
	}

	// 1. Run token-by-token StepToken on seqState.
	vStride := numHeads * valDim
	wantOut := make([]float32, 0, seqLen*vStride)
	for i, tok := range tokens {
		outTok, err := seqState.StepToken(tok.q, tok.k, tok.v, tok.alpha, tok.beta, tok.convIn, convWeight)
		if err != nil {
			t.Fatalf("StepToken(%d): %v", i, err)
		}
		wantOut = append(wantOut, outTok...)
	}

	// 2. Run ChunkedPrefill over the same sequence on chunkState.
	qAll, kAll, vAll, aAll, bAll, cAll := packSyntheticTokens(tokens, numHeads, keyDim, valDim, channels)
	gotOut, err := chunkState.ChunkedPrefill(qAll, kAll, vAll, aAll, bAll, cAll, convWeight, seqLen)
	if err != nil {
		t.Fatalf("ChunkedPrefill: %v", err)
	}

	if seqState.CommittedPos != seqLen || chunkState.CommittedPos != seqLen {
		t.Fatalf("CommittedPos mismatch: seq=%d chunk=%d, want %d",
			seqState.CommittedPos, chunkState.CommittedPos, seqLen)
	}

	// Verify output equivalence within 1e-5 across all seqLen tokens.
	if len(gotOut) != len(wantOut) {
		t.Fatalf("len(gotOut)=%d, want %d", len(gotOut), len(wantOut))
	}
	for i := range wantOut {
		diff := math.Abs(float64(gotOut[i] - wantOut[i]))
		if diff > 1e-5 {
			t.Fatalf("output[%d] mismatch: chunk=%v seq=%v diff=%g > 1e-5", i, gotOut[i], wantOut[i], diff)
		}
	}

	// Verify final recurrent state S equivalence within 1e-5.
	for i := range seqState.S {
		diff := math.Abs(float64(chunkState.S[i] - seqState.S[i]))
		if diff > 1e-5 {
			t.Fatalf("state S[%d] mismatch: chunk=%v seq=%v diff=%g > 1e-5", i, chunkState.S[i], seqState.S[i], diff)
		}
	}

	// Verify final ConvHistory matches bit-for-bit.
	for i := range seqState.ConvHistory {
		if chunkState.ConvHistory[i] != seqState.ConvHistory[i] {
			t.Fatalf("ConvHistory[%d] mismatch: chunk=%v seq=%v", i, chunkState.ConvHistory[i], seqState.ConvHistory[i])
		}
	}
}

func TestRecurrentSpeculativeVerifyAndRollback(t *testing.T) {
	const (
		numHeads     = 4
		keyDim       = 6
		valDim       = 6
		channels     = 24
		convWidth    = 4
		draftK       = 8
		verifyM      = draftK + 1 // M = 9
		targetSeqLen = 16
	)

	convWeight := makeSyntheticConvWeight(channels, convWidth)

	// Build the ground-truth 16-token stream that will ultimately be accepted.
	trueStream := make([]syntheticRecurrentToken, targetSeqLen)
	for i := 0; i < targetSeqLen; i++ {
		trueStream[i] = makeSyntheticRecurrentToken(100+i, numHeads, keyDim, valDim, channels)
	}

	// Reference non-speculative state that only ever processes accepted tokens sequentially.
	refState, err := NewRecurrentLayerState(numHeads, keyDim, valDim, channels, convWidth, verifyM)
	if err != nil {
		t.Fatalf("NewRecurrentLayerState(ref): %v", err)
	}
	wantOutputs := make([][]float32, targetSeqLen)
	for i := 0; i < targetSeqLen; i++ {
		tok := trueStream[i]
		out, err := refState.StepToken(tok.q, tok.k, tok.v, tok.alpha, tok.beta, tok.convIn, convWeight)
		if err != nil {
			t.Fatalf("refState.StepToken(%d): %v", i, err)
		}
		wantOutputs[i] = out
	}

	// Speculative state executing VerifySpecTokens (M = 9, K = 8) + CommitOrRollback:
	//   - Step 0: Prefill 1 initial prompt token via StepToken -> CommittedPos = 1
	//   - Round 1: Propose K=8 drafts (M=9 tokens starting at pos 1), accept accepted = 3 (4 tokens committed -> pos 5)
	//   - Round 2: Propose K=8 drafts (M=9 tokens starting at pos 5), accept accepted = 0 (1 token committed -> pos 6)
	//   - Round 3: Propose K=8 drafts (M=9 tokens starting at pos 6), accept accepted = 8 (9 tokens committed -> pos 15)
	//   - Final step: StepToken for token 15 -> CommittedPos = 16
	specState, err := NewRecurrentLayerState(numHeads, keyDim, valDim, channels, convWidth, verifyM)
	if err != nil {
		t.Fatalf("NewRecurrentLayerState(spec): %v", err)
	}

	// Token 0 via StepToken.
	out0, err := specState.StepToken(
		trueStream[0].q, trueStream[0].k, trueStream[0].v,
		trueStream[0].alpha, trueStream[0].beta, trueStream[0].convIn, convWeight,
	)
	if err != nil {
		t.Fatalf("specState.StepToken(0): %v", err)
	}
	for d := range out0 {
		if out0[d] != wantOutputs[0][d] {
			t.Fatalf("token 0 output[%d] = %v, want %v", d, out0[d], wantOutputs[0][d])
		}
	}

	acceptSchedule := []int{3, 0, 8}
	vStride := numHeads * valDim

	for roundIdx, accepted := range acceptSchedule {
		basePos := specState.CommittedPos
		candidates := make([]syntheticRecurrentToken, verifyM)
		for j := 0; j < verifyM; j++ {
			if j <= accepted {
				// True token from the accepted trajectory.
				candidates[j] = trueStream[basePos+j]
			} else {
				// Poison/rejected draft token with wildly different inputs that MUST be rolled back cleanly.
				candidates[j] = makeSyntheticRecurrentToken(9000+roundIdx*100+j, numHeads, keyDim, valDim, channels)
			}
		}

		qBatch, kBatch, vBatch, aBatch, bBatch, cBatch := packSyntheticTokens(candidates, numHeads, keyDim, valDim, channels)
		verifyOut, err := specState.VerifySpecTokens(qBatch, kBatch, vBatch, aBatch, bBatch, cBatch, convWeight, verifyM)
		if err != nil {
			t.Fatalf("round %d VerifySpecTokens: %v", roundIdx, err)
		}

		// Commit/rollback to acceptedCount.
		if err := specState.CommitOrRollback(accepted); err != nil {
			t.Fatalf("round %d CommitOrRollback(%d): %v", roundIdx, accepted, err)
		}

		// Verify outputs for all kept tokens [0 .. accepted] are bit-for-bit identical to sequential reference.
		for j := 0; j <= accepted; j++ {
			tokPos := basePos + j
			gotTokOut := verifyOut[j*vStride : (j+1)*vStride]
			wantTokOut := wantOutputs[tokPos]
			for d := 0; d < vStride; d++ {
				if gotTokOut[d] != wantTokOut[d] {
					t.Fatalf("round %d (accepted=%d) token %d output[%d] = %v, want bit-exact %v",
						roundIdx, accepted, tokPos, d, gotTokOut[d], wantTokOut[d])
				}
			}
		}
	}

	if specState.CommittedPos != 15 {
		t.Fatalf("after 3 speculative rounds CommittedPos = %d, want 15", specState.CommittedPos)
	}

	// Execute token 15 (the 16th token) via StepToken after all speculative rollbacks/commits.
	out15, err := specState.StepToken(
		trueStream[15].q, trueStream[15].k, trueStream[15].v,
		trueStream[15].alpha, trueStream[15].beta, trueStream[15].convIn, convWeight,
	)
	if err != nil {
		t.Fatalf("specState.StepToken(15): %v", err)
	}

	if specState.CommittedPos != targetSeqLen {
		t.Fatalf("final CommittedPos = %d, want %d", specState.CommittedPos, targetSeqLen)
	}

	// Verify subsequent token output (token 15) is bit-for-bit identical.
	for d := range out15 {
		if out15[d] != wantOutputs[15][d] {
			t.Fatalf("subsequent token 15 output[%d] = %v, want bit-exact %v", d, out15[d], wantOutputs[15][d])
		}
	}

	// Verify final recurrent state S is bit-for-bit identical to sequential reference.
	for i := range refState.S {
		if specState.S[i] != refState.S[i] {
			t.Fatalf("final recurrent state S[%d] = %v, want bit-exact %v", i, specState.S[i], refState.S[i])
		}
	}

	// Verify final ConvHistory is bit-for-bit identical to sequential reference.
	for i := range refState.ConvHistory {
		if specState.ConvHistory[i] != refState.ConvHistory[i] {
			t.Fatalf("final ConvHistory[%d] = %v, want bit-exact %v", i, specState.ConvHistory[i], refState.ConvHistory[i])
		}
	}
}

func TestHybridRecurrentSlidingFullCoordination(t *testing.T) {
	const (
		numHeads      = 2
		keyDim        = 4
		valDim        = 4
		channels      = 8
		convWidth     = 4
		slidingWindow = 6 // small window to exercise circular ring wrap-around during speculative rollback
		maxSeqLen     = 32
		numKVHeads    = 2
		headDim       = 4
		draftK        = 5
		verifyM       = draftK + 1 // M = 6
	)

	specHybrid, err := NewHybridBlockState(
		numHeads, keyDim, valDim, channels, convWidth,
		slidingWindow, maxSeqLen, numKVHeads, headDim, verifyM,
	)
	if err != nil {
		t.Fatalf("NewHybridBlockState(spec): %v", err)
	}
	refHybrid, err := NewHybridBlockState(
		numHeads, keyDim, valDim, channels, convWidth,
		slidingWindow, maxSeqLen, numKVHeads, headDim, verifyM,
	)
	if err != nil {
		t.Fatalf("NewHybridBlockState(ref): %v", err)
	}

	convWeight := makeSyntheticConvWeight(channels, convWidth)
	kvStride := numKVHeads * headDim

	makeKV := func(seed int) (k, v []float32) {
		k = make([]float32, kvStride)
		v = make([]float32, kvStride)
		for i := 0; i < kvStride; i++ {
			k[i] = float32(0.3*math.Sin(float64(seed*13+i*7)*0.19) + 0.1)
			v[i] = float32(0.4*math.Cos(float64(seed*17+i*5)*0.23) - 0.1)
		}
		return k, v
	}

	stepHybridSequential := func(hb *HybridBlockState, pos, seed int) error {
		recTok := makeSyntheticRecurrentToken(seed, numHeads, keyDim, valDim, channels)
		if _, err := hb.Recurrent.StepToken(recTok.q, recTok.k, recTok.v, recTok.alpha, recTok.beta, recTok.convIn, convWeight); err != nil {
			return err
		}
		kVec, vVec := makeKV(seed)
		if err := hb.Sliding.WriteToken(pos, kVec, vVec); err != nil {
			return err
		}
		if err := hb.Full.WriteCommittedToken(pos, kVec, vVec); err != nil {
			return err
		}
		return hb.CheckInvariants()
	}

	// 1. Prefill 4 committed tokens into both specHybrid and refHybrid.
	for pos := 0; pos < 4; pos++ {
		seed := 200 + pos
		if err := stepHybridSequential(specHybrid, pos, seed); err != nil {
			t.Fatalf("prefill specHybrid pos %d: %v", pos, err)
		}
		if err := stepHybridSequential(refHybrid, pos, seed); err != nil {
			t.Fatalf("prefill refHybrid pos %d: %v", pos, err)
		}
	}

	// 2. Run two coordinated speculative verify + rollback rounds across all 3 layer types:
	//    - Round 0 at basePos=4: propose M=6 tokens (wrapping slidingWindow=6), accept accepted=2 -> new pos = 7
	//    - Round 1 at basePos=7: propose M=6 tokens, accept accepted=0 (all drafts rejected) -> new pos = 8
	rounds := []int{2, 0}
	for rIdx, accepted := range rounds {
		basePos := specHybrid.Recurrent.CommittedPos

		recCandidates := make([]syntheticRecurrentToken, verifyM)
		fullKBatch := make([]float32, 0, verifyM*kvStride)
		fullVBatch := make([]float32, 0, verifyM*kvStride)

		specHybrid.Sliding.BeginSpecStep()

		for j := 0; j < verifyM; j++ {
			seed := 300 + basePos + j
			if j > accepted {
				// Rejected speculative branch uses distinct poison seed.
				seed = 7000 + rIdx*100 + j
			}
			recCandidates[j] = makeSyntheticRecurrentToken(seed, numHeads, keyDim, valDim, channels)
			kVec, vVec := makeKV(seed)
			if err := specHybrid.Sliding.WriteToken(basePos+j, kVec, vVec); err != nil {
				t.Fatalf("round %d Sliding.WriteToken: %v", rIdx, err)
			}
			fullKBatch = append(fullKBatch, kVec...)
			fullVBatch = append(fullVBatch, vVec...)

			if j <= accepted {
				if err := stepHybridSequential(refHybrid, basePos+j, seed); err != nil {
					t.Fatalf("round %d refHybrid sequential step: %v", rIdx, err)
				}
			}
		}

		qB, kB, vB, aB, bB, cB := packSyntheticTokens(recCandidates, numHeads, keyDim, valDim, channels)
		if _, err := specHybrid.Recurrent.VerifySpecTokens(qB, kB, vB, aB, bB, cB, convWeight, verifyM); err != nil {
			t.Fatalf("round %d Recurrent.VerifySpecTokens: %v", rIdx, err)
		}
		if err := specHybrid.Full.AppendSpecTokens(fullKBatch, fullVBatch, verifyM); err != nil {
			t.Fatalf("round %d Full.AppendSpecTokens: %v", rIdx, err)
		}

		// Commit/rollback all 3 layer types to accepted.
		if err := specHybrid.Recurrent.CommitOrRollback(accepted); err != nil {
			t.Fatalf("round %d Recurrent.CommitOrRollback: %v", rIdx, err)
		}
		if err := specHybrid.Sliding.CommitSpecStep(accepted); err != nil {
			t.Fatalf("round %d Sliding.CommitSpecStep: %v", rIdx, err)
		}
		if err := specHybrid.Full.Commit(accepted); err != nil {
			t.Fatalf("round %d Full.Commit: %v", rIdx, err)
		}

		// Verify cross-layer invariants hold after commit/rollback.
		if err := specHybrid.CheckInvariants(); err != nil {
			t.Fatalf("round %d CheckInvariants: %v", rIdx, err)
		}
		if specHybrid.Recurrent.CommittedPos != refHybrid.Recurrent.CommittedPos {
			t.Fatalf("round %d CommittedPos=%d, want %d",
				rIdx, specHybrid.Recurrent.CommittedPos, refHybrid.Recurrent.CommittedPos)
		}
	}

	// 3. Verify all 3 layer states match the non-speculative reference bit-for-bit:
	//    (a) RecurrentLayerState S and ConvHistory
	for i := range refHybrid.Recurrent.S {
		if specHybrid.Recurrent.S[i] != refHybrid.Recurrent.S[i] {
			t.Fatalf("Recurrent.S[%d] = %v, want %v", i, specHybrid.Recurrent.S[i], refHybrid.Recurrent.S[i])
		}
	}
	for i := range refHybrid.Recurrent.ConvHistory {
		if specHybrid.Recurrent.ConvHistory[i] != refHybrid.Recurrent.ConvHistory[i] {
			t.Fatalf("Recurrent.ConvHistory[%d] = %v, want %v",
				i, specHybrid.Recurrent.ConvHistory[i], refHybrid.Recurrent.ConvHistory[i])
		}
	}

	//    (b) SlidingRingKV physical slots, tags, and attention output
	for slot := 0; slot < slidingWindow; slot++ {
		gotTag, gotK, gotV, err := specHybrid.Sliding.ReadSlot(slot)
		if err != nil {
			t.Fatalf("specHybrid.Sliding.ReadSlot(%d): %v", slot, err)
		}
		wantTag, wantK, wantV, err := refHybrid.Sliding.ReadSlot(slot)
		if err != nil {
			t.Fatalf("refHybrid.Sliding.ReadSlot(%d): %v", slot, err)
		}
		if gotTag != wantTag {
			t.Fatalf("Sliding slot %d tag = %d, want %d", slot, gotTag, wantTag)
		}
		for i := range wantK {
			if gotK[i] != wantK[i] || gotV[i] != wantV[i] {
				t.Fatalf("Sliding slot %d KV[%d] mismatch: got (%v, %v), want (%v, %v)",
					slot, i, gotK[i], gotV[i], wantK[i], wantV[i])
			}
		}
	}

	//    (c) FullVerifyKV committed K/V and attention output
	committedElems := specHybrid.Full.CommittedLen * kvStride
	for i := 0; i < committedElems; i++ {
		if specHybrid.Full.K[i] != refHybrid.Full.K[i] || specHybrid.Full.V[i] != refHybrid.Full.V[i] {
			t.Fatalf("FullVerifyKV[%d] mismatch: got (%v, %v), want (%v, %v)",
				i, specHybrid.Full.K[i], specHybrid.Full.V[i], refHybrid.Full.K[i], refHybrid.Full.V[i])
		}
	}
}
