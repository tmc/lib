package main

import (
	"errors"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/driver"
	"github.com/tmc/lib/nvidia/x/cudalaunch"
	"github.com/tmc/lib/nvidia/x/cudamem"
)

func afmoeVerifySyntheticBF16(n int, seed int) []float32 {
	out := make([]float32, n)
	for i := range out {
		v := math.Sin(float64((i+1)*(seed+3))*0.137) + 0.5*math.Cos(float64(i+seed)*0.071)
		out[i] = afmoeBF16(float32(v))
	}
	return out
}

func afmoeVerifyLayerTypes(numLayers int) []string {
	types := make([]string, numLayers)
	for i := 0; i < numLayers; i++ {
		if (i+1)%4 == 0 {
			types[i] = "full_attention"
		} else {
			types[i] = "sliding_attention"
		}
	}
	return types
}

// TestAfmoeVerifyMQACPUvsSequential proves bit-for-bit equivalence between
// AfmoeAttentionVerifyMQACPU over M tokens in parallel and running
// afmoeAttentionDecodeFullF32 sequentially for m = 0..M-1 across both
// sliding_attention and full_attention layers (for M=8 verify and M=16 prefill,
// with 32 Q heads / 4 KV heads / 128 head_dim).
func TestAfmoeVerifyMQACPUvsSequential(t *testing.T) {
	shape := afmoeAttentionShape{Heads: 32, KVHeads: 4, HeadDim: 128}
	qWidth := shape.Heads * shape.HeadDim
	kvStride := shape.KVHeads * shape.HeadDim

	for _, tc := range []struct {
		name      string
		layerType string
		startPos  int
		tokens    int
		window    int
	}{
		{"verify_M8_sliding_w2048", "sliding_attention", 2044, 8, 2048},
		{"verify_M8_sliding_tight_w4", "sliding_attention", 6, 8, 4},
		{"verify_M8_full_attention", "full_attention", 12, 8, 0},
		{"prefill_M16_sliding_w2048", "sliding_attention", 0, 16, 2048},
		{"prefill_M16_sliding_boundary", "sliding_attention", 2040, 16, 2048},
		{"prefill_M16_full_attention", "full_attention", 0, 16, 0},
	} {
		t.Run(tc.name, func(t *testing.T) {
			totalSeq := tc.startPos + tc.tokens
			committedKeys := afmoeVerifySyntheticBF16(tc.startPos*kvStride, 1)
			committedVals := afmoeVerifySyntheticBF16(tc.startPos*kvStride, 2)
			newKeys := afmoeVerifySyntheticBF16(tc.tokens*kvStride, 3)
			newVals := afmoeVerifySyntheticBF16(tc.tokens*kvStride, 4)
			qTokens := afmoeVerifySyntheticBF16(tc.tokens*qWidth, 5)
			gateTokens := afmoeVerifySyntheticBF16(tc.tokens*qWidth, 6)

			// Sequential oracle: append 1 token to KV cache at a time and run
			// afmoeAttentionDecodeFullF32 at pos = startPos + m.
			seqKeys := make([]float32, totalSeq*kvStride)
			seqVals := make([]float32, totalSeq*kvStride)
			copy(seqKeys[:tc.startPos*kvStride], committedKeys)
			copy(seqVals[:tc.startPos*kvStride], committedVals)

			wantSequential := make([]float32, tc.tokens*qWidth)
			for m := 0; m < tc.tokens; m++ {
				pos := tc.startPos + m
				copy(seqKeys[pos*kvStride:(pos+1)*kvStride], newKeys[m*kvStride:(m+1)*kvStride])
				copy(seqVals[pos*kvStride:(pos+1)*kvStride], newVals[m*kvStride:(m+1)*kvStride])
				// Poison future KV positions > pos to prove sequential decode never reads them.
				for future := (pos + 1) * kvStride; future < len(seqKeys); future++ {
					seqKeys[future] = float32(math.NaN())
					seqVals[future] = float32(math.NaN())
				}
				qRow := qTokens[m*qWidth : (m+1)*qWidth]
				gRow := gateTokens[m*qWidth : (m+1)*qWidth]
				outRow, err := afmoeAttentionDecodeFullF32(qRow, seqKeys[:(pos+1)*kvStride], seqVals[:(pos+1)*kvStride], gRow, shape, pos, tc.window)
				if err != nil {
					t.Fatalf("sequential step %d: %v", m, err)
				}
				copy(wantSequential[m*qWidth:(m+1)*qWidth], outRow)
			}

			// Multi-query verify pass: stage all M tokens' K and V at once and
			// run AfmoeAttentionVerifyMQACPU in a single call.
			mqaKeys := make([]float32, totalSeq*kvStride)
			mqaVals := make([]float32, totalSeq*kvStride)
			copy(mqaKeys[:tc.startPos*kvStride], committedKeys)
			copy(mqaVals[:tc.startPos*kvStride], committedVals)
			copy(mqaKeys[tc.startPos*kvStride:], newKeys)
			copy(mqaVals[tc.startPos*kvStride:], newVals)

			gotMQA, err := AfmoeAttentionVerifyMQACPU(qTokens, mqaKeys, mqaVals, gateTokens, shape, tc.tokens, tc.startPos, tc.window)
			if err != nil {
				t.Fatalf("AfmoeAttentionVerifyMQACPU: %v", err)
			}
			if !slices.Equal(gotMQA, wantSequential) {
				for i := range gotMQA {
					if gotMQA[i] != wantSequential[i] {
						t.Fatalf("mismatch at index %d (tok=%d): got %g, want %g", i, i/qWidth, gotMQA[i], wantSequential[i])
					}
				}
			}
		})
	}
}

// TestAfmoeVerifyKVCommitAndRollbackEquivalence verifies that drafting K=8
// tokens, accepting a=5 (rejecting 3), rolling back KV, and continuing decode
// produces 100% bit-identical attention outputs and KV caches compared to
// decoding only the 5 accepted tokens sequentially and continuing decode.
func TestAfmoeVerifyKVCommitAndRollbackEquivalence(t *testing.T) {
	const (
		numLayers       = 4
		hiddenSize      = 32
		maxSeqLen       = 32
		maxVerifyTokens = 16
		promptLen       = 4
		draftCount      = 8
		acceptedCount   = 5
		continueSteps   = 3
	)
	shape := afmoeAttentionShape{Heads: 8, KVHeads: 2, HeadDim: 8}
	qWidth := shape.Heads * shape.HeadDim
	kvStride := shape.KVHeads * shape.HeadDim
	layerTypes := afmoeVerifyLayerTypes(numLayers)

	specSession, err := NewAfmoeVerifySession(numLayers, hiddenSize, shape, 6, maxSeqLen, maxVerifyTokens, layerTypes, nil)
	if err != nil {
		t.Fatal(err)
	}
	seqSession, err := NewAfmoeVerifySession(numLayers, hiddenSize, shape, 6, maxSeqLen, maxVerifyTokens, layerTypes, nil)
	if err != nil {
		t.Fatal(err)
	}

	makeLayerInputs := func(tokens, baseSeed int) []AfmoeVerifyLayerInput {
		inputs := make([]AfmoeVerifyLayerInput, numLayers)
		for l := 0; l < numLayers; l++ {
			seed := baseSeed*100 + l*13
			inputs[l] = AfmoeVerifyLayerInput{
				Q:                  afmoeVerifySyntheticBF16(tokens*qWidth, seed+1),
				K:                  afmoeVerifySyntheticBF16(tokens*kvStride, seed+2),
				V:                  afmoeVerifySyntheticBF16(tokens*kvStride, seed+3),
				Gate:               afmoeVerifySyntheticBF16(tokens*qWidth, seed+4),
				PreFinalNormHidden: afmoeVerifySyntheticBF16(tokens*hiddenSize, seed+5),
				FinalNormApplied:   false,
			}
		}
		return inputs
	}

	// 1. Prefill promptLen=4 tokens on both sessions and commit.
	promptInputs := makeLayerInputs(promptLen, 1)
	if _, err := specSession.VerifyStepCPU(promptLen, promptInputs); err != nil {
		t.Fatal(err)
	}
	if _, err := specSession.CommitAcceptedKV(promptLen); err != nil {
		t.Fatal(err)
	}
	if _, err := seqSession.VerifyStepCPU(promptLen, promptInputs); err != nil {
		t.Fatal(err)
	}
	if _, err := seqSession.CommitAcceptedKV(promptLen); err != nil {
		t.Fatal(err)
	}

	// 2. Build 8 draft tokens' per-layer inputs.
	draftInputs := makeLayerInputs(draftCount, 2)

	// Run M=8 speculative verify step on specSession, then accept 5 (reject 3)
	// and roll back rejected KV positions [promptLen+5, promptLen+8).
	specVerifyOut, err := specSession.VerifyStepCPU(draftCount, draftInputs)
	if err != nil {
		t.Fatal(err)
	}
	specTap, err := specSession.RollbackRejectedKV(acceptedCount, draftCount)
	if err != nil {
		t.Fatal(err)
	}

	// Run only the 5 accepted tokens one by one sequentially on seqSession.
	seqAcceptedOut := make([][]float32, numLayers)
	for l := 0; l < numLayers; l++ {
		seqAcceptedOut[l] = make([]float32, acceptedCount*qWidth)
	}
	var seqTap []float32
	for tok := 0; tok < acceptedCount; tok++ {
		oneTokInputs := make([]AfmoeVerifyLayerInput, numLayers)
		for l := 0; l < numLayers; l++ {
			in := draftInputs[l]
			oneTokInputs[l] = AfmoeVerifyLayerInput{
				Q:                  in.Q[tok*qWidth : (tok+1)*qWidth],
				K:                  in.K[tok*kvStride : (tok+1)*kvStride],
				V:                  in.V[tok*kvStride : (tok+1)*kvStride],
				Gate:               in.Gate[tok*qWidth : (tok+1)*qWidth],
				PreFinalNormHidden: in.PreFinalNormHidden[tok*hiddenSize : (tok+1)*hiddenSize],
			}
		}
		stepOut, err := seqSession.VerifyStepCPU(1, oneTokInputs)
		if err != nil {
			t.Fatalf("sequential accepted token %d: %v", tok, err)
		}
		for l := 0; l < numLayers; l++ {
			copy(seqAcceptedOut[l][tok*qWidth:(tok+1)*qWidth], stepOut[l])
		}
		seqTap, err = seqSession.CommitAcceptedKV(1)
		if err != nil {
			t.Fatal(err)
		}
	}

	// Verify that the 5 accepted tokens' attention outputs from M=8 verify
	// match sequential token-by-token decode bit-for-bit.
	for l := 0; l < numLayers; l++ {
		gotAccepted := specVerifyOut[l][:acceptedCount*qWidth]
		if !slices.Equal(gotAccepted, seqAcceptedOut[l]) {
			t.Fatalf("layer %d accepted attention outputs differ from sequential decode", l)
		}
	}
	// Verify the extracted pre-norm tap vector of the 5th accepted token matches.
	if !slices.Equal(specTap, seqTap) {
		t.Fatalf("accepted token pre-norm tap vector differs after rollback: got %v, want %v", specTap, seqTap)
	}
	// Verify KV cache contents (including zeroed rejected tail) and committedPos match 100%.
	if specSession.KV.CommittedPos != seqSession.KV.CommittedPos || specSession.KV.CommittedPos != promptLen+acceptedCount {
		t.Fatalf("committedPos spec=%d seq=%d, want %d", specSession.KV.CommittedPos, seqSession.KV.CommittedPos, promptLen+acceptedCount)
	}
	for l := 0; l < numLayers; l++ {
		if !slices.Equal(specSession.KV.Keys[l], seqSession.KV.Keys[l]) {
			t.Fatalf("layer %d K cache after rollback differs from sequential decode", l)
		}
		if !slices.Equal(specSession.KV.Values[l], seqSession.KV.Values[l]) {
			t.Fatalf("layer %d V cache after rollback differs from sequential decode", l)
		}
	}

	// 3. Continue decoding continueSteps=3 subsequent tokens on both sessions
	// and verify 100% bit-identical attention outputs and KV caches.
	for step := 0; step < continueSteps; step++ {
		nextInputs := makeLayerInputs(1, 10+step)
		specNextOut, err := specSession.VerifyStepCPU(1, nextInputs)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := specSession.CommitAcceptedKV(1); err != nil {
			t.Fatal(err)
		}
		seqNextOut, err := seqSession.VerifyStepCPU(1, nextInputs)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := seqSession.CommitAcceptedKV(1); err != nil {
			t.Fatal(err)
		}
		for l := 0; l < numLayers; l++ {
			if !slices.Equal(specNextOut[l], seqNextOut[l]) {
				t.Fatalf("continuation step %d layer %d attention output differs", step, l)
			}
			if !slices.Equal(specSession.KV.Keys[l], seqSession.KV.Keys[l]) || !slices.Equal(specSession.KV.Values[l], seqSession.KV.Values[l]) {
				t.Fatalf("continuation step %d layer %d KV cache differs", step, l)
			}
		}
	}
}

// TestAfmoeVerifyPreNormHiddenStateTaps verifies pre-final-norm hidden state
// taps at the final 3 layers ([N-3, N-2, N-1]), checking that they are
// captured before model.norm, concatenated as [h_tap0, h_tap1, h_tap2]
// (3 * HiddenSize per token), and sliced cleanly to the last accepted token
// on partial rejection.
func TestAfmoeVerifyPreNormHiddenStateTaps(t *testing.T) {
	if got := DefaultAfmoeTapLayers(48); got != [3]int{45, 46, 47} {
		t.Fatalf("48-layer default taps = %v, want [45 46 47]", got)
	}
	if got := DefaultAfmoeTapLayers(32); got != [3]int{29, 30, 31} {
		t.Fatalf("32-layer default taps = %v, want [29 30 31]", got)
	}

	for _, tc := range []struct {
		name            string
		numHiddenLayers int
		hiddenSize      int
		wantTaps        [3]int
	}{
		{"Extended_48L_45_46_47", 48, 16, [3]int{45, 46, 47}},
		{"TrinityMini_32L_29_30_31", 32, 16, [3]int{29, 30, 31}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			const (
				draftCount    = 8
				acceptedCount = 5
			)
			tap, err := NewAfmoeHiddenStateTap(tc.numHiddenLayers, tc.hiddenSize, draftCount, nil)
			if err != nil {
				t.Fatal(err)
			}
			if tap.TapLayers() != tc.wantTaps {
				t.Fatalf("TapLayers() = %v, want %v", tap.TapLayers(), tc.wantTaps)
			}

			layerHidden := make([][]float32, tc.numHiddenLayers)
			for l := 0; l < tc.numHiddenLayers; l++ {
				layerHidden[l] = afmoeVerifySyntheticBF16(draftCount*tc.hiddenSize, l+1)
				if err := tap.CaptureLayerBeforeFinalNorm(l, layerHidden[l], draftCount, false); err != nil {
					t.Fatalf("CaptureLayerBeforeFinalNorm(%d): %v", l, err)
				}
			}

			// Verify full [M, 3*H] concatenation [h_tap0, h_tap1, h_tap2].
			concatAll, err := tap.ConcatTokens(draftCount)
			if err != nil {
				t.Fatal(err)
			}
			rowStride := 3 * tc.hiddenSize
			if len(concatAll) != draftCount*rowStride {
				t.Fatalf("concat len = %d, want %d", len(concatAll), draftCount*rowStride)
			}
			for m := 0; m < draftCount; m++ {
				for slot, layerIdx := range tc.wantTaps {
					gotSlice := concatAll[m*rowStride+slot*tc.hiddenSize : m*rowStride+(slot+1)*tc.hiddenSize]
					wantSlice := layerHidden[layerIdx][m*tc.hiddenSize : (m+1)*tc.hiddenSize]
					if !slices.Equal(gotSlice, wantSlice) {
						t.Fatalf("token %d slot %d (layer %d) tap mismatch", m, slot, layerIdx)
					}
				}
			}

			// Verify partial rejection slicing (5 accepted out of 8 drafted).
			acceptedRows, err := tap.SliceAcceptedTapRows(acceptedCount, draftCount)
			if err != nil {
				t.Fatal(err)
			}
			if len(acceptedRows) != acceptedCount*rowStride {
				t.Fatalf("acceptedRows len = %d, want %d", len(acceptedRows), acceptedCount*rowStride)
			}
			if !slices.Equal(acceptedRows, concatAll[:acceptedCount*rowStride]) {
				t.Fatal("acceptedRows does not match first acceptedCount rows")
			}

			lastAcceptedTap, err := tap.SliceAcceptedTokenTap(acceptedCount, draftCount)
			if err != nil {
				t.Fatal(err)
			}
			wantLast := concatAll[(acceptedCount-1)*rowStride : acceptedCount*rowStride]
			if !slices.Equal(lastAcceptedTap, wantLast) {
				t.Fatalf("last accepted token tap mismatch: got %v, want %v", lastAcceptedTap, wantLast)
			}

			// Verify that capturing after final RMSNorm (model.norm) is rejected.
			if err := tap.CaptureLayerBeforeFinalNorm(tc.wantTaps[0], layerHidden[tc.wantTaps[0]], draftCount, true); err == nil || !strings.Contains(err.Error(), "before final RMSNorm") {
				t.Fatalf("expected post-final-norm capture rejection, got %v", err)
			}
		})
	}

	// Verify explicit validation rejects out-of-range or non-ascending tap indices.
	for _, badTaps := range [][3]int{
		{37, 38, 40}, // 40 >= numHiddenLayers(40)
		{30, 31, 32}, // 32 >= numHiddenLayers(32) when tested against 32
		{-1, 38, 39},
		{38, 37, 39},
		{37, 37, 39},
	} {
		limit := 40
		if badTaps[2] == 32 {
			limit = 32
		}
		if err := ValidateAfmoeTapLayers(limit, badTaps, true); err == nil {
			t.Fatalf("accepted invalid taps %v for %d layers", badTaps, limit)
		}
	}
}

// TestAfmoeVerifyModuleAndLaunchContracts tests module symbol lookup, cleanup
// retention, embedded CUDA kernel definitions, and indirect GPU launch contracts.
func TestAfmoeVerifyModuleAndLaunchContracts(t *testing.T) {
	for _, symbol := range []string{
		"afmoe_attention_verify_mqa",
		"afmoe_kv_rollback_clear",
		"afmoe_tap_hidden_concat",
	} {
		if !strings.Contains(afmoeVerifyCUDA, symbol) {
			t.Fatalf("afmoe_verify.cu missing kernel %s", symbol)
		}
	}

	lookupErr, unloadErr := errors.New("lookup failed"), errors.New("unload failed")
	for _, failClose := range []bool{false, true} {
		calls, closes := 0, 0
		m, err := prepareAfmoeVerifyModule(driver.Module(21),
			func(fn func() error) error { return fn() },
			func(string) (driver.Function, error) {
				calls++
				if calls == 2 {
					return 0, lookupErr
				}
				return driver.Function(30 + calls), nil
			},
			func(*driver.Module) error {
				closes++
				if failClose {
					return unloadErr
				}
				return nil
			})
		if !errors.Is(err, lookupErr) || calls != 2 || closes != 1 {
			t.Fatalf("cleanup: err=%v calls=%d closes=%d", err, calls, closes)
		}
		if !failClose {
			if m != nil {
				t.Fatal("retained unloaded module")
			}
			continue
		}
		if !errors.Is(err, unloadErr) || m == nil || m.mod != 21 {
			t.Fatalf("lost module owner on failed close: %v, %v", m, err)
		}
		if err := m.close(func(*driver.Module) error { closes++; return nil }); err != nil || m.mod != 0 || closes != 2 {
			t.Fatalf("retry close failed: %v", err)
		}
	}

	m := &afmoeVerifyModule{mod: 1, verifyMQA: 2, kvRollbackClear: 3, tapHiddenConcat: 4}
	shape := afmoeAttentionShape{Heads: 32, KVHeads: 4, HeadDim: 128}
	const (
		tokens   = 8
		startPos = 16
		maxPos   = 64
		hidden   = 2048
	)
	qWidth := shape.Heads * shape.HeadDim
	kvStride := shape.KVHeads * shape.HeadDim

	q := afmoeCoreTestSlice[float32](t, 0x100000, tokens*qWidth)
	keys := afmoeCoreTestSlice[float32](t, 0x200000, maxPos*kvStride)
	vals := afmoeCoreTestSlice[float32](t, 0x300000, maxPos*kvStride)
	gate := afmoeCoreTestSlice[float32](t, 0x400000, tokens*qWidth)
	out := afmoeCoreTestSlice[float32](t, 0x500000, tokens*qWidth)
	dPos := afmoeCoreTestSlice[int32](t, 0x600000, 1)
	xHidden := afmoeCoreTestSlice[float32](t, 0x700000, tokens*hidden)
	tapOut := afmoeCoreTestSlice[float32](t, 0x800000, tokens*3*hidden)

	var launched int
	emit := func(_ *cudalaunch.Launcher, args ...any) error {
		launched++
		if len(args) == 0 {
			t.Fatal("empty kernel args")
		}
		return nil
	}

	if err := m.emitVerifyMQA(q, keys, vals, gate, out, shape, tokens, startPos, maxPos, 2048, 0, emit); err != nil {
		t.Fatal(err)
	}
	if err := m.emitKVRollbackClear(keys, vals, dPos, 21, 24, maxPos, kvStride, emit); err != nil {
		t.Fatal(err)
	}
	if err := m.emitTapHiddenConcat(xHidden, tapOut, tokens, hidden, 2, 3, emit); err != nil {
		t.Fatal(err)
	}
	if launched != 3 {
		t.Fatalf("launched = %d, want 3", launched)
	}

	badEmit := func(*cudalaunch.Launcher, ...any) error {
		t.Fatal("invalid launch reached emitter")
		return nil
	}
	if err := m.emitVerifyMQA(q, keys, vals, gate, q, shape, tokens, startPos, maxPos, 2048, 0, badEmit); err == nil {
		t.Fatal("accepted overlapping output in emitVerifyMQA")
	}
	if err := m.emitKVRollbackClear(keys, keys, dPos, 21, 24, maxPos, kvStride, badEmit); err == nil {
		t.Fatal("accepted overlapping K/V in emitKVRollbackClear")
	}
	if err := m.emitTapHiddenConcat(xHidden, tapOut, tokens, hidden, 3, 3, badEmit); err == nil {
		t.Fatal("accepted out-of-range tap slot in emitTapHiddenConcat")
	}
	if err := (*afmoeVerifyModule)(nil).emitVerifyMQA(q, keys, vals, cudamem.Slice[float32]{}, out, shape, tokens, startPos, maxPos, 0, 0, badEmit); err == nil {
		t.Fatal("accepted nil module")
	}
}
