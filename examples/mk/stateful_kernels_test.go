package main

import (
	"bufio"
	"bytes"
	"encoding/json"
	"math"
	"strings"
	"testing"
)

func TestOwnedQuantizedActivationContracts(t *testing.T) {
	const (
		rows        = 4
		cols        = 64
		inputStride = 80 // non-contiguous row stride (> cols)
	)
	srcBF16 := make([]uint16, rows*inputStride)
	for i := range srcBF16 {
		srcBF16[i] = EncodeBF16(9999.0)
	}
	contigF32 := make([]float32, rows*cols)
	for r := 0; r < rows; r++ {
		for c := 0; c < cols; c++ {
			v := float32(math.Sin(float64(r*cols+c+1)*0.19)*1.75 + math.Cos(float64(c)*0.11)*0.45)
			bits := EncodeBF16(v)
			srcBF16[r*inputStride+c] = bits
			contigF32[r*cols+c] = DecodeBF16(bits)
		}
	}

	// 1. Block-32 MXFP8 with round-to-nearest-even vs round-toward-zero
	layoutRNE := DefaultMXFP8ActivationLayout(rows, cols, QuantRoundNearestEven)
	layoutRNE.InputRowStride = inputStride
	actRNE, err := QuantizeActivationOwned(srcBF16, layoutRNE)
	if err != nil {
		t.Fatalf("QuantizeActivationOwned(MXFP8, RNE): %v", err)
	}
	if err := actRNE.VerifyLive(); err != nil {
		t.Fatalf("VerifyLive on live activation: %v", err)
	}
	if actRNE.Layout.ScaleRowStride != cols/32 {
		t.Fatalf("ScaleRowStride=%d, want %d", actRNE.Layout.ScaleRowStride, cols/32)
	}

	layoutRTZ := DefaultMXFP8ActivationLayout(rows, cols, QuantRoundTowardZero)
	layoutRTZ.InputRowStride = inputStride
	actRTZ, err := QuantizeActivationOwned(srcBF16, layoutRTZ)
	if err != nil {
		t.Fatalf("QuantizeActivationOwned(MXFP8, RTZ): %v", err)
	}
	defer func() { _ = actRTZ.Close() }()

	differCount := 0
	for i := range actRNE.Values {
		if actRNE.Values[i] != actRTZ.Values[i] {
			differCount++
		}
	}
	if differCount == 0 {
		t.Fatalf("expected QuantRoundNearestEven and QuantRoundTowardZero to differ on at least one element")
	}

	deqAll, err := actRNE.DequantizeAll()
	if err != nil {
		t.Fatalf("DequantizeAll: %v", err)
	}
	var maxErr float32
	for i, got := range deqAll {
		diff := float32(math.Abs(float64(got - contigF32[i])))
		if diff > maxErr {
			maxErr = diff
		}
	}
	if maxErr > 0.25 {
		t.Fatalf("MXFP8 block-32 dequantize maxErr=%.4f, want <= 0.25", maxErr)
	}

	// Verify Release() / Close() invalidates owned buffers and rejects use-after-release.
	if err := actRNE.Release(); err != nil {
		t.Fatalf("actRNE.Release(): %v", err)
	}
	if err := actRNE.VerifyLive(); err == nil {
		t.Fatal("expected VerifyLive() to fail after Release()")
	}
	if _, err := actRNE.DequantizeRow(0); err == nil {
		t.Fatal("expected DequantizeRow() to fail after Release()")
	}
	if _, err := actRNE.DequantizeAll(); err == nil {
		t.Fatal("expected DequantizeAll() to fail after Release()")
	}

	// 2. Per-token FP8 E4M3 quantization
	layoutTok := DefaultFP8PerTokenActivationLayout(rows, cols, QuantRoundNearestEven)
	layoutTok.InputRowStride = inputStride
	actPerTok, err := QuantizeActivationOwned(srcBF16, layoutTok)
	if err != nil {
		t.Fatalf("QuantizeActivationOwned(FP8PerToken): %v", err)
	}
	defer func() { _ = actPerTok.Release() }()
	if actPerTok.Layout.ScaleRowStride != 1 || len(actPerTok.ScalesF32) != rows {
		t.Fatalf("unexpected FP8PerToken scale layout: %+v len=%d", actPerTok.Layout, len(actPerTok.ScalesF32))
	}
	deqTok, err := actPerTok.DequantizeAll()
	if err != nil {
		t.Fatalf("actPerTok.DequantizeAll: %v", err)
	}
	var maxTokErr float32
	for i, got := range deqTok {
		diff := float32(math.Abs(float64(got - contigF32[i])))
		if diff > maxTokErr {
			maxTokErr = diff
		}
	}
	if maxTokErr > 0.25 {
		t.Fatalf("FP8PerToken dequantize maxErr=%.4f, want <= 0.25", maxTokErr)
	}
}

func TestGroupedSharedInputProjectionsAndSmallMGEMM(t *testing.T) {
	const (
		kDim  = 64
		qDim  = 32
		kvDim = 16
		inter = 48
	)

	wQBF16 := make([]uint16, qDim*kDim)
	wQF32 := make([]float32, qDim*kDim)
	wKBF16 := make([]uint16, kvDim*kDim)
	wVBF16 := make([]uint16, kvDim*kDim)
	for i := range wQBF16 {
		wQBF16[i] = EncodeBF16(float32(math.Sin(float64(i+1)*0.13) * 0.25))
		wQF32[i] = DecodeBF16(wQBF16[i])
	}
	for i := range wKBF16 {
		wKBF16[i] = EncodeBF16(float32(math.Cos(float64(i+2)*0.17) * 0.25))
		wVBF16[i] = EncodeBF16(float32(math.Sin(float64(i+5)*0.19) * 0.25))
	}

	wGateBF16 := make([]uint16, inter*kDim)
	wUpBF16 := make([]uint16, inter*kDim)
	wGateF32 := make([]float32, inter*kDim)
	wUpF32 := make([]float32, inter*kDim)
	for i := range wGateBF16 {
		wGateBF16[i] = EncodeBF16(float32(math.Sin(float64(i+1)*0.11) * 0.22))
		wUpBF16[i] = EncodeBF16(float32(math.Cos(float64(i+3)*0.15) * 0.22))
		wGateF32[i] = DecodeBF16(wGateBF16[i])
		wUpF32[i] = DecodeBF16(wUpBF16[i])
	}
	wGateQ, err := QuantizeActivationOwned(wGateBF16, DefaultMXFP8ActivationLayout(inter, kDim, QuantRoundNearestEven))
	if err != nil {
		t.Fatalf("QuantizeActivationOwned(wGate): %v", err)
	}
	defer func() { _ = wGateQ.Release() }()
	wUpQ, err := QuantizeActivationOwned(wUpBF16, DefaultMXFP8ActivationLayout(inter, kDim, QuantRoundNearestEven))
	if err != nil {
		t.Fatalf("QuantizeActivationOwned(wUp): %v", err)
	}
	defer func() { _ = wUpQ.Release() }()
	wQQ, err := QuantizeActivationOwned(wQBF16, DefaultMXFP8ActivationLayout(qDim, kDim, QuantRoundNearestEven))
	if err != nil {
		t.Fatalf("QuantizeActivationOwned(wQ): %v", err)
	}
	defer func() { _ = wQQ.Release() }()

	for _, batchM := range []int{1, 4, 8, 16} {
		xInBF16 := make([]uint16, batchM*kDim)
		for i := range xInBF16 {
			xInBF16[i] = EncodeBF16(float32(math.Sin(float64(i+1)*0.21) * 0.9))
		}
		xNormBF16 := make([]uint16, batchM*kDim)
		for m := 0; m < batchM; m++ {
			row := xInBF16[m*kDim : (m+1)*kDim]
			sumSq := ctaReduceSum128ForRow(row, nil, kDim)
			invRMS := float32(1.0 / math.Sqrt(float64(sumSq/float32(kDim)+1e-5)))
			for k := 0; k < kDim; k++ {
				xNormBF16[m*kDim+k] = EncodeBF16(DecodeBF16(row[k]) * invRMS)
			}
		}

		// 1. Grouped shared-input QKV vs separate small-M GEMMs.
		qGot, kGot, vGot, err := SimulateGroupedSharedQKVBF16(xInBF16, nil, wQBF16, wKBF16, wVBF16, batchM, qDim, kvDim, kDim, 1e-5)
		if err != nil {
			t.Fatalf("M=%d SimulateGroupedSharedQKVBF16: %v", batchM, err)
		}
		qRef, err := SimulateBatchedGEMMSmallMBF16(wQBF16, xNormBF16, batchM, qDim, kDim)
		if err != nil {
			t.Fatalf("M=%d SimulateBatchedGEMMSmallMBF16(Q): %v", batchM, err)
		}
		kRef, err := SimulateBatchedGEMMSmallMBF16(wKBF16, xNormBF16, batchM, kvDim, kDim)
		if err != nil {
			t.Fatalf("M=%d SimulateBatchedGEMMSmallMBF16(K): %v", batchM, err)
		}
		vRef, err := SimulateBatchedGEMMSmallMBF16(wVBF16, xNormBF16, batchM, kvDim, kDim)
		if err != nil {
			t.Fatalf("M=%d SimulateBatchedGEMMSmallMBF16(V): %v", batchM, err)
		}
		for i := range qGot {
			diff := float32(math.Abs(float64(DecodeBF16(qGot[i]) - DecodeBF16(qRef[i]))))
			if diff > 0.08 {
				t.Fatalf("M=%d Q mismatch at %d: diff=%g", batchM, i, diff)
			}
		}
		for i := range kGot {
			diffK := float32(math.Abs(float64(DecodeBF16(kGot[i]) - DecodeBF16(kRef[i]))))
			diffV := float32(math.Abs(float64(DecodeBF16(vGot[i]) - DecodeBF16(vRef[i]))))
			if diffK > 0.08 || diffV > 0.08 {
				t.Fatalf("M=%d KV mismatch at %d: diffK=%g diffV=%g", batchM, i, diffK, diffV)
			}
		}

		// 2. Grouped shared-input Gate+Up+SwiGLU (BF16 vs MXFP8 with owned quantized activation).
		bf16SwiGLU, err := SimulateGroupedSharedGateUpSwiGLUBF16(xInBF16, nil, wGateBF16, wUpBF16, batchM, inter, kDim, 1e-5)
		if err != nil {
			t.Fatalf("M=%d SimulateGroupedSharedGateUpSwiGLUBF16: %v", batchM, err)
		}
		actQ, err := QuantizeActivationOwned(xNormBF16, DefaultMXFP8ActivationLayout(batchM, kDim, QuantRoundNearestEven))
		if err != nil {
			t.Fatalf("M=%d QuantizeActivationOwned: %v", batchM, err)
		}
		mxfp8SwiGLU, err := SimulateGroupedSharedGateUpSwiGLUMXFP8(actQ, wGateQ.Values, wGateQ.ScalesE8M0, wUpQ.Values, wUpQ.ScalesE8M0, inter)
		if err != nil {
			t.Fatalf("M=%d SimulateGroupedSharedGateUpSwiGLUMXFP8: %v", batchM, err)
		}
		var maxDiff float32
		for i := range bf16SwiGLU {
			diff := float32(math.Abs(float64(DecodeBF16(bf16SwiGLU[i]) - DecodeBF16(mxfp8SwiGLU[i]))))
			if diff > maxDiff {
				maxDiff = diff
			}
		}
		if maxDiff > 0.55 {
			t.Fatalf("M=%d GateUpSwiGLU BF16 vs MXFP8 maxDiff=%.4f, want <= 0.55", batchM, maxDiff)
		}

		// 3. Small-M MXFP8 batched GEMM parity against BF16.
		qMXFP8, err := SimulateBatchedGEMMSmallMMXFP8(wQQ.Values, wQQ.ScalesE8M0, actQ, qDim)
		if err != nil {
			t.Fatalf("M=%d SimulateBatchedGEMMSmallMMXFP8: %v", batchM, err)
		}
		var maxGEMMDiff float32
		for i := range qRef {
			diff := float32(math.Abs(float64(DecodeBF16(qRef[i]) - DecodeBF16(qMXFP8[i]))))
			if diff > maxGEMMDiff {
				maxGEMMDiff = diff
			}
		}
		if maxGEMMDiff > 0.35 {
			t.Fatalf("M=%d SmallM GEMM BF16 vs MXFP8 maxDiff=%.4f, want <= 0.35", batchM, maxGEMMDiff)
		}
		if err := actQ.Release(); err != nil {
			t.Fatalf("M=%d actQ.Release: %v", batchM, err)
		}
	}
}

func TestGroupedMoECompactWorklistAndBalancedScheduling(t *testing.T) {
	const (
		numExperts = 8
		nDim       = 32
		kDim       = 64
		tileM      = 8
		tileN      = 16
		numSMs     = 16
	)
	// Skewed routing:
	// - Experts 1, 3, 5, 7 receive 0 tokens (inactive)
	// - Expert 0 is hot (22 tokens -> 3 M-tiles * 2 N-tiles = 6 work items)
	// - Expert 2 receives 7 tokens -> 1 M-tile * 2 N-tiles = 2 work items
	// - Expert 4 receives 2 tokens -> 1 M-tile * 2 N-tiles = 2 work items
	// - Expert 6 receives 1 token  -> 1 M-tile * 2 N-tiles = 2 work items
	expertCounts := []int{22, 0, 7, 0, 2, 0, 1, 0}

	wl, err := BuildCompactMoEWorklist(expertCounts, nDim, kDim, tileM, tileN, numSMs)
	if err != nil {
		t.Fatalf("BuildCompactMoEWorklist: %v", err)
	}
	if wl.ActiveExpertCount != 4 || wl.SkippedInactiveExperts != 4 {
		t.Fatalf("ActiveExpertCount=%d SkippedInactiveExperts=%d, want 4 and 4", wl.ActiveExpertCount, wl.SkippedInactiveExperts)
	}
	if wl.MaxExpertTokens != 22 || wl.TotalRoutedTokens != 32 {
		t.Fatalf("MaxExpertTokens=%d TotalRoutedTokens=%d, want 22 and 32", wl.MaxExpertTokens, wl.TotalRoutedTokens)
	}
	if wl.NumWorkItems != 12 {
		t.Fatalf("NumWorkItems=%d, want 12", wl.NumWorkItems)
	}

	totalTok := wl.TotalRoutedTokens
	tokensBF16 := make([]uint16, totalTok*kDim)
	routingWeights := make([]float32, totalTok)
	for i := range tokensBF16 {
		tokensBF16[i] = EncodeBF16(float32(math.Sin(float64(i+1)*0.17) * 0.8))
	}
	for i := range routingWeights {
		routingWeights[i] = 0.5 + 0.25*float32(i%3)
	}

	expertWeightsBF16 := make([]uint16, numExperts*nDim*kDim)
	for i := range expertWeightsBF16 {
		expertWeightsBF16[i] = EncodeBF16(float32(math.Cos(float64(i+1)*0.13) * 0.2))
	}

	gotBF16, err := SimulateGroupedMoEBalancedBF16(tokensBF16, expertWeightsBF16, routingWeights, wl)
	if err != nil {
		t.Fatalf("SimulateGroupedMoEBalancedBF16: %v", err)
	}
	sched, err := BuildGroupedMoESchedule(expertCounts, nDim, kDim, tileM, tileN, numSMs)
	if err != nil {
		t.Fatalf("BuildGroupedMoESchedule: %v", err)
	}
	refBF16, err := SimulateGroupedMoEGEMM(tokensBF16, expertWeightsBF16, routingWeights, sched, numExperts, nDim, kDim)
	if err != nil {
		t.Fatalf("SimulateGroupedMoEGEMM: %v", err)
	}
	for i := range gotBF16 {
		if gotBF16[i] != refBF16[i] {
			t.Fatalf("Balanced MoE BF16 mismatch at %d: got 0x%04x want 0x%04x", i, gotBF16[i], refBF16[i])
		}
	}

	actQ, err := QuantizeActivationOwned(tokensBF16, DefaultMXFP8ActivationLayout(totalTok, kDim, QuantRoundNearestEven))
	if err != nil {
		t.Fatalf("QuantizeActivationOwned: %v", err)
	}
	defer func() { _ = actQ.Release() }()
	expWQ, err := QuantizeActivationOwned(expertWeightsBF16, DefaultMXFP8ActivationLayout(numExperts*nDim, kDim, QuantRoundNearestEven))
	if err != nil {
		t.Fatalf("QuantizeActivationOwned(expertWeights): %v", err)
	}
	defer func() { _ = expWQ.Release() }()
	gotMXFP8, err := SimulateGroupedMoEBalancedMXFP8(actQ, expWQ.Values, expWQ.ScalesE8M0, routingWeights, wl)
	if err != nil {
		t.Fatalf("SimulateGroupedMoEBalancedMXFP8: %v", err)
	}
	var maxMoEDiff float32
	for i := range gotMXFP8 {
		diff := float32(math.Abs(float64(DecodeBF16(gotMXFP8[i]) - DecodeBF16(refBF16[i]))))
		if diff > maxMoEDiff {
			maxMoEDiff = diff
		}
	}
	if maxMoEDiff > 0.12 {
		t.Fatalf("Balanced MoE MXFP8 vs BF16 maxDiff=%.4f, want <= 0.12", maxMoEDiff)
	}
}

func TestProjectionArgmaxAndTopKEpilogues(t *testing.T) {
	const (
		batchM    = 4
		hiddenDim = 32
		vocabSize = 96
		topK      = 5
	)
	xInBF16 := make([]uint16, batchM*hiddenDim)
	for i := range xInBF16 {
		xInBF16[i] = EncodeBF16(float32(math.Sin(float64(i+1)*0.29) * 0.9))
	}
	wVocabBF16 := make([]uint16, vocabSize*hiddenDim)
	for i := range wVocabBF16 {
		wVocabBF16[i] = EncodeBF16(float32(math.Cos(float64(i+3)*0.19) * 0.3))
	}
	// Force an exact tie on token row 0 between vocabulary IDs 11 and 47 (both made maximal)
	// to verify deterministic lowest-token-ID tie-breaking.
	for k := 0; k < hiddenDim; k++ {
		sign := float32(1.0)
		if DecodeBF16(xInBF16[k]) < 0 {
			sign = -1.0
		}
		v := EncodeBF16(sign * 2.0)
		wVocabBF16[11*hiddenDim+k] = v
		wVocabBF16[47*hiddenDim+k] = v
	}

	argmaxIDs, argmaxVals, err := SimulateProjArgmaxEpilogueBF16(wVocabBF16, xInBF16, batchM, vocabSize, hiddenDim)
	if err != nil {
		t.Fatalf("SimulateProjArgmaxEpilogueBF16: %v", err)
	}
	if argmaxIDs[0] != 11 {
		t.Fatalf("row 0 tie-break BestTokenID=%d, want 11 (lowest ID)", argmaxIDs[0])
	}

	topKIDs, topKVals, err := SimulateProjTopKEpilogueBF16(wVocabBF16, xInBF16, batchM, vocabSize, hiddenDim, topK)
	if err != nil {
		t.Fatalf("SimulateProjTopKEpilogueBF16: %v", err)
	}
	if topKIDs[0] != 11 || topKIDs[1] != 47 {
		t.Fatalf("row 0 top-2 IDs=[%d, %d], want [11, 47]", topKIDs[0], topKIDs[1])
	}

	for m := 0; m < batchM; m++ {
		if topKIDs[m*topK] != argmaxIDs[m] {
			t.Fatalf("row %d top-1 ID=%d != argmax ID=%d", m, topKIDs[m*topK], argmaxIDs[m])
		}
		if math.Abs(float64(topKVals[m*topK]-argmaxVals[m])) > 1e-6 {
			t.Fatalf("row %d top-1 value=%g, want %g", m, topKVals[m*topK], argmaxVals[m])
		}
	}
}

func TestStrictNativeCLIFailureAndQualificationLabels(t *testing.T) {
	// Ensure GPU_LOCK_HELD is unset so native requests must fail clearly and never silently simulate.
	t.Setenv("GPU_LOCK_HELD", "")

	for _, cmdArgs := range [][]string{
		{"compile", "-native", "-arch", "sm_103a"},
		{"bench", "-native", "-synthetic", "-device", "NVIDIA H200"},
		{"stat", "-native", "-synthetic", "-device", "NVIDIA H200"},
		{"search", "-native"},
	} {
		var stdout, stderr bytes.Buffer
		code := run(cmdArgs, &stdout, &stderr)
		if code == 0 {
			t.Fatalf("mk %v succeeded without GPU_LOCK_HELD; must fail loudly instead of silently simulating", cmdArgs)
		}
		if !strings.Contains(stderr.String(), "GPU_LOCK_HELD") {
			t.Fatalf("mk %v error=%q missing GPU_LOCK_HELD explanation", cmdArgs, stderr.String())
		}
	}

	// Verify explicit `-sim` mode produces unmistakable `host_simulated` qualification labels.
	var ptxOut, ptxErr bytes.Buffer
	if code := run([]string{"compile", "-sim", "-arch", "sm_103a", "-emit", "ptx"}, &ptxOut, &ptxErr); code != 0 {
		t.Fatalf("mk compile -sim -emit ptx exit=%d stderr=%s", code, ptxErr.String())
	}
	if !strings.Contains(ptxOut.String(), "Qualification: host_simulated") {
		t.Fatalf("mk compile -sim -emit ptx output missing host_simulated qualification header:\n%s", ptxOut.String())
	}

	var benchOut, benchErr bytes.Buffer
	if code := run([]string{"bench", "-sim", "-synthetic", "-device", "NVIDIA H200", "-batches", "1,4"}, &benchOut, &benchErr); code != 0 {
		t.Fatalf("mk bench -sim -synthetic exit=%d stderr=%s", code, benchErr.String())
	}
	scanner := bufio.NewScanner(bytes.NewReader(benchOut.Bytes()))
	seen := 0
	for scanner.Scan() {
		var rec BenchResultRecord
		if err := json.Unmarshal(scanner.Bytes(), &rec); err != nil {
			t.Fatalf("unmarshal BenchResultRecord: %v", err)
		}
		if rec.Qualification != "host_simulated" {
			t.Fatalf("rec %s Qualification=%q, want \"host_simulated\"", rec.CandidateID, rec.Qualification)
		}
		seen++
	}
	if seen == 0 {
		t.Fatal("mk bench -sim -synthetic emitted 0 records")
	}
}
