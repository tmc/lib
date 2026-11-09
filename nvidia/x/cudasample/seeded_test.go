// SPDX-License-Identifier: Apache-2.0

package cudasample_test

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudasample"
)

func TestPhilox4x32_10(t *testing.T) {
	// Independent reference vector for Philox-4x32-10 with zero key and zero counter
	// (Salmon et al. SC11, "Parallel Random Numbers: As Easy as 1, 2, 3").
	gotZero := cudasample.Philox4x32_10(0, 0, 0)
	wantZero := [4]uint32{0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8}
	if gotZero != wantZero {
		t.Fatalf("Philox4x32_10(0, 0, 0) = %#x, want %#x", gotZero, wantZero)
	}

	// Verify determinism and sensitivity to each of (seed, offset, subseq) across >= 1024 cases.
	const numCases = 1024
	seen := make(map[[4]uint32]int, numCases)
	for i := 0; i < numCases; i++ {
		seed := uint64(0x123456789abcdef0) + uint64(i*7)
		offset := uint64(i * 13)
		subseq := uint64(i / 4)
		a := cudasample.Philox4x32_10(seed, offset, subseq)
		b := cudasample.Philox4x32_10(seed, offset, subseq)
		if a != b {
			t.Fatalf("case %d: non-deterministic Philox4x32_10 output %v != %v", i, a, b)
		}
		if prev, dup := seen[a]; dup {
			t.Fatalf("case %d collided with case %d: %#x", i, prev, a)
		}
		seen[a] = i

		if diffSeed := cudasample.Philox4x32_10(seed+1, offset, subseq); diffSeed == a {
			t.Fatalf("case %d: changing seed did not change Philox output", i)
		}
		if diffOffset := cudasample.Philox4x32_10(seed, offset+1, subseq); diffOffset == a {
			t.Fatalf("case %d: changing offset did not change Philox output", i)
		}
		if diffSubseq := cudasample.Philox4x32_10(seed, offset, subseq+1); diffSubseq == a {
			t.Fatalf("case %d: changing subseq did not change Philox output", i)
		}
	}
	if len(seen) < 1000 {
		t.Fatalf("compared %d cases, want >= 1000", len(seen))
	}
}

func TestPhiloxUniformFloat32(t *testing.T) {
	const N = 2048
	var sum float64
	for i := 0; i < N; i++ {
		u := cudasample.PhiloxUniformFloat32(42, uint64(i/16), i%16)
		if !(u > 0 && u < 1) {
			t.Fatalf("draw %d: u = %v out of open interval (0, 1)", i, u)
		}
		uAgain := cudasample.PhiloxUniformFloat32(42, uint64(i/16), i%16)
		if math.Float32bits(u) != math.Float32bits(uAgain) {
			t.Fatalf("draw %d: non-deterministic uniform %v != %v", i, u, uAgain)
		}
		sum += float64(u)
	}
	mean := sum / N
	if math.Abs(mean-0.5) > 0.03 {
		t.Fatalf("mean over %d Philox uniforms = %v, want ~0.5", N, mean)
	}
}

func TestSampleBatchSeededInvariance(t *testing.T) {
	const numSeqs = 16
	const vocabSize = 64

	batchLogits := make([][]float32, numSeqs)
	batchParams := make([]cudasample.SequenceSampleParams, numSeqs)
	soloTokens := make([]int32, numSeqs)

	for b := 0; b < numSeqs; b++ {
		row := make([]float32, vocabSize)
		for v := 0; v < vocabSize; v++ {
			u := cudasample.PhiloxUniformFloat32(uint64(1000+b), uint64(v), v)
			row[v] = (u - 0.5) * 6.0
		}
		batchLogits[b] = row
		batchParams[b] = cudasample.SequenceSampleParams{
			SeqSeed:     uint64(5000 + b*17),
			StepOffset:  uint64(b * 3),
			Temperature: 0.85,
			TopK:        16,
			TopP:        0.9,
			MinP:        0.05,
		}
		tok, _, err := cudasample.SampleSeededCPU(row, batchParams[b])
		if err != nil {
			t.Fatalf("solo SampleSeededCPU[%d]: %v", b, err)
		}
		soloTokens[b] = tok
	}

	// Full batch in forward order.
	gotBatch, err := cudasample.SampleBatchSeededCPU(batchLogits, batchParams)
	if err != nil {
		t.Fatalf("SampleBatchSeededCPU: %v", err)
	}
	for b := 0; b < numSeqs; b++ {
		if gotBatch[b] != soloTokens[b] {
			t.Fatalf("row %d: batched token %d != solo token %d", b, gotBatch[b], soloTokens[b])
		}
	}

	// Reversed permutation and arbitrary subsets.
	revLogits := make([][]float32, numSeqs)
	revParams := make([]cudasample.SequenceSampleParams, numSeqs)
	for b := 0; b < numSeqs; b++ {
		revLogits[b] = batchLogits[numSeqs-1-b]
		revParams[b] = batchParams[numSeqs-1-b]
	}
	gotRev, err := cudasample.SampleBatchSeededCPU(revLogits, revParams)
	if err != nil {
		t.Fatalf("SampleBatchSeededCPU(reversed): %v", err)
	}
	for b := 0; b < numSeqs; b++ {
		want := soloTokens[numSeqs-1-b]
		if gotRev[b] != want {
			t.Fatalf("reversed row %d: got %d, want %d", b, gotRev[b], want)
		}
	}

	// Subset of [3, 0, 11, 7].
	subIndices := []int{3, 0, 11, 7}
	subLogits := make([][]float32, len(subIndices))
	subParams := make([]cudasample.SequenceSampleParams, len(subIndices))
	for i, idx := range subIndices {
		subLogits[i] = batchLogits[idx]
		subParams[i] = batchParams[idx]
	}
	gotSub, err := cudasample.SampleBatchSeededCPU(subLogits, subParams)
	if err != nil {
		t.Fatalf("SampleBatchSeededCPU(subset): %v", err)
	}
	for i, idx := range subIndices {
		if gotSub[i] != soloTokens[idx] {
			t.Fatalf("subset[%d] (seq %d): got %d, want %d", i, idx, gotSub[i], soloTokens[idx])
		}
	}
}

func TestVerifySpeculativeSeededCPU(t *testing.T) {
	// Step 0: targetProbs[0][1] = 0.8 >= draftProbs[0][1] = 0.5 -> always accepted (ratio >= 1).
	// Step 1: targetProbs[1][2] = 0.0 < draftProbs[1][2] = 0.9 -> always rejected (ratio == 0).
	// Residual at step 1: max(0, [0.0, 0.3, 0.0, 0.7] - [0.0, 0.3, 0.9, 0.0]) = [0.0, 0.0, 0.0, 0.7] -> bonus token must be 3!
	// Step 2: never reached because step 1 was rejected.
	targetProbs := [][]float32{
		{0.1, 0.8, 0.05, 0.05},
		{0.0, 0.3, 0.0, 0.7},
		{0.25, 0.25, 0.25, 0.25},
		{1.0, 0.0, 0.0, 0.0},
	}
	draftProbs := [][]float32{
		{0.2, 0.5, 0.2, 0.1},
		{0.0, 0.3, 0.7, 0.0},
		{0.25, 0.25, 0.25, 0.25},
	}
	draftTokens := []int32{1, 2, 0}

	accepted, bonus, err := cudasample.VerifySpeculativeSeededCPU(targetProbs, draftProbs, draftTokens, 42, 100)
	if err != nil {
		t.Fatalf("VerifySpeculativeSeededCPU: %v", err)
	}
	if len(accepted) != 1 || accepted[0] != 1 {
		t.Fatalf("acceptedTokens = %v, want [1]", accepted)
	}
	if bonus != 3 {
		t.Fatalf("bonusToken = %d, want 3 (only positive residual entry)", bonus)
	}

	// All-accepted case: p_target >= p_draft at every draft step, bonus sampled from targetProbs[3].
	draftTokensAllPass := []int32{1, 1, 0}
	acceptedAll, bonusAll, err := cudasample.VerifySpeculativeSeededCPU(targetProbs, draftProbs, draftTokensAllPass, 42, 100)
	if err != nil {
		t.Fatalf("VerifySpeculativeSeededCPU(all pass): %v", err)
	}
	if len(acceptedAll) != 3 || acceptedAll[0] != 1 || acceptedAll[1] != 1 || acceptedAll[2] != 0 {
		t.Fatalf("acceptedAll = %v, want [1 1 0]", acceptedAll)
	}
	if bonusAll != 0 {
		t.Fatalf("bonusAll = %d, want 0", bonusAll)
	}
}
