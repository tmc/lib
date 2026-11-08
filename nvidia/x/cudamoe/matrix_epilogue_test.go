// SPDX-License-Identifier: Apache-2.0

package cudamoe_test

import (
	"math"
	"sort"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudamoe"
)

func TestCompactWorklist(t *testing.T) {
	expertCounts := []int{8, 64, 128, 256}
	const (
		tokens     = 32
		topK       = 4
		tileTokens = 16
	)

	for _, numExperts := range expertCounts {
		routes := make([]int32, tokens*topK)
		hotExpert := int32(numExperts / 3)
		secondaryExpert := int32((numExperts * 2) / 3)
		// Route 2 tokens * 4 slots + 28 tokens * 2 slots = 64 routes to hotExpert (> 60 tokens).
		for tok := 0; tok < tokens; tok++ {
			for slot := 0; slot < topK; slot++ {
				idx := tok*topK + slot
				switch {
				case slot < 2:
					routes[idx] = hotExpert
				case tok < 4 && slot == 2:
					routes[idx] = hotExpert
				case slot == 2:
					routes[idx] = secondaryExpert
				default:
					// Sparse deterministic spread leaving at least half of experts at 0 tokens.
					routes[idx] = int32((tok * 2) % (numExperts / 2))
				}
			}
		}

		wl, err := cudamoe.BuildCompactWorklist(routes, tokens, topK, numExperts, tileTokens)
		if err != nil {
			t.Fatalf("numExperts=%d: BuildCompactWorklist failed: %v", numExperts, err)
		}

		if wl.NumExperts != numExperts || wl.TopK != topK || wl.TotalRoutes != tokens*topK {
			t.Fatalf("numExperts=%d: unexpected header fields: %+v", numExperts, wl)
		}
		if len(wl.ExpertOffsets) != numExperts+1 {
			t.Fatalf("numExperts=%d: len(ExpertOffsets)=%d, want %d", numExperts, len(wl.ExpertOffsets), numExperts+1)
		}

		// Independent scalar reference for counts and ordered (token, slot) pairs per expert.
		wantCounts := make([]int, numExperts)
		type pair struct {
			tok  int32
			slot int32
		}
		wantByExpert := make([][]pair, numExperts)
		for tok := 0; tok < tokens; tok++ {
			for slot := 0; slot < topK; slot++ {
				e := int(routes[tok*topK+slot])
				wantCounts[e]++
				wantByExpert[e] = append(wantByExpert[e], pair{tok: int32(tok), slot: int32(slot)})
			}
		}

		wantActive := make([]int32, 0, numExperts)
		wantMaxLoad := 0
		for e, c := range wantCounts {
			if c > 0 {
				wantActive = append(wantActive, int32(e))
				if c > wantMaxLoad {
					wantMaxLoad = c
				}
			}
		}
		if wantCounts[hotExpert] < 60 {
			t.Fatalf("numExperts=%d: test setup expected hotExpert load >= 60, got %d", numExperts, wantCounts[hotExpert])
		}
		if len(wantActive) >= numExperts {
			t.Fatalf("numExperts=%d: expected inactive experts in skewed distribution, got %d active", numExperts, len(wantActive))
		}
		if wl.MaxExpertLoad != wantMaxLoad {
			t.Fatalf("numExperts=%d: MaxExpertLoad=%d, want %d", numExperts, wl.MaxExpertLoad, wantMaxLoad)
		}
		if len(wl.ActiveExperts) != len(wantActive) {
			t.Fatalf("numExperts=%d: len(ActiveExperts)=%d, want %d", numExperts, len(wl.ActiveExperts), len(wantActive))
		}
		for i, gotE := range wl.ActiveExperts {
			if gotE != wantActive[i] {
				t.Fatalf("numExperts=%d: ActiveExperts[%d]=%d, want %d", numExperts, i, gotE, wantActive[i])
			}
		}

		// Verify prefix sums and sorted token/slot order per expert.
		for e := 0; e < numExperts; e++ {
			start := int(wl.ExpertOffsets[e])
			end := int(wl.ExpertOffsets[e+1])
			if end-start != wantCounts[e] {
				t.Fatalf("numExperts=%d expert=%d: offset span=%d, want %d", numExperts, e, end-start, wantCounts[e])
			}
			for j := 0; j < wantCounts[e]; j++ {
				gotTok := wl.SortedTokenIdx[start+j]
				gotSlot := wl.SortedSlotIdx[start+j]
				want := wantByExpert[e][j]
				if gotTok != want.tok || gotSlot != want.slot {
					t.Fatalf("numExperts=%d expert=%d pos=%d: got (tok=%d, slot=%d), want (tok=%d, slot=%d)",
						numExperts, e, j, gotTok, gotSlot, want.tok, want.slot)
				}
			}
		}

		// Verify balanced tile assignments cover all active experts and split hot experts evenly.
		tileSums := make(map[int32]int)
		tileMin := make(map[int32]int)
		tileMax := make(map[int32]int)
		expectedNextOffset := make(map[int32]int32)
		for _, e := range wantActive {
			expectedNextOffset[e] = wl.ExpertOffsets[e]
			tileMin[e] = math.MaxInt
		}
		for _, tile := range wl.TileAssignments {
			if wantCounts[tile.ExpertID] == 0 {
				t.Fatalf("numExperts=%d: zero-token expert %d present in TileAssignments", numExperts, tile.ExpertID)
			}
			if tile.TokenCount < 1 || int(tile.TokenCount) > tileTokens {
				t.Fatalf("numExperts=%d expert=%d: TokenCount=%d outside [1, %d]", numExperts, tile.ExpertID, tile.TokenCount, tileTokens)
			}
			if tile.StartOffset != expectedNextOffset[tile.ExpertID] {
				t.Fatalf("numExperts=%d expert=%d: tile StartOffset=%d, want %d", numExperts, tile.ExpertID, tile.StartOffset, expectedNextOffset[tile.ExpertID])
			}
			expectedNextOffset[tile.ExpertID] += tile.TokenCount
			c := int(tile.TokenCount)
			tileSums[tile.ExpertID] += c
			if c < tileMin[tile.ExpertID] {
				tileMin[tile.ExpertID] = c
			}
			if c > tileMax[tile.ExpertID] {
				tileMax[tile.ExpertID] = c
			}
		}
		for _, e := range wantActive {
			if tileSums[e] != wantCounts[e] {
				t.Fatalf("numExperts=%d expert=%d: tile token sum=%d, want %d", numExperts, e, tileSums[e], wantCounts[e])
			}
			if tileMax[e]-tileMin[e] > 1 {
				t.Fatalf("numExperts=%d expert=%d: unbalanced tiles max=%d min=%d", numExperts, e, tileMax[e], tileMin[e])
			}
		}
	}

	// Validation error cases.
	if _, err := cudamoe.BuildCompactWorklist([]int32{0}, 1, 1, 0, 8); err == nil {
		t.Fatal("expected error for numExperts=0")
	}
	if _, err := cudamoe.BuildCompactWorklist([]int32{0}, 1, 1, cudamoe.MaxSupportedExperts+1, 8); err == nil {
		t.Fatal("expected error for numExperts > MaxSupportedExperts")
	}
	if _, err := cudamoe.BuildCompactWorklist([]int32{0, 1}, 1, 2, 1, 8); err == nil {
		t.Fatal("expected error for topK > numExperts")
	}
	if _, err := cudamoe.BuildCompactWorklist([]int32{4}, 1, 1, 4, 8); err == nil {
		t.Fatal("expected error for out-of-range route ID")
	}
	if _, err := cudamoe.BuildCompactWorklist([]int32{-1}, 1, 1, 4, 8); err == nil {
		t.Fatal("expected error for negative route ID")
	}
	if _, err := cudamoe.BuildCompactWorklist([]int32{0}, 2, 1, 4, 8); err == nil {
		t.Fatal("expected error for routeIDs length mismatch")
	}
}

func scalarRefMatMulBF16(xBF16, wBF16 []uint16, m, n, k int) []float32 {
	out := make([]float32, m*n)
	for r := 0; r < m; r++ {
		for c := 0; c < n; c++ {
			var acc float64
			for p := 0; p < k; p++ {
				xv := float64(cudamoe.DecodeBF16(xBF16[r*k+p]))
				wv := float64(cudamoe.DecodeBF16(wBF16[c*k+p]))
				acc += xv * wv
			}
			out[r*n+c] = float32(acc)
		}
	}
	return out
}

func TestSharedInputMultiProj(t *testing.T) {
	// Include non-multiple-of-8 and non-multiple-of-16 tail dimensions (m=3, outDims={19, 7, 33}, k=29).
	const (
		m = 3
		k = 29
	)
	outDims := []int{19, 7, 33}

	xBF16 := make([]uint16, m*k)
	for i := range xBF16 {
		val := float32((i%11)-5) * 0.25
		xBF16[i] = cudamoe.EncodeBF16(val)
	}

	weightsBF16 := make([][]uint16, len(outDims))
	for p, n := range outDims {
		w := make([]uint16, n*k)
		for i := range w {
			val := float32(((i+p*3)%9)-4) * 0.125
			w[i] = cudamoe.EncodeBF16(val)
		}
		weightsBF16[p] = w
	}

	got, err := cudamoe.SharedInputMultiProjBF16(xBF16, weightsBF16, outDims, m, k)
	if err != nil {
		t.Fatalf("SharedInputMultiProjBF16 failed: %v", err)
	}
	if len(got) != len(outDims) {
		t.Fatalf("len(got)=%d, want %d", len(got), len(outDims))
	}

	for p, n := range outDims {
		want := scalarRefMatMulBF16(xBF16, weightsBF16[p], m, n, k)
		if len(got[p]) != len(want) {
			t.Fatalf("proj %d: len=%d, want %d", p, len(got[p]), len(want))
		}
		for i := range want {
			diff := float32(math.Abs(float64(got[p][i] - want[i])))
			if diff > 1e-5 {
				t.Fatalf("proj %d index %d: got %v, want %v (diff=%v)", p, i, got[p][i], want[i], diff)
			}
		}
	}

	// Mutant check: zeroing the K-tail (indices 24..28) must change the output and be caught.
	xTailZero := append([]uint16(nil), xBF16...)
	for r := 0; r < m; r++ {
		for col := 24; col < k; col++ {
			xTailZero[r*k+col] = cudamoe.EncodeBF16(0)
		}
	}
	mutOut, err := cudamoe.SharedInputMultiProjBF16(xTailZero, weightsBF16, outDims, m, k)
	if err != nil {
		t.Fatalf("SharedInputMultiProjBF16 mutant run failed: %v", err)
	}
	tailDiffFound := false
	for i := range got[0] {
		if got[0][i] != mutOut[0][i] {
			tailDiffFound = true
			break
		}
	}
	if !tailDiffFound {
		t.Fatal("expected K-tail mutation to alter projection output")
	}

	// Error handling checks.
	if _, err := cudamoe.SharedInputMultiProjBF16(xBF16, nil, nil, m, k); err == nil {
		t.Fatal("expected error on empty projections")
	}
	badX := append([]uint16(nil), xBF16...)
	badX[0] = 0x7fc0 // NaN
	if _, err := cudamoe.SharedInputMultiProjBF16(badX, weightsBF16, outDims, m, k); err == nil {
		t.Fatal("expected error on NaN BF16 input")
	}
}

func TestSmallMMatMul(t *testing.T) {
	cases := []struct {
		name    string
		m, n, k int
	}{
		{name: "single_row_tail", m: 1, n: 5, k: 11},
		{name: "tail_m3_n19_k29", m: 3, n: 19, k: 29},
		{name: "aligned_m16_n32_k32", m: 16, n: 32, k: 32},
		{name: "max_small_m64", m: 64, n: 17, k: 23},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			x := make([]uint16, tc.m*tc.k)
			w := make([]uint16, tc.n*tc.k)
			for i := range x {
				x[i] = cudamoe.EncodeBF16(float32((i%7)-3) * 0.5)
			}
			for i := range w {
				w[i] = cudamoe.EncodeBF16(float32((i%5)-2) * 0.25)
			}

			got, err := cudamoe.SmallMMatMulBF16(x, w, tc.m, tc.n, tc.k)
			if err != nil {
				t.Fatalf("SmallMMatMulBF16 failed: %v", err)
			}
			gotRepeat, err := cudamoe.SmallMMatMulBF16(x, w, tc.m, tc.n, tc.k)
			if err != nil {
				t.Fatalf("SmallMMatMulBF16 repeat failed: %v", err)
			}
			want := scalarRefMatMulBF16(x, w, tc.m, tc.n, tc.k)

			for i := range want {
				if got[i] != gotRepeat[i] {
					t.Fatalf("non-deterministic result at %d: %v vs %v", i, got[i], gotRepeat[i])
				}
				diff := float32(math.Abs(float64(got[i] - want[i])))
				if diff > 1e-5 {
					t.Fatalf("index %d: got %v, want %v (diff=%v)", i, got[i], want[i], diff)
				}
			}
		})
	}

	// Out-of-bounds M rejected.
	if _, err := cudamoe.SmallMMatMulBF16([]uint16{0}, []uint16{0}, 0, 1, 1); err == nil {
		t.Fatal("expected error for m=0")
	}
	if _, err := cudamoe.SmallMMatMulBF16(make([]uint16, 65), []uint16{0}, cudamoe.MaxSmallM+1, 1, 1); err == nil {
		t.Fatal("expected error for m > MaxSmallM")
	}
}

func TestProjEpilogue(t *testing.T) {
	// Test non-multiple-of-16 tail dimensions (m=3, vocabSize=19, k=29) against dense oracle.
	const (
		m         = 3
		vocabSize = 19
		k         = 29
		topK      = 5
	)

	xBF16 := make([]uint16, m*k)
	for i := range xBF16 {
		xBF16[i] = cudamoe.EncodeBF16(float32((i%9)-4) * 0.25)
	}
	wVocabBF16 := make([]uint16, vocabSize*k)
	for v := 0; v < vocabSize; v++ {
		for col := 0; col < k; col++ {
			wVocabBF16[v*k+col] = cudamoe.EncodeBF16(float32(((v*5+col)%11)-5) * 0.125)
		}
	}
	// Plant an exact tie on vocab entries 4 and 11 by giving them identical weight rows
	// and making them the maximum across all rows.
	for col := 0; col < k; col++ {
		xSign := float32(1.0)
		if cudamoe.DecodeBF16(xBF16[col]) < 0 {
			xSign = -1.0
		}
		wVocabBF16[4*k+col] = cudamoe.EncodeBF16(2.0 * xSign)
		wVocabBF16[11*k+col] = cudamoe.EncodeBF16(2.0 * xSign)
	}

	denseRef := scalarRefMatMulBF16(xBF16, wVocabBF16, m, vocabSize, k)
	gotArgmaxIDs, gotArgmaxVals, err := cudamoe.ProjArgmaxEpilogueBF16(xBF16, wVocabBF16, m, vocabSize, k)
	if err != nil {
		t.Fatalf("ProjArgmaxEpilogueBF16 failed: %v", err)
	}
	gotTopK, err := cudamoe.ProjTopKEpilogueBF16(xBF16, wVocabBF16, m, vocabSize, k, topK)
	if err != nil {
		t.Fatalf("ProjTopKEpilogueBF16 failed: %v", err)
	}

	for r := 0; r < m; r++ {
		type cand struct {
			id  int32
			val float32
		}
		rowCands := make([]cand, vocabSize)
		for v := 0; v < vocabSize; v++ {
			rowCands[v] = cand{id: int32(v), val: denseRef[r*vocabSize+v]}
		}
		sort.Slice(rowCands, func(i, j int) bool {
			if rowCands[i].val != rowCands[j].val {
				return rowCands[i].val > rowCands[j].val
			}
			return rowCands[i].id < rowCands[j].id
		})

		if gotArgmaxIDs[r] != rowCands[0].id {
			t.Fatalf("row %d argmax ID=%d, want %d", r, gotArgmaxIDs[r], rowCands[0].id)
		}
		if math.Abs(float64(gotArgmaxVals[r]-rowCands[0].val)) > 1e-5 {
			t.Fatalf("row %d argmax val=%v, want %v", r, gotArgmaxVals[r], rowCands[0].val)
		}

		for j := 0; j < topK; j++ {
			if gotTopK[r].TokenIDs[j] != rowCands[j].id {
				t.Fatalf("row %d topK[%d] ID=%d, want %d", r, j, gotTopK[r].TokenIDs[j], rowCands[j].id)
			}
			if math.Abs(float64(gotTopK[r].Values[j]-rowCands[j].val)) > 1e-5 {
				t.Fatalf("row %d topK[%d] val=%v, want %v", r, j, gotTopK[r].Values[j], rowCands[j].val)
			}
		}
	}

	// Row 0 specifically has an exact tie between vocab ID 4 and vocab ID 11 at the top;
	// lowest-ID tie-breaking requires ID 4 first and ID 11 second.
	if gotArgmaxIDs[0] != 4 {
		t.Fatalf("row 0 tie-break argmax ID=%d, want lowest ID 4", gotArgmaxIDs[0])
	}
	if gotTopK[0].TokenIDs[0] != 4 || gotTopK[0].TokenIDs[1] != 11 {
		t.Fatalf("row 0 tie-break top-2 IDs=%v, want [4 11]", gotTopK[0].TokenIDs[:2])
	}
}

func TestProjSpecVerifyEpilogueBF16(t *testing.T) {
	const (
		draftK    = 4
		m         = draftK + 1
		vocabSize = 17
		kCols     = 21
	)

	xBF16 := make([]uint16, m*kCols)
	for i := range xBF16 {
		xBF16[i] = cudamoe.EncodeBF16(float32((i%9)-4) * 0.25)
	}
	wVocabBF16 := make([]uint16, vocabSize*kCols)
	for v := 0; v < vocabSize; v++ {
		for col := 0; col < kCols; col++ {
			wVocabBF16[v*kCols+col] = cudamoe.EncodeBF16(float32(((v*7+col)%11)-5) * 0.125)
		}
	}

	wantTargets, _, err := cudamoe.ProjArgmaxEpilogueBF16(xBF16, wVocabBF16, m, vocabSize, kCols)
	if err != nil {
		t.Fatalf("ProjArgmaxEpilogueBF16 failed: %v", err)
	}

	// 1. All draft tokens accepted.
	allMatch := append([]int32(nil), wantTargets[:draftK]...)
	acc, bonus, gotTargets, err := cudamoe.ProjSpecVerifyEpilogueBF16(xBF16, wVocabBF16, allMatch, vocabSize, kCols)
	if err != nil {
		t.Fatalf("ProjSpecVerifyEpilogueBF16(allMatch) failed: %v", err)
	}
	if acc != draftK || bonus != wantTargets[draftK] {
		t.Fatalf("allMatch: got accepted=%d bonus=%d, want accepted=%d bonus=%d", acc, bonus, draftK, wantTargets[draftK])
	}
	for r := range wantTargets {
		if gotTargets[r] != wantTargets[r] {
			t.Fatalf("allMatch: targetTokens[%d]=%d, want %d", r, gotTargets[r], wantTargets[r])
		}
	}

	// 2. Partial acceptance: mismatch at position 2.
	partial := append([]int32(nil), wantTargets[:draftK]...)
	partial[2] = (partial[2] + 1) % vocabSize
	acc, bonus, gotTargets, err = cudamoe.ProjSpecVerifyEpilogueBF16(xBF16, wVocabBF16, partial, vocabSize, kCols)
	if err != nil {
		t.Fatalf("ProjSpecVerifyEpilogueBF16(partial) failed: %v", err)
	}
	if acc != 2 || bonus != wantTargets[2] {
		t.Fatalf("partial: got accepted=%d bonus=%d, want accepted=2 bonus=%d", acc, bonus, wantTargets[2])
	}
	for r := range wantTargets {
		if gotTargets[r] != wantTargets[r] {
			t.Fatalf("partial: targetTokens[%d]=%d, want %d", r, gotTargets[r], wantTargets[r])
		}
	}

	// 3. Immediate rejection at position 0.
	reject0 := append([]int32(nil), wantTargets[:draftK]...)
	reject0[0] = (reject0[0] + 1) % vocabSize
	acc, bonus, _, err = cudamoe.ProjSpecVerifyEpilogueBF16(xBF16, wVocabBF16, reject0, vocabSize, kCols)
	if err != nil {
		t.Fatalf("ProjSpecVerifyEpilogueBF16(reject0) failed: %v", err)
	}
	if acc != 0 || bonus != wantTargets[0] {
		t.Fatalf("reject0: got accepted=%d bonus=%d, want accepted=0 bonus=%d", acc, bonus, wantTargets[0])
	}

	// 4. Validation error cases.
	if _, _, _, err := cudamoe.ProjSpecVerifyEpilogueBF16(xBF16, wVocabBF16, nil, vocabSize, kCols); err == nil {
		t.Fatal("expected error for empty draftTokens")
	}
	if _, _, _, err := cudamoe.ProjSpecVerifyEpilogueBF16(make([]uint16, 65*kCols), wVocabBF16, make([]int32, 64), vocabSize, kCols); err == nil {
		t.Fatal("expected error for len(draftTokens) > 63")
	}
	if _, _, _, err := cudamoe.ProjSpecVerifyEpilogueBF16(xBF16, wVocabBF16, []int32{-1, 0, 0, 0}, vocabSize, kCols); err == nil {
		t.Fatal("expected error for negative draft token ID")
	}
	if _, _, _, err := cudamoe.ProjSpecVerifyEpilogueBF16(xBF16, wVocabBF16, []int32{0, vocabSize, 0, 0}, vocabSize, kCols); err == nil {
		t.Fatal("expected error for out-of-range draft token ID")
	}
	if _, _, _, err := cudamoe.ProjSpecVerifyEpilogueBF16(xBF16[:len(xBF16)-1], wVocabBF16, allMatch, vocabSize, kCols); err == nil {
		t.Fatal("expected error for xBF16 length mismatch")
	}
	if _, _, _, err := cudamoe.ProjSpecVerifyEpilogueBF16(xBF16, wVocabBF16[:len(wVocabBF16)-1], allMatch, vocabSize, kCols); err == nil {
		t.Fatal("expected error for wVocabBF16 length mismatch")
	}
}

func TestSelectRepeatedMeasuredDispatch(t *testing.T) {
	wantIDs := []int32{10, 20, 30, 40}
	base := []time.Duration{100 * time.Microsecond, 102 * time.Microsecond, 99 * time.Microsecond, 101 * time.Microsecond, 100 * time.Microsecond}
	fast := []time.Duration{80 * time.Microsecond, 82 * time.Microsecond, 79 * time.Microsecond, 81 * time.Microsecond, 80 * time.Microsecond}

	// 1. Consistently faster candidate with matching greedy token IDs is accepted.
	dec := cudamoe.SelectRepeatedMeasuredDispatch(base, fast, wantIDs, wantIDs, 1e-4, 1e-3)
	if !dec.UseCandidate {
		t.Fatalf("expected UseCandidate=true, got false (reason: %s)", dec.Reason)
	}
	if !dec.BoundaryIDsMatch || dec.CandidateWins != 5 || dec.Speedup <= 1.1 {
		t.Fatalf("unexpected decision metrics: %+v", dec)
	}

	// 2. Greedy token ID mismatch must be rejected even when candidate is much faster.
	badIDs := []int32{10, 20, 999, 40}
	decMismatch := cudamoe.SelectRepeatedMeasuredDispatch(base, fast, wantIDs, badIDs, 0, 1e-3)
	if decMismatch.UseCandidate || decMismatch.BoundaryIDsMatch {
		t.Fatalf("expected rejection on greedy ID mismatch, got %+v", decMismatch)
	}

	// 3. Single-trial fluke (candidate wins only 1 of 3 trials) must be rejected.
	base3 := []time.Duration{100 * time.Microsecond, 100 * time.Microsecond, 100 * time.Microsecond}
	fluke3 := []time.Duration{50 * time.Microsecond, 105 * time.Microsecond, 110 * time.Microsecond}
	decFluke := cudamoe.SelectRepeatedMeasuredDispatch(base3, fluke3, wantIDs, wantIDs, 0, 1e-3)
	if decFluke.UseCandidate {
		t.Fatalf("expected rejection on single-trial fluke, got %+v", decFluke)
	}

	// 4. Faster median but not strict majority of wins (e.g. 2/4 wins in 4 trials) must be rejected.
	base4 := []time.Duration{100 * time.Microsecond, 100 * time.Microsecond, 100 * time.Microsecond, 100 * time.Microsecond}
	cand4 := []time.Duration{80 * time.Microsecond, 80 * time.Microsecond, 100 * time.Microsecond, 105 * time.Microsecond}
	decMajority := cudamoe.SelectRepeatedMeasuredDispatch(base4, cand4, wantIDs, wantIDs, 0, 1e-3)
	if decMajority.UseCandidate {
		t.Fatalf("expected rejection when candidate wins 2/4 (not strict majority), got %+v", decMajority)
	}

	// 5. Logit diff exceeding tolerance must be rejected.
	decTol := cudamoe.SelectRepeatedMeasuredDispatch(base, fast, wantIDs, wantIDs, 2e-2, 1e-3)
	if decTol.UseCandidate {
		t.Fatalf("expected rejection when maxLogitDiff > maxLogitTol, got %+v", decTol)
	}

	// 6. Fewer than 3 trials must be rejected.
	decTooFew := cudamoe.SelectRepeatedMeasuredDispatch(base[:2], fast[:2], wantIDs, wantIDs, 0, 1e-3)
	if decTooFew.UseCandidate {
		t.Fatalf("expected rejection for fewer than 3 trials, got %+v", decTooFew)
	}
}
