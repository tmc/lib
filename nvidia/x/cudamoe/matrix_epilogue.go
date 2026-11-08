// SPDX-License-Identifier: Apache-2.0

package cudamoe

import (
	"fmt"
	"math"
	"sort"
	"time"
)

// MaxSupportedExperts is the maximum number of routed experts supported by
// [BuildCompactWorklist].
const MaxSupportedExperts = 256

// MaxSmallM is the maximum batch/token row count M admitted by
// [SmallMMatMulBF16].
const MaxSmallM = 64

// ExpertTileAssignment describes a contiguous slice of routed token-slot pairs
// assigned to a single expert execution tile in [CompactWorklist].
type ExpertTileAssignment struct {
	ExpertID    int32
	StartOffset int32
	TokenCount  int32
}

// CompactWorklist holds a compacted, active-expert-only routing schedule and
// balanced tile assignments built by [BuildCompactWorklist].
type CompactWorklist struct {
	NumExperts      int
	TopK            int
	TotalRoutes     int
	ActiveExperts   []int32
	ExpertOffsets   []int32
	SortedTokenIdx  []int32
	SortedSlotIdx   []int32
	MaxExpertLoad   int
	TileAssignments []ExpertTileAssignment
}

// BuildCompactWorklist builds a deterministic compact MoE worklist from
// row-major token route IDs of shape [tokens, topK].
//
// It supports any 1 <= numExperts <= [MaxSupportedExperts] and
// 1 <= topK <= numExperts, validates that every route ID lies in
// [0, numExperts), omits zero-token experts from ActiveExperts, builds a
// prefix-sum offset table ExpertOffsets of length numExperts+1, orders routed
// entries by (expertID, tokenIdx, slotIdx), and splits heavily loaded experts
// (load > tileTokens) into balanced [ExpertTileAssignment] work items.
func BuildCompactWorklist(routeIDs []int32, tokens, topK, numExperts, tileTokens int) (*CompactWorklist, error) {
	if numExperts < 1 || numExperts > MaxSupportedExperts {
		return nil, fmt.Errorf("cudamoe: numExperts %d outside [1, %d]", numExperts, MaxSupportedExperts)
	}
	if topK < 1 || topK > numExperts {
		return nil, fmt.Errorf("cudamoe: topK %d outside [1, %d]", topK, numExperts)
	}
	if tokens <= 0 {
		return nil, fmt.Errorf("cudamoe: tokens %d must be positive", tokens)
	}
	if tileTokens <= 0 {
		return nil, fmt.Errorf("cudamoe: tileTokens %d must be positive", tileTokens)
	}
	if tokens > math.MaxInt32/topK {
		return nil, fmt.Errorf("cudamoe: tokens*topK overflows int32")
	}
	totalRoutes := tokens * topK
	if len(routeIDs) != totalRoutes {
		return nil, fmt.Errorf("cudamoe: len(routeIDs) = %d, want tokens*topK = %d", len(routeIDs), totalRoutes)
	}

	counts := make([]int, numExperts)
	for i, eid := range routeIDs {
		if eid < 0 || int(eid) >= numExperts {
			return nil, fmt.Errorf("cudamoe: routeIDs[%d] = %d outside [0, %d)", i, eid, numExperts)
		}
		counts[eid]++
	}

	offsets := make([]int32, numExperts+1)
	active := make([]int32, 0, numExperts)
	maxLoad := 0
	var running int32
	for e := 0; e < numExperts; e++ {
		offsets[e] = running
		c := counts[e]
		if c > 0 {
			active = append(active, int32(e))
			if c > maxLoad {
				maxLoad = c
			}
		}
		running += int32(c)
	}
	offsets[numExperts] = running

	sortedTokens := make([]int32, totalRoutes)
	sortedSlots := make([]int32, totalRoutes)
	writeCursor := make([]int32, numExperts)
	copy(writeCursor, offsets[:numExperts])

	for t := 0; t < tokens; t++ {
		rowBase := t * topK
		for s := 0; s < topK; s++ {
			eid := routeIDs[rowBase+s]
			pos := writeCursor[eid]
			sortedTokens[pos] = int32(t)
			sortedSlots[pos] = int32(s)
			writeCursor[eid] = pos + 1
		}
	}

	tiles := make([]ExpertTileAssignment, 0, len(active))
	for _, eid := range active {
		c := counts[eid]
		start := int(offsets[eid])
		numTiles := (c + tileTokens - 1) / tileTokens
		base := c / numTiles
		rem := c % numTiles
		offset := start
		for tileIdx := 0; tileIdx < numTiles; tileIdx++ {
			span := base
			if tileIdx < rem {
				span++
			}
			tiles = append(tiles, ExpertTileAssignment{
				ExpertID:    eid,
				StartOffset: int32(offset),
				TokenCount:  int32(span),
			})
			offset += span
		}
	}

	return &CompactWorklist{
		NumExperts:      numExperts,
		TopK:            topK,
		TotalRoutes:     totalRoutes,
		ActiveExperts:   active,
		ExpertOffsets:   offsets,
		SortedTokenIdx:  sortedTokens,
		SortedSlotIdx:   sortedSlots,
		MaxExpertLoad:   maxLoad,
		TileAssignments: tiles,
	}, nil
}

// EncodeBF16 converts a float32 value to IEEE 754 bfloat16 using
// round-to-nearest-even. NaN payloads are canonicalized to quiet NaN (0x7fc0).
func EncodeBF16(f float32) uint16 {
	if math.IsNaN(float64(f)) {
		return 0x7fc0
	}
	bits := math.Float32bits(f)
	roundBias := uint32(0x7fff) + ((bits >> 16) & 1)
	return uint16((bits + roundBias) >> 16)
}

// DecodeBF16 converts a bfloat16 bit pattern to float32 by zero-extending the
// low 16 mantissa bits.
func DecodeBF16(bits uint16) float32 {
	return math.Float32frombits(uint32(bits) << 16)
}

func dotBF16Row8Lane(xRow []float32, wRow []uint16, k int) (float32, error) {
	var lanes [8]float32
	base := 0
	for ; base+8 <= k; base += 8 {
		w0 := DecodeBF16(wRow[base+0])
		w1 := DecodeBF16(wRow[base+1])
		w2 := DecodeBF16(wRow[base+2])
		w3 := DecodeBF16(wRow[base+3])
		w4 := DecodeBF16(wRow[base+4])
		w5 := DecodeBF16(wRow[base+5])
		w6 := DecodeBF16(wRow[base+6])
		w7 := DecodeBF16(wRow[base+7])
		if !finite(w0) || !finite(w1) || !finite(w2) || !finite(w3) ||
			!finite(w4) || !finite(w5) || !finite(w6) || !finite(w7) {
			return 0, fmt.Errorf("cudamoe: non-finite BF16 weight in 8-wide chunk at k=%d", base)
		}
		lanes[0] += xRow[base+0] * w0
		lanes[1] += xRow[base+1] * w1
		lanes[2] += xRow[base+2] * w2
		lanes[3] += xRow[base+3] * w3
		lanes[4] += xRow[base+4] * w4
		lanes[5] += xRow[base+5] * w5
		lanes[6] += xRow[base+6] * w6
		lanes[7] += xRow[base+7] * w7
	}
	for l := 0; base+l < k; l++ {
		wv := DecodeBF16(wRow[base+l])
		if !finite(wv) {
			return 0, fmt.Errorf("cudamoe: non-finite BF16 weight at tail k=%d", base+l)
		}
		lanes[l] += xRow[base+l] * wv
	}
	s01 := lanes[0] + lanes[1]
	s23 := lanes[2] + lanes[3]
	s45 := lanes[4] + lanes[5]
	s67 := lanes[6] + lanes[7]
	return (s01 + s23) + (s45 + s67), nil
}

func decodeCheckedBF16Input(xBF16 []uint16, m, k int) ([]float32, error) {
	if m <= 0 || k <= 0 {
		return nil, fmt.Errorf("cudamoe: dimensions m=%d and k=%d must be positive", m, k)
	}
	if m > math.MaxInt/k {
		return nil, fmt.Errorf("cudamoe: m*k overflows int")
	}
	wantX := m * k
	if len(xBF16) != wantX {
		return nil, fmt.Errorf("cudamoe: len(xBF16) = %d, want m*k = %d", len(xBF16), wantX)
	}
	xDecoded := make([]float32, wantX)
	for i, raw := range xBF16 {
		v := DecodeBF16(raw)
		if !finite(v) {
			return nil, fmt.Errorf("cudamoe: non-finite BF16 input at index %d", i)
		}
		xDecoded[i] = v
	}
	return xDecoded, nil
}

// SharedInputMultiProjBF16 computes multiple BF16 linear projections
// Y_p = X * W_p^T from a single decoded shared input matrix X of row-major
// shape [m, k].
//
// Each weight matrix weightsBF16[p] has row-major shape [outDims[p], k], and
// each returned output slice has row-major shape [m, outDims[p]]. Inner
// products use deterministic 8-lane pairwise tree accumulation with explicit
// K-tail and N-tail handling for arbitrary m, outDims[p], k >= 1.
func SharedInputMultiProjBF16(xBF16 []uint16, weightsBF16 [][]uint16, outDims []int, m, k int) ([][]float32, error) {
	xDecoded, err := decodeCheckedBF16Input(xBF16, m, k)
	if err != nil {
		return nil, err
	}
	if len(weightsBF16) == 0 {
		return nil, fmt.Errorf("cudamoe: weightsBF16 must not be empty")
	}
	if len(weightsBF16) != len(outDims) {
		return nil, fmt.Errorf("cudamoe: len(weightsBF16) = %d, want len(outDims) = %d", len(weightsBF16), len(outDims))
	}

	outputs := make([][]float32, len(outDims))
	for p, n := range outDims {
		if n <= 0 {
			return nil, fmt.Errorf("cudamoe: outDims[%d] = %d must be positive", p, n)
		}
		if n > math.MaxInt/k || m > math.MaxInt/n {
			return nil, fmt.Errorf("cudamoe: projection %d dimension product overflows int", p)
		}
		if len(weightsBF16[p]) != n*k {
			return nil, fmt.Errorf("cudamoe: len(weightsBF16[%d]) = %d, want %d*%d = %d", p, len(weightsBF16[p]), n, k, n*k)
		}
		outputs[p] = make([]float32, m*n)
	}

	const nTile = 16
	for r := 0; r < m; r++ {
		xRow := xDecoded[r*k : (r+1)*k]
		for p, n := range outDims {
			wProj := weightsBF16[p]
			outRow := outputs[p][r*n : (r+1)*n]
			colBase := 0
			for ; colBase+nTile <= n; colBase += nTile {
				for c := colBase; c < colBase+nTile; c++ {
					val, err := dotBF16Row8Lane(xRow, wProj[c*k:(c+1)*k], k)
					if err != nil {
						return nil, err
					}
					outRow[c] = val
				}
			}
			for c := colBase; c < n; c++ {
				val, err := dotBF16Row8Lane(xRow, wProj[c*k:(c+1)*k], k)
				if err != nil {
					return nil, err
				}
				outRow[c] = val
			}
		}
	}
	return outputs, nil
}

// SmallMMatMulBF16 computes Y = X * W^T for small token batches
// (1 <= m <= [MaxSmallM]), where xBF16 has row-major shape [m, k], wBF16 has
// row-major shape [n, k], and the returned slice has row-major shape [m, n].
//
// Accumulation uses deterministic 8-lane block-tree reduction with explicit
// N-tile and K-tail handling for arbitrary positive n and k.
func SmallMMatMulBF16(xBF16, wBF16 []uint16, m, n, k int) ([]float32, error) {
	if m < 1 || m > MaxSmallM {
		return nil, fmt.Errorf("cudamoe: m %d outside [1, %d]", m, MaxSmallM)
	}
	if n <= 0 || k <= 0 {
		return nil, fmt.Errorf("cudamoe: dimensions n=%d and k=%d must be positive", n, k)
	}
	outs, err := SharedInputMultiProjBF16(xBF16, [][]uint16{wBF16}, []int{n}, m, k)
	if err != nil {
		return nil, err
	}
	return outs[0], nil
}

// ProjTopKResult holds the top-K vocabulary token IDs and their corresponding
// projection logits for a single token row from [ProjTopKEpilogueBF16].
type ProjTopKResult struct {
	TokenIDs []int32
	Values   []float32
}

// ProjArgmaxEpilogueBF16 computes the vocabulary projection X * W_vocab^T for
// xBF16 ([m, k]) and wVocabBF16 ([vocabSize, k]) and reduces each row online
// to its greedy token ID and maximum logit without materializing a dense
// [m, vocabSize] logit matrix.
//
// Ties are broken deterministically in favor of the lowest vocabulary token ID.
func ProjArgmaxEpilogueBF16(xBF16, wVocabBF16 []uint16, m, vocabSize, k int) ([]int32, []float32, error) {
	if vocabSize <= 0 {
		return nil, nil, fmt.Errorf("cudamoe: vocabSize %d must be positive", vocabSize)
	}
	xDecoded, err := decodeCheckedBF16Input(xBF16, m, k)
	if err != nil {
		return nil, nil, err
	}
	if vocabSize > math.MaxInt/k {
		return nil, nil, fmt.Errorf("cudamoe: vocabSize*k overflows int")
	}
	if len(wVocabBF16) != vocabSize*k {
		return nil, nil, fmt.Errorf("cudamoe: len(wVocabBF16) = %d, want vocabSize*k = %d", len(wVocabBF16), vocabSize*k)
	}

	bestIDs := make([]int32, m)
	bestVals := make([]float32, m)
	for r := 0; r < m; r++ {
		xRow := xDecoded[r*k : (r+1)*k]
		bestID := int32(0)
		bestVal := float32(math.Inf(-1))
		for v := 0; v < vocabSize; v++ {
			logit, err := dotBF16Row8Lane(xRow, wVocabBF16[v*k:(v+1)*k], k)
			if err != nil {
				return nil, nil, err
			}
			if v == 0 || logit > bestVal || (logit == bestVal && int32(v) < bestID) {
				bestVal = logit
				bestID = int32(v)
			}
		}
		bestIDs[r] = bestID
		bestVals[r] = bestVal
	}
	return bestIDs, bestVals, nil
}

// ProjTopKEpilogueBF16 computes the vocabulary projection X * W_vocab^T for
// xBF16 ([m, k]) and wVocabBF16 ([vocabSize, k]) and maintains a per-row
// bounded top-K candidate buffer online without materializing a dense
// [m, vocabSize] logit matrix.
//
// Returned candidates for each row are ordered by descending logit, breaking
// ties in favor of the lowest vocabulary token ID.
func ProjTopKEpilogueBF16(xBF16, wVocabBF16 []uint16, m, vocabSize, k, topK int) ([]ProjTopKResult, error) {
	if vocabSize <= 0 {
		return nil, fmt.Errorf("cudamoe: vocabSize %d must be positive", vocabSize)
	}
	if topK < 1 || topK > vocabSize {
		return nil, fmt.Errorf("cudamoe: topK %d outside [1, %d]", topK, vocabSize)
	}
	xDecoded, err := decodeCheckedBF16Input(xBF16, m, k)
	if err != nil {
		return nil, err
	}
	if vocabSize > math.MaxInt/k {
		return nil, fmt.Errorf("cudamoe: vocabSize*k overflows int")
	}
	if len(wVocabBF16) != vocabSize*k {
		return nil, fmt.Errorf("cudamoe: len(wVocabBF16) = %d, want vocabSize*k = %d", len(wVocabBF16), vocabSize*k)
	}

	results := make([]ProjTopKResult, m)
	for r := 0; r < m; r++ {
		xRow := xDecoded[r*k : (r+1)*k]
		ids := make([]int32, 0, topK)
		vals := make([]float32, 0, topK)

		for v := 0; v < vocabSize; v++ {
			logit, err := dotBF16Row8Lane(xRow, wVocabBF16[v*k:(v+1)*k], k)
			if err != nil {
				return nil, err
			}
			candID := int32(v)
			if len(ids) < topK {
				ids = append(ids, candID)
				vals = append(vals, logit)
				for i := len(ids) - 1; i > 0; i-- {
					if vals[i] > vals[i-1] || (vals[i] == vals[i-1] && ids[i] < ids[i-1]) {
						vals[i], vals[i-1] = vals[i-1], vals[i]
						ids[i], ids[i-1] = ids[i-1], ids[i]
					} else {
						break
					}
				}
				continue
			}
			last := topK - 1
			if logit < vals[last] || (logit == vals[last] && candID >= ids[last]) {
				continue
			}
			ids[last] = candID
			vals[last] = logit
			for i := last; i > 0; i-- {
				if vals[i] > vals[i-1] || (vals[i] == vals[i-1] && ids[i] < ids[i-1]) {
					vals[i], vals[i-1] = vals[i-1], vals[i]
					ids[i], ids[i-1] = ids[i-1], ids[i]
				} else {
					break
				}
			}
		}

		results[r] = ProjTopKResult{
			TokenIDs: ids,
			Values:   vals,
		}
	}
	return results, nil
}

// ProjSpecVerifyEpilogueBF16 evaluates the vocabulary projection
// [len(draftTokens)+1, kCols] x [vocabSize, kCols]^T in BF16/FP32 and verifies
// proposed draftTokens against greedy target argmax token IDs without
// materializing the dense [len(draftTokens)+1, vocabSize] logit matrix.
//
// It returns acceptedCount in [0, len(draftTokens)], the bonus/correction token
// ID at row acceptedCount, and all [len(draftTokens)+1] greedy target token IDs.
func ProjSpecVerifyEpilogueBF16(
	xBF16, wVocabBF16 []uint16,
	draftTokens []int32,
	vocabSize, kCols int,
) (acceptedCount int, bonusTokenID int32, targetTokens []int32, err error) {
	draftK := len(draftTokens)
	if draftK < 1 || draftK > MaxSmallM-1 {
		return 0, 0, nil, fmt.Errorf("cudamoe: len(draftTokens) = %d outside [1, %d]", draftK, MaxSmallM-1)
	}
	if vocabSize <= 0 || kCols <= 0 {
		return 0, 0, nil, fmt.Errorf("cudamoe: dimensions vocabSize=%d and kCols=%d must be positive", vocabSize, kCols)
	}
	mRows := draftK + 1
	if _, err := decodeCheckedBF16Input(xBF16, mRows, kCols); err != nil {
		return 0, 0, nil, err
	}
	if _, err := decodeCheckedBF16Input(wVocabBF16, vocabSize, kCols); err != nil {
		return 0, 0, nil, err
	}
	for i, tok := range draftTokens {
		if tok < 0 || int(tok) >= vocabSize {
			return 0, 0, nil, fmt.Errorf("cudamoe: draftTokens[%d] = %d outside [0, %d)", i, tok, vocabSize)
		}
	}

	targetTokens, _, err = ProjArgmaxEpilogueBF16(xBF16, wVocabBF16, mRows, vocabSize, kCols)
	if err != nil {
		return 0, 0, nil, err
	}

	acceptedCount = draftK
	for r := 0; r < draftK; r++ {
		if targetTokens[r] != draftTokens[r] {
			acceptedCount = r
			break
		}
	}
	bonusTokenID = targetTokens[acceptedCount]
	return acceptedCount, bonusTokenID, targetTokens, nil
}

// RepeatedDispatchDecision summarizes a repeated-measure enclosing-boundary
// dispatch evaluation produced by [SelectRepeatedMeasuredDispatch].
type RepeatedDispatchDecision struct {
	UseCandidate     bool
	Trials           int
	BaselineMedian   time.Duration
	CandidateMedian  time.Duration
	Speedup          float64
	CandidateWins    int
	BoundaryIDsMatch bool
	Reason           string
}

func medianDuration(samples []time.Duration) time.Duration {
	cp := append([]time.Duration(nil), samples...)
	sort.Slice(cp, func(i, j int) bool { return cp[i] < cp[j] })
	n := len(cp)
	if n == 0 {
		return 0
	}
	if n%2 == 1 {
		return cp[n/2]
	}
	return (cp[n/2-1] + cp[n/2]) / 2
}

// SelectRepeatedMeasuredDispatch evaluates whether a candidate fused/epilogue
// kernel path should replace a baseline path across an enclosing decode or
// prefill boundary.
//
// UseCandidate is true only when wantIDs and gotIDs are non-empty and identical
// at every position, maxLogitDiff <= maxLogitTol, at least 3 paired timing
// trials are provided with positive durations, CandidateMedian < BaselineMedian,
// and the candidate wins a strict majority of paired trials
// (CandidateWins > Trials/2).
func SelectRepeatedMeasuredDispatch(
	baselineSamples, candidateSamples []time.Duration,
	wantIDs, gotIDs []int32,
	maxLogitDiff, maxLogitTol float32,
) RepeatedDispatchDecision {
	idsMatch := len(wantIDs) > 0 && len(wantIDs) == len(gotIDs)
	if idsMatch {
		for i := range wantIDs {
			if wantIDs[i] != gotIDs[i] {
				idsMatch = false
				break
			}
		}
	}

	decision := RepeatedDispatchDecision{
		Trials:           len(baselineSamples),
		BoundaryIDsMatch: idsMatch,
	}

	if !idsMatch {
		decision.Reason = "boundary greedy token IDs do not match"
		return decision
	}
	if !finite(maxLogitDiff) || !finite(maxLogitTol) || maxLogitDiff < 0 || maxLogitTol < 0 || maxLogitDiff > maxLogitTol {
		decision.Reason = fmt.Sprintf("maxLogitDiff %v exceeds tolerance %v", maxLogitDiff, maxLogitTol)
		return decision
	}
	if len(baselineSamples) != len(candidateSamples) || len(baselineSamples) < 3 {
		decision.Reason = fmt.Sprintf("need at least 3 paired timing trials, got baseline=%d candidate=%d", len(baselineSamples), len(candidateSamples))
		return decision
	}
	for i := range baselineSamples {
		if baselineSamples[i] <= 0 || candidateSamples[i] <= 0 {
			decision.Reason = fmt.Sprintf("trial %d has non-positive duration", i)
			return decision
		}
		if candidateSamples[i] < baselineSamples[i] {
			decision.CandidateWins++
		}
	}

	decision.BaselineMedian = medianDuration(baselineSamples)
	decision.CandidateMedian = medianDuration(candidateSamples)
	if decision.CandidateMedian > 0 {
		decision.Speedup = float64(decision.BaselineMedian) / float64(decision.CandidateMedian)
	}

	if decision.CandidateMedian >= decision.BaselineMedian {
		decision.Reason = fmt.Sprintf("candidate median %v is not faster than baseline median %v", decision.CandidateMedian, decision.BaselineMedian)
		return decision
	}
	if decision.CandidateWins <= decision.Trials/2 {
		decision.Reason = fmt.Sprintf("candidate won %d/%d trials, need strict majority", decision.CandidateWins, decision.Trials)
		return decision
	}

	decision.UseCandidate = true
	decision.Reason = "candidate verified faster across repeated enclosing-boundary trials with matching token IDs"
	return decision
}
