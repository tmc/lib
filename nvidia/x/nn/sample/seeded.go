// SPDX-License-Identifier: Apache-2.0

package sample

import (
	"cmp"
	"fmt"
	"math"
	"slices"
)

// SequenceSampleParams holds per-sequence deterministic sampling hyperparameters
// and optional packed grammar bitmask constraints.
type SequenceSampleParams struct {
	SeqSeed        uint64
	StepOffset     uint64
	Temperature    float32
	TopK           int
	TopP           float32
	MinP           float32
	AllowedBitmask []uint32
}

const (
	philoxM0 = uint64(0xD2511F53)
	philoxM1 = uint64(0xCD9E8D57)
	philoxW0 = uint32(0x9E3779B9)
	philoxW1 = uint32(0xBB67AE85)
)

// Philox4x32_10 executes 10 rounds of the counter-based Philox-4x32 PRNG
// matching CUDA's curand_philox4x32_10. Output words depend strictly on
// (seed, offset, subseq) and are independent of batch size or row index.
func Philox4x32_10(seed uint64, offset uint64, subseq uint64) [4]uint32 {
	ctr := [4]uint32{
		uint32(offset),
		uint32(offset >> 32),
		uint32(subseq),
		uint32(subseq >> 32),
	}
	key0 := uint32(seed)
	key1 := uint32(seed >> 32)

	for round := 0; round < 10; round++ {
		prod0 := philoxM0 * uint64(ctr[0])
		prod1 := philoxM1 * uint64(ctr[2])
		hi0, lo0 := uint32(prod0>>32), uint32(prod0)
		hi1, lo1 := uint32(prod1>>32), uint32(prod1)

		ctr[0] = hi1 ^ ctr[1] ^ key0
		ctr[1] = lo1
		ctr[2] = hi0 ^ ctr[3] ^ key1
		ctr[3] = lo0

		key0 += philoxW0
		key1 += philoxW1
	}
	return ctr
}

// PhiloxUniformFloat32 maps (seed, offset, vocabIdx) to a deterministic uniform
// float32 strictly inside the open interval (0, 1) using [Philox4x32_10]:
// word vocabIdx%4 of the block at subsequence vocabIdx/4.
func PhiloxUniformFloat32(seed uint64, offset uint64, vocabIdx int) float32 {
	uIdx := uint64(uint32(vocabIdx))
	words := Philox4x32_10(seed, offset, uIdx>>2)
	return philoxUniform(words[uIdx&3])
}

// philoxUniform maps the top 23 bits of w to the centre of one of 2^23
// equal intervals of (0, 1). With 24 bits the top interval's centre,
// 1 - 2^-25, would round to 1 in float32.
func philoxUniform(w uint32) float32 {
	return (float32(w>>9) + 0.5) * (1.0 / 8388608.0)
}

// SampleSeededCPU draws one token from logits with the rules of the
// SampleRows kernel (see the package documentation), keyed by
// (params.SeqSeed, params.StepOffset). It is the reference the kernel is
// tested against.
//
// Tokens masked by params.AllowedBitmask (when non-nil), NaN logits and
// negative infinities are excluded. With params.Temperature <= 0 it
// returns the lowest-index largest logit. filteredProbs holds the
// probabilities, renormalized over the tokens that pass the filters, that
// the token was drawn from.
func SampleSeededCPU(logits []float32, params SequenceSampleParams) (tokenID int32, filteredProbs []float32, err error) {
	vocabSize := len(logits)
	if vocabSize == 0 {
		return -1, nil, fmt.Errorf("cudasample: empty logits")
	}
	if math.IsNaN(float64(params.Temperature)) || math.IsInf(float64(params.Temperature), 1) {
		return -1, nil, fmt.Errorf("cudasample: invalid temperature %v", params.Temperature)
	}
	if math.IsNaN(float64(params.TopP)) || params.TopP < 0 || params.TopP > 1 {
		return -1, nil, fmt.Errorf("cudasample: top_p %v out of [0, 1]", params.TopP)
	}
	if math.IsNaN(float64(params.MinP)) || params.MinP < 0 || params.MinP > 1 {
		return -1, nil, fmt.Errorf("cudasample: min_p %v out of [0, 1]", params.MinP)
	}
	if params.AllowedBitmask != nil && len(params.AllowedBitmask) < (vocabSize+31)/32 {
		return -1, nil, fmt.Errorf("cudasample: allowed bitmask length %d < required %d words for vocab size %d",
			len(params.AllowedBitmask), (vocabSize+31)/32, vocabSize)
	}

	// cand holds the candidate tokens, by index.
	var cand []int
	v := make([]float32, vocabSize)
	vmax := float32(math.Inf(-1))
	for i, l := range logits {
		if params.AllowedBitmask != nil && params.AllowedBitmask[i/32]&(1<<uint(i%32)) == 0 {
			continue
		}
		if !(l > float32(math.Inf(-1))) {
			continue // NaN or -inf
		}
		if l == 0 {
			l = 0 // -0 is +0
		}
		v[i] = l
		cand = append(cand, i)
		vmax = max(vmax, l)
	}
	if len(cand) == 0 {
		return -1, nil, fmt.Errorf("cudasample: all tokens masked, NaN or -inf")
	}
	filteredProbs = make([]float32, vocabSize)
	if params.Temperature <= 0 || math.IsInf(float64(vmax), 1) {
		for _, i := range cand {
			if v[i] == vmax {
				filteredProbs[i] = 1
				return int32(i), filteredProbs, nil
			}
		}
	}

	t := params.Temperature
	x := make([]float32, vocabSize) // (v - vmax) / t
	q := make([]float32, vocabSize) // exp(x), 1 at vmax
	for _, i := range cand {
		x[i] = (v[i] - vmax) / t
		q[i] = expf(x[i])
	}

	threshold := keptThreshold(v, q, cand, params.TopK, params.TopP)
	var keptSum float64
	best, bestScore := -1, float32(0)
	for _, i := range cand {
		if v[i] < threshold || params.MinP > 0 && q[i] < params.MinP {
			continue
		}
		filteredProbs[i] = q[i]
		keptSum += float64(q[i])
		s := x[i] + gumbel(params.SeqSeed, params.StepOffset, i)
		if s == 0 {
			s = 0
		}
		if best < 0 || s > bestScore {
			best, bestScore = i, s
		}
	}
	for i, p := range filteredProbs {
		filteredProbs[i] = float32(float64(p) / keptSum)
	}
	return int32(best), filteredProbs, nil
}

// keptThreshold returns the smallest value the top-k and top-p filters
// keep, given the values v and the masses q = exp((v-vmax)/T) of the
// candidate tokens cand. Each filter keeps the tokens of value at least a
// threshold, so ties are kept or dropped together; it walks the distinct
// values downward. With neither filter on it returns -Inf.
func keptThreshold(v, q []float32, cand []int, topK int, topP float32) float32 {
	byValue := slices.Clone(cand)
	slices.SortStableFunc(byValue, func(a, b int) int { return cmp.Compare(v[b], v[a]) })
	threshold := float32(math.Inf(-1))
	kOn := topK > 0 && topK < len(v)
	pOn := topP > 0 && topP < 1
	if !kOn && !pOn {
		return threshold
	}
	var limit uint64
	if pOn {
		var z uint64
		for _, i := range cand {
			z += massFixed(q[i])
		}
		limit = uint64(float64(topP) * float64(z))
	}
	var count int
	var mass uint64
	for g := 0; g < len(byValue); {
		val := v[byValue[g]]
		if kOn && count > topK-1 || pOn && mass > limit {
			break
		}
		threshold = val
		for ; g < len(byValue) && v[byValue[g]] == val; g++ {
			count++
			mass += massFixed(q[byValue[g]])
		}
	}
	return threshold
}

// expf is the float32 exponential, rounded once from float64.
func expf(x float32) float32 { return float32(math.Exp(float64(x))) }

// massFixed is q in units of 2^-40, rounded toward zero. Integer masses sum
// to the same total in any order, which keeps the kernel's top-p cutoff
// independent of how its blocks are scheduled.
func massFixed(q float32) uint64 { return uint64(q * (1 << 40)) }

// gumbel is the Gumbel noise -log(-log(u)) for token i at (seed, step),
// with u from [PhiloxUniformFloat32] and each log rounded to float32.
func gumbel(seed, step uint64, i int) float32 {
	return gumbelOf(PhiloxUniformFloat32(seed, step, i))
}

func gumbelOf(u float32) float32 {
	l := float32(math.Log(float64(u)))
	return -float32(math.Log(float64(-l)))
}

// SampleBatchSeededCPU evaluates a batch of sequences with [SampleSeededCPU].
// Because each sequence draws solely from (batchParams[b].SeqSeed, batchParams[b].StepOffset),
// any permutation or subset of the batch yields identical token IDs.
func SampleBatchSeededCPU(batchLogits [][]float32, batchParams []SequenceSampleParams) ([]int32, error) {
	if len(batchLogits) == 0 {
		return nil, fmt.Errorf("cudasample: empty batch logits")
	}
	if len(batchLogits) != len(batchParams) {
		return nil, fmt.Errorf("cudasample: batch logits count %d != batch params count %d", len(batchLogits), len(batchParams))
	}
	out := make([]int32, len(batchLogits))
	for b := range batchLogits {
		tok, _, err := SampleSeededCPU(batchLogits[b], batchParams[b])
		if err != nil {
			return nil, fmt.Errorf("cudasample: batch row %d: %w", b, err)
		}
		out[b] = tok
	}
	return out, nil
}

// VerifySpeculativeSeededCPU performs deterministic speculative rejection sampling
// over draftTokens using (seqSeed, baseStepOffset + s) at draft step s.
// Draft token x_s is accepted when u_s < min(1, targetProbs[s][x_s] / draftProbs[s][x_s]).
// On the first rejection at step s, bonusToken is resampled from the normalized
// residual distribution max(0, targetProbs[s] - draftProbs[s]) keyed by
// (seqSeed, baseStepOffset + s). If all draft tokens are accepted, bonusToken
// is sampled from targetProbs[len(draftTokens)] (or targetProbs[len(draftTokens)-1]
// when len(targetProbs) == len(draftTokens)).
func VerifySpeculativeSeededCPU(
	targetProbs [][]float32,
	draftProbs [][]float32,
	draftTokens []int32,
	seqSeed uint64,
	baseStepOffset uint64,
) (acceptedTokens []int32, bonusToken int32, err error) {
	numDraft := len(draftTokens)
	if len(draftProbs) != numDraft {
		return nil, -1, fmt.Errorf("cudasample: draftProbs length %d != draftTokens length %d", len(draftProbs), numDraft)
	}
	if len(targetProbs) == 0 || len(targetProbs) < numDraft || len(targetProbs) > numDraft+1 {
		return nil, -1, fmt.Errorf("cudasample: targetProbs length %d must be %d or %d", len(targetProbs), numDraft, numDraft+1)
	}
	vocabSize := len(targetProbs[0])
	if vocabSize == 0 {
		return nil, -1, fmt.Errorf("cudasample: empty vocabulary in targetProbs")
	}
	for s, row := range targetProbs {
		if len(row) != vocabSize {
			return nil, -1, fmt.Errorf("cudasample: targetProbs[%d] length %d != vocab size %d", s, len(row), vocabSize)
		}
	}
	for s, row := range draftProbs {
		if len(row) != vocabSize {
			return nil, -1, fmt.Errorf("cudasample: draftProbs[%d] length %d != vocab size %d", s, len(row), vocabSize)
		}
	}

	acceptedTokens = make([]int32, 0, numDraft)
	for s := 0; s < numDraft; s++ {
		stepOffset := baseStepOffset + uint64(s)
		tok := draftTokens[s]
		if tok < -1 || int(tok) >= vocabSize {
			return nil, -1, fmt.Errorf("cudasample: draft token %d at step %d out of range [-1, %d)", tok, s, vocabSize)
		}

		accepted := false
		if tok >= 0 {
			pTarget := targetProbs[s][tok]
			pDraft := draftProbs[s][tok]
			var acceptProb float32
			switch {
			case pTarget <= 0:
				acceptProb = 0
			case pDraft <= 0 || pTarget >= pDraft:
				acceptProb = 1.0
			default:
				acceptProb = pTarget / pDraft
			}
			uAccept := PhiloxUniformFloat32(seqSeed, stepOffset, 0)
			accepted = uAccept < acceptProb
		}

		if accepted {
			acceptedTokens = append(acceptedTokens, tok)
			continue
		}

		residual := make([]float32, vocabSize)
		var resSum float64
		for v := 0; v < vocabSize; v++ {
			diff := targetProbs[s][v] - draftProbs[s][v]
			if diff > 0 {
				residual[v] = diff
				resSum += float64(diff)
			}
		}
		uRes := PhiloxUniformFloat32(seqSeed, stepOffset, 1)
		if resSum > 0 {
			bonus, sampleErr := sampleFromNormalizedProbs(residual, resSum, uRes)
			if sampleErr != nil {
				return nil, -1, sampleErr
			}
			return acceptedTokens, bonus, nil
		}
		var targetSum float64
		for _, p := range targetProbs[s] {
			if p > 0 {
				targetSum += float64(p)
			}
		}
		bonus, sampleErr := sampleFromNormalizedProbs(targetProbs[s], targetSum, uRes)
		if sampleErr != nil {
			return nil, -1, sampleErr
		}
		return acceptedTokens, bonus, nil
	}

	bonusRow := targetProbs[len(targetProbs)-1]
	var bonusSum float64
	for _, p := range bonusRow {
		if p > 0 {
			bonusSum += float64(p)
		}
	}
	uBonus := PhiloxUniformFloat32(seqSeed, baseStepOffset+uint64(numDraft), 0)
	bonus, err := sampleFromNormalizedProbs(bonusRow, bonusSum, uBonus)
	if err != nil {
		return nil, -1, err
	}
	return acceptedTokens, bonus, nil
}

func sampleFromNormalizedProbs(probs []float32, sum float64, u float32) (int32, error) {
	if sum <= 0 || math.IsNaN(sum) {
		return -1, fmt.Errorf("cudasample: probability distribution has non-positive mass %v", sum)
	}
	target := float64(u) * sum
	var cdf float64
	lastPositive := int32(-1)
	for v, p := range probs {
		if p <= 0 {
			continue
		}
		lastPositive = int32(v)
		cdf += float64(p)
		if target <= cdf {
			return int32(v), nil
		}
	}
	if lastPositive < 0 {
		return -1, fmt.Errorf("cudasample: no positive probability entry")
	}
	return lastPositive, nil
}
