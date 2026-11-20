// SPDX-License-Identifier: Apache-2.0

package wavepp

import "fmt"

// SuffixBlocks returns N_suf(e) = ceil((numTokens - e*blockSize) / blockSize),
// the number of suffix blocks required beyond e reused whole blocks.
// Returns 0 if blockSize <= 0 or numTokens <= e*blockSize.
func SuffixBlocks(numTokens, endpoint, blockSize int) int {
	if blockSize <= 0 || numTokens <= 0 {
		return 0
	}
	reused := endpoint * blockSize
	if reused >= numTokens {
		return 0
	}
	rem := numTokens - reused
	return (rem + blockSize - 1) / blockSize
}

// MaxReuseBlocks returns the largest whole-block reuse endpoint B_max for a
// prompt of numTokens tokens with blockSize tokens per block, leaving at least
// one suffix token to compute.
func MaxReuseBlocks(numTokens, blockSize int) int {
	if blockSize <= 0 || numTokens <= 1 {
		return 0
	}
	return (numTokens - 1) / blockSize
}

// ReconcileStep computes one monotone reconciliation round from current bound e
// and per-stage reported endpoints es. Every e_s is bounded by e; the next
// endpoint is e' = min(e, min_s e_s), and converged is true iff e' == e.
func ReconcileStep(e int, es []int) (next int, converged bool) {
	next = e
	for _, s := range es {
		if s < next {
			next = s
		}
	}
	return next, next == e
}

// ReconcileLoop runs monotone reconciliation starting from initial endpoint
// min(e0, bMax) against report(e), returning the converged endpoint e* and
// the number of rounds executed.
//
// Each call to report(e) must return per-stage endpoints in [0, e]. Because e
// strictly decreases on every non-converged round, convergence is guaranteed in
// at most bMax + 1 rounds.
func ReconcileLoop(bMax, e0 int, report func(e int) []int) (endpoint, rounds int, err error) {
	if bMax < 0 {
		return 0, 0, fmt.Errorf("wavepp: negative bMax %d", bMax)
	}
	cur := e0
	if cur > bMax {
		cur = bMax
	}
	if cur < 0 {
		cur = 0
	}
	limit := bMax + 1
	for r := 1; r <= limit; r++ {
		es := report(cur)
		for i, s := range es {
			if s < 0 || s > cur {
				return 0, r, fmt.Errorf("wavepp: stage %d reported non-monotone endpoint %d > %d", i, s, cur)
			}
		}
		next, done := ReconcileStep(cur, es)
		if done {
			return next, r, nil
		}
		cur = next
	}
	return 0, limit, fmt.Errorf("wavepp: reconciliation exceeded %d rounds", limit)
}

// StageBlocksFromMemory computes per-stage KV block capacities from unequal
// per-stage layer counts given a uniform byte budget per stage and bytes per
// layer per block.
func StageBlocksFromMemory(layers []int, bytesPerStage, bytesPerLayerBlock int) ([]int, error) {
	if len(layers) == 0 {
		return nil, fmt.Errorf("wavepp: at least one stage required")
	}
	if bytesPerStage <= 0 || bytesPerLayerBlock <= 0 {
		return nil, fmt.Errorf("wavepp: invalid memory parameters (stage=%d, layerBlock=%d)", bytesPerStage, bytesPerLayerBlock)
	}
	out := make([]int, len(layers))
	for i, l := range layers {
		if l <= 0 {
			return nil, fmt.Errorf("wavepp: stage %d has invalid layer count %d", i, l)
		}
		out[i] = bytesPerStage / (l * bytesPerLayerBlock)
	}
	return out, nil
}
