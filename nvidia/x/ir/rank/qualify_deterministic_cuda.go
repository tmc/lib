package rank

import (
	"fmt"
	diag "github.com/tmc/lib/nvidia/x/obs/diag"
)

// DeterministicCUDA returns CUDA C++ source for the deterministic-mode
// kernels, written so that cudahostemu and nvcc both build it:
//
//   - qd_stochastic_round: the twin of [EmitDeterministicStochasticRoundPTX]
//     with the rounding step done in software as [StochasticRoundE2M1x4]
//     models it, so it runs on targets without cvt.rs (sm_121a);
//   - qd_det_gemv: y[r][c] = x[r]·w[c] with K split into kchunk-element
//     chunks spread over blockDim.x threads (the split count) and the chunk
//     partials added in the [FixedTreeSum] tree, so the result is the same
//     for every split count; grid (N, rows), at most 256 chunks;
//   - qd_naive_splitk_gemv: the same product with each thread summing a
//     contiguous run of chunks and adding its total with a float atomicAdd,
//     the split-K reduction deterministic mode forbids. y must start zeroed.
//
// All products and sums use __fmul_rn and __fadd_rn, so the compiler cannot
// contract them and results match the Go reference bit for bit.
func DeterministicCUDA(cfg DeterministicConfig) (string, error) {
	rounds := cfg.rounds()
	if rounds < 1 || rounds > 16 {
		return "", fmt.Errorf("deterministic cuda: PhiloxRounds %d out of range 1..16", rounds)
	}
	key := StochasticRoundKey(cfg.GlobalSeed, 0)
	return diag.EmitQualifyDeterministicCUDA(rounds, key)
}
