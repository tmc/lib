//go:build !tpu

package main

import (
	"os"
	"strings"
)

// fp8SpecExactMode controls how FP8 speculative verification aligns its GEMM
// reduction order with M=1 target-only FP8 decoding.
type fp8SpecExactMode int

const (
	// fp8SpecExactAlgo pins a single SplitK=1 cuBLASLt MatmulAlgo across M=1
	// and verify widths (2, 4, 8, 16) so batched verification uses the same
	// kernel and reduction order as M=1 decode at full Tensor Core speed.
	fp8SpecExactAlgo fp8SpecExactMode = iota
	// fp8SpecExactOff keeps cuBLASLt's per-width heuristic selection (fastest,
	// not guaranteed bit-exact across near-tie argmax logits).
	fp8SpecExactOff
	// fp8SpecExactSerial verifies speculative rows one at a time at M=1 with
	// early stop on first mismatch (mathematically bit-exact to M=1 decode).
	fp8SpecExactSerial
)

func (m fp8SpecExactMode) String() string {
	switch m {
	case fp8SpecExactAlgo:
		return "algo"
	case fp8SpecExactOff:
		return "off"
	case fp8SpecExactSerial:
		return "serial"
	default:
		return "unknown"
	}
}

func parseFP8SpecExactMode(v string) fp8SpecExactMode {
	switch strings.ToLower(strings.TrimSpace(v)) {
	case "", "1", "true", "algo", "pin", "exact":
		return fp8SpecExactAlgo
	case "0", "false", "off", "fast", "heuristic":
		return fp8SpecExactOff
	case "serial", "row1", "m1":
		return fp8SpecExactSerial
	default:
		return fp8SpecExactAlgo
	}
}

func fp8SpecExactModeFromEnv() fp8SpecExactMode {
	return parseFP8SpecExactMode(os.Getenv("LLAMA_FP8_SPEC_EXACT"))
}

// fp8AlgoKey identifies a deterministic cuBLASLt algorithm configuration.
type fp8AlgoKey struct {
	ID              int32
	Tile            int32
	Stages          int32
	CustomOption    int32
	SplitK          int32
	ReductionScheme int32
}

func (k fp8AlgoKey) deterministic() bool {
	return k.SplitK <= 1 && k.ReductionScheme == 0
}

// selectCommonFP8SpecAlgo chooses the first deterministic candidate algorithm
// that passes check across every width in widths, preferring primaryM1 first
// so M=1 target-only execution keeps its exact algorithm whenever possible.
func selectCommonFP8SpecAlgo[A any](
	widths []int,
	primaryM1 A,
	candidateLists [][]A,
	keyOf func(A) (fp8AlgoKey, bool),
	check func(width int, algo A) (uint, bool),
) (chosen A, workspaces map[int]uint, preservedM1 bool, ok bool) {
	if len(widths) == 0 {
		return chosen, nil, false, false
	}
	seen := make(map[fp8AlgoKey]bool)
	tryCandidate := func(cand A, isPrimary bool) (map[int]uint, bool) {
		k, valid := keyOf(cand)
		if !valid || !k.deterministic() || seen[k] {
			return nil, false
		}
		seen[k] = true
		ws := make(map[int]uint, len(widths))
		for _, w := range widths {
			size, pass := check(w, cand)
			if !pass {
				return nil, false
			}
			ws[w] = size
		}
		return ws, true
	}

	if ws, pass := tryCandidate(primaryM1, true); pass {
		return primaryM1, ws, true, true
	}
	for _, list := range candidateLists {
		for _, cand := range list {
			if ws, pass := tryCandidate(cand, false); pass {
				return cand, ws, false, true
			}
		}
	}
	return chosen, nil, false, false
}
