// Package experiment runs paired Gate 7 input-selection arms on bounded,
// project-owned arithmetic fixtures. It has no device or process dependencies.
package experiment

import (
	"context"
	"fmt"
	"math/rand/v2"
)

// Arm selects which feedback is available to the input selector.
type Arm uint8

const (
	Guided Arm = iota
	Constant
	Shuffled
)

// Input selects one of four local arithmetic variants and a bounded operand.
// Variant zero is a fixed correctness control.
type Input struct {
	Variant uint8
	Value   int8
}

// Reference returns the unchanged arithmetic reference for in-envelope
// inputs (variant 0–3, operand -32–31).
func (in Input) Reference() int64 {
	x := int64(in.Value)
	switch in.Variant {
	case 0, 1:
		return 2*x + 1
	case 2:
		return x*x - 3
	default:
		return 3*x - 4
	}
}

// Observation is the validated numerical output and occupied basic-block slots
// from a single evaluation. The caller must return an error for device, oracle,
// or feedback failures. Slots are comparable across all fixture variants.
type Observation struct {
	Output int64
	Blocks []uint16
}

// Config fixes the host execution budget, batch size and paired seed.
type Config struct {
	Arm   Arm
	Count int
	Batch int
	Seed  uint64
}

// Finding records the first validated discrepancy for a non-control variant.
type Finding struct {
	Launch int
	Input  Input
	Got    int64
	Want   int64
}

// Result retains the validated prefix on failure. Only Complete results can be
// scored. For those, the endpoint is the number of distinct Findings.
type Result struct {
	Attempted int
	Completed int
	Complete  bool
	Findings  []Finding
}

// Run evaluates one arm. Candidate inputs in a batch are fixed before any
// feedback from that batch can affect selection. All arms use the same seed,
// proposal rule and number of proposals. The shuffle uses a separate stream.
func Run(ctx context.Context, cfg Config, evaluate func(context.Context, Input) (Observation, error)) (Result, error) {
	var result Result
	if cfg.Arm > Shuffled || cfg.Count < 1 || cfg.Batch < 2 || cfg.Batch > cfg.Count || cfg.Batch > 4096 || evaluate == nil {
		return result, fmt.Errorf("invalid arithmetic experiment configuration")
	}
	proposals := rand.New(rand.NewPCG(cfg.Seed, 1))
	shuffle := rand.New(rand.NewPCG(cfg.Seed, 2))
	seen := make(map[uint16]bool)
	var found [4]bool
	anchor := Input{Value: int8(proposals.IntN(64) - 32)}
	for result.Completed < cfg.Count {
		batch := min(cfg.Batch, cfg.Count-result.Completed)
		inputs := make([]Input, batch)
		feedback := make([][]uint16, batch)
		for i := range inputs {
			// Retain one unconditional control per batch. Other inputs
			// change one field of the previously selected parent.
			in := anchor
			if i == 0 {
				in.Variant = 0
			} else if proposals.IntN(2) == 0 {
				in.Variant = uint8(proposals.IntN(4))
			} else {
				in.Value = int8(proposals.IntN(64) - 32)
			}
			inputs[i] = in
			if err := ctx.Err(); err != nil {
				return result, err
			}
			result.Attempted++
			obs, err := evaluate(ctx, in)
			if err != nil {
				return result, fmt.Errorf("launch %d: %w", result.Attempted, err)
			}
			if len(obs.Blocks) == 0 {
				return result, fmt.Errorf("launch %d: no basic-block feedback", result.Attempted)
			}
			want := in.Reference()
			if obs.Output != want {
				if in.Variant == 0 {
					return result, fmt.Errorf("launch %d: fixed arithmetic control disagreed with reference", result.Attempted)
				}
				if !found[in.Variant] {
					found[in.Variant] = true
					result.Findings = append(result.Findings, Finding{result.Attempted, in, obs.Output, want})
				}
			}
			result.Completed++
			feedback[i] = append([]uint16(nil), obs.Blocks...)
		}

		if cfg.Arm == Shuffled {
			shuffle.Shuffle(batch, func(i, j int) { feedback[i], feedback[j] = feedback[j], feedback[i] })
		}
		// Prefer novel focus in guided and shuffled. Constant sees the
		// same token everywhere. Ties in every arm favor the last input.
		best, bestScore := 0, -1
		for i, blocks := range feedback {
			var score int
			if cfg.Arm != Constant {
				for _, slot := range blocks {
					if !seen[slot] {
						seen[slot] = true
						score++
					}
				}
			}
			if score >= bestScore {
				best, bestScore = i, score
			}
		}
		anchor = inputs[best]
	}
	result.Complete = true
	return result, nil
}
