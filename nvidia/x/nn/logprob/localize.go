// SPDX-License-Identifier: Apache-2.0

package logprob

import (
	"errors"
	"fmt"
	"math"
)

// A Block is one stage of a forward pass at one position: its input and
// output activations. Name identifies it ("embed", "layer.3",
// "final_norm", "lm_head"); both traces must use the same names in the
// same order.
type Block struct {
	Name   string    `json:"name"`
	Input  []float32 `json:"input"`
	Output []float32 `json:"output"`
}

// A Trace is the blocks of one position, in execution order.
type Trace struct {
	Pos    int     `json:"pos"`
	Blocks []Block `json:"blocks"`
}

// A Blame is the verdict of [Localize].
type Blame struct {
	Pos   int    `json:"pos"`
	Block string `json:"block"`
	Index int    `json:"index"`
	// Verdict is "none" (every output agrees), "operator" (the block's
	// inputs agree and its output does not), or "input" (the block's
	// inputs already differ although the previous block's outputs agree:
	// the data between blocks, such as a packing mask or a cache read).
	Verdict string `json:"verdict"`
	// InMax and OutMax are max |Δ| of the block's input and output.
	InMax  float64 `json:"in_max"`
	OutMax float64 `json:"out_max"`
}

// Localize returns the earliest block of ref and got whose input or
// output differs by more than tol. It blames an operator only when its
// inputs agree within tol.
func Localize(ref, got Trace, tol float64) (Blame, error) {
	if len(ref.Blocks) != len(got.Blocks) {
		return Blame{}, fmt.Errorf("traces have %d and %d blocks", len(ref.Blocks), len(got.Blocks))
	}
	if len(ref.Blocks) == 0 {
		return Blame{}, errors.New("empty traces")
	}
	for i := range ref.Blocks {
		r, g := ref.Blocks[i], got.Blocks[i]
		if r.Name != g.Name {
			return Blame{}, fmt.Errorf("block %d: %q vs %q", i, r.Name, g.Name)
		}
		in, err := maxAbsDiff(r.Input, g.Input)
		if err != nil {
			return Blame{}, fmt.Errorf("block %s input: %w", r.Name, err)
		}
		out, err := maxAbsDiff(r.Output, g.Output)
		if err != nil {
			return Blame{}, fmt.Errorf("block %s output: %w", r.Name, err)
		}
		b := Blame{Pos: ref.Pos, Block: r.Name, Index: i, InMax: in, OutMax: out}
		switch {
		case !(in <= tol):
			b.Verdict = "input"
			return b, nil
		case !(out <= tol):
			b.Verdict = "operator"
			return b, nil
		}
	}
	last := len(ref.Blocks) - 1
	return Blame{Pos: ref.Pos, Block: ref.Blocks[last].Name, Index: last, Verdict: "none"}, nil
}

func maxAbsDiff(a, b []float32) (float64, error) {
	if len(a) != len(b) {
		return 0, fmt.Errorf("lengths %d and %d", len(a), len(b))
	}
	var m float64
	for i := range a {
		if math.Float32bits(a[i]) == math.Float32bits(b[i]) {
			continue
		}
		d := math.Abs(float64(a[i]) - float64(b[i]))
		if !(d <= m) {
			m = d
			if math.IsNaN(d) {
				return math.NaN(), nil
			}
		}
	}
	return m, nil
}
