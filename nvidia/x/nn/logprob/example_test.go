// SPDX-License-Identifier: Apache-2.0

package logprob_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/nn/logprob"
)

// record scores tokens from logits rows, as an engine or a reference
// would: row p-1 gives the log-probability of tokens[p].
func record(rows [][]float32, tokens []int32) *logprob.Record {
	sc := logprob.Scorer{Vocab: 4, Mode: "raw"}
	pos, err := sc.TeacherForce(rows, tokens, 1)
	if err != nil {
		panic(err)
	}
	return &logprob.Record{
		Schema:   logprob.Schema,
		Sequence: logprob.Sequence{ID: "s0", TokenIDs: tokens, PromptLen: 1},
		Mode:     "raw",
		Pos:      pos,
	}
}

// Example compares a recorded sequence with a reference scoring of the
// same tokens: bit-exact counts first, then the first divergence.
func Example() {
	tokens := []int32{0, 2, 1}
	ref := record([][]float32{{0, 1, 2, 0}, {1, 3, 0, 0}}, tokens)
	got := record([][]float32{{0, 1, 2, 0}, {1, 3.01, 0, 0}}, tokens)

	a, err := logprob.Align(ref, got)
	if err != nil {
		panic(err)
	}
	z := logprob.ZeroDiff(a)
	fmt.Printf("exact %d of %d\n", z.Exact, z.N)
	fd := logprob.FirstDiv(a, 1e-4)
	fmt.Printf("first divergence at position %d (%s)\n", fd.Pos, fd.Pattern)
	// Output:
	// exact 1 of 2
	// first divergence at position 2 (jump)
}

// ExampleCalibrate builds a gate from an A/A comparison and a null
// replicate, then checks a new comparison of the same N against it.
func ExampleCalibrate() {
	tokens := []int32{0, 2, 1}
	ref := record([][]float32{{0, 1, 2, 0}, {1, 3, 0, 0}}, tokens)
	near := func(d float32) *logprob.Record {
		return record([][]float32{{0, 1, 2 + d, 0}, {1, 3 + d, 0, 0}}, tokens)
	}
	aa, _ := logprob.Align(ref, near(0.002))
	null, _ := logprob.Align(ref, near(0.001))
	g, err := logprob.Calibrate(aa, null)
	if err != nil {
		panic(err)
	}
	for _, d := range []float32{0.001, 0.1} {
		a, _ := logprob.Align(ref, near(d))
		r, _ := g.Check(a)
		fmt.Printf("shift %g: pass %v\n", d, r.Pass)
	}
	fmt.Printf("false-fail bound %.2f\n", g.FalseFailBound)
	// Output:
	// shift 0.001: pass true
	// shift 0.1: pass false
	// false-fail bound 0.50
}
