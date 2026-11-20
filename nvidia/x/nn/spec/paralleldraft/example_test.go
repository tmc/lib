// SPDX-License-Identifier: Apache-2.0

package paralleldraft_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/nn/spec"
	"github.com/tmc/lib/nvidia/x/nn/spec/paralleldraft"
)

// Example runs the bookkeeping of one DNeo-style round on toy sizes: encode
// the prefix with MoFA, build the block and its mask, verify the drafted
// tokens and commit the result. The backbone and head are elided.
func Example() {
	const width = 2
	// Features of the prompt's three positions at two target layers.
	j, _ := paralleldraft.NewJournal(2, width)
	j.Append([]float32{
		1, 1, 3, 3,
		2, 2, 4, 4,
		0, 1, 2, 3,
	})
	weights, _ := paralleldraft.MoFAWeights([]float32{0, 0}, nil)
	context, _ := paralleldraft.MoFA(j.Prefix(), weights, width)
	fmt.Println("context:", context)

	const block = 4
	tokens := paralleldraft.BlockTokens(42, 99, block)
	positions := paralleldraft.BlockPositions(j.Len(), block)
	mask := paralleldraft.Mask(j.Len(), 0, block, paralleldraft.PrefixOnly)
	fmt.Println("block:", tokens, positions, len(mask[0]), "keys")

	// The drafter proposed three tokens; the target, run on the anchor and
	// the proposal, predicted these four.
	draft := []int32{7, 8, 9}
	target := []int32{7, 8, 5, 6}
	res := spec.VerifyGreedy(target, draft)
	fmt.Println("accepted:", res.AcceptedCount, "bonus:", res.BonusToken)

	// The target's features for the anchor and the three draft rows.
	verified := []float32{
		5, 5, 5, 5,
		6, 6, 6, 6,
		7, 7, 7, 7,
		8, 8, 8, 8,
	}
	j.Commit(verified, res.AcceptedCount)
	_, memory := j.Memory()
	fmt.Println("prefix:", j.Len(), "memory positions:", memory)

	// Output:
	// context: [2 2 3 3 1 2]
	// block: [42 99 99 99] [3 4 5 6] 7 keys
	// accepted: 2 bonus: 5
	// prefix: 6 memory positions: [6]
}
