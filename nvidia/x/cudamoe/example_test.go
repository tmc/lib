// SPDX-License-Identifier: Apache-2.0

package cudamoe_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudamoe"
)

func ExampleProjSpecVerifyEpilogueBF16() {
	// 2 draft tokens + 1 bonus verification row (mRows = 3, kCols = 2, vocabSize = 3).
	x := []uint16{
		cudamoe.EncodeBF16(1), cudamoe.EncodeBF16(2), // row 0 -> greedy token 1
		cudamoe.EncodeBF16(0), cudamoe.EncodeBF16(3), // row 1 -> greedy token 2
		cudamoe.EncodeBF16(3), cudamoe.EncodeBF16(0), // row 2 -> greedy token 1
	}
	wVocab := []uint16{
		cudamoe.EncodeBF16(1), cudamoe.EncodeBF16(0), // token 0
		cudamoe.EncodeBF16(2), cudamoe.EncodeBF16(1), // token 1
		cudamoe.EncodeBF16(0), cudamoe.EncodeBF16(2), // token 2
	}
	// Draft proposes [1, 0]; token 0 matches (1 == 1), token 1 mismatches (0 != 2).
	accepted, bonus, targets, err := cudamoe.ProjSpecVerifyEpilogueBF16(x, wVocab, []int32{1, 0}, 3, 2)
	if err != nil {
		panic(err)
	}
	fmt.Printf("accepted=%d bonus=%d targets=%v\n", accepted, bonus, targets)
	// Output:
	// accepted=1 bonus=2 targets=[1 2 1]
}
