// SPDX-License-Identifier: Apache-2.0

package spec_test

import (
	"fmt"

	nnspec "github.com/tmc/lib/nvidia/x/nn/spec"
)

func ExampleComputeSeqlensQByConfidenceCPU() {
	prob := [][]float32{
		{0.9, 0.8, 0.5},
		{0.8, 0.5, 0.5},
		{0.7, 0.2, 0.1},
	}
	seqlensQ, cuSeqlensQ, err := nnspec.ComputeSeqlensQByConfidenceCPU(prob, nil, 6, 3)
	if err != nil {
		panic(err)
	}
	fmt.Printf("seqlensQ=%v cuSeqlensQ=%v\n", seqlensQ, cuSeqlensQ)
	// Output:
	// seqlensQ=[3 2 1] cuSeqlensQ=[0 3 5 6]
}
