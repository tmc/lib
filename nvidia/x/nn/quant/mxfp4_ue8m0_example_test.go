// SPDX-License-Identifier: Apache-2.0

package quant_test

import (
	"fmt"

	nnquant "github.com/tmc/lib/nvidia/x/nn/quant"
)

func ExamplePackOCPBlocks() {
	src := make([]float32, 32)
	src[0], src[1] = 6.0, -3.0
	packed, err := nnquant.PackOCPBlocks(src)
	if err != nil {
		panic(err)
	}
	unpacked, err := nnquant.UnpackOCPBlocks(packed, 32)
	if err != nil {
		panic(err)
	}
	fmt.Printf("bytes=%d scaleExp=%d firstTwo=[%.1f %.1f]\n",
		len(packed), packed[16], unpacked[0], unpacked[1])
	// Output:
	// bytes=17 scaleExp=127 firstTwo=[6.0 -3.0]
}
