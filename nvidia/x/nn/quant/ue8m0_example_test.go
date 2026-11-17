// SPDX-License-Identifier: Apache-2.0

package quant_test

import (
	"fmt"

	nnquant "github.com/tmc/lib/nvidia/x/nn/quant"
)

func ExampleQuantizeScaleUE8M0() {
	exp := nnquant.QuantizeScaleUE8M0(448.0, 448.0)
	scale := nnquant.DequantizeScaleUE8M0(exp)
	packed, err := nnquant.PackUE8M0([]uint8{exp, exp + 1})
	if err != nil {
		panic(err)
	}
	unpacked, err := nnquant.UnpackUE8M0(packed, 2)
	if err != nil {
		panic(err)
	}
	fmt.Printf("exp=%d scale=%.1f unpacked=%v\n", exp, scale, unpacked)
	// Output:
	// exp=127 scale=1.0 unpacked=[127 128]
}
