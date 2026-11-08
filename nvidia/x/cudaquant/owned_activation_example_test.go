// SPDX-License-Identifier: Apache-2.0

package cudaquant_test

import (
	"fmt"

	"github.com/tmc/lib/nvidia/x/cudaquant"
)

func ExampleNewActivationLayout() {
	layout, err := cudaquant.NewActivationLayout(cudaquant.ActFormatMXFP8Block32, 2, 64, cudaquant.RoundNearestEven)
	if err != nil {
		panic(err)
	}
	fmt.Printf("format=%s stride=%d block=%d scaleStride=%d rounding=%s\n",
		layout.Format, layout.RowStrideBytes, layout.ScaleBlockSize, layout.ScaleStride, layout.Rounding)
	// Output:
	// format=mxfp8_e4m3_ue8m0_b32 stride=64 block=32 scaleStride=2 rounding=round_nearest_even
}

func ExampleQuantizeActivation() {
	layout, err := cudaquant.NewActivationLayout(cudaquant.ActFormatMXFP8Block32, 1, 32, cudaquant.RoundNearestEven)
	if err != nil {
		panic(err)
	}
	input := make([]float32, 32)
	for i := range input {
		input[i] = float32((i%4)+1) * 16.0
	}
	act, err := cudaquant.QuantizeActivation(input, layout)
	if err != nil {
		panic(err)
	}
	deq, err := act.DequantizeFloat32()
	if err != nil {
		panic(err)
	}
	if err := act.Release(); err != nil {
		panic(err)
	}
	fmt.Printf("deq0=%.1f deq1=%.1f scales=%d released=%v\n",
		deq[0], deq[1], len(act.UE8M0Scales), act.Released())
	// Output:
	// deq0=16.0 deq1=32.0 scales=1 released=true
}
