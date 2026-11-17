// SPDX-License-Identifier: Apache-2.0

package quant_test

import (
	"fmt"

	nnquant "github.com/tmc/lib/nvidia/x/nn/quant"
)

func ExamplePackNVFP4Weight() {
	// A 1x64 weight: one 16-element block of 3, the rest 0.75.
	w := make([]float32, 64)
	for i := range w {
		w[i] = 0.75
	}
	for i := range 16 {
		w[i] = 3
	}
	q, err := nnquant.PackNVFP4Weight(w, 1, 64)
	if err != nil {
		panic(err)
	}
	x := make([]float32, 64)
	for i := range x {
		x[i] = 1
	}
	y, err := q.GEMV(x)
	if err != nil {
		panic(err)
	}
	fmt.Printf("packed=%dB scales=%dB tensor_scale=%.6g y=%.4g\n", len(q.Packed), len(q.Scales), q.TensorScale, y[0])
	// Output:
	// packed=32B scales=4B tensor_scale=0.00111607 y=84
}
