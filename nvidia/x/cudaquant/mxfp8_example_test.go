// SPDX-License-Identifier: Apache-2.0

package cudaquant_test

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/cudadtype"
	"github.com/tmc/lib/nvidia/x/cudaquant"
)

// This example quantizes two blocks of float32 values to MXFP8: one whose
// largest magnitude is 3, and one of zeros, which gets scale 0 and keeps
// the sign of its negative zero.
func ExampleQuantizeMXFP8() {
	src := make([]byte, 4*64)
	for i, v := range map[int]float32{0: 3, 1: -0.75, 2: 0.1, 33: float32(math.Copysign(0, -1))} {
		binary.LittleEndian.PutUint32(src[4*i:], math.Float32bits(v))
	}
	q, scales := make([]byte, 64), make([]byte, 2)
	if _, err := cudaquant.QuantizeMXFP8(q, scales, src, cudadtype.F32); err != nil {
		fmt.Println(err)
		return
	}
	out := make([]float32, 64)
	if err := cudaquant.DequantizeMXFP8(out, q, scales); err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("scales %v\n", scales)
	fmt.Printf("codes %x %x\n", q[:3], q[32:34])
	fmt.Println(out[:3], out[32:34])
	// Output:
	// scales [120 0]
	// codes 7cec55 0080
	// [3 -0.75 0.1015625] [0 -0]
}
