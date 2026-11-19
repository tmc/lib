// SPDX-License-Identifier: Apache-2.0

package kvquant_test

import (
	"fmt"
	"math"

	"github.com/tmc/lib/nvidia/x/nn/kvquant"
)

func Example() {
	const (
		n = 16
		d = 16
	)
	q := make([]float32, d)
	k := make([]float32, n*d)
	v := make([]float32, n*d)
	for j := 0; j < d; j++ {
		q[j] = 1.0
	}
	for i := 0; i < n; i++ {
		for j := 0; j < d; j++ {
			k[i*d+j] = float32(i%4) * 0.25
			v[i*d+j] = float32(i) * 0.1
		}
	}

	ref, err := kvquant.AttentionFP64(q, k, v, n, d)
	if err != nil {
		panic(err)
	}
	out, err := kvquant.DecodeAttention(q, k, v, n, d, kvquant.DefaultAttentionConfig(kvquant.NVFP4))
	if err != nil {
		panic(err)
	}
	fmt.Printf("ok=%v\n", math.Abs(float64(out[0])-ref[0]) < 0.05)
	// Output:
	// ok=true
}

func ExampleQuantizeNVFP4() {
	src := make([]float32, 16)
	for i := range src {
		src[i] = float32(i-8) * 0.5
	}
	b, err := kvquant.QuantizeNVFP4(src)
	if err != nil {
		panic(err)
	}
	got, err := b.Dequantize()
	if err != nil {
		panic(err)
	}
	fmt.Printf("format=%s blocks=%d len=%d\n", b.Format, len(b.Scales), len(got))
	// Output:
	// format=nvfp4 blocks=1 len=16
}

func ExampleQuantizeDualQuery() {
	q := make([]float32, 16)
	q[0] = 6.0
	for i := 1; i < 16; i++ {
		q[i] = 0.35
	}
	dq, err := kvquant.QuantizeDualQuery(q, kvquant.NVFP4)
	if err != nil {
		panic(err)
	}
	q1, _ := dq.First.Dequantize()
	q2, _ := dq.Second.Dequantize()
	fmt.Printf("single=%.2f dual=%.2f\n", q1[1], q1[1]+q2[1])
	// Output:
	// single=0.50 dual=0.35
}
