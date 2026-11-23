//go:build linux

package main

import (
	"bytes"
	"math"
	"math/rand/v2"
	"testing"
)

func TestCUDAExactGroupedQueryPrep(t *testing.T) {
	r := cudaSynthFoundation(t)
	rng := rand.New(rand.NewPCG(25, 41))
	values := func(count int) []float32 {
		x := make([]float32, count)
		for i := range x {
			x[i] = float32(math.Ldexp(rng.NormFloat64(), i/32%9-6))
		}
		return x
	}
	for n := 2; n <= exactGroupedMaxRows; n++ {
		const rowBytes = cudaQLoraWidth / 32 * 36
		q := values(n*cudaAttentionHeads + 32)
		lora := cudaSynthUpload(t, r, values(n*cudaQLoraWidth))
		scalar, grouped := cudaSynthUpload(t, r, q), cudaSynthUpload(t, r, q)
		scalarPacked, groupedPacked := cudaExpertAllocBytes(t, r, n*rowBytes+32), cudaExpertAllocBytes(t, r, n*rowBytes+32)
		fill := bytes.Repeat([]byte{0xa5}, scalarPacked.Len())
		for _, d := range []func([]byte) error{scalarPacked.CopyFromHost, groupedPacked.CopyFromHost} {
			if err := d(fill); err != nil {
				t.Fatal(err)
			}
		}
		for i := range n {
			head := scalar.Slice(i*cudaAttentionHeads, (i+1)*cudaAttentionHeads)
			if err := r.encodeRMS(head, cudaModelTensor{}, head, 64, false); err != nil {
				t.Fatal(err)
			}
			if err := r.encodeQuantQ81(lora.Slice(i*cudaQLoraWidth, (i+1)*cudaQLoraWidth),
				scalarPacked.Slice(i*rowBytes, (i+1)*rowBytes), cudaQLoraWidth); err != nil {
				t.Fatal(err)
			}
		}
		heads := grouped.Slice(0, n*cudaAttentionHeads)
		if err := r.encodeRMS(heads, cudaModelTensor{}, heads, n*64, false); err != nil {
			t.Fatal(err)
		}
		if err := r.encodeQuantQ81(lora, groupedPacked.Slice(0, n*rowBytes), cudaQLoraWidth); err != nil {
			t.Fatal(err)
		}
		if err := syncStream(r.stream()); err != nil {
			t.Fatal(err)
		}
		want, got := make([]float32, scalar.Len()), make([]float32, grouped.Len())
		if err := scalar.CopyToHost(want); err != nil {
			t.Fatal(err)
		}
		if err := grouped.CopyToHost(got); err != nil {
			t.Fatal(err)
		}
		for i := range got {
			if math.Float32bits(got[i]) != math.Float32bits(want[i]) {
				t.Fatalf("width %d, query word %d: got %08x, want %08x", n, i, math.Float32bits(got[i]), math.Float32bits(want[i]))
			}
			if i >= n*cudaAttentionHeads && got[i] != q[i] {
				t.Fatalf("width %d: changed query guard at word %d", n, i)
			}
		}
		if err := scalarPacked.CopyToHost(fill); err != nil {
			t.Fatal(err)
		}
		for i, b := range fill[n*rowBytes:] {
			if b != 0xa5 {
				t.Fatalf("width %d: changed packing guard at byte %d", n, i)
			}
		}
		cudaQ81CheckBytes(t, groupedPacked, fill)
		t.Logf("width %d: %d query words and %d packed bytes exact; guards intact", n, n*cudaAttentionHeads, n*rowBytes)
	}
}
