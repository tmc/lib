//go:build linux

package main

import (
	"bytes"
	"slices"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestCUDAExactGroupedQueryViews(t *testing.T) {
	f := cudaSynthFoundation(t)
	r := &cudaRuntime{cudaFoundation: f, batch: new(cudaBatchResources)}
	d := &r.batch.dense
	var scalar cudaTokenState
	var row cudaTokenState
	tests := []struct {
		name            string
		src, dst, local *cuda.Slice[float32]
		width           int
	}{
		{"query LoRA", &d.qLora, &scalar.qLora, &row.qLora, cudaQLoraWidth},
		{"raw KV", &d.kvRaw, &scalar.kvRaw, &row.kvRaw, cudaKVWidth},
		{"current KV", &d.kvCur, &scalar.kvCur, &row.kvCur, cudaKVWidth},
		{"query heads", &d.qHeads, &scalar.qHeads, &row.qHeads, cudaAttentionHeads},
	}
	for j, tt := range tests {
		values := make([]float32, 2*tt.width)
		for i := range values {
			values[i] = float32(1 + j*len(values) + i)
		}
		*tt.src = cudaSynthUpload(t, f, values)
		*tt.dst = cudaSynthUpload(t, f, make([]float32, tt.width))
	}
	const packed = cudaQLoraWidth / 32 * 36
	a := cuda.NewArena(f.device)
	t.Cleanup(func() {
		if err := a.Close(); err != nil {
			t.Error(err)
		}
	})
	d.q81QLora = cuda.AllocIn[byte](a, "batch LoRA", 2*packed)
	scalar.q80Input = cuda.AllocIn[byte](a, "scalar scratch", 2*packed)
	if err := a.Err(); err != nil {
		t.Fatal(err)
	}
	if err := d.q81QLora.CopyFromHost(append(bytes.Repeat([]byte{11}, packed), bytes.Repeat([]byte{22}, packed)...)); err != nil {
		t.Fatal(err)
	}
	if err := scalar.q80Input.CopyFromHost(bytes.Repeat([]byte{77}, 2*packed)); err != nil {
		t.Fatal(err)
	}

	row = scalar
	if err := r.bindExactGroupedQueryBRow(&row, 0, false); err != nil {
		t.Fatal(err)
	}
	for _, tt := range tests {
		if tt.local.Ptr() != tt.src.Ptr() || tt.local.Len() != tt.width {
			t.Fatalf("%s did not bind the first batch row", tt.name)
		}
		if got := cudaTestRead(t, *tt.dst); !slices.Equal(got, make([]float32, tt.width)) {
			t.Fatalf("%s changed scalar scratch while binding batch views", tt.name)
		}
	}
	row = scalar
	if err := r.bindExactGroupedQueryBRow(&row, 1, true); err != nil {
		t.Fatal(err)
	}
	if err := syncStream(f.stream()); err != nil {
		t.Fatal(err)
	}
	for _, tt := range tests {
		if tt.local.Ptr() != tt.dst.Ptr() ||
			!slices.Equal(cudaTestRead(t, *tt.dst), cudaTestRead(t, tt.src.Slice(tt.width, 2*tt.width))) {
			t.Fatalf("%s did not preserve the terminal scalar allocation and row contents", tt.name)
		}
	}
	got := make([]byte, 2*packed)
	if err := scalar.q80Input.CopyToHost(got); err != nil {
		t.Fatal(err)
	}
	if !bytes.Equal(got[:packed], bytes.Repeat([]byte{22}, packed)) ||
		!bytes.Equal(got[packed:], bytes.Repeat([]byte{77}, packed)) {
		t.Fatal("terminal packed copy changed the wrong region")
	}
}
