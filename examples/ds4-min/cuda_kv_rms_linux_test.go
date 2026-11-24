//go:build linux

package main

import (
	"math"
	"math/rand"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
)

func TestCUDAOrderedKVNorm(t *testing.T) {
	r := cudaSynthFoundation(t)
	if r.major != 12 || r.minor != 1 {
		t.Skip("ordered KV RMS is admitted on GB10")
	}
	const rows = 128
	const guard = 16
	const canary = 0x3f5d7082
	rng := rand.New(rand.NewSource(17323))
	weight := cudaSynthTensor(t, r, "kv-norm", 0, []uint64{cudaKVWidth},
		float32Bytes(cudaSynthVector(rng, cudaKVWidth, 2)))
	raw := cudaSynthUpload(t, r, cudaSynthVector(rng, rows*cudaKVWidth, 7))
	query := cudaSynthUpload(t, r, cudaSynthVector(rng, cudaQLoraWidth, 3))
	queryOut := cudaTestAlloc(t, r, cudaQLoraWidth)
	scalar := cudaTestAlloc(t, r, rows*cudaKVWidth)
	legacy := cudaTestAlloc(t, r, rows*cudaKVWidth)
	ordered := cudaTestAlloc(t, r, rows*cudaKVWidth+2*guard)
	poison := make([]float32, ordered.Len())
	for i := range poison {
		poison[i] = math.Float32frombits(canary)
	}
	must := func(err error) {
		t.Helper()
		if err != nil {
			t.Fatal(err)
		}
	}

	for p := range rows {
		lo, hi := p*cudaKVWidth, (p+1)*cudaKVWidth
		must(r.encodeRMSPair(query, cudaModelTensor{}, queryOut, raw.Slice(lo, hi), weight, scalar.Slice(lo, hi)))
	}
	must(r.encodeRMS(raw, weight, legacy, rows, true))
	must(syncStream(r.stream()))
	want, control := cudaTestRead(t, scalar), cudaTestRead(t, legacy)
	differences := 0
	for i, v := range want {
		if math.Float32bits(v) != math.Float32bits(control[i]) {
			differences++
		}
	}
	if differences == 0 {
		t.Fatal("fixture failed to distinguish the old 256-thread sum")
	}

	for _, n := range []int{1, 5, rows} {
		words := n * cudaKVWidth
		must(ordered.CopyFromHost(poison))
		must(r.encodeKVNormOrdered(raw.Slice(0, words), weight, ordered.Slice(guard, guard+words)))
		must(syncStream(r.stream()))
		got := cudaTestRead(t, ordered)
		for i, v := range got {
			bits := uint32(canary)
			if i >= guard && i < guard+words {
				wantValue := want[i-guard]
				if math.IsNaN(float64(wantValue)) || math.IsInf(float64(wantValue), 0) {
					t.Fatalf("row count %d reference word %d is nonfinite", n, i-guard)
				}
				bits = math.Float32bits(wantValue)
			}
			if gotBits := math.Float32bits(v); gotBits != bits {
				t.Fatalf("row count %d word %d = %#08x, want %#08x", n, i, gotBits, bits)
			}
		}
	}
	var empty cuda.Slice[float32]
	if err := r.encodeKVNormOrdered(empty, weight, empty); err == nil {
		t.Fatal("ordered KV RMS accepted empty input")
	}
	t.Logf("legacy differed at %d of %d values; ordered rows 1, 5 and 128 matched the scalar RMS and guards", differences, len(want))
}
