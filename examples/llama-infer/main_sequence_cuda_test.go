//go:build !darwin && !tpu

package main

import (
	"testing"

	cudakv "github.com/tmc/lib/nvidia/x/nn/kv"
)

// TestMainSequence checks that the single-stream sequence a nil-cache call
// falls back to carries the cache the engine was compiled with. The batched
// prefill once dropped the fp8 cache here and refused every fp8 prompt as
// having a nil cache. No device is needed: each engine already holds its cache.
func TestMainSequence(t *testing.T) {
	dense := new(cudakv.Cache)
	paged := new(pagedSequence)
	fp8 := new(cudakv.FP8Cache)
	tests := []struct {
		name string
		eng  *ModelEngine
		want SequenceKVCache
	}{
		{"dense", &ModelEngine{kvCache: dense}, SequenceKVCache{Cache: dense}},
		{"paged", &ModelEngine{paged: new(pagedKVRuntime), pagedMain: paged}, SequenceKVCache{paged: paged}},
		{"fp8", &ModelEngine{fp8: new(fp8KVRuntime), fp8Main: fp8}, SequenceKVCache{fp8: fp8}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := tt.eng.mainSequence()
			if err != nil {
				t.Fatal(err)
			}
			if !got.usable() {
				t.Fatal("main sequence is not usable")
			}
			if *got != tt.want {
				t.Errorf("main sequence = %+v, want %+v", *got, tt.want)
			}
		})
	}
}
