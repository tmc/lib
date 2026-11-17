package kv

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func TestKVKernelSpecs(t *testing.T) {
	spec, ok := kernel.LookupSpec("kv/fused_index_store")
	if !ok {
		t.Fatal("kv/fused_index_store not registered")
	}
	cfg := FusedIndexKVStoreSpec{PageBlockSize: 16, HeadDim: 64}
	direct, err := CompileFusedIndexKVStore(cfg)
	if err != nil {
		t.Fatal(err)
	}
	viaSpec, err := spec.Source(cfg)
	if err != nil || direct != viaSpec {
		t.Fatalf("kv/fused_index_store source mismatch: err=%v", err)
	}
}
