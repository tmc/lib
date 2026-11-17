package moe

import (
	"math"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
	"github.com/tmc/lib/nvidia/x/nn/ref"
)

func TestKernelSpecsAndRefTopK(t *testing.T) {
	spec, ok := kernel.LookupSpec("moe/gather")
	if !ok {
		t.Fatal("moe/gather not registered")
	}
	direct, err := GatherSource(16)
	if err != nil {
		t.Fatal(err)
	}
	viaSpec, err := spec.Source(16)
	if err != nil || direct != viaSpec {
		t.Fatalf("moe/gather source mismatch: err=%v", err)
	}
	ids, weights := ref.RowTopKSoftmaxFloat64([]float64{0.1, 0.7, 0.2, 0.5}, nil, 1, 4, 2, true, 0, 1.0)
	if ids[0] != 1 || ids[1] != 3 {
		t.Fatalf("ids = %v, want [1 3]", ids)
	}
	if math.Abs((weights[0]+weights[1])-1.0) > 1e-12 {
		t.Fatalf("weights sum = %v, want 1.0", weights[0]+weights[1])
	}
}
