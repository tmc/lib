package quant

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func TestQuantKernelSpecs(t *testing.T) {
	spec, ok := kernel.LookupSpec("quant/rmsnorm_q8_1")
	if !ok {
		t.Fatal("quant/rmsnorm_q8_1 not registered")
	}
	src, err := spec.Source(nil)
	if err != nil || src != RMSNormQ8_1Source() {
		t.Fatalf("quant/rmsnorm_q8_1 source mismatch: err=%v", err)
	}
	in := make([]float64, 32)
	for i := range in {
		in[i] = float64(i + 1)
	}
	out, err := spec.Reference(nil, in)
	if err != nil || len(out) != 32 {
		t.Fatalf("spec.Reference: out=%v err=%v", len(out), err)
	}
}
