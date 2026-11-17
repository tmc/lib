package tcgen05

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda"
	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func TestTCGen05KernelSpecs(t *testing.T) {
	spec, ok := kernel.LookupSpec("tcgen05/gemm")
	if !ok {
		t.Fatal("tcgen05/gemm not registered")
	}
	g := TCGen05GEMM{Name: "tcgen05_gemm_test", N: 128, K: 64, BM: 128, BN: 128, BK: 64, Weight: WeightBF16, Out: cuda.BF16}
	direct, err := g.Source()
	if err != nil {
		t.Fatal(err)
	}
	viaSpec, err := spec.Source(g)
	if err != nil || direct != viaSpec {
		t.Fatalf("tcgen05/gemm source mismatch: err=%v", err)
	}
	if spec.SupportsTarget(g, "sm_90a") || spec.SupportsTarget(g, "sm_100") || !spec.SupportsTarget(g, "sm_100a") {
		t.Fatal("unexpected tcgen05 target admission")
	}
}
