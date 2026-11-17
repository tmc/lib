package attn

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func TestKernelSpecsDualCallPaths(t *testing.T) {
	spec, ok := kernel.LookupSpec("attn/rmsnorm_gemv")
	if !ok {
		t.Fatal("attn/rmsnorm_gemv not registered")
	}
	direct := EmitEGraphRMSNormGEMV("fused_rmsnorm_gemv", "float", "eps", "EG_TO_F32(weight[i])")
	viaSpec, err := spec.Source("fused_rmsnorm_gemv")
	if err != nil {
		t.Fatalf("spec.Source: %v", err)
	}
	if direct != viaSpec || !strings.Contains(viaSpec, "fused_rmsnorm_gemv") {
		t.Fatalf("call path mismatch")
	}
	if !spec.SupportsTarget(nil, "sm_90a") {
		t.Fatal("expected sm_90a support")
	}
	out, err := spec.Reference(nil, []float64{3, 4}, []float64{1, 1})
	if err != nil || len(out) != 2 {
		t.Fatalf("spec.Reference: out=%v err=%v", out, err)
	}
}
