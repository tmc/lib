package spec

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cuda/kernel"
)

func TestSpecKernelSpecs(t *testing.T) {
	spec, ok := kernel.LookupSpec("spec/mtp_paged_attention")
	if !ok {
		t.Fatal("spec/mtp_paged_attention not registered")
	}
	a := MTPPagedAttention{Name: "mtp_test", NumHeads: 4, KVHeads: 1, HeadDim: 64, PageSize: 16, MaxPages: 4, QTokensPerSeq: 4}
	direct, err := a.Source()
	if err != nil {
		t.Fatal(err)
	}
	viaSpec, err := spec.Source(a)
	if err != nil || direct != viaSpec {
		t.Fatalf("spec/mtp_paged_attention source mismatch: err=%v", err)
	}
	wgmmaCfg := a
	wgmmaCfg.NumHeads = 8
	wgmmaCfg.KVFP8 = true
	wgmmaCfg.WGMMA = true
	if spec.SupportsTarget(wgmmaCfg, "sm_80") || !spec.SupportsTarget(wgmmaCfg, "sm_90a") {
		t.Fatal("unexpected WGMMA target support")
	}
}
