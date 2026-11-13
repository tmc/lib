package model

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cudadevicetable"
	"github.com/tmc/lib/nvidia/x/cudadtype"
)

// TestCompileExtendedLayerSM100ADevice checks that an sm_100a part the
// roofline tables lack is lowered for its own SM count, not another
// device's.
func TestCompileExtendedLayerSM100ADevice(t *testing.T) {
	prof, err := cudadevicetable.LookupProfile("sm_100a")
	if err != nil {
		t.Fatal(err)
	}
	cfg := ArchConfig{
		HiddenSize:        64,
		IntermediateSize:  128,
		NumHiddenLayers:   2,
		NumAttentionHeads: 4,
		NumKeyValueHeads:  2,
		HeadDim:           16,
		RMSNormEps:        1e-5,
		WeightDType:       cudadtype.BF16,
		KVDType:           cudadtype.BF16,
	}
	const dev = "NVIDIA B200"
	if _, err := CompileLayer(cfg, 2, 64, dev); err == nil {
		t.Fatalf("CompileLayer(%q) succeeded; the test needs a part the roofline tables lack", dev)
	}
	bundle, err := CompileExtendedLayer(cfg, ExtendedArchOptions{Device: dev, BatchM: 2, SeqLen: 64})
	if err != nil {
		t.Fatalf("CompileExtendedLayer: %v", err)
	}
	if bundle.Base.Device != dev {
		t.Errorf("Base.Device = %q, want %q", bundle.Base.Device, dev)
	}
	gemms := 0
	for _, k := range bundle.Base.Plan.Kernels {
		if k.GEMM == nil {
			continue
		}
		gemms++
		if k.GEMM.SMs != int(prof.SMs.Value) {
			t.Errorf("%s: lowered for %d SMs, want sm_100a's %d", k.GEMM.Name, k.GEMM.SMs, prof.SMs.Value)
		}
	}
	if gemms == 0 {
		t.Fatal("plan has no skinny gemm to check")
	}
}
