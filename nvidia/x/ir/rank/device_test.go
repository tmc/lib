package rank

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/diag"
)

func TestMeasuredRates(t *testing.T) {
	peaks := func(p diag.Provenance) map[diag.Precision]diag.PrecisionPeak {
		return map[diag.Precision]diag.PrecisionPeak{diag.BF16Tensor: {PeakTFLOPS: 100, Provenance: p}}
	}
	for _, tt := range []struct {
		name         string
		c            diag.Ceiling
		dram, tensor Basis
	}{
		{"both measured", diag.Ceiling{PeakMemoryGBps: 200, MemoryProvenance: diag.Measured, PrecisionPeaks: peaks(diag.Measured)}, Measured, Measured},
		{"datasheet bandwidth", diag.Ceiling{PeakMemoryGBps: 200, MemoryProvenance: diag.Unverified, PrecisionPeaks: peaks(diag.Measured)}, "", Measured},
		{"datasheet tensor peak", diag.Ceiling{PeakMemoryGBps: 200, MemoryProvenance: diag.Measured, PrecisionPeaks: peaks(diag.Unverified)}, Measured, ""},
		{"no tensor peak", diag.Ceiling{PeakMemoryGBps: 200, MemoryProvenance: diag.Measured}, Measured, ""},
	} {
		dram, tensor := measuredRates(tt.c)
		bf16 := tensor[diag.BF16Tensor]
		if dram.Basis != tt.dram || bf16.Basis != tt.tensor || dram.known() != (tt.dram != "") || bf16.known() != (tt.tensor != "") {
			t.Errorf("%s: DRAM %+v, tensor %+v; want bases %q and %q", tt.name, dram, tensor, tt.dram, tt.tensor)
		}
		// A record at one precision gives no rate at another.
		if r, ok := tensor[diag.FP16Tensor]; ok || r.known() {
			t.Errorf("%s: fp16 tensor rate %+v from a ceiling that records only bf16", tt.name, r)
		}
	}
}
