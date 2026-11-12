package kernelrank

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

func TestMeasuredRates(t *testing.T) {
	peaks := func(p cudaroofline.Provenance) map[cudaroofline.Precision]cudaroofline.PrecisionPeak {
		return map[cudaroofline.Precision]cudaroofline.PrecisionPeak{cudaroofline.BF16Tensor: {PeakTFLOPS: 100, Provenance: p}}
	}
	for _, tt := range []struct {
		name         string
		c            cudaroofline.Ceiling
		dram, tensor Basis
	}{
		{"both measured", cudaroofline.Ceiling{PeakMemoryGBps: 200, MemoryProvenance: cudaroofline.Measured, PrecisionPeaks: peaks(cudaroofline.Measured)}, Measured, Measured},
		{"datasheet bandwidth", cudaroofline.Ceiling{PeakMemoryGBps: 200, MemoryProvenance: cudaroofline.Unverified, PrecisionPeaks: peaks(cudaroofline.Measured)}, "", Measured},
		{"datasheet tensor peak", cudaroofline.Ceiling{PeakMemoryGBps: 200, MemoryProvenance: cudaroofline.Measured, PrecisionPeaks: peaks(cudaroofline.Unverified)}, Measured, ""},
		{"no tensor peak", cudaroofline.Ceiling{PeakMemoryGBps: 200, MemoryProvenance: cudaroofline.Measured}, Measured, ""},
	} {
		dram, tensor := measuredRates(tt.c)
		bf16 := tensor[cudaroofline.BF16Tensor]
		if dram.Basis != tt.dram || bf16.Basis != tt.tensor || dram.known() != (tt.dram != "") || bf16.known() != (tt.tensor != "") {
			t.Errorf("%s: DRAM %+v, tensor %+v; want bases %q and %q", tt.name, dram, tensor, tt.dram, tt.tensor)
		}
		// A record at one precision gives no rate at another.
		if r, ok := tensor[cudaroofline.FP16Tensor]; ok || r.known() {
			t.Errorf("%s: fp16 tensor rate %+v from a ceiling that records only bf16", tt.name, r)
		}
	}
}
