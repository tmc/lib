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
		if dram.Basis != tt.dram || tensor.Basis != tt.tensor || dram.known() != (tt.dram != "") || tensor.known() != (tt.tensor != "") {
			t.Errorf("%s: DRAM %+v, tensor %+v; want bases %q and %q", tt.name, dram, tensor, tt.dram, tt.tensor)
		}
	}
}
