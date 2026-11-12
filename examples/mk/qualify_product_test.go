package main

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

// TestParseHardwareSnapshotL4 checks that an L4 is recognised by product
// and takes cudaroofline's L4 ceilings, not the sm_89 (L40S) defaults, and
// that it gets no FP8 peak, which the table does not hold for it.
func TestParseHardwareSnapshotL4(t *testing.T) {
	c, err := cudaroofline.LookupDeviceCeiling("NVIDIA L4", cudaroofline.DeviceResident)
	if err != nil {
		t.Fatal(err)
	}
	bf16, _, err := cudaroofline.NewModelWithCeiling(c).PeakTFLOPSFor(cudaroofline.BF16Tensor)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"NVIDIA L4", "nvidia  l4"} {
		snap, err := ParseHardwareSnapshot(RawHardwareInputs{NvidiaSmiQ: "Attached GPUs : 1\n    Product Name : " + name + "\n"})
		if err != nil {
			t.Fatal(err)
		}
		if snap.Arch != "sm_89" || snap.MemBandwidthGBs != c.PeakMemoryGBps || snap.PeakBF16TFLOPS != bf16 || snap.PeakFP8TFLOPS != 0 {
			t.Errorf("%q: arch %q bw %v bf16 %v fp8 %v; want sm_89 %v %v 0", name, snap.Arch, snap.MemBandwidthGBs, snap.PeakBF16TFLOPS, snap.PeakFP8TFLOPS, c.PeakMemoryGBps, bf16)
		}
		if snap.CeilingSource != "cudaroofline NVIDIA L4" {
			t.Errorf("%q: CeilingSource = %q", name, snap.CeilingSource)
		}
	}
	// An L40S is still the sm_89 defaults.
	snap, err := ParseHardwareSnapshot(RawHardwareInputs{NvidiaSmiQ: "Attached GPUs : 1\n    Product Name : NVIDIA L40S\n"})
	if err != nil {
		t.Fatal(err)
	}
	if snap.MemBandwidthGBs != 864 || snap.CeilingSource != "" {
		t.Errorf("L40S: bw %v source %q, want 864 and none", snap.MemBandwidthGBs, snap.CeilingSource)
	}
}
