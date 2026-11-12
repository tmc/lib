package main

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

// TestParseHardwareSnapshotL4 checks that an L4 is recognised by product
// and takes cudaroofline's L4 ceilings, including the datasheet's dense FP8
// peak, and that an L40S, which cudaroofline does not hold, takes only its
// datasheet bandwidth from cudadevicetable.
func TestParseHardwareSnapshotL4(t *testing.T) {
	c, err := cudaroofline.LookupDeviceCeiling("NVIDIA L4", cudaroofline.DeviceResident)
	if err != nil {
		t.Fatal(err)
	}
	bf16, _, err := cudaroofline.NewModelWithCeiling(c).PeakTFLOPSFor(cudaroofline.BF16Tensor)
	if err != nil {
		t.Fatal(err)
	}
	fp8, _, err := cudaroofline.NewModelWithCeiling(c).PeakTFLOPSFor(cudaroofline.FP8Tensor)
	if err != nil {
		t.Fatal(err)
	}
	for _, name := range []string{"NVIDIA L4", "nvidia  l4"} {
		snap, err := ParseHardwareSnapshot(RawHardwareInputs{NvidiaSmiQ: "Attached GPUs : 1\n    Product Name : " + name + "\n"})
		if err != nil {
			t.Fatal(err)
		}
		if snap.Arch != "sm_89" || snap.MemBandwidthGBs != c.PeakMemoryGBps || snap.PeakBF16TFLOPS != bf16 || snap.PeakFP8TFLOPS != fp8 {
			t.Errorf("%q: arch %q bw %v bf16 %v fp8 %v; want sm_89 %v %v %v", name, snap.Arch, snap.MemBandwidthGBs, snap.PeakBF16TFLOPS, snap.PeakFP8TFLOPS, c.PeakMemoryGBps, bf16, fp8)
		}
		if snap.CeilingSource != "cudaroofline NVIDIA L4" {
			t.Errorf("%q: CeilingSource = %q", name, snap.CeilingSource)
		}
	}
	// An L40S has its datasheet bandwidth and no peaks.
	snap, err := ParseHardwareSnapshot(RawHardwareInputs{NvidiaSmiQ: "Attached GPUs : 1\n    Product Name : NVIDIA L40S\n"})
	if err != nil {
		t.Fatal(err)
	}
	if snap.MemBandwidthGBs != 864 || snap.PeakFP8TFLOPS != 0 || snap.CeilingSource != "cudadevicetable L40S" || snap.CeilingUnknown == "" {
		t.Errorf("L40S: bw %v fp8 %v source %q unknown %q, want 864, 0, cudadevicetable L40S and a reason", snap.MemBandwidthGBs, snap.PeakFP8TFLOPS, snap.CeilingSource, snap.CeilingUnknown)
	}
}
