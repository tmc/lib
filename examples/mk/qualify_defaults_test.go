package main

import (
	"strings"
	"testing"
)

// TestArchDefaultsRefuseUnknown checks that a snapshot takes only the device
// tables' figures for its own product: a GPU whose architecture is not
// recognized gets nothing, an A100 or H100 gets its datasheet bandwidth and
// no FP8 peak (no table cites one), and an H200 gets cudaroofline's entry.
func TestArchDefaultsRefuseUnknown(t *testing.T) {
	tests := []struct {
		name     string
		product  string
		wantArch string
		wantBW   float64
		wantFP8  float64
	}{
		{"unknown gpu", "NVIDIA RTX 9999", "", 0, 0},
		{"empty name", "", "", 0, 0},
		{"a100", "NVIDIA A100-SXM4-80GB", "sm_80", 2039, 0},
		{"h100", "NVIDIA H100 SXM", "sm_90a", 3350, 0},
		{"h200", "NVIDIA H200", "sm_90a", 2740.48, 1979},
		{"gb10", "NVIDIA GB10", "sm_121a", 239.6, 0},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			snap, err := ParseHardwareSnapshot(RawHardwareInputs{NvidiaSmiQ: "Attached GPUs : 1\n    Product Name : " + tt.product + "\n"})
			if err != nil {
				t.Fatal(err)
			}
			if snap.Arch != tt.wantArch || snap.MemBandwidthGBs != tt.wantBW || snap.PeakFP8TFLOPS != tt.wantFP8 {
				t.Fatalf("arch %q bw %v fp8 %v, want %q %v %v", snap.Arch, snap.MemBandwidthGBs, snap.PeakFP8TFLOPS, tt.wantArch, tt.wantBW, tt.wantFP8)
			}
			_, err = CalibrateRoofline(snap, 0, 0, 0, []int{1})
			if (err == nil) != (tt.wantFP8 > 0) {
				t.Errorf("CalibrateRoofline error = %v, want error %v", err, tt.wantFP8 == 0)
			}
		})
	}
}

// TestHardwareRooflineParamsNoFP8Peak checks that Normalize fills only
// what the device tables hold for the named device, and refuses an
// architecture whose products differ, a part with no FP8 peak, and EP over
// NVLink on GB10, which has none, instead of planning with another part's
// figures.
func TestHardwareRooflineParamsNoFP8Peak(t *testing.T) {
	for _, tt := range []struct {
		p       HardwareRooflineParams
		wantErr string
	}{
		{HardwareRooflineParams{}, "no architecture"},
		{HardwareRooflineParams{Arch: "sm_80"}, "differ in bandwidth"},
		{HardwareRooflineParams{Arch: "sm_90a"}, "differ in bandwidth"},
		{HardwareRooflineParams{Arch: "sm_90a", Device: "NVIDIA H100 SXM"}, "no FP8 peak"},
		{HardwareRooflineParams{Arch: "sm_103a"}, "differ in bandwidth"},
		{HardwareRooflineParams{Arch: "sm_103a", Device: "NVIDIA GB300"}, "no FP8 peak"},
		{HardwareRooflineParams{Arch: "sm_103a", Device: "NVIDIA GB300 Max-Q"}, "no FP8 peak"},
		{HardwareRooflineParams{Arch: "sm_121a"}, "no FP8 peak"},
		{HardwareRooflineParams{Arch: "sm_121a", TFLOPS: 100, EPDegree: 2}, "no NVLink"},
	} {
		if err := tt.p.Normalize(); err == nil || !strings.Contains(err.Error(), tt.wantErr) {
			t.Errorf("Normalize(%+v) = %v, want error containing %q", tt.p, err, tt.wantErr)
		}
	}
	p := HardwareRooflineParams{Arch: "sm_90a", Device: "NVIDIA H200", EPDegree: 2}
	if err := p.Normalize(); err != nil || p.TFLOPS != 1979 || p.HBMGBs != 2740.48 || p.NVLinkGBs != 900 {
		t.Fatalf("Normalize(H200) = %v, %+v; want 1979 TFLOPS, 2740.48 GB/s, 900 GB/s NVLink", err, p)
	}
	// EP over NVLink takes the table's NVLink even when the bandwidth and
	// peak are given.
	p = HardwareRooflineParams{Arch: "sm_90a", Device: "NVIDIA H200", HBMGBs: 1, TFLOPS: 1, EPDegree: 2}
	if err := p.Normalize(); err != nil || p.NVLinkGBs != 900 {
		t.Fatalf("Normalize(H200 given, EP=2) = %v, NVLink %v; want nil, 900", err, p.NVLinkGBs)
	}
	// Caller-given figures need no table.
	p = HardwareRooflineParams{Arch: "sm_121a", HBMGBs: 239.6, TFLOPS: 100}
	if err := p.Normalize(); err != nil || p.NVLinkGBs != 0 {
		t.Fatalf("Normalize(GB10 given) = %v, NVLink %v; want nil, 0", err, p.NVLinkGBs)
	}
}

// TestSearchAndTraceNeedATarget checks that the search and trace refuse a
// missing or ambiguous target instead of costing it as sm_90a or sm_103a.
func TestSearchAndTraceNeedATarget(t *testing.T) {
	for _, tt := range []struct {
		arch, device, wantErr string
	}{
		{"", "", "no target architecture"},
		{"sm_90a", "", "differ in bandwidth"},
	} {
		cfg := DefaultSearchPipelineConfig()
		cfg.TargetArch, cfg.Device = tt.arch, tt.device
		if _, err := RunEndToEndSearch(cfg); err == nil || !strings.Contains(err.Error(), tt.wantErr) {
			t.Errorf("RunEndToEndSearch(%q, %q) = %v, want error containing %q", tt.arch, tt.device, err, tt.wantErr)
		}
	}
	c, err := SearchCostModelConfigFor("NVIDIA H200", "sm_90a")
	if err != nil || c.PeakHBMGBs != 2740.48 {
		t.Errorf("SearchCostModelConfigFor(H200) = %+v, %v; want 2740.48 GB/s", c, err)
	}
	c, err = SearchCostModelConfigFor("NVIDIA GB300", "sm_103a")
	if err != nil || c.PeakHBMGBs != 8000 {
		t.Errorf("SearchCostModelConfigFor(GB300) = %+v, %v; want the GB300's 8000 GB/s", c, err)
	}
	// sm_103a's products differ, so one must be named.
	if c, err := SearchCostModelConfigFor("", "sm_103a"); err == nil || !strings.Contains(err.Error(), "name one of GB300, B300, GB300 Max-Q") {
		t.Errorf("SearchCostModelConfigFor(\"\", sm_103a) = %+v, %v; want the products to choose from", c, err)
	}
	// The GB300 Max-Q's bandwidth is an outside report, and its ceilings
	// say so.
	d, err := lookupDeviceCeilings("NVIDIA GB300 Max-Q", "sm_103a")
	if err != nil || d.MemBandwidthGBs != 7545 || !strings.Contains(d.Source, "cudadevicetable GB300 Max-Q (reported: ") || !strings.Contains(d.Source, "reported by an outside user") {
		t.Errorf("lookupDeviceCeilings(GB300 Max-Q) = %v GB/s from %q, %v; want the reported 7545 cited", d.MemBandwidthGBs, d.Source, err)
	}

	topo, err := PresetTopology("small")
	if err != nil {
		t.Fatal(err)
	}
	for _, arch := range []string{"", "sm_103a"} {
		if _, err := GenerateTraceDocument(topo, TraceOptions{TargetArch: arch, EPDegree: 4}); err == nil {
			t.Errorf("GenerateTraceDocument(%q) succeeded, want an error", arch)
		}
	}
	// Given every ceiling, a trace still needs an architecture.
	given := TraceOptions{EPDegree: 4, HBMGBs: 1000, NVLinkGBs: 900, TFLOPS: 1000}
	if _, err := GenerateTraceDocument(topo, given); err == nil || !strings.Contains(err.Error(), "no architecture") {
		t.Errorf("GenerateTraceDocument(no arch, ceilings given) = %v, want a no-architecture error", err)
	}
}

// TestSnapshotNVLinkFromTable checks that an NV18 topology takes the NVLink
// bandwidth and generation from the device table (900 GB/s and NVLink 4
// for an H200), not 1800 GB/s and NVLink 5 for any NV18 part.
func TestSnapshotNVLinkFromTable(t *testing.T) {
	snap, err := ParseHardwareSnapshot(RawHardwareInputs{
		NvidiaSmiQ: "Attached GPUs : 8\n    Product Name : NVIDIA H200\n",
		TopoM:      "GPU0\tX\tNV18\tNV18",
	})
	if err != nil {
		t.Fatal(err)
	}
	if snap.NVLinkBandwidthGBs != 900 || snap.NVLinkGen != 4 {
		t.Errorf("NVLink bandwidth %v, generation %d; want 900 and 4", snap.NVLinkBandwidthGBs, snap.NVLinkGen)
	}
	// The table does not state an H100 PCIe bridge's generation, so it is
	// unknown, whatever the topology shows.
	snap, err = ParseHardwareSnapshot(RawHardwareInputs{
		NvidiaSmiQ: "Attached GPUs : 2\n    Product Name : NVIDIA H100 PCIe\n",
		TopoM:      "GPU0\tX\tNV12",
	})
	if err != nil {
		t.Fatal(err)
	}
	if snap.NVLinkGen != 0 {
		t.Errorf("H100 PCIe NVLink generation %d, want 0 (unknown)", snap.NVLinkGen)
	}
}
