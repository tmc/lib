package obsmodel

import (
	"slices"
	"strings"
	"testing"
)

func TestLookupDeviceCeiling(t *testing.T) {
	tests := []struct {
		device    string
		residency Residency
		arch      string
		gbps      float64
		wantErr   string
	}{
		{"NVIDIA H200", DeviceResident, "sm_90", 2740.48, ""},
		{"  nvidia   H200 ", DeviceResident, "sm_90", 2740.48, ""},
		{"NVIDIA L4", DeviceResident, "sm_89", 261.6, ""},
		{"nvidia l4", DeviceResident, "sm_89", 261.6, ""},
		{"NVIDIA GB10", DeviceResident, "sm_121", 239.6, ""},
		{"NVIDIA GB10", HostPageTableResident, "sm_121", 162.4, ""},
		{"NVIDIA GB300", DeviceResident, "sm_103a", 7545.0, ""},
		{"NVIDIA GB300 Max-Q", DeviceResident, "sm_103a", 7545.0, ""},
		{"NVIDIA GB300", HostPageTableResident, "", 0, `no ceiling for "NVIDIA GB300" at "host_page_table" residency (have: device)`},
		{"NVIDIA H200", HostPageTableResident, "", 0, `no ceiling for "NVIDIA H200" at "host_page_table" residency (have: device)`},
		{"NVIDIA L4", HostPageTableResident, "", 0, `no ceiling for "NVIDIA L4" at "host_page_table" residency (have: device)`},
		{"NVIDIA H200 NVL", DeviceResident, "", 0, `no measured ceiling for device "NVIDIA H200 NVL" (have: NVIDIA GB10, NVIDIA GB300, NVIDIA GB300 Max-Q, NVIDIA H200, NVIDIA L4)`},
		{"NVIDIA H100 80GB HBM3", DeviceResident, "", 0, "no measured ceiling"},
	}
	for _, tt := range tests {
		c, err := LookupDeviceCeiling(tt.device, tt.residency)
		if tt.wantErr != "" {
			if err == nil || !strings.Contains(err.Error(), tt.wantErr) {
				t.Errorf("LookupDeviceCeiling(%q, %q) error = %v, want %q", tt.device, tt.residency, err, tt.wantErr)
			}
			continue
		}
		if err != nil || c.Architecture != tt.arch || c.PeakMemoryGBps != tt.gbps || c.Device == "" {
			t.Errorf("LookupDeviceCeiling(%q, %q) = %+v, %v", tt.device, tt.residency, c, err)
		}
	}
}

func TestLookupDeviceCeilingPrecisionPeaksAndDefensiveClone(t *testing.T) {
	for _, tc := range []struct {
		device   string
		res      Residency
		wantArch string
		wantMHz  uint32
		wantFP32 float64
		wantBF16 float64
		wantMem  float64
	}{
		{"NVIDIA L4", DeviceResident, "sm_89", 2040, 30.29, 80.08, 261.6},
		{"NVIDIA GB10", DeviceResident, "sm_121", 3003, 40.0, 88.46, 239.6},
		{"NVIDIA GB10", HostPageTableResident, "sm_121", 3003, 40.0, 88.46, 162.4},
		{"NVIDIA GB300", DeviceResident, "sm_103a", 2070, 73.16, 2409.04, 7545.0},
		{"NVIDIA GB300 Max-Q", DeviceResident, "sm_103a", 2070, 73.16, 2409.04, 7545.0},
	} {
		c, err := LookupDeviceCeiling(tc.device, tc.res)
		if err != nil {
			t.Fatalf("LookupDeviceCeiling(%q, %q): %v", tc.device, tc.res, err)
		}
		if c.Architecture != tc.wantArch || c.DeviceName != tc.device || c.MaxSMClockMHz != tc.wantMHz {
			t.Errorf("%s/%s: got arch=%q name=%q clock=%d, want %q/%q/%d",
				tc.device, tc.res, c.Architecture, c.DeviceName, c.MaxSMClockMHz, tc.wantArch, tc.device, tc.wantMHz)
		}
		if c.PeakTFLOPS != tc.wantFP32 || c.PeakMemoryGBps != tc.wantMem {
			t.Errorf("%s/%s: got fp32=%v mem=%v, want %v/%v",
				tc.device, tc.res, c.PeakTFLOPS, c.PeakMemoryGBps, tc.wantFP32, tc.wantMem)
		}
		m := NewModelWithCeiling(c)
		bf16, prov, err := m.PeakTFLOPSFor(BF16Tensor)
		if err != nil || bf16 != tc.wantBF16 || prov != Measured {
			t.Errorf("%s/%s: PeakTFLOPSFor(BF16Tensor) = (%v, %q, %v), want (%v, %q, nil)",
				tc.device, tc.res, bf16, prov, err, tc.wantBF16, Measured)
		}

		// Mutating the map returned by LookupDeviceCeiling must not mutate the built-in table.
		c.PrecisionPeaks[BF16Tensor] = PrecisionPeak{PeakTFLOPS: 9999, Provenance: Unverified, Citation: "mutated"}
		fresh, err := LookupDeviceCeiling(tc.device, tc.res)
		if err != nil {
			t.Fatalf("second LookupDeviceCeiling(%q, %q): %v", tc.device, tc.res, err)
		}
		if fresh.PrecisionPeaks[BF16Tensor].PeakTFLOPS != tc.wantBF16 {
			t.Fatalf("%s/%s: table PrecisionPeaks mutated through returned Ceiling: got %v, want %v",
				tc.device, tc.res, fresh.PrecisionPeaks[BF16Tensor].PeakTFLOPS, tc.wantBF16)
		}
	}
}

// TestDeviceCeilingsAreMeasured holds the device table to its reason for
// existing: every memory figure in it was measured on the named part, and
// every entry is a valid ceiling for its architecture.
func TestDeviceCeilingsAreMeasured(t *testing.T) {
	for k, c := range knownDeviceCeilings {
		if c.MemoryProvenance != Measured {
			t.Errorf("%s: memory provenance %q, want measured", c.Device, c.MemoryProvenance)
		}
		if normalizeDevice(c.Device) != k.name || c.Residency != k.residency {
			t.Errorf("%s: key %+v does not match entry", c.Device, k)
		}
		if err := ValidateCeiling(c); err != nil {
			t.Errorf("%s: %v", c.Device, err)
		}
	}
	// The GB10 device rows must agree with the sm_121 rows they repeat.
	for _, r := range []Residency{DeviceResident, HostPageTableResident} {
		d, _ := LookupDeviceCeiling("NVIDIA GB10", r)
		a, _ := LookupCeiling("sm_121", r)
		if d.PeakMemoryGBps != a.PeakMemoryGBps || d.PeakTFLOPS != a.PeakTFLOPS {
			t.Errorf("GB10 %s: device %v GB/s, arch %v GB/s", r, d.PeakMemoryGBps, a.PeakMemoryGBps)
		}
	}
}

// TestH200TensorPeakCitation keeps the H200 BF16 entry from reading as a
// measurement: it is one unstamped timing.
func TestH200TensorPeakCitation(t *testing.T) {
	c, err := LookupDeviceCeiling("NVIDIA H200", DeviceResident)
	if err != nil {
		t.Fatal(err)
	}
	pk := c.PrecisionPeaks[BF16Tensor]
	if pk.Provenance != Unverified {
		t.Errorf("provenance = %q, want unverified", pk.Provenance)
	}
	if !strings.HasPrefix(pk.Citation, "one unstamped torch.mm timing") {
		t.Errorf("citation = %q, want it to start %q", pk.Citation, "one unstamped torch.mm timing")
	}
}

func TestDevices(t *testing.T) {
	names := Devices()
	if len(names) == 0 {
		t.Fatal("Devices() is empty")
	}
	if !slices.IsSorted(names) {
		t.Errorf("Devices() = %q, not sorted", names)
	}
	for _, name := range names {
		_, errDev := LookupDeviceCeiling(name, DeviceResident)
		_, errHost := LookupDeviceCeiling(name, HostPageTableResident)
		if errDev != nil && errHost != nil {
			t.Errorf("Devices() lists %q, which LookupDeviceCeiling refuses: %v", name, errDev)
		}
	}
	_, err := LookupDeviceCeiling("no such gpu", DeviceResident)
	if err == nil || !strings.Contains(err.Error(), strings.Join(names, ", ")) {
		t.Errorf("unknown device error %v does not list %q", err, names)
	}
}

// TestGB300MeasuredDeviceCeiling verifies that GB300 (sm_103a) carries the
// receipt-backed 7,545 GB/s HBM bandwidth, 73.16 TFLOPS dense FP32 FMA peak
// (3-run median), and 2409.04 TFLOPS dense BF16 tcgen05.mma peak (3-run median,
// all Measured), while leaving unmeasured precisions (FP16, FP8, FP64) absent.
func TestGB300MeasuredDeviceCeiling(t *testing.T) {
	for _, dev := range []string{"NVIDIA GB300", "NVIDIA GB300 Max-Q"} {
		t.Run(dev, func(t *testing.T) {
			c, err := LookupDeviceCeiling(dev, DeviceResident)
			if err != nil {
				t.Fatalf("LookupDeviceCeiling(%q): %v", dev, err)
			}
			if c.Architecture != "sm_103a" {
				t.Errorf("Architecture = %q, want sm_103a", c.Architecture)
			}
			if c.MaxSMClockMHz != 2070 {
				t.Errorf("MaxSMClockMHz = %d, want 2070", c.MaxSMClockMHz)
			}
			if c.PeakMemoryGBps != 7545.0 || c.MemoryProvenance != Measured {
				t.Errorf("Memory = (%v, %q), want (7545, measured)", c.PeakMemoryGBps, c.MemoryProvenance)
			}
			if c.PeakTFLOPS != 73.16 || c.ComputeProvenance != Measured {
				t.Errorf("Compute = (%v, %q), want (73.16, measured)", c.PeakTFLOPS, c.ComputeProvenance)
			}
			if len(c.PrecisionPeaks) != 1 {
				t.Fatalf("PrecisionPeaks = %v, want only BF16Tensor", c.PrecisionPeaks)
			}
			bf16, ok := c.PrecisionPeaks[BF16Tensor]
			if !ok || bf16.PeakTFLOPS != 2409.04 || bf16.Provenance != Measured {
				t.Errorf("PrecisionPeaks[BF16Tensor] = %+v, want (2409.04, measured)", bf16)
			}
			for _, tok := range []string{"sm_103a", "580.178.04", "13.0", "13.0.88", "TestMeasurePeakFLOPSNative", "2409.04", "3-run median", "spread 0.69"} {
				if !strings.Contains(bf16.Citation, tok) {
					t.Errorf("BF16Tensor citation %q missing %q", bf16.Citation, tok)
				}
			}
			if err := ValidateCeiling(c); err != nil {
				t.Errorf("ValidateCeiling = %v, want nil", err)
			}

			m := NewModelWithCeiling(c)
			if peak, prov, err := m.PeakTFLOPSFor(FP32); err != nil || peak != 73.16 || prov != Measured {
				t.Errorf("PeakTFLOPSFor(FP32) = (%v, %q, %v), want (73.16, measured, nil)", peak, prov, err)
			}
			if peak, prov, err := m.PeakTFLOPSFor(BF16Tensor); err != nil || peak != 2409.04 || prov != Measured {
				t.Errorf("PeakTFLOPSFor(BF16Tensor) = (%v, %q, %v), want (2409.04, measured, nil)", peak, prov, err)
			}
			for _, p := range []Precision{FP64, FP16, FP8Tensor, FP16Tensor, TF32Tensor} {
				if peak, _, err := m.PeakTFLOPSFor(p); err == nil || peak != 0 {
					t.Errorf("PeakTFLOPSFor(%s) = (%v, %v), want error and 0 (unmeasured)", p, peak, err)
				}
			}

			// Memory-bound FP32 floor uses both measured ceilings (7,545 GB/s and 73.16 TFLOPS).
			j := m.Floor(Operation{Name: "stream_read", Bytes: 7545000, FLOPs: 7545000, Precision: FP32})
			if j.Basis != FloorFromBothAxes || j.Axis != MemoryLimited || j.CeilingProvenance != Measured {
				t.Errorf("Floor = %+v, want memory_and_compute/memory/measured", j)
			}
			if j.ComputeFloorNs <= 0 {
				t.Errorf("ComputeFloorNs = %v, want > 0 from measured 73.16 TFLOPS FP32 peak", j.ComputeFloorNs)
			}
			if j.MemoryFloorNs != 1000.0 {
				t.Errorf("MemoryFloorNs = %v, want 1000.0", j.MemoryFloorNs)
			}

			// Evaluate scores memory-bound work against 7,545 GB/s.
			pt := m.Evaluate("stream_read", 7545000, 7545000, 1100)
			if pt.LimitingAxis != MemoryLimited || pt.CeilingProvenance != Measured || pt.Classification != ClassMemoryBound {
				t.Errorf("Evaluate = %+v, want memory_bound/memory/measured", pt)
			}
		})
	}

	// Reject a non-zero peak marked Unmeasured.
	bad := Ceiling{
		Architecture: "sm_103a", Residency: DeviceResident,
		PeakTFLOPS: 100.0, PeakMemoryGBps: 7545.0,
		ComputeProvenance: Unmeasured, MemoryProvenance: Measured,
	}
	if err := ValidateCeiling(bad); err == nil {
		t.Error("ValidateCeiling accepted non-zero PeakTFLOPS with Unmeasured provenance")
	}
}
