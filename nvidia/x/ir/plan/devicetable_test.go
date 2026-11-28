package plan

import (
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/isa/devicetable"
)

// TestTargetMemoryGBps pins the bandwidth the multi-arch latency estimate
// divides by for each target whose products agree.
func TestTargetMemoryGBps(t *testing.T) {
	tests := []struct {
		target string
		want   float64
	}{
		{"sm_100a", 8000},
		{"sm_100f", 8000},
		{"sm_120a", 1792},
		{"sm_121a", 273},
		{"sm_107a", 19200}, // Rubin, the Vera Rubin NVL72 product page
	}
	for _, tt := range tests {
		spec, err := LookupArchTarget(tt.target)
		if err != nil {
			t.Fatal(err)
		}
		got, err := targetMemoryGBps(spec)
		if err != nil || got != tt.want {
			t.Errorf("targetMemoryGBps(%s) = %v, %v, want %v", tt.target, got, err, tt.want)
		}
	}
	// sm_90a's H100 and H200 differ, so it names no product's, and so do
	// sm_103a's GB300 and GB300 Max-Q, whose rate is only reported.
	for _, target := range []string{"sm_90a", "sm_103a"} {
		spec, err := LookupArchTarget(target)
		if err != nil {
			t.Fatal(err)
		}
		if got, err := targetMemoryGBps(spec); err == nil {
			t.Errorf("targetMemoryGBps(%s) = %v, want an error", target, got)
		}
	}
}

// TestTargetMemoryGBpsProduct checks that the bandwidth is the named
// product's, that a compute capability whose products differ needs one
// named, and that one without a profile is an error, not a guess.
func TestTargetMemoryGBpsProduct(t *testing.T) {
	tests := []struct {
		major, minor int
		product      string
		want         float64 // 0 for an error
	}{
		{8, 9, "L4", 300},
		{8, 9, "L40S", 864},
		{8, 9, "", 0}, // L4, L40S and RTX 4090 differ
		{8, 9, "H200", 0},
		{9, 0, "H100 SXM", 3350},
		{9, 0, "H100", 0}, // SXM, PCIe and NVL differ
		{9, 0, "", 0},     // H100 and H200 differ
		{10, 0, "", 8000},
		{10, 3, "GB300", 7545},              // measured HBM3e streaming read ceiling
		{10, 3, "NVIDIA GB300 Max-Q", 7545}, // reported; see TestTargetMemoryReported
		{10, 3, "", 0},                      // B300 (8000) and GB300/Max-Q (7545) differ
		{7, 0, "", 0},
	}
	for _, tt := range tests {
		got, err := targetMemoryGBps(ArchTargetSpec{ComputeMajor: tt.major, ComputeMinor: tt.minor, Product: tt.product})
		if tt.want == 0 {
			if err == nil {
				t.Errorf("targetMemoryGBps(%d.%d %q) = %v, want an error", tt.major, tt.minor, tt.product, got)
			}
			continue
		}
		if err != nil || got != tt.want {
			t.Errorf("targetMemoryGBps(%d.%d %q) = %v, %v, want %v", tt.major, tt.minor, tt.product, got, err, tt.want)
		}
	}
}

// TestTargetMemoryReported checks that the GB300 Max-Q's bandwidth keeps
// its source, an outside report, on the way to a cost.
func TestTargetMemoryReported(t *testing.T) {
	v, err := targetMemory(ArchTargetSpec{ComputeMajor: 10, ComputeMinor: 3, Product: "NVIDIA GB300 Max-Q"})
	if err != nil || v.Value != 7545 || v.Source != devicetable.Reported || !strings.Contains(v.Note, "reported by an outside user") {
		t.Errorf("targetMemory(GB300 Max-Q) = %+v, %v; want the reported 7545 GB/s with its note", v, err)
	}
}

// TestClassifyHasTMA pins the one capability flag TestClassifyComputeCapability
// does not check: every supported architecture has TMA.
func TestClassifyHasTMA(t *testing.T) {
	for _, cc := range [][2]int{{9, 0}, {10, 0}, {10, 3}, {10, 7}, {12, 0}, {12, 1}} {
		spec, err := ClassifyComputeCapability(cc[0], cc[1])
		if err != nil {
			t.Fatal(err)
		}
		if !spec.HasTMA {
			t.Errorf("%s: HasTMA = false, want true", spec.Target)
		}
	}
}

func TestSM100ACostCeilingBandwidth(t *testing.T) {
	if got := SM100ACostCeiling("NVIDIA B200").PeakMemoryGBps; got != 8000 {
		t.Errorf("SM100ACostCeiling PeakMemoryGBps = %v, want 8000", got)
	}
}
