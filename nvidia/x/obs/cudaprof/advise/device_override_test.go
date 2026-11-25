package advise

import (
	"strings"
	"testing"

	"github.com/google/pprof/profile"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/internal/obsjournaltest"
	"github.com/tmc/lib/nvidia/x/obs/internal/obsprofcore"
)

func captureWithoutDevice(arch string) *obsprofcore.Capture {
	c := decodeCapture(50, 200_000, 4_000)
	if arch != "" {
		c.Metadata = []byte(`{"arch":"` + arch + `"}`)
	} else {
		c.Metadata = nil
	}
	return c
}

func TestDeviceOverride_MissingProvenanceRequiresDeviceOrFlag(t *testing.T) {
	for _, tc := range []struct {
		name string
		arch string
	}{
		{"no metadata at all", ""},
		{"bare sm_103 does not silently guess", "sm_103"},
		{"bare sm_103a does not silently guess", "sm_103a"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := &Report{}
			err := r.ProjectTo(captureWithoutDevice(tc.arch), "b200")
			if err == nil {
				t.Fatalf("ProjectTo succeeded unexpectedly for %s", tc.name)
			}
			msg := err.Error()
			if !strings.Contains(msg, "capture-provenance.json") || !strings.Contains(msg, "-device") {
				t.Fatalf("error = %q, want mention of both capture-provenance.json and -device", msg)
			}
		})
	}
}

func TestDeviceOverride_ProjectToWithOptions(t *testing.T) {
	c := captureWithoutDevice("sm_103a")
	r := &Report{}
	if err := r.ProjectToWithOptions(c, "b200", ProjectOptions{DeviceOverride: "NVIDIA GB300 Max-Q"}); err != nil {
		t.Fatalf("ProjectToWithOptions failed: %v", err)
	}
	p := r.Target
	if p == nil {
		t.Fatal("r.Target is nil")
	}
	if p.SourceProduct != "GB300 Max-Q" {
		t.Errorf("SourceProduct = %q, want GB300 Max-Q", p.SourceProduct)
	}
	if p.SourceGBps != 7545 {
		t.Errorf("SourceGBps = %v, want 7545", p.SourceGBps)
	}
	if p.SourceDeviceProvenance != "explicit -device override" {
		t.Errorf("SourceDeviceProvenance = %q, want %q", p.SourceDeviceProvenance, "explicit -device override")
	}
	if !strings.Contains(p.BandwidthSource, "explicit -device override") {
		t.Errorf("BandwidthSource = %q, want explicit -device override noted", p.BandwidthSource)
	}
	if len(r.Items) == 0 || !strings.Contains(r.Items[0].Finding, "explicit -device override") {
		t.Errorf("finding = %+v, want explicit -device override noted", r.Items)
	}
}

func TestDeviceOverride_AnalyzeWithOptionsAndProjectTo(t *testing.T) {
	c := captureWithoutDevice("sm_103a")
	for _, s := range c.Profile.Sample {
		s.Label["grid"] = []string{"1x1x1"}
		s.Label["block"] = []string{"128x1x1"}
	}
	r, err := AnalyzeWithOptions(c, Options{DeviceOverride: "gb300"})
	if err != nil {
		t.Fatalf("AnalyzeWithOptions failed: %v", err)
	}
	if r.DeviceOverride != "GB300" {
		t.Errorf("DeviceOverride = %q, want GB300", r.DeviceOverride)
	}
	if r.DeviceProvenance != "explicit -device override" {
		t.Errorf("DeviceProvenance = %q, want %q", r.DeviceProvenance, "explicit -device override")
	}
	md := r.Markdown()
	if !strings.Contains(md, "explicit -device override") {
		t.Errorf("markdown missing explicit -device override caveat:\n%s", md)
	}
	// Report remembers its explicit override when ProjectTo is called.
	if err := r.ProjectTo(c, "b200"); err != nil {
		t.Fatalf("ProjectTo after AnalyzeWithOptions failed: %v", err)
	}
	if r.Target == nil || r.Target.SourceProduct != "GB300" || r.Target.SourceDeviceProvenance != "explicit -device override" {
		t.Fatalf("Target = %+v, want GB300 with explicit -device override", r.Target)
	}
	// Latency-bound finding must cite explicit -device override, never capture provenance.
	var foundLatency bool
	for _, it := range r.Items {
		if it.Rule == "latency-bound" {
			foundLatency = true
			if !strings.Contains(it.Finding, "explicit -device override") {
				t.Errorf("latency-bound finding = %q, want explicit -device override", it.Finding)
			}
		}
	}
	if !foundLatency {
		t.Errorf("expected latency-bound finding with 1-CTA grid on 152-SM GB300 override")
	}
}

func TestDeviceOverride_CaptureDeviceTakesPrecedenceWhenUnset(t *testing.T) {
	c := decodeCapture(50, 200_000, 4_000)
	c.Metadata = nil
	c.SystemInfo = &obsprofcore.SystemInfo{GPUName: "NVIDIA GB10"}

	r, err := AnalyzeWithOptions(c, Options{})
	if err != nil {
		t.Fatalf("AnalyzeWithOptions failed: %v", err)
	}
	if r.DeviceOverride != "" || r.DeviceProvenance != "" {
		t.Fatalf("unexpected override fields when -device unset: %q / %q", r.DeviceOverride, r.DeviceProvenance)
	}
	if err := r.ProjectTo(c, "gb300"); err != nil {
		t.Fatalf("ProjectTo failed: %v", err)
	}
	if r.Target.SourceProduct != "GB10" {
		t.Errorf("SourceProduct = %q, want GB10", r.Target.SourceProduct)
	}
	if r.Target.SourceDeviceProvenance != "" {
		t.Errorf("SourceDeviceProvenance = %q, want empty for capture provenance", r.Target.SourceDeviceProvenance)
	}
}

func TestDeviceOverride_JournalDeviceRecordReadFirst(t *testing.T) {
	b := obsjournaltest.NewWithCapability(map[string]any{
		"kind":        "capability",
		"device_info": map[string]any{"name": "NVIDIA GB300 Max-Q"},
	})
	b.Named("kernel", "matvec", 1_000_000, 1_200_000, 1)

	c := &obsprofcore.Capture{
		Files: map[string][]byte{
			"capture.journal": b.Finalize(),
		},
		Profile: &profile.Profile{
			SampleType: []*profile.ValueType{{Type: "kernel_time", Unit: "nanoseconds"}},
			Sample:     []*profile.Sample{microKernelSample("matvec", 7, 1_000_000, 1_200_000, 1)},
		},
	}

	if got := captureDeviceName(c); got != "NVIDIA GB300 Max-Q" {
		t.Fatalf("captureDeviceName(journal) = %q, want NVIDIA GB300 Max-Q", got)
	}
	r := &Report{}
	if err := r.ProjectTo(c, "b200"); err != nil {
		t.Fatalf("ProjectTo with journal device record failed: %v", err)
	}
	if r.Target.SourceProduct != "GB300 Max-Q" || r.Target.SourceDeviceProvenance != "" {
		t.Fatalf("Target = %+v, want GB300 Max-Q from capture provenance", r.Target)
	}
}

func TestDeviceOverride_UnknownOrAmbiguousFailsClearly(t *testing.T) {
	c := captureWithoutDevice("sm_103a")
	for _, bad := range []string{"NVIDIA Nonexistent 9000", "sm_103a", "NVIDIA H100"} {
		t.Run("analyze/"+bad, func(t *testing.T) {
			if _, err := AnalyzeWithOptions(c, Options{DeviceOverride: bad}); err == nil {
				t.Fatalf("AnalyzeWithOptions accepted invalid -device %q", bad)
			}
		})
		t.Run("project/"+bad, func(t *testing.T) {
			if err := (&Report{}).ProjectToWithOptions(c, "b200", ProjectOptions{DeviceOverride: bad}); err == nil {
				t.Fatalf("ProjectToWithOptions accepted invalid -device %q", bad)
			}
		})
	}
}

func TestDeviceNameFromJSON_NestedKeysDoNotShadowDeviceInfo(t *testing.T) {
	tests := []struct {
		name string
		raw  string
		want string
	}{
		{
			name: "nested toolchain product does not shadow top-level device_info.name",
			raw:  `{"toolchain":{"product":"cupti"},"device_info":{"name":"NVIDIA GB300 Max-Q"}}`,
			want: "NVIDIA GB300 Max-Q",
		},
		{
			name: "nested child device does not shadow top-level gpu_info.name",
			raw:  `{"a_meta":{"device":"software"},"gpu_info":{"name":"NVIDIA B200"}}`,
			want: "NVIDIA B200",
		},
		{
			name: "direct top-level device wins over nested device_info",
			raw:  `{"device":"NVIDIA GB10","device_info":{"name":"NVIDIA B200"}}`,
			want: "NVIDIA GB10",
		},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if got := deviceNameFromJSON([]byte(tc.raw)); got != tc.want {
				t.Errorf("deviceNameFromJSON = %q, want %q", got, tc.want)
			}
		})
	}
}
