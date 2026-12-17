package egservecmd

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/diag"
)

func TestRooflineResolveHardwareSpec(t *testing.T) {
	gb10, err := diag.LookupDeviceCeiling("NVIDIA GB10", diag.DeviceResident)
	if err != nil {
		t.Fatal(err)
	}
	tests := []struct {
		device     string
		arch       string
		wantDevice string
		wantHBM    float64
		wantL2     float64
		wantFP32   float64 // 0 for unknown, and then no ridge point
		wantMemSrc string
	}{
		// Pass through the table's device-resident L2 bandwidth.
		{"", "sm_121a", "NVIDIA GB10", 239.6, gb10.L2BandwidthGBps, 40000, "measured"},
		// cudaroofline's H200 entry, when the H200 is named: the measured
		// copy bandwidth, not the 4800 GB/s datasheet figure.
		{"NVIDIA H200", "sm_90a", "NVIDIA H200", 2740.48, 0, 67000, "measured"},
		// An H100 has no cudaroofline entry: its datasheet bandwidth only.
		{"NVIDIA H100 80GB HBM3", "sm_90a", "NVIDIA H100 SXM", 3350, 0, 0, "unverified"},
		// cudadevicetable's B200 and GB200 bandwidth; no compute ceiling.
		{"", "sm_100a", "NVIDIA B200 or GB200", 8000, 0, 0, "unverified"},
		// cudadevicetable's Rubin, the Vera Rubin NVL72 product page's
		// 19.2 TB/s; no compute ceiling.
		{"", "sm_107a", "NVIDIA Rubin", 19200, 0, 0, "unverified"},
	}

	for _, tc := range tests {
		t.Run(tc.device+tc.arch, func(t *testing.T) {
			got, err := ResolveHardwareRooflineSpec(tc.device, tc.arch)
			if err != nil {
				t.Fatal(err)
			}
			if got.Arch != tc.arch || got.DeviceName != tc.wantDevice {
				t.Fatalf("Arch, DeviceName = %q, %q; want %q, %q", got.Arch, got.DeviceName, tc.arch, tc.wantDevice)
			}
			if got.PeakHBMBandwidthGBps != tc.wantHBM || got.MemoryProvenance != tc.wantMemSrc {
				t.Fatalf("PeakHBMBandwidthGBps = %v (%s), want %v (%s)", got.PeakHBMBandwidthGBps, got.MemoryProvenance, tc.wantHBM, tc.wantMemSrc)
			}
			if got.PeakL2BandwidthGBps != tc.wantL2 {
				t.Fatalf("PeakL2BandwidthGBps = %v, want %v", got.PeakL2BandwidthGBps, tc.wantL2)
			}
			if got.PeakFP32GFLOPS != tc.wantFP32 {
				t.Fatalf("PeakFP32GFLOPS = %v, want %v", got.PeakFP32GFLOPS, tc.wantFP32)
			}
			if (got.RidgePointFLOPPerByte > 0) != (tc.wantFP32 > 0) {
				t.Fatalf("RidgePointFLOPPerByte = %v with FP32 %v", got.RidgePointFLOPPerByte, tc.wantFP32)
			}
		})
	}
}

// TestRooflineResolveHardwareSpecRefusesUnknown checks that an architecture
// with no ceiling, or of several products that differ when no device is
// named, is refused instead of being given GB10's or the H200's, as is a
// device of another architecture.
func TestRooflineResolveHardwareSpecRefusesUnknown(t *testing.T) {
	for _, tc := range []struct{ device, arch string }{
		{"", ""}, {"", "sm_89"}, {"", "sm_90a"}, {"", "sm_130a"}, {"", "gb10"},
		{"NVIDIA H200", "sm_121a"}, {"NVIDIA H200 NVL", "sm_90a"},
	} {
		t.Run(tc.device+tc.arch, func(t *testing.T) {
			got, err := ResolveHardwareRooflineSpec(tc.device, tc.arch)
			if !errors.Is(err, errUnknownRooflineArch) {
				t.Fatalf("ResolveHardwareRooflineSpec(%q, %q) = %+v, %v; want errUnknownRooflineArch", tc.device, tc.arch, got, err)
			}
			if _, err := BuildRooflineTrajectory(tc.device, tc.arch, []KernelStreamIteration{{LatencyUs: 1}}); err == nil {
				t.Fatalf("BuildRooflineTrajectory(%q, %q) succeeded, want error", tc.device, tc.arch)
			}
		})
	}
}

func TestRooflineTrajectory24Candidates(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    2,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}

	iters, err := srv.BuildKernelStreamIterations("simple", 1)
	if err != nil {
		t.Fatalf("BuildKernelStreamIterations: %v", err)
	}
	if len(iters) != 24 {
		t.Fatalf("len(iters) = %d, want 24", len(iters))
	}

	rep, err := BuildRooflineTrajectory("", "sm_121a", iters)
	if err != nil {
		t.Fatalf("BuildRooflineTrajectory: %v", err)
	}
	if len(rep.Points) != 24 {
		t.Fatalf("len(rep.Points) = %d, want 24", len(rep.Points))
	}
	// No candidate has a measurement record, so none is placed.
	for _, p := range rep.Points {
		if p.Measurement != MeasurementUnknown {
			t.Fatalf("point %d Measurement = %q, want %q", p.Iteration, p.Measurement, MeasurementUnknown)
		}
	}
}

func TestRooflineHTTPHandler(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{
		Arch:      "sm_121a",
		HiddenDim: 256,
		IntermDim: 512,
		Layers:    2,
	})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}

	req := httptest.NewRequest(http.MethodGet, "/v1/kernels/roofline?arch=sm_121a&mode=simple&bucket=1", nil)
	rec := httptest.NewRecorder()
	srv.handleKernelsRoofline(rec, req)

	if rec.Code != http.StatusOK {
		t.Fatalf("status = %d, want 200: %s", rec.Code, rec.Body.String())
	}

	var rep RooflineTrajectoryReport
	if err := json.Unmarshal(rec.Body.Bytes(), &rep); err != nil {
		t.Fatalf("json.Unmarshal: %v", err)
	}
	if rep.Hardware.Arch != "sm_121a" {
		t.Fatalf("Hardware.Arch = %q, want sm_121a", rep.Hardware.Arch)
	}
	if len(rep.Points) != 24 {
		t.Fatalf("len(rep.Points) = %d, want 24", len(rep.Points))
	}
	if got := rep.Points[23].Measurement; got != MeasurementUnknown {
		t.Fatalf("Points[23].Measurement = %q, want %q", got, MeasurementUnknown)
	}
}

// TestRooflineHTTPHandlerUnknownArch checks that an architecture with no
// ceiling is the client's error (400), not a server failure.
func TestRooflineHTTPHandlerUnknownArch(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{Arch: "sm_121a", HiddenDim: 256, IntermDim: 512, Layers: 2})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	req := httptest.NewRequest(http.MethodGet, "/v1/kernels/roofline?arch=sm_89&mode=simple&bucket=1", nil)
	rec := httptest.NewRecorder()
	srv.handleKernelsRoofline(rec, req)
	if rec.Code != http.StatusBadRequest {
		t.Fatalf("status = %d, want 400: %s", rec.Code, rec.Body.String())
	}
}

// TestRooflineSpecReadsGB10Ceiling checks that sm_121a's spec is
// cudaroofline's GB10 device entry, with its provenance, and that a
// ceiling the entry lacks is omitted from the JSON rather than printed.
func TestRooflineSpecReadsGB10Ceiling(t *testing.T) {
	c, err := diag.LookupDeviceCeiling("NVIDIA GB10", diag.DeviceResident)
	if err != nil {
		t.Fatal(err)
	}
	spec, err := ResolveHardwareRooflineSpec("", "sm_121a")
	if err != nil {
		t.Fatal(err)
	}
	if spec.PeakHBMBandwidthGBps != c.PeakMemoryGBps || spec.MemoryProvenance != string(c.MemoryProvenance) {
		t.Errorf("HBM = %v (%s), want cudaroofline's %v (%s)", spec.PeakHBMBandwidthGBps, spec.MemoryProvenance, c.PeakMemoryGBps, c.MemoryProvenance)
	}
	if spec.PeakFP32GFLOPS != c.PeakTFLOPS*1000 || spec.ComputeProvenance != string(c.ComputeProvenance) {
		t.Errorf("FP32 = %v GFLOPS (%s), want %v (%s)", spec.PeakFP32GFLOPS, spec.ComputeProvenance, c.PeakTFLOPS*1000, c.ComputeProvenance)
	}
	data, err := json.Marshal(spec)
	if err != nil {
		t.Fatal(err)
	}
	if c.L2BandwidthGBps == 0 && strings.Contains(string(data), "peak_l2_bandwidth_gbps") {
		t.Errorf("JSON %s reports an L2 bandwidth cudaroofline does not have", data)
	}
}

// TestRooflineHTTPHandlerServedDevice checks that the served device costs
// the served arch, that a query names its own device for another arch,
// and that an arch of several products with no device is refused.
func TestRooflineHTTPHandlerServedDevice(t *testing.T) {
	srv, err := NewEGServer(ServerConfig{Arch: "sm_90a", Device: "NVIDIA H200", HiddenDim: 256, IntermDim: 512, Layers: 2})
	if err != nil {
		t.Fatalf("NewEGServer: %v", err)
	}
	for _, tc := range []struct {
		query      string
		wantCode   int
		wantDevice string
	}{
		{"", http.StatusOK, "NVIDIA H200"},
		{"arch=sm_121a", http.StatusOK, "NVIDIA GB10"},
		{"arch=sm_90a", http.StatusBadRequest, ""},
		{"arch=sm_90a&device=NVIDIA+H100+80GB+HBM3", http.StatusOK, "NVIDIA H100 SXM"},
	} {
		req := httptest.NewRequest(http.MethodGet, "/v1/kernels/roofline?mode=simple&bucket=1&"+tc.query, nil)
		rec := httptest.NewRecorder()
		srv.handleKernelsRoofline(rec, req)
		if rec.Code != tc.wantCode {
			t.Errorf("%q: status = %d, want %d: %s", tc.query, rec.Code, tc.wantCode, rec.Body.String())
			continue
		}
		if tc.wantCode != http.StatusOK {
			continue
		}
		var rep RooflineTrajectoryReport
		if err := json.Unmarshal(rec.Body.Bytes(), &rep); err != nil {
			t.Fatal(err)
		}
		if rep.Hardware.DeviceName != tc.wantDevice {
			t.Errorf("%q: device = %q, want %q", tc.query, rep.Hardware.DeviceName, tc.wantDevice)
		}
	}
}
