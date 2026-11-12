package main

import (
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"

	"github.com/tmc/lib/nvidia/x/cudaroofline"
)

func TestRooflineResolveHardwareSpec(t *testing.T) {
	tests := []struct {
		device     string
		arch       string
		wantDevice string
		wantHBM    float64
		wantFP32   float64 // 0 for unknown, and then no ridge point
		wantMemSrc string
	}{
		// cudaroofline's GB10 entry: measured 239.6 GB/s, the FP32
		// datasheet 40 TFLOPS, and no L2 figure.
		{"", "sm_121a", "NVIDIA GB10", 239.6, 40000, "measured"},
		// cudaroofline's H200 entry, when the H200 is named: the measured
		// copy bandwidth, not the 4800 GB/s datasheet figure.
		{"NVIDIA H200", "sm_90a", "NVIDIA H200", 2740.48, 67000, "measured"},
		// An H100 has no cudaroofline entry: its datasheet bandwidth only.
		{"NVIDIA H100 80GB HBM3", "sm_90a", "NVIDIA H100 SXM", 3350, 0, "unverified"},
		// cudadevicetable's B200 and GB200 bandwidth; no compute ceiling.
		{"", "sm_100a", "NVIDIA B200 or GB200", 8000, 0, "unverified"},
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
			if got.PeakL2BandwidthGBps != 0 {
				t.Fatalf("PeakL2BandwidthGBps = %v, want 0: no table holds an L2 ceiling", got.PeakL2BandwidthGBps)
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
		{"", ""}, {"", "sm_89"}, {"", "sm_90a"}, {"", "sm_107a"}, {"", "sm_130a"}, {"", "gb10"},
		{"NVIDIA H200", "sm_121a"},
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
	if rep.InitialSOLPct >= 25.0 {
		t.Fatalf("InitialSOLPct = %.2f, want < 25.0 (expected ~14.6%%)", rep.InitialSOLPct)
	}
	if rep.ChampionSOLPct <= 80.0 {
		t.Fatalf("ChampionSOLPct = %.2f, want > 80.0 (expected ~88.4%%)", rep.ChampionSOLPct)
	}
	if rep.ChampionIter != 23 {
		t.Fatalf("ChampionIter = %d, want 23", rep.ChampionIter)
	}

	for i := 1; i < len(rep.Points); i++ {
		prev := rep.Points[i-1].BestSOLPctSoFar
		cur := rep.Points[i].BestSOLPctSoFar
		if cur < prev {
			t.Fatalf("BestSOLPctSoFar decreased at iter %d: %.2f < %.2f", i, cur, prev)
		}
	}

	p0 := rep.Points[0]
	p3 := rep.Points[3]
	p6 := rep.Points[6]
	p16 := rep.Points[16]
	p22 := rep.Points[22]
	p23 := rep.Points[23]

	// #03 has local-memory spill traffic -> higher HBMBytesTransferred than #00.
	if p3.HBMBytesTransferred <= p0.HBMBytesTransferred {
		t.Fatalf("#03 HBMBytesTransferred = %d, want > #00 (%d) due to local spills", p3.HBMBytesTransferred, p0.HBMBytesTransferred)
	}

	// #06 has uncoalesced sector split -> 4x HBMBytesTransferred of #00.
	if p6.HBMBytesTransferred != p0.HBMBytesTransferred*4 {
		t.Fatalf("#06 HBMBytesTransferred = %d, want 4x #00 (%d)", p6.HBMBytesTransferred, p0.HBMBytesTransferred*4)
	}

	// #16 register tiling shifts ArithmeticIntensityFLOPPerByte rightward vs #00.
	if p16.ArithmeticIntensityFLOPPerByte <= p0.ArithmeticIntensityFLOPPerByte {
		t.Fatalf("#16 AI = %.2f, want > #00 AI (%.2f)", p16.ArithmeticIntensityFLOPPerByte, p0.ArithmeticIntensityFLOPPerByte)
	}

	// #22 and #23 L2::evict_last have higher ArithmeticIntensityFLOPPerByte than #00 and #16.
	if p22.ArithmeticIntensityFLOPPerByte <= p0.ArithmeticIntensityFLOPPerByte {
		t.Fatalf("#22 AI = %.2f, want > #00 AI (%.2f)", p22.ArithmeticIntensityFLOPPerByte, p0.ArithmeticIntensityFLOPPerByte)
	}
	if p23.ArithmeticIntensityFLOPPerByte <= p16.ArithmeticIntensityFLOPPerByte {
		t.Fatalf("#23 AI = %.2f, want > #16 AI (%.2f)", p23.ArithmeticIntensityFLOPPerByte, p16.ArithmeticIntensityFLOPPerByte)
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
	if rep.InitialSOLPct >= 25.0 || rep.ChampionSOLPct <= 80.0 {
		t.Fatalf("InitialSOLPct=%.1f%% ChampionSOLPct=%.1f%% out of expected range", rep.InitialSOLPct, rep.ChampionSOLPct)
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
	c, err := cudaroofline.LookupDeviceCeiling("NVIDIA GB10", cudaroofline.DeviceResident)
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
