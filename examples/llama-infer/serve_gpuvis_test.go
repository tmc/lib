//go:build !tpu

package main

import (
	"bytes"
	"context"
	"encoding/json"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	nnserve "github.com/tmc/lib/nvidia/x/nn/serve"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

func serveGPUVisBundle(t *testing.T) *iket.Bundle {
	t.Helper()
	r, err := iket.NewFlightRing(8, ikettrace.FlightConfig{RingPtr: 0x1000, Mode: iket.FlightModeEntryExit, Mask: 1})
	if err != nil {
		t.Fatal(err)
	}
	r.Append(iket.FlightRecord{Clock: 1, KernelID: 1, Flags: iket.FlightFlagEntry})
	r.Append(iket.FlightRecord{Clock: 2, KernelID: 1, Flags: iket.FlightFlagExit})
	s, err := iket.DecodeFlightRing(r, iket.FlightRingDecodeOptions{
		KernelNames: map[uint32]string{1: "decode"},
		ClockToNs:   func(clock uint64) int64 { return int64(clock) * 1_000 },
	})
	if err != nil {
		t.Fatal(err)
	}
	b := iket.NewBundle(iket.Manifest{})
	b.Files["flight_ring.json"], err = json.Marshal(s)
	if err != nil {
		t.Fatal(err)
	}
	b.Files["gpuvis_capture.json"] = []byte(`{"capture_id":"test","device":"gpu-test","clock":"host_monotonic_ns","start_ns":500,"end_ns":5000}`)
	return b
}

func serveGPUVisArchive(t *testing.T, b *iket.Bundle) []byte {
	t.Helper()
	var archive bytes.Buffer
	if err := iket.WriteBundle(&archive, b); err != nil {
		t.Fatal(err)
	}
	return archive.Bytes()
}

func TestServeGPUVisRetained(t *testing.T) {
	disabled := NewTelemetryServer(nil, Config{})
	t.Cleanup(func() { _ = disabled.Close() })
	w := httptest.NewRecorder()
	disabled.ServeHTTP(w, httptest.NewRequest("GET", serveGPUVisPath, nil))
	if w.Code != 404 {
		t.Fatalf("disabled GPUVis returned %d", w.Code)
	}

	data := serveGPUVisArchive(t, serveGPUVisBundle(t))
	path := filepath.Join(t.TempDir(), "archive.tar")
	if err := os.WriteFile(path, data, 0600); err != nil {
		t.Fatal(err)
	}
	if _, err := openServeGPUVis(path, ""); err == nil {
		t.Fatal("opened GPUVis archive without a token")
	}
	h, err := openServeGPUVis(path, "app-secret")
	if err != nil {
		t.Fatal(err)
	}
	app := NewTelemetryServer(nil, Config{gpuvisHandler: h})
	t.Cleanup(func() { _ = app.Close() })
	for _, tt := range []struct {
		method, credential string
		status             int
	}{
		{"GET", "", 403},
		{"GET", "Bearer wrong", 403},
		{"POST", "Bearer app-secret", 405},
		{"GET", "Bearer app-secret", 200},
	} {
		r := httptest.NewRequest(tt.method, serveGPUVisPath, nil)
		r.Header.Set("Authorization", tt.credential)
		w := httptest.NewRecorder()
		app.ServeHTTP(w, r)
		if w.Code != tt.status || w.Header().Get("Cache-Control") != "no-store" {
			t.Fatalf("%s: status %d, headers %v", tt.method, w.Code, w.Header())
		}
		if tt.status != 200 {
			continue
		}
		tl, err := iket.DecodeGPUVisTimeline(w.Body)
		if err != nil {
			t.Fatal(err)
		}
		if tl.OtherData["capture_id"] != "test" || tl.OtherData["device"] != "gpu-test" {
			t.Fatalf("wrong ownership: %v", tl.OtherData)
		}
		if _, ok := tl.OtherData["nccl_submission_count"]; ok {
			t.Fatal("unobserved NCCL reported as observed")
		}
		for _, e := range tl.TraceEvents {
			if e.Name == "decode" && e.Ph == "X" && e.Ts == 1 && e.Dur == 1 {
				return
			}
		}
		t.Fatal("missing decoded ring span")
	}
}

func TestServeGPUVisRequiresCalibratedDecodedRing(t *testing.T) {
	b := serveGPUVisBundle(t)
	delete(b.Files, "flight_ring.json")
	b.Files["flight_ring.bin"] = []byte("raw ticks")
	if _, err := readServeGPUVis(bytes.NewReader(serveGPUVisArchive(t, b))); err == nil {
		t.Fatal("accepted an uncalibrated raw ring")
	}
	b.Files["flight_ring.json"] = []byte(`{}`)
	if _, err := readServeGPUVis(bytes.NewReader(serveGPUVisArchive(t, b))); err == nil {
		t.Fatal("accepted an invalid ring as an empty capture")
	}
}

type serveGPUVisTestGroup struct {
	observe func(ncclx.Submission)
}

func (g *serveGPUVisTestGroup) SetObserver(observer func(ncclx.Submission)) { g.observe = observer }

func TestServeGPUVisComposesObserver(t *testing.T) {
	s, err := readServeGPUVis(bytes.NewReader(serveGPUVisArchive(t, serveGPUVisBundle(t))))
	if err != nil {
		t.Fatal(err)
	}
	host := time.Now()
	group := new(serveGPUVisTestGroup)
	provider, err := nnserve.GPUVisTelemetrySource(group, nnserve.GPUVisNCCL{
		CaptureID: s.CaptureID, Device: s.Device, DeviceOrdinal: 1, HostAnchor: host, TimelineAnchorNs: 1_000,
	}, 4, func(context.Context) (*nnserve.GPUVisSnapshot, error) { return s, nil })
	if err != nil {
		t.Fatal(err)
	}
	group.observe(ncclx.Submission{Device: 1, Rank: 2, Transport: ncclx.TransportCUDAPeer, Operation: ncclx.AllReduceResidual, Start: host.Add(1_200), End: host.Add(1_700)})
	h, err := newServeGPUVis("app-secret", provider)
	if err != nil {
		t.Fatal(err)
	}
	app := NewTelemetryServer(nil, Config{gpuvisHandler: h})
	t.Cleanup(func() { _ = app.Close() })
	r := httptest.NewRequest("GET", serveGPUVisPath, nil)
	r.Header.Set("Authorization", "Bearer app-secret")
	w := httptest.NewRecorder()
	app.ServeHTTP(w, r)
	if w.Code != 200 {
		t.Fatalf("status %d: %s", w.Code, w.Body)
	}
	tl, err := iket.DecodeGPUVisTimeline(w.Body)
	if err != nil || tl.OtherData["host_submission_count"] != "1" {
		t.Fatalf("timeline %+v, %v", tl, err)
	}
	for _, e := range tl.TraceEvents {
		if e.Cat == "host,cuda_peer" && e.Args["transport"] == "cuda_peer_kernel" && e.Tid == 2 && e.Ts == 2.2 && e.Dur == 0.5 {
			return
		}
	}
	t.Fatal("missing observed CUDA peer submission")
}
