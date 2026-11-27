//go:build !tpu && unix

package main

import (
	"context"
	"fmt"
	"net/http/httptest"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

func TestServeTPGPUVis(t *testing.T) {
	host, err := iket.MonotonicNanos()
	if err != nil {
		t.Fatal(err)
	}
	var ranks [2]serveTPGPUVisRank
	var evidence [2]serveTPGPUVisEvidence
	var reads [2]int
	for i := range ranks {
		capture := fmt.Sprintf("tp-%d", i)
		tick := uint64(10_000 + 1_000*i)
		ring, err := iket.NewFlightRing(2, ikettrace.FlightConfig{Mode: iket.FlightModeEntryExit, Mask: 1})
		if err != nil {
			t.Fatal(err)
		}
		ring.Append(iket.FlightRecord{Clock: tick, Flags: iket.FlightFlagEntry})
		ring.Append(iket.FlightRecord{Clock: tick + 1_000, KernelID: 1, Flags: iket.FlightFlagEntry})
		ring.Append(iket.FlightRecord{Clock: tick + 2_000, KernelID: 1, Flags: iket.FlightFlagExit})
		data, err := ring.Encode()
		if err != nil {
			t.Fatal(err)
		}
		evidence[i] = serveTPGPUVisEvidence{
			Rank: i, Ordinal: 7, CaptureID: capture, Device: "physical-7",
			Clock: "globaltimer", Ring: data,
		}
		ranks[i] = serveTPGPUVisRank{
			Rank: i, Ordinal: 7, CaptureID: capture, Device: "physical-7",
			StartNS: int64(host) - min(int64(host)/2, int64(time.Minute)), EndNS: int64(host) + int64(time.Minute),
			Calibration: iket.ClockCalibration{Rank: i, HostBaseNs: host, DeviceBaseNs: tick, Scale: float64(i + 1),
				UncertaintyNs: 4, Samples: 3, DriftBoundPPM: 11},
			KernelNames: map[uint32]string{1: "TP step"},
			Read: func(context.Context) (serveTPGPUVisEvidence, error) {
				reads[i]++
				return evidence[i], nil
			},
		}
	}

	launch, profileFixture := serveTPGPUVisProfileFixture(t, ranks[0])
	evidence[0].Launches = []serveTPGPUVisObservedLaunch{launch}
	profileReads := 0
	ranks[0].ReadProfiles = func(context.Context) ([]serveTPGPUVisProfile, error) {
		profileReads++
		return []serveTPGPUVisProfile{profileFixture}, nil
	}
	digest := profileFixture.Launch.CubinSHA256

	group := new(serveGPUVisTestGroup)
	handler, err := newServeTPGPUVis("secret", group, ranks, 1)
	if err != nil {
		t.Fatal(err)
	}
	app := NewTelemetryServer(nil, Config{gpuvisHandler: handler})
	t.Cleanup(func() { _ = app.Close() })
	request := func(method, rank, credential string) *httptest.ResponseRecorder {
		r := httptest.NewRequest(method, serveGPUVisPath+"?rank="+rank, nil)
		r.Header.Set("Authorization", credential)
		w := httptest.NewRecorder()
		app.ServeHTTP(w, r)
		return w
	}
	if w := request("GET", "0", ""); w.Code != 403 || reads != [2]int{} || profileReads != 0 {
		t.Fatalf("unauthorized read: status %d, reads %v", w.Code, reads)
	}
	if w := request("POST", "0", "Bearer secret"); w.Code != 405 || reads != [2]int{} || profileReads != 0 {
		t.Fatalf("wrong method read: status %d, reads %v", w.Code, reads)
	}
	if w := request("GET", "2", "Bearer secret"); w.Code != 503 || reads != [2]int{} || profileReads != 0 {
		t.Fatalf("invalid rank read: status %d, reads %v", w.Code, reads)
	}

	now := time.Now()
	sub := ncclx.Submission{Rank: 0, Device: 7, Transport: ncclx.TransportCUDAPeer, Operation: ncclx.AllReduceResidual, Start: now, End: now.Add(time.Microsecond)}
	outside := sub
	outside.Start = outside.Start.Add(2 * time.Minute)
	outside.End = outside.End.Add(2 * time.Minute)
	group.observe(outside)
	group.observe(sub)
	group.observe(sub)
	sub.Rank = 1
	group.observe(sub)
	for i := range ranks {
		w := request("GET", fmt.Sprint(i), "Bearer secret")
		if w.Code != 200 {
			t.Fatalf("rank %d: status %d: %s", i, w.Code, w.Body)
		}
		tl, err := iket.DecodeGPUVisTimeline(w.Body)
		if err != nil {
			t.Fatal(err)
		}
		m := tl.OtherData
		if m["capture_id"] != ranks[i].CaptureID || m["device"] != "physical-7" || m["overwritten"] != "1" ||
			m["host_submission_count"] != "1" || m["host_dropped_submission_count"] != fmt.Sprint(1-i) {
			t.Fatalf("rank %d: metadata %v", i, m)
		}
		var gpu, hostSpan, profile bool
		for _, e := range tl.TraceEvents {
			switch e.Cat {
			case "gpu,flight_record":
				gpu = gpu || (e.Name == "TP step" && e.Dur == float64(i+1) && e.Ts == float64(host+uint64(i+1)*1_000)/1000)
			case "host,cuda_peer":
				hostSpan = hostSpan || (e.Tid == i && e.Dur == 1)
			case "profiler,capture_evidence":
				profile = profile || (e.Ph == "M" && e.Ts == 0 && e.Args["kernel"] == "fill" && e.Args["cubin_sha256"] == digest)
			}
		}
		if !gpu || !hostSpan || profile != (i == 0) {
			t.Fatalf("rank %d: GPU %v, host %v, cubin evidence %v", i, gpu, hostSpan, profile)
		}
	}
	profileFixture.Launch.Correlation++
	if w := request("GET", "0", "Bearer secret"); w.Code != 503 {
		t.Fatalf("foreign profiler launch returned %d", w.Code)
	}
	profileFixture.Launch.Correlation--
	evidence[0].Clock = "clock64"
	if w := request("GET", "0", "Bearer secret"); w.Code != 503 {
		t.Fatalf("clock64 evidence returned %d", w.Code)
	}
	evidence[0].Clock = "globaltimer"
	ring := evidence[0].Ring
	evidence[0].Ring = ring[:len(ring)-1]
	if w := request("GET", "0", "Bearer secret"); w.Code != 503 {
		t.Fatalf("truncated ring returned %d", w.Code)
	}
	evidence[0].Ring = ring
	sub.Rank, sub.Device = 0, 8
	group.observe(sub)
	if w := request("GET", "0", "Bearer secret"); w.Code != 503 {
		t.Fatalf("foreign observer device returned %d", w.Code)
	}
	evidence[1].CaptureID = evidence[0].CaptureID
	if w := request("GET", "1", "Bearer secret"); w.Code != 503 {
		t.Fatalf("foreign capture evidence returned %d", w.Code)
	}
}

func TestServeTPGPUVisRequiresTPBackend(t *testing.T) {
	app := NewTelemetryServer(nil, Config{tpGPUVisWindow: time.Second, tpGPUVisToken: "token"})
	t.Cleanup(func() { _ = app.Close() })
	if app.continuousInitErr == nil {
		t.Fatal("accepted TP capture without a CUDA TP backend")
	}
	w := httptest.NewRecorder()
	app.ServeHTTP(w, httptest.NewRequest("GET", serveGPUVisPath+"?rank=0", nil))
	if w.Code != 404 {
		t.Fatalf("unavailable TP capture route returned %d", w.Code)
	}
}
