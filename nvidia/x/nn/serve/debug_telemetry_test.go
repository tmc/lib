package serve

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/fabric/ncclx"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/limiter"
	"github.com/tmc/lib/nvidia/x/obs/cudaprof/stallmap"
	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

func telemetrySnapshot(t *testing.T) *GPUVisSnapshot {
	t.Helper()
	ring, err := iket.NewFlightRing(8, ikettrace.FlightConfig{
		RingPtr: 0x1000, Mode: iket.FlightModeEntryExit, Mask: 1,
	})
	if err != nil {
		t.Fatal(err)
	}
	ring.Append(iket.FlightRecord{Clock: 1000, KernelID: 1, Flags: iket.FlightFlagEntry})
	ring.Append(iket.FlightRecord{Clock: 1500, KernelID: 1, Flags: iket.FlightFlagExit})
	snap, err := iket.DecodeFlightRing(ring, iket.FlightRingDecodeOptions{
		KernelNames: map[uint32]string{1: "kernel"},
		ClockToNs:   func(clock uint64) int64 { return int64(clock) },
	})
	if err != nil {
		t.Fatal(err)
	}
	anchor := time.Now()
	digest := strings.Repeat("a", 64)
	return &GPUVisSnapshot{
		Ring: snap, CaptureID: "capture1", Device: "device1", StartNs: 500, EndNs: 2500,
		NCCL: &GPUVisNCCL{
			CaptureID: "capture1", Device: "device1", DeviceOrdinal: 1, HostAnchor: anchor, TimelineAnchorNs: 1000, UncertaintyNs: 5,
			Submissions: []ncclx.Submission{
				{Rank: 3, Device: 1, Transport: ncclx.TransportLibNCCL, Operation: ncclx.AllReduce, Start: anchor.Add(250), End: anchor.Add(500)},
			},
		},
		Kernels: []GPUVisKernel{{
			CaptureID: "capture1", Device: "device1", CubinSHA256: digest,
			StallMap: &stallmap.Map{Schema: stallmap.Schema, Kernel: "kernel", CubinSHA256: digest, TotalSamples: 17},
			Limiter:  &limiter.Verdict{Kernel: "kernel", Limiter: "memory"},
		}},
	}
}

func TestGPUVisTelemetryRoute(t *testing.T) {
	snap := telemetrySnapshot(t)
	calls := 0
	h, err := New(nil, "test").HandlerWithDebug(DebugRoutes{
		Authorize: func(r *http.Request) bool { return r.Header.Get("Authorization") == "test" },
		Telemetry: func(context.Context) (*GPUVisSnapshot, error) {
			calls++
			if calls == 2 {
				return nil, errors.New("collection failed")
			}
			return snap, nil
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		method      string
		auth        bool
		code, calls int
	}{
		{"GET", false, 403, 0},
		{"POST", true, 405, 0},
		{"GET", true, 200, 1},
		{"GET", true, 503, 2},
	} {
		r := httptest.NewRequest(tt.method, "/debug/gpuvis", nil)
		if tt.auth {
			r.Header.Set("Authorization", "test")
		}
		w := httptest.NewRecorder()
		h.ServeHTTP(w, r)
		if w.Code != tt.code || calls != tt.calls {
			t.Fatalf("status %d and %d calls, want %d and %d", w.Code, calls, tt.code, tt.calls)
		}
		if w.Code != 200 {
			continue
		}
		tl, err := iket.DecodeGPUVisTimeline(w.Body)
		if err != nil {
			t.Fatal(err)
		}
		counts := make(map[string]int)
		for _, e := range tl.TraceEvents {
			switch e.Name {
			case "kernel":
				if e.Ph == "X" && e.Ts == 1 && e.Dur == 0.5 {
					counts[e.Name]++
				}
			case "NCCL submission":
				if e.Ph == "X" && e.Ts == 1.25 && e.Dur == 0.25 && e.Tid == 3 && e.Args["transport"] == "libnccl" && e.Args["operation"] == "all_reduce" {
					counts[e.Name]++
				}
			case "kernel_profile":
				m, ok := e.Args["stallmap"].(map[string]any)
				v, okVerdict := e.Args["limiter"].(map[string]any)
				if e.Ph == "M" && ok && m["total_samples"] == float64(17) &&
					okVerdict && v["limiter"] == "memory" && e.Args["cubin_sha256"] == snap.Kernels[0].CubinSHA256 {
					counts[e.Name]++
				}
			}
		}
		if counts["kernel"] != 1 || counts["NCCL submission"] != 1 || counts["kernel_profile"] != 1 ||
			tl.OtherData["capture_id"] != snap.CaptureID || tl.OtherData["device"] != snap.Device {
			t.Fatalf("unexpected joined telemetry: %+v", tl)
		}
	}
}

func TestGPUVisTelemetryRefusesUnrelatedEvidence(t *testing.T) {
	for _, tt := range []struct {
		name   string
		change func(*GPUVisSnapshot)
	}{
		{"ring-clock", func(s *GPUVisSnapshot) { s.Ring.Spans[0].EntryNs = 0 }},
		{"ordinal", func(s *GPUVisSnapshot) { s.NCCL.Submissions[0].Device = 7 }},
		{"clock", func(s *GPUVisSnapshot) { s.NCCL.TimelineAnchorNs = 0 }},
		{"device", func(s *GPUVisSnapshot) { s.NCCL.Device = "other" }},
		{"capture", func(s *GPUVisSnapshot) { s.Kernels[0].CaptureID = "other" }},
		{"cubin", func(s *GPUVisSnapshot) { s.Kernels[0].StallMap.CubinSHA256 = strings.Repeat("b", 64) }},
		{"kernel", func(s *GPUVisSnapshot) { s.Kernels[0].Limiter.Kernel = "other" }},
	} {
		t.Run(tt.name, func(t *testing.T) {
			s := telemetrySnapshot(t)
			tt.change(s)
			if got, err := s.Timeline(); got != nil || err == nil {
				t.Fatal("unrelated evidence was merged")
			}
		})
	}
}

func TestGPUVisTelemetryDistinguishesMissingSubmissionsFromEmpty(t *testing.T) {
	s := telemetrySnapshot(t)
	s.NCCL.Submissions = nil
	empty, err := s.Timeline()
	if err != nil || empty.OtherData["host_submission_count"] != "0" {
		t.Fatalf("successful empty collection: %+v, %v", empty, err)
	}
	s.NCCL = nil
	missing, err := s.Timeline()
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := missing.OtherData["host_submission_count"]; ok {
		t.Fatalf("missing collection represented as observed: %+v", missing.OtherData)
	}
}

type submissionGroup struct {
	observe func(ncclx.Submission)
}

func (g *submissionGroup) SetObserver(fn func(ncclx.Submission)) { g.observe = fn }

func TestGPUVisTelemetrySource(t *testing.T) {
	snap := telemetrySnapshot(t)
	calibration := *snap.NCCL
	sub := calibration.Submissions[0]
	calibration.Submissions = nil
	snap.NCCL = nil
	group := new(submissionGroup)
	provider, err := GPUVisTelemetrySource(group, calibration, 1, func(context.Context) (*GPUVisSnapshot, error) {
		return snap, nil
	})
	if err != nil {
		t.Fatal(err)
	}
	initial, err := provider(t.Context())
	if err != nil || initial.NCCL == nil || len(initial.NCCL.Submissions) != 0 {
		t.Fatalf("initial = %+v, %v", initial, err)
	}
	foreign := sub
	foreign.Device++
	group.observe(foreign)
	group.observe(sub)
	group.observe(sub)
	got, err := provider(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	tl, err := got.Timeline()
	if err != nil {
		t.Fatal(err)
	}
	if tl.OtherData["nccl_submission_count"] != "1" || tl.OtherData["host_dropped_submission_count"] != "1" {
		t.Fatalf("unexpected count metadata: %v", tl.OtherData)
	}
	if snap.NCCL != nil || len(initial.NCCL.Submissions) != 0 {
		t.Fatal("provider mutated the source capture or earlier snapshot")
	}
	wallOnly := sub
	wallOnly.Start = wallOnly.Start.Round(0)
	group.observe(wallOnly)
	if got, err := provider(t.Context()); got != nil || err == nil {
		t.Fatalf("malformed observation yielded %+v, %v", got, err)
	}
}

func TestGPUVisTelemetryPeerTransport(t *testing.T) {
	s := telemetrySnapshot(t)
	s.NCCL.Submissions[0].Transport = ncclx.TransportCUDAPeer
	s.NCCL.Submissions[0].Operation = ncclx.AllReduceResidual
	tl, err := s.Timeline()
	if err != nil {
		t.Fatal(err)
	}
	if _, ok := tl.OtherData["nccl_submission_count"]; ok {
		t.Fatal("CUDA peer submission counted as a libNCCL call")
	}
	if tl.OtherData["host_submission_count"] != "1" {
		t.Fatal("missing observed host submission")
	}
	for _, e := range tl.TraceEvents {
		if e.Name == "CUDA peer submission" && e.Cat == "host,cuda_peer" && e.Tid == 3 &&
			e.Args["transport"] == ncclx.TransportCUDAPeer && e.Args["operation"] == ncclx.AllReduceResidual {
			return
		}
	}
	t.Fatal("missing CUDA peer transport evidence")
}
