package serve

import (
	"context"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/iket"
	"github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

func TestHandlerWithDebug(t *testing.T) {
	s := New(nil, "test")
	for _, path := range []string{"/debug/gpuvis", "/debug/hotswap/v1/push_stage"} {
		w := httptest.NewRecorder()
		s.Handler().ServeHTTP(w, httptest.NewRequest(http.MethodGet, path, nil))
		if w.Code != http.StatusNotFound {
			t.Fatalf("default %s returned %d", path, w.Code)
		}
	}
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
	var snapshots, swaps int
	routes := DebugRoutes{
		GPUVis: func(context.Context) (*iket.FlightRingSnapshot, error) {
			snapshots++
			return snap, nil
		},
		Hotswap: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			swaps++
			if r.Method != http.MethodPost || r.URL.Path != "/v1/push_stage" || r.URL.Query().Get("generation") != "1" {
				t.Errorf("forwarded request %s %s", r.Method, r.URL)
			}
			w.WriteHeader(http.StatusNoContent)
		}),
	}
	if h, err := s.HandlerWithDebug(routes); h != nil || err == nil {
		t.Fatal("debug routes accepted without authorization")
	}
	routes.Authorize = func(r *http.Request) bool { return r.Header.Get("Authorization") == "test" }
	h, err := s.HandlerWithDebug(routes)
	if err != nil {
		t.Fatal(err)
	}
	for _, tt := range []struct {
		method, path string
		auth         bool
		code         int
	}{
		{http.MethodGet, "/v1/models", false, http.StatusOK},
		{http.MethodGet, "/debug/trace.pftrace", false, http.StatusServiceUnavailable},
		{http.MethodGet, "/debug/gpuvis", false, http.StatusForbidden},
		{http.MethodPost, "/debug/hotswap", false, http.StatusForbidden},
		{http.MethodPost, "/debug/hotswap/v1/push_stage", false, http.StatusForbidden},
		{http.MethodPost, "/debug/gpuvis", true, http.StatusMethodNotAllowed},
		{http.MethodGet, "/debug/gpuvis", true, http.StatusOK},
		{http.MethodPost, "/debug/hotswap/v1/push_stage?generation=1", true, http.StatusNoContent},
	} {
		w := httptest.NewRecorder()
		r := httptest.NewRequest(tt.method, tt.path, nil)
		if tt.auth {
			r.Header.Set("Authorization", "test")
		}
		h.ServeHTTP(w, r)
		if w.Code != tt.code {
			t.Fatalf("%s %s returned %d, want %d", tt.method, tt.path, w.Code, tt.code)
		}
		if tt.path == "/debug/gpuvis" && tt.code == http.StatusOK {
			timeline, err := iket.DecodeGPUVisTimeline(w.Body)
			if err != nil || timeline.Format != iket.GPUVisTimelineFormat ||
				w.Header().Get("Content-Type") != "application/json" ||
				w.Header().Get("Cache-Control") != "no-store" {
				t.Fatalf("GPUVis response %+v with headers %v, error %v", timeline, w.Header(), err)
			}
			seen := false
			for _, ev := range timeline.TraceEvents {
				if ev.Ph == "X" && ev.Name == "kernel" && ev.Ts == 1 && ev.Dur == 0.5 {
					seen = true
				}
			}
			if !seen {
				t.Fatal("GPUVis export is missing the recorded kernel span")
			}
		}
	}
	if snapshots != 1 || swaps != 1 {
		t.Fatalf("snapshots=%d swaps=%d", snapshots, swaps)
	}
}

func TestHandlerWithDebugUnavailableSnapshot(t *testing.T) {
	h, err := New(nil, "test").HandlerWithDebug(DebugRoutes{
		Authorize: func(*http.Request) bool { return true },
		GPUVis: func(context.Context) (*iket.FlightRingSnapshot, error) {
			return nil, errors.New("provider failed")
		},
	})
	if err != nil {
		t.Fatal(err)
	}
	w := httptest.NewRecorder()
	h.ServeHTTP(w, httptest.NewRequest(http.MethodGet, "/debug/gpuvis", nil))
	if w.Code != http.StatusServiceUnavailable {
		t.Fatalf("unavailable snapshot returned %d", w.Code)
	}
}
