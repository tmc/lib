package main

import (
	"context"
	"crypto/sha256"
	"crypto/subtle"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"

	nnserve "github.com/tmc/lib/nvidia/x/nn/serve"
	"github.com/tmc/lib/nvidia/x/obs/iket"
)

const serveGPUVisPath = "/debug/gpuvis"

// serveGPUVisCapture is the producer's attestation that the decoded ring
// timestamps are on the stated, calibrated host clock axis.
type serveGPUVisCapture struct {
	CaptureID string `json:"capture_id"`
	Device    string `json:"device"`
	Clock     string `json:"clock"`
	StartNS   int64  `json:"start_ns"`
	EndNS     int64  `json:"end_ns"`
}

func openServeGPUVis(path, token string) (http.Handler, error) {
	if token == "" {
		return nil, errors.New("LLAMA_GPUVIS_TOKEN is required with -gpuvis-retained-bundle")
	}
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer f.Close()
	s, err := readServeGPUVis(f)
	if err != nil {
		return nil, err
	}
	return newServeGPUVis(token, func(context.Context) (*nnserve.GPUVisSnapshot, error) {
		return s, nil
	})
}

func readServeGPUVis(r io.Reader) (*nnserve.GPUVisSnapshot, error) {
	b, err := iket.ReadBundle(r)
	if err != nil {
		return nil, err
	}
	var c serveGPUVisCapture
	if err := json.Unmarshal(b.Files["gpuvis_capture.json"], &c); err != nil {
		return nil, fmt.Errorf("decode gpuvis_capture.json: %w", err)
	}
	if c.Clock != "host_monotonic_ns" || len(b.Files["flight_ring.json"]) == 0 {
		return nil, errors.New("GPUVis bundle requires a decoded ring on the calibrated host monotonic clock")
	}
	ring, err := b.FlightRingSnapshot()
	if err != nil {
		return nil, err
	}
	if err := ring.Header.Validate(); err != nil {
		return nil, fmt.Errorf("validate retained GPUVis ring: %w", err)
	}
	s := &nnserve.GPUVisSnapshot{Ring: ring, CaptureID: c.CaptureID, Device: c.Device, StartNs: c.StartNS, EndNs: c.EndNS}
	if _, err := s.Timeline(); err != nil {
		return nil, err
	}
	return s, nil
}

func newServeGPUVis(token string, provider func(context.Context) (*nnserve.GPUVisSnapshot, error)) (http.Handler, error) {
	if token == "" || provider == nil {
		return nil, errors.New("GPUVis requires a bearer token and snapshot provider")
	}
	want := sha256.Sum256([]byte(token))
	return nnserve.New(nil, "").HandlerWithDebug(nnserve.DebugRoutes{
		Authorize: func(r *http.Request) bool {
			scheme, credential, ok := strings.Cut(r.Header.Get("Authorization"), " ")
			if !ok || !strings.EqualFold(scheme, "Bearer") {
				return false
			}
			got := sha256.Sum256([]byte(credential))
			return subtle.ConstantTimeCompare(got[:], want[:]) == 1
		},
		Telemetry: provider,
	})
}
