//go:build !tpu

package main

import (
	"testing"

	"github.com/tmc/lib/nvidia/x/obs/iket"
)

func TestServeTPGPUVisRecorder(t *testing.T) {
	rank := serveTPGPUVisRank{
		Rank: 1, Ordinal: 4, CaptureID: "capture-r1", Device: "cuda:device",
		StartNS: 100, EndNS: 500,
		Calibration: iket.ClockCalibration{Rank: 1, HostBaseNs: 200, DeviceBaseNs: 1000, Scale: 2},
		KernelNames: map[uint32]string{serveTPGPUVisStepID: "TP step"},
	}
	r, err := newServeTPGPUVisRecorder(rank, 2)
	if err != nil {
		t.Fatal(err)
	}
	r.record(1010, 1020)
	r.record(1030, 1040)
	r.record(1150, 1151) // The step crosses the calibrated capture end.
	rank.Read = r.read
	s, err := rank.snapshot(t.Context())
	if err != nil {
		t.Fatal(err)
	}
	if s.CaptureID != rank.CaptureID || s.Device != rank.Device || s.Ring.Header.Dropped != 2 ||
		s.Ring.Overwritten != 2 || len(s.Ring.Spans) != 1 {
		t.Fatalf("inconsistent capture: %+v", s)
	}
	span := s.Ring.Spans[0]
	if span.EntryNs != 260 || span.ExitNs != 280 || span.KernelName != "TP step" {
		t.Fatalf("calibrated step = %+v", span)
	}
	r.record(1041, 1039)
	if _, err := rank.snapshot(t.Context()); err == nil {
		t.Fatal("reported capture after invalid timestamp pair")
	}
}
