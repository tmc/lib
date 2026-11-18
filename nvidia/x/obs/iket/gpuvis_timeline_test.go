package iket_test

import (
	"bytes"
	"strings"
	"testing"

	cudaflightrecorder "github.com/tmc/lib/nvidia/x/obs/iket"
	iket "github.com/tmc/lib/nvidia/x/obs/iket/ikettrace"
)

func TestGPUVisTimelineFromSnapshot(t *testing.T) {
	cfg := iket.FlightConfig{
		RingPtr: 0x7f0010000000,
		Mode:    iket.FlightModeEntryExit,
		Mask:    0x00000001,
	}
	ring, err := iket.NewFlightRing(8, cfg)
	if err != nil {
		t.Fatalf("NewFlightRing: %v", err)
	}

	ring.Append(iket.FlightRecord{Clock: 1000, KernelID: 1, Flags: iket.FlightFlagEntry, SMID: 0, CTAID: 0})
	ring.Append(iket.FlightRecord{Clock: 1100, KernelID: 2, Flags: iket.FlightFlagEntry, SMID: 1, CTAID: 1})
	ring.Append(iket.FlightRecord{Clock: 1450, KernelID: 1, Flags: iket.FlightFlagExit, SMID: 0, CTAID: 0})
	ring.Append(iket.FlightRecord{Clock: 1600, KernelID: 2, Flags: iket.FlightFlagExit, SMID: 1, CTAID: 1})

	snap, err := cudaflightrecorder.DecodeFlightRing(ring, cudaflightrecorder.FlightRingDecodeOptions{
		KernelNames: map[uint32]string{
			1: "gemm_kernel",
			2: "vector_add",
		},
		ClockToNs: func(clock uint64) int64 { return int64(clock * 10) },
	})
	if err != nil {
		t.Fatalf("DecodeFlightRing: %v", err)
	}

	timeline, err := snap.GPUVisTimeline()
	if err != nil {
		t.Fatalf("GPUVisTimeline: %v", err)
	}

	if timeline.Format != cudaflightrecorder.GPUVisTimelineFormat {
		t.Errorf("format = %q, want %q", timeline.Format, cudaflightrecorder.GPUVisTimelineFormat)
	}

	// Filter for complete span events ("X")
	var spans []cudaflightrecorder.GPUVisEvent
	for _, ev := range timeline.TraceEvents {
		if ev.Ph == "X" {
			spans = append(spans, ev)
		}
	}

	if len(spans) != 2 {
		t.Fatalf("len(spans) = %d, want 2", len(spans))
	}

	// Verify events are ordered by start timestamp
	ev0 := spans[0]
	if ev0.Name != "gemm_kernel" || ev0.Ts != 10.0 || ev0.Dur != 4.5 {
		t.Errorf("ev0 = %+v, want gemm_kernel ts=10.0 dur=4.5", ev0)
	}
	if ev0.Cat != "gpu,flight_record" {
		t.Errorf("ev0.Cat = %q, want gpu,flight_record", ev0.Cat)
	}

	ev1 := spans[1]
	if ev1.Name != "vector_add" || ev1.Ts != 11.0 || ev1.Dur != 5.0 {
		t.Errorf("ev1 = %+v, want vector_add ts=11.0 dur=5.0", ev1)
	}
}

func TestGPUVisTimelineExportAndDecodeRoundTrip(t *testing.T) {
	cfg := iket.FlightConfig{
		RingPtr: 0x1000,
		Mode:    iket.FlightModeEntryExit,
	}
	ring, err := iket.NewFlightRing(4, cfg)
	if err != nil {
		t.Fatalf("NewFlightRing: %v", err)
	}
	ring.Append(iket.FlightRecord{Clock: 200, KernelID: 10, Flags: iket.FlightFlagEntry, SMID: 2, CTAID: 3})
	ring.Append(iket.FlightRecord{Clock: 500, KernelID: 10, Flags: iket.FlightFlagExit, SMID: 2, CTAID: 3})

	snap, err := cudaflightrecorder.DecodeFlightRing(ring, cudaflightrecorder.FlightRingDecodeOptions{})
	if err != nil {
		t.Fatalf("DecodeFlightRing: %v", err)
	}

	var buf bytes.Buffer
	if err := cudaflightrecorder.ExportGPUVisTimeline(&buf, snap); err != nil {
		t.Fatalf("ExportGPUVisTimeline: %v", err)
	}

	decoded, err := cudaflightrecorder.DecodeGPUVisTimeline(&buf)
	if err != nil {
		t.Fatalf("DecodeGPUVisTimeline: %v", err)
	}

	if decoded.Format != cudaflightrecorder.GPUVisTimelineFormat {
		t.Errorf("decoded format = %q, want %q", decoded.Format, cudaflightrecorder.GPUVisTimelineFormat)
	}

	var spans []cudaflightrecorder.GPUVisEvent
	for _, ev := range decoded.TraceEvents {
		if ev.Ph == "X" {
			spans = append(spans, ev)
		}
	}

	if len(spans) != 1 {
		t.Fatalf("len(spans) = %d, want 1", len(spans))
	}
	if spans[0].Dur != 0.3 {
		t.Errorf("decoded event dur = %f, want 0.3", spans[0].Dur)
	}
}

func TestBundleGPUVisTimelineIntegration(t *testing.T) {
	bundle := cudaflightrecorder.NewBundle(cudaflightrecorder.Manifest{
		Reason: "test_integration",
	})

	// Before timeline, export returns error
	var buf bytes.Buffer
	if err := bundle.ExportGPUVisTimeline(&buf); err == nil {
		t.Errorf("bundle.ExportGPUVisTimeline expected error on missing timeline, got nil")
	}

	// Add timeline file directly into bundle
	jsonTimeline := `{
  "format": "gpuvis.timeline.v1",
  "displayTimeUnit": "ns",
  "traceEvents": [
    {
      "name": "mock_kernel",
      "cat": "gpu,flight_record",
      "ph": "X",
      "ts": 100.0,
      "dur": 50.0,
      "pid": 1,
      "tid": 1
    }
  ]
}`
	bundle.Files["gpuvis_timeline.json"] = []byte(jsonTimeline)

	tl, err := bundle.GPUVisTimeline()
	if err != nil {
		t.Fatalf("bundle.GPUVisTimeline: %v", err)
	}
	if tl.Format != cudaflightrecorder.GPUVisTimelineFormat {
		t.Fatalf("tl.Format = %q, want %q", tl.Format, cudaflightrecorder.GPUVisTimelineFormat)
	}
	if len(tl.TraceEvents) != 1 || tl.TraceEvents[0].Name != "mock_kernel" {
		t.Errorf("traceEvents = %+v, want mock_kernel", tl.TraceEvents)
	}

	// Export should now succeed
	buf.Reset()
	if err := bundle.ExportGPUVisTimeline(&buf); err != nil {
		t.Fatalf("bundle.ExportGPUVisTimeline: %v", err)
	}
	if !strings.Contains(buf.String(), "mock_kernel") {
		t.Errorf("exported timeline missing mock_kernel: %s", buf.String())
	}
}
