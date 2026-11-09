package main

import (
	"testing"
	"time"

	"github.com/tmc/lib/nvidia/x/cudaotlp"
	"github.com/tmc/lib/nvidia/x/cudaprofile/iket"
)

// TestEgraphIKETWallClock exports a step timed on a device clock 5 s behind
// CLOCK_MONOTONIC, calibrated by bracketed samples, and checks that every
// span lands at the wall-clock time it ran and that the session records the
// capture's start; uncalibrated, the export keeps device time and says so.
func TestEgraphIKETWallClock(t *testing.T) {
	const (
		deviceLag = 5_000_000_000             // device reads 5 s behind CLOCK_MONOTONIC
		bootUnix  = 1_794_000_000_000_000_000 // Unix ns when CLOCK_MONOTONIC read 0
	)
	cfg := llama32_1B
	newIK := func() *egraphIKET {
		eg := newBoundIKETDecoder(t, &cfg, egraphOptions{Profile: mustProfile(t, "L4"), Attn: true, AttnSplits: -1, IKET: true})
		ik := eg.ik
		ik.traceID = egraphSpanID("test", "trace", 0)
		ts, err := ik.timings(eg, fakeStepBuffers(t, eg, func(i int) uint64 { return 3000 }))
		if err != nil {
			t.Fatal(err)
		}
		spans := ik.spans(eg, 0, 9, ts)
		if err := ik.keep(0, spans[:1], spans[1:], egraphStepTimes{}); err != nil {
			t.Fatal(err)
		}
		return ik
	}

	ik := newIK()
	var samples []iket.ClockSample
	for i := range 32 {
		h := uint64(deviceLag + 1_000_000 + i*10_000) // around the fake step, which starts at device 1 ms
		samples = append(samples, iket.ClockSample{HostStartNs: h - 2000, DeviceTick: h - deviceLag, HostEndNs: h + 2000})
	}
	cal, err := iket.CalibrateFromSamples(samples, iket.CalibrationConfig{TimerTickNs: 1024})
	if err != nil {
		t.Fatal(err)
	}
	ik.clock = egraphClock{cal: cal, samples: samples, tickNs: 1024, wallNs: bootUnix}
	device := ik.steps[0].head[0].Start
	out, _, err := ik.export(&cfg)
	if err != nil {
		t.Fatal(err)
	}
	session := out[0]
	want := bootUnix + deviceLag + device
	if d := int64(out[1].Start) - int64(want); d < -int64(cal.UncertaintyNs) || d > int64(cal.UncertaintyNs) {
		t.Errorf("step starts at %d, want %d ± %d", out[1].Start, want, cal.UncertaintyNs)
	}
	if session.Attrs["clock.domain"] != "unix_wall" || session.Attrs["capture.start_unix_ns"] != int64(session.Start) || session.Attrs["clock.wall_offset_ns"] != int64(bootUnix) {
		t.Errorf("session clock attributes %v %v %v, start %d", session.Attrs["clock.domain"], session.Attrs["capture.start_unix_ns"], session.Attrs["clock.wall_offset_ns"], session.Start)
	}
	year := time.Unix(0, int64(session.Start)).UTC().Year()
	for _, s := range out {
		if y := time.Unix(0, int64(s.Start)).UTC().Year(); y != year || year < 2026 || s.Start < session.Start || s.End > session.End {
			t.Fatalf("%s at %d (%d), outside session [%d, %d] of %d", s.Name, s.Start, y, session.Start, session.End, year)
		}
	}

	// The control: uncalibrated, spans keep the device's time, in 1970.
	raw, _, err := newIK().export(&cfg)
	if err != nil {
		t.Fatal(err)
	}
	if raw[0].Attrs["clock.domain"] != "device_globaltimer" || raw[0].Attrs["capture.start_unix_ns"] != nil || raw[1].Start != device {
		t.Errorf("uncalibrated: domain %v capture.start_unix_ns %v start %d, want device_globaltimer, none, %d",
			raw[0].Attrs["clock.domain"], raw[0].Attrs["capture.start_unix_ns"], raw[1].Start, device)
	}
}

// TestEgraphIKETTickFloor checks that kernel and stage spans of at most one
// tick of the device timer say so, and longer ones do not; with no
// measured tick, no span claims a resolution.
func TestEgraphIKETTickFloor(t *testing.T) {
	cfg := llama32_1B
	for _, mega := range []bool{false, true} {
		eg := newBoundIKETDecoder(t, &cfg, egraphOptions{Profile: mustProfile(t, "GB10"), Attn: true, AttnSplits: -1, Mega: mega, IKET: true})
		ik := eg.ik
		ik.traceID = egraphSpanID("test", "trace", 0)
		// Launch i lasts 1024 ns when i is even, 1024·5 ns when odd.
		ts, err := ik.timings(eg, fakeStepBuffers(t, eg, func(i int) uint64 { return 1024 * uint64(1+4*(i%2)) }))
		if err != nil {
			t.Fatal(err)
		}
		for _, s := range ik.spans(eg, 0, 9, ts) {
			if _, ok := s.Attrs["iket.tick_ns"]; ok {
				t.Fatalf("%s: iket.tick_ns with no measured tick", s.Name)
			}
		}
		ik.clock.tickNs = 1024
		below, above := 0, 0
		for _, s := range ik.spans(eg, 0, 9, ts) {
			kind := s.Attrs["span_kind"]
			if kind != cudaotlp.SpanKindKernel && kind != cudaotlp.SpanKindIKETStage {
				continue
			}
			ns := s.Attrs["duration_ns"].(int64)
			want := ns <= 1024+1023
			if s.Attrs["iket.tick_ns"] != int64(1024) || s.Attrs["iket.duration_ticks"] != ns/1024 || s.Attrs["iket.below_tick"] != want {
				t.Errorf("mega=%v %s of %d ns: tick %v ticks %v below %v", mega, s.Name, ns, s.Attrs["iket.tick_ns"], s.Attrs["iket.duration_ticks"], s.Attrs["iket.below_tick"])
			}
			if want {
				below++
			} else {
				above++
			}
		}
		if below == 0 || above == 0 {
			t.Errorf("mega=%v: %d spans below a tick and %d above; the test needs both", mega, below, above)
		}
	}
}
